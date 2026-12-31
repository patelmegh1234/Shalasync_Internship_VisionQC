"""FastAPI routes for VisionQC edge inspection, Active Learning queue, and Model Registry."""

from __future__ import annotations

import json
import uuid

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
)
from fastapi.responses import FileResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import limiter, validate_image_upload, verify_api_key
from app.db.models import (
    ActiveLearningItem,
    InspectionEventRecord,
    enqueue_active_learning,
    get_session_factory,
    list_active_learning_items,
    save_inspection_event,
)
from app.ml.dataset import DEFECT_CLASSES
from app.services.inference import get_visionqc_engine
from app.services.registry import (
    approve_annotated_batch,
    list_model_versions,
    load_object_artifact,
    promote_model_version,
    register_candidate_version,
    seed_initial_model_registry,
    store_object_artifact,
)

router = APIRouter()
SessionLocal = get_session_factory()


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


class BoundingBoxInput(BaseModel):
    box_xyxy: list[float] = Field(..., min_length=4, max_length=4)
    class_name: str
    confidence: float = 1.0


class AnnotateRequest(BaseModel):
    corrected_boxes: list[BoundingBoxInput]
    operator_notes: str | None = Field(default=None, max_length=400)


class BatchApproveRequest(BaseModel):
    item_ids: list[str] = Field(..., min_length=1)


class CandidateRegisterRequest(BaseModel):
    version: str = Field(..., min_length=3, max_length=48)
    precision: str = Field(default="INT8", pattern="^(FP32|FP16|INT8)$")
    map_50: float = Field(..., ge=0.0, le=1.0)
    mean_iou: float = Field(..., ge=0.0, le=1.0)
    speedup_vs_fp32: float = Field(..., ge=0.1)
    map_delta_pct: float
    p95_latency_ms: float = Field(..., gt=0.0)


@router.get("/health")
def health(db: Session = Depends(get_db)) -> dict:
    engine = get_visionqc_engine()
    if engine.benchmark_report:
        seed_initial_model_registry(db, engine.benchmark_report)
    return {
        "status": "healthy" if engine.is_ready else "degraded_missing_model",
        "service": get_settings().app_name,
        "model_ready": engine.is_ready,
    }


@router.get("/metrics")
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@router.get("/api/v1/benchmark")
def get_quantization_benchmark(db: Session = Depends(get_db)) -> dict:
    engine = get_visionqc_engine()
    if engine.benchmark_report:
        seed_initial_model_registry(db, engine.benchmark_report)
    return {"benchmark": engine.benchmark_report, "classes": DEFECT_CLASSES}


@router.get("/api/v1/samples")
def list_sample_tiles() -> dict:
    sdir = get_settings().samples_dir
    items = []
    if sdir.exists():
        for p in sorted(sdir.glob("*.png")):
            items.append({"filename": p.name, "size_bytes": p.stat().st_size})
    return {"samples": items}


@router.get("/api/v1/samples/{filename}")
def get_sample_tile(filename: str) -> FileResponse:
    sdir = get_settings().samples_dir
    safe = filename.split("/")[-1].split("\\")[-1]
    target = (sdir / safe).resolve()
    if not str(target).startswith(str(sdir.resolve())) or not target.exists():
        raise HTTPException(status_code=404, detail="Sample not found.")
    return FileResponse(target, media_type="image/png", filename=safe)


@router.post("/api/v1/inspect", dependencies=[Depends(verify_api_key)])
@limiter.limit(lambda: get_settings().rate_limit_inspect)
async def inspect_pcb_frame(
    request: Request,
    file: UploadFile = File(...),
    compare_fp32: bool = Query(default=True),
    force_queue: bool = Query(default=False),
    db: Session = Depends(get_db),
) -> dict:
    raw = await file.read()
    safe_name, _ = validate_image_upload(raw, file.filename)

    engine = get_visionqc_engine()
    try:
        res = await engine.inspect_frame(raw, safe_name, compare_fp32=compare_fp32)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if force_queue:
        res["routed_to_active_learning"] = True

    if res["routed_to_active_learning"]:
        al_id = f"AL_{uuid.uuid4().hex[:10].upper()}"
        obj_key = store_object_artifact(al_id, safe_name, raw)
        enqueue_active_learning(
            db,
            item_id=al_id,
            filename=safe_name,
            object_key=obj_key,
            uncertainty_score=res["uncertainty_score"],
            mean_entropy=res["mean_entropy"],
            min_margin=res["min_margin"],
            predicted_boxes=res["int8_detections"],
        )
        res["active_learning_item_id"] = al_id

    save_inspection_event(db, res)
    return res


@router.get("/api/v1/active-learning")
def get_active_learning_queue(
    status_filter: str = Query(default="ALL"),
    db: Session = Depends(get_db),
) -> dict:
    return {"items": list_active_learning_items(db, status_filter=status_filter)}


@router.get("/api/v1/active-learning/{item_id}/image")
def get_active_learning_image(item_id: str, db: Session = Depends(get_db)) -> Response:
    item = db.query(ActiveLearningItem).filter_by(id=item_id).first()
    if item is None:
        raise HTTPException(status_code=404, detail="Active learning item not found.")
    raw = load_object_artifact(item.object_key)
    if raw is None:
        raise HTTPException(status_code=404, detail="Artifact missing in object store.")
    return Response(content=raw, media_type="image/png")


@router.post("/api/v1/active-learning/{item_id}/annotate", dependencies=[Depends(verify_api_key)])
def annotate_active_learning_item(
    item_id: str,
    payload: AnnotateRequest,
    db: Session = Depends(get_db),
) -> dict:
    item = db.query(ActiveLearningItem).filter_by(id=item_id).first()
    if item is None:
        raise HTTPException(status_code=404, detail="Active learning item not found.")
    item.corrected_boxes_json = json.dumps([b.model_dump() for b in payload.corrected_boxes])
    item.operator_notes = payload.operator_notes
    item.status = "ANNOTATED"
    db.commit()
    return {"id": item.id, "status": item.status, "box_count": len(payload.corrected_boxes)}


@router.post("/api/v1/active-learning/approve-batch", dependencies=[Depends(verify_api_key)])
def approve_al_batch(payload: BatchApproveRequest, db: Session = Depends(get_db)) -> dict:
    return approve_annotated_batch(db, payload.item_ids)


@router.get("/api/v1/registry")
def list_registry_versions(db: Session = Depends(get_db)) -> dict:
    engine = get_visionqc_engine()
    if engine.benchmark_report:
        seed_initial_model_registry(db, engine.benchmark_report)
    return {"versions": list_model_versions(db)}


@router.post("/api/v1/registry/candidates", dependencies=[Depends(verify_api_key)])
def register_candidate(payload: CandidateRegisterRequest, db: Session = Depends(get_db)) -> dict:
    return register_candidate_version(db, **payload.model_dump())


@router.post("/api/v1/registry/{version}/promote", dependencies=[Depends(verify_api_key)])
def promote_version(version: str, db: Session = Depends(get_db)) -> dict:
    try:
        return promote_model_version(db, version)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/api/v1/analytics/defects")
def defect_analytics(db: Session = Depends(get_db)) -> dict:
    rows = db.query(InspectionEventRecord).order_by(InspectionEventRecord.created_at.desc()).limit(200).all()
    class_counts: dict[str, int] = {c: 0 for c in DEFECT_CLASSES}
    latencies: list[float] = []
    routed_count = 0
    for r in rows:
        latencies.append(float(r.latency_ms))
        if r.routed_to_al:
            routed_count += 1
        meta = json.loads(r.summary_json)
        for cname in meta.get("classes", []):
            if cname in class_counts:
                class_counts[cname] += 1
    return {
        "total_inspections": len(rows),
        "routed_to_active_learning": routed_count,
        "mean_int8_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "class_distribution": [{"defect_class": k, "count": v} for k, v in class_counts.items()],
    }
