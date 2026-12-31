"""Active Learning Object Store (MinIO-compatible) & Gated Model Promotion Registry."""

from __future__ import annotations

import json
import uuid
from typing import Any

from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.db.models import ActiveLearningItem, ModelVersionRecord


def store_object_artifact(item_id: str, filename: str, raw_bytes: bytes) -> str:
    """Persist uncertain frame into local S3/MinIO-compatible bucket directory."""
    settings = get_settings()
    bucket_dir = settings.object_store_dir / "active-learning"
    bucket_dir.mkdir(parents=True, exist_ok=True)
    safe = filename.split("/")[-1].split("\\")[-1]
    obj_key = f"active-learning/{item_id}_{safe}"
    target = (settings.object_store_dir / obj_key).resolve()
    target.write_bytes(raw_bytes)
    return obj_key


def load_object_artifact(object_key: str) -> bytes | None:
    settings = get_settings()
    target = (settings.object_store_dir / object_key).resolve()
    if not str(target).startswith(str(settings.object_store_dir.resolve())) or not target.exists():
        return None
    return target.read_bytes()


def seed_initial_model_registry(session: Session, bench_report: dict[str, Any]) -> None:
    """Register baseline FP32 and quantized INT8 versions from benchmark report."""
    if not bench_report:
        return
    fp32 = bench_report.get("onnx_fp32", {})
    int8 = bench_report.get("onnx_int8", {})
    speedup = float(bench_report.get("effective_edge_speedup", 1.0))
    map_delta = float(bench_report.get("map_delta_pct", 0.0))
    settings = get_settings()

    if not session.query(ModelVersionRecord).filter_by(version="v1.0.0-fp32").first():
        session.add(
            ModelVersionRecord(
                version="v1.0.0-fp32",
                precision="FP32",
                stage="ARCHIVED",
                map_50=float(fp32.get("map_50", 0.0)),
                mean_iou=float(fp32.get("mean_iou", 0.0)),
                speedup_vs_fp32=1.0,
                map_delta_pct=0.0,
                p95_latency_ms=float(fp32.get("p95_latency_ms", 0.0)),
                gate_passed=True,
                artifact_path="artifacts/visionqc_fp32.onnx",
            )
        )

    gate_ok = (
        speedup >= settings.min_speedup_gate
        and map_delta <= settings.max_map_drop_pct_gate
        and float(int8.get("map_50", 0.0)) >= settings.min_map_50_gate
    )
    if not session.query(ModelVersionRecord).filter_by(version="v1.0.0-int8").first():
        session.add(
            ModelVersionRecord(
                version="v1.0.0-int8",
                precision="INT8",
                stage="PRODUCTION" if gate_ok else "CANDIDATE",
                map_50=float(int8.get("map_50", 0.0)),
                mean_iou=float(int8.get("mean_iou", 0.0)),
                speedup_vs_fp32=speedup,
                map_delta_pct=map_delta,
                p95_latency_ms=float(int8.get("p95_latency_ms", 0.0)),
                gate_passed=gate_ok,
                artifact_path="artifacts/visionqc_int8.onnx",
            )
        )
    session.commit()


def register_candidate_version(
    session: Session,
    version: str,
    precision: str,
    map_50: float,
    mean_iou: float,
    speedup_vs_fp32: float,
    map_delta_pct: float,
    p95_latency_ms: float,
) -> dict[str, Any]:
    settings = get_settings()
    gate_passed = (
        speedup_vs_fp32 >= settings.min_speedup_gate
        and map_delta_pct <= settings.max_map_drop_pct_gate
        and map_50 >= settings.min_map_50_gate
    )
    rec = ModelVersionRecord(
        version=version,
        precision=precision,
        stage="CANDIDATE",
        map_50=map_50,
        mean_iou=mean_iou,
        speedup_vs_fp32=speedup_vs_fp32,
        map_delta_pct=map_delta_pct,
        p95_latency_ms=p95_latency_ms,
        gate_passed=gate_passed,
        artifact_path="artifacts/visionqc_int8.onnx",
    )
    merged = session.merge(rec)
    session.commit()
    session.refresh(merged)
    return serialize_version(merged)


def promote_model_version(session: Session, version: str) -> dict[str, Any]:
    rec = session.query(ModelVersionRecord).filter_by(version=version).first()
    if rec is None:
        raise KeyError(f"Model version '{version}' not found.")
    if not rec.gate_passed:
        raise PermissionError(
            "Promotion gate blocked: candidate failed speedup >= 2.0x or mAP delta <= 1.5% threshold."
        )
    # Demote current PRODUCTION to ARCHIVED
    for prod in session.query(ModelVersionRecord).filter_by(stage="PRODUCTION").all():
        prod.stage = "ARCHIVED"
    rec.stage = "PRODUCTION"
    session.commit()
    return serialize_version(rec)


def serialize_version(r: ModelVersionRecord) -> dict[str, Any]:
    return {
        "version": r.version,
        "precision": r.precision,
        "stage": r.stage,
        "map_50": r.map_50,
        "mean_iou": r.mean_iou,
        "speedup_vs_fp32": r.speedup_vs_fp32,
        "map_delta_pct": r.map_delta_pct,
        "p95_latency_ms": r.p95_latency_ms,
        "gate_passed": r.gate_passed,
        "artifact_path": r.artifact_path,
        "created_at": r.created_at.isoformat(),
    }


def list_model_versions(session: Session) -> list[dict[str, Any]]:
    rows = session.query(ModelVersionRecord).order_by(ModelVersionRecord.created_at.desc()).all()
    return [serialize_version(r) for r in rows]


def approve_annotated_batch(session: Session, item_ids: list[str]) -> dict[str, Any]:
    """Approve corrected Active Learning items into a versioned training manifest."""
    settings = get_settings()
    items = session.query(ActiveLearningItem).filter(ActiveLearningItem.id.in_(item_ids)).all()
    approved = []
    for item in items:
        item.status = "APPROVED_FOR_RETRAIN"
        approved.append(
            {
                "id": item.id,
                "object_key": item.object_key,
                "boxes": json.loads(item.corrected_boxes_json or item.predicted_boxes_json),
            }
        )
    session.commit()

    batch_id = f"batch_{uuid.uuid4().hex[:8]}"
    manifest_dir = settings.object_store_dir / "training-batches"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / f"{batch_id}.json"
    manifest_path.write_text(json.dumps({"batch_id": batch_id, "items": approved}, indent=2))
    return {"batch_id": batch_id, "approved_count": len(approved), "manifest": str(manifest_path)}
