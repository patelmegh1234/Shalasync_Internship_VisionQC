"""SQLAlchemy models for Active Learning Annotation Queue & Versioned Model Registry."""

from __future__ import annotations

import datetime as dt
import json
from typing import Any

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker

from app.core.config import get_settings


class Base(DeclarativeBase):
    pass


class ActiveLearningItem(Base):
    __tablename__ = "active_learning_queue"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    filename: Mapped[str] = mapped_column(String(160), nullable=False)
    object_key: Mapped[str] = mapped_column(String(256), nullable=False)
    uncertainty_score: Mapped[float] = mapped_column(Float, nullable=False)
    mean_entropy: Mapped[float] = mapped_column(Float, nullable=False)
    min_margin: Mapped[float] = mapped_column(Float, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="PENDING_REVIEW", index=True)
    predicted_boxes_json: Mapped[str] = mapped_column(Text, nullable=False)
    corrected_boxes_json: Mapped[str | None] = mapped_column(Text, nullable=True)
    operator_notes: Mapped[str | None] = mapped_column(String(512), nullable=True)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: dt.datetime.now(dt.UTC)
    )


class ModelVersionRecord(Base):
    __tablename__ = "model_registry"

    version: Mapped[str] = mapped_column(String(48), primary_key=True)
    precision: Mapped[str] = mapped_column(String(16), nullable=False)
    stage: Mapped[str] = mapped_column(String(24), default="CANDIDATE", index=True)
    map_50: Mapped[float] = mapped_column(Float, nullable=False)
    mean_iou: Mapped[float] = mapped_column(Float, nullable=False)
    speedup_vs_fp32: Mapped[float] = mapped_column(Float, nullable=False)
    map_delta_pct: Mapped[float] = mapped_column(Float, nullable=False)
    p95_latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    gate_passed: Mapped[bool] = mapped_column(Boolean, default=False)
    artifact_path: Mapped[str] = mapped_column(String(256), nullable=False)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: dt.datetime.now(dt.UTC)
    )


class InspectionEventRecord(Base):
    __tablename__ = "inspection_events"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    filename: Mapped[str] = mapped_column(String(160), nullable=False)
    defect_count: Mapped[int] = mapped_column(Integer, default=0)
    routed_to_al: Mapped[bool] = mapped_column(Boolean, default=False)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    summary_json: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[dt.datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: dt.datetime.now(dt.UTC)
    )


def get_session_factory():
    settings = get_settings()
    connect_args = {"check_same_thread": False} if settings.database_url.startswith("sqlite") else {}
    engine = create_engine(settings.database_url, connect_args=connect_args, future=True)
    Base.metadata.create_all(bind=engine)
    return sessionmaker(bind=engine, autoflush=False, autocommit=False, class_=Session)


def save_inspection_event(session: Session, result: dict[str, Any]) -> None:
    rec = InspectionEventRecord(
        id=result["inspection_id"],
        filename=result["filename"],
        defect_count=len(result.get("int8_detections", [])),
        routed_to_al=bool(result.get("routed_to_active_learning", False)),
        latency_ms=float(result["int8_latency_ms"]),
        summary_json=json.dumps(
            {
                "classes": [d["class_name"] for d in result.get("int8_detections", [])],
                "uncertainty": result.get("uncertainty_score", 0.0),
            }
        ),
    )
    session.add(rec)
    session.commit()


def enqueue_active_learning(
    session: Session,
    item_id: str,
    filename: str,
    object_key: str,
    uncertainty_score: float,
    mean_entropy: float,
    min_margin: float,
    predicted_boxes: list[dict[str, Any]],
) -> None:
    row = ActiveLearningItem(
        id=item_id,
        filename=filename,
        object_key=object_key,
        uncertainty_score=uncertainty_score,
        mean_entropy=mean_entropy,
        min_margin=min_margin,
        status="PENDING_REVIEW",
        predicted_boxes_json=json.dumps(predicted_boxes),
    )
    session.add(row)
    session.commit()


def list_active_learning_items(session: Session, status_filter: str = "ALL") -> list[dict[str, Any]]:
    q = session.query(ActiveLearningItem)
    if status_filter != "ALL":
        q = q.filter(ActiveLearningItem.status == status_filter)
    rows = q.order_by(ActiveLearningItem.created_at.desc()).limit(100).all()
    return [
        {
            "id": r.id,
            "filename": r.filename,
            "object_key": r.object_key,
            "uncertainty_score": r.uncertainty_score,
            "mean_entropy": r.mean_entropy,
            "min_margin": r.min_margin,
            "status": r.status,
            "predicted_boxes": json.loads(r.predicted_boxes_json),
            "corrected_boxes": json.loads(r.corrected_boxes_json) if r.corrected_boxes_json else None,
            "operator_notes": r.operator_notes,
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]
