"""SQLAlchemy persistence layer for SenseFusion events and reconstruction audits.

Defaults to local SQLite (`data/sensefusion.db`) and seamlessly switches to
PostgreSQL when `DATABASE_URL` is configured.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
from sqlalchemy import DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker


DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "sensefusion.db"


def get_database_url() -> str:
    env_url = os.getenv("DATABASE_URL")
    if env_url:
        return env_url
    DEFAULT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{DEFAULT_DB_PATH}"


class Base(DeclarativeBase):
    pass


class FailureEventRecord(Base):
    __tablename__ = "failure_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(timezone.utc))
    step: Mapped[int] = mapped_column(Integer)
    modality: Mapped[str] = mapped_column(String(32))
    event_type: Mapped[str] = mapped_column(String(48))
    message: Mapped[str] = mapped_column(Text)


class ReconstructionAuditRecord(Base):
    __tablename__ = "reconstruction_audits"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(timezone.utc))
    modality: Mapped[str] = mapped_column(String(32))
    outage_start: Mapped[int] = mapped_column(Integer)
    outage_end: Mapped[int] = mapped_column(Integer)
    steps_inferred: Mapped[int] = mapped_column(Integer)
    rmse: Mapped[float] = mapped_column(Float)
    interval_coverage: Mapped[float] = mapped_column(Float)
    worst_feature: Mapped[str] = mapped_column(String(64))
    audit_mode: Mapped[str] = mapped_column(String(48))


class EventStore:
    """Thread-safe lightweight persistence helper."""

    def __init__(self, database_url: str | None = None) -> None:
        url = database_url or get_database_url()
        connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
        self.engine = create_engine(url, connect_args=connect_args, future=True)
        Base.metadata.create_all(self.engine)
        self.SessionLocal = sessionmaker(bind=self.engine, autoflush=False, autocommit=False)

    def log_event(self, step: int, modality: str, event_type: str, message: str) -> None:
        with self.SessionLocal() as session:
            session.add(
                FailureEventRecord(
                    step=int(step),
                    modality=str(modality),
                    event_type=str(event_type),
                    message=str(message),
                )
            )
            session.commit()

    def log_audit(self, audit: Dict[str, Any]) -> None:
        with self.SessionLocal() as session:
            session.add(
                ReconstructionAuditRecord(
                    modality=str(audit["modality"]),
                    outage_start=int(audit["outage_start"]),
                    outage_end=int(audit["outage_end"]),
                    steps_inferred=int(audit["steps_inferred"]),
                    rmse=float(audit["rmse"]),
                    interval_coverage=float(audit["interval_coverage"]),
                    worst_feature=str(audit["worst_feature"]),
                    audit_mode=str(audit.get("audit_mode", "outage_ground_truth")),
                )
            )
            session.commit()

    def list_audits(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self.SessionLocal() as session:
            rows = (
                session.query(ReconstructionAuditRecord)
                .order_by(ReconstructionAuditRecord.id.desc())
                .limit(limit)
                .all()
            )
            return [
                {
                    "id": r.id,
                    "modality": r.modality,
                    "outage_start": r.outage_start,
                    "outage_end": r.outage_end,
                    "steps_inferred": r.steps_inferred,
                    "rmse": r.rmse,
                    "interval_coverage": r.interval_coverage,
                    "worst_feature": r.worst_feature,
                    "audit_mode": r.audit_mode,
                    "created_at": r.created_at.isoformat(),
                }
                for r in rows
            ]

    def list_events(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self.SessionLocal() as session:
            rows = (
                session.query(FailureEventRecord)
                .order_by(FailureEventRecord.id.desc())
                .limit(limit)
                .all()
            )
            return [
                {
                    "id": r.id,
                    "step": r.step,
                    "modality": r.modality,
                    "type": r.event_type,
                    "message": r.message,
                    "created_at": r.created_at.isoformat(),
                }
                for r in rows
            ]
