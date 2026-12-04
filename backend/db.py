"""SQLAlchemy persistence for CausalTwin events, interventions, and challenge audits."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
from sqlalchemy import DateTime, Float, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "causaltwin.db"


def get_database_url() -> str:
    env_url = os.getenv("DATABASE_URL")
    if env_url:
        return env_url
    DEFAULT_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{DEFAULT_DB_PATH}"


class Base(DeclarativeBase):
    pass


class TwinEventRecord(Base):
    __tablename__ = "twin_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(timezone.utc))
    step: Mapped[int] = mapped_column(Integer)
    event_type: Mapped[str] = mapped_column(String(48))
    detail: Mapped[str] = mapped_column(Text)


class InterventionLogRecord(Base):
    __tablename__ = "intervention_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=lambda: datetime.now(timezone.utc))
    step: Mapped[int] = mapped_column(Integer)
    intervention_json: Mapped[str] = mapped_column(Text)
    risk_before: Mapped[float] = mapped_column(Float)
    predicted_risk_after: Mapped[float] = mapped_column(Float)
    oracle_risk_after: Mapped[float] = mapped_column(Float)
    prevented: Mapped[int] = mapped_column(Integer)


class CausalStore:
    """Thread-safe SQLite/PostgreSQL persistence helper."""

    def __init__(self, database_url: str | None = None) -> None:
        url = database_url or get_database_url()
        connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
        self.engine = create_engine(url, connect_args=connect_args, future=True)
        Base.metadata.create_all(self.engine)
        self.SessionLocal = sessionmaker(bind=self.engine, autoflush=False, autocommit=False)

    def log_event(self, step: int, event_type: str, detail: str) -> None:
        with self.SessionLocal() as s:
            s.add(TwinEventRecord(step=int(step), event_type=str(event_type), detail=str(detail)))
            s.commit()

    def log_intervention(
        self,
        step: int,
        intervention_json: str,
        risk_before: float,
        predicted_risk_after: float,
        oracle_risk_after: float,
        prevented: bool,
    ) -> None:
        with self.SessionLocal() as s:
            s.add(
                InterventionLogRecord(
                    step=int(step),
                    intervention_json=intervention_json,
                    risk_before=float(risk_before),
                    predicted_risk_after=float(predicted_risk_after),
                    oracle_risk_after=float(oracle_risk_after),
                    prevented=1 if prevented else 0,
                )
            )
            s.commit()

    def list_events(self, limit: int = 80) -> List[Dict[str, Any]]:
        with self.SessionLocal() as s:
            rows = s.query(TwinEventRecord).order_by(TwinEventRecord.id.desc()).limit(limit).all()
            return [
                {"id": r.id, "step": r.step, "event": r.event_type, "detail": r.detail, "created_at": r.created_at.isoformat()}
                for r in rows
            ]

    def list_interventions(self, limit: int = 40) -> List[Dict[str, Any]]:
        with self.SessionLocal() as s:
            rows = s.query(InterventionLogRecord).order_by(InterventionLogRecord.id.desc()).limit(limit).all()
            return [
                {
                    "id": r.id,
                    "step": r.step,
                    "intervention": r.intervention_json,
                    "risk_before": r.risk_before,
                    "predicted_risk_after": r.predicted_risk_after,
                    "oracle_risk_after": r.oracle_risk_after,
                    "prevented": bool(r.prevented),
                }
                for r in rows
            ]
