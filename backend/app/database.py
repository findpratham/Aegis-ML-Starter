from __future__ import annotations
import os
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import JSON, DateTime, Float, Integer, String, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


class Base(DeclarativeBase):
    pass


class Incident(Base):
    __tablename__ = "incidents"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    predicted_type: Mapped[str] = mapped_column(String(64))
    known_scenario: Mapped[str | None] = mapped_column(String(64), nullable=True)
    detector: Mapped[str] = mapped_column(String(30))
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    review_status: Mapped[str] = mapped_column(String(20), default="pending")
    source: Mapped[str] = mapped_column(String(64), default="simulator")
    top_signals: Mapped[list] = mapped_column(JSON)
    suggested_checks: Mapped[list] = mapped_column(JSON)
    telemetry: Mapped[list] = mapped_column(JSON)


def make_engine(url: str | None = None):
    url = url or os.getenv("AEGIS_DATABASE_URL", "sqlite:///./data/aegis.db")
    if url.startswith("sqlite:///") and ":memory:" not in url:
        db_path = Path(url.removeprefix("sqlite:///"))
        db_path.parent.mkdir(parents=True, exist_ok=True)
    opts = {"connect_args": {"check_same_thread": False}} if url.startswith("sqlite:") else {}
    return create_engine(url, pool_pre_ping=True, **opts)


def session_factory(engine):
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
