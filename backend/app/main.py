
"""Aegis research prototype API.

Features:
- Infrastructure incident detection
- Synthetic failure simulation
- Incident history and human review
- ML model status
- Synthetic ML experiment results
- Real SMD autoencoder evaluation results
- Three-model SMD comparison across two machines

Research prototype only.
No login, live infrastructure control, or automated remediation.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path

import json
import os
import secrets

import numpy as np

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from .database import (
    Base,
    Incident,
    make_engine,
    session_factory,
)

from .detection import (
    model_status,
    predict,
)

from .simulator import (
    FEATURES,
    SCENARIOS,
    WINDOW_SIZE,
    as_records,
    generate_window,
)


# ==================================================
# CONFIGURATION
# ==================================================

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


# ==================================================
# REQUEST AND RESPONSE MODELS
# ==================================================

class TelemetryPoint(BaseModel):
    cpu_pct: float = Field(ge=0, le=100)
    memory_pct: float = Field(ge=0, le=100)
    requests_per_sec: float = Field(ge=0)
    latency_ms: float = Field(ge=0)
    db_connections: float = Field(ge=0)
    error_rate_pct: float = Field(ge=0, le=100)


class AnalyzeRequest(BaseModel):
    telemetry: list[TelemetryPoint] = Field(
        min_length=WINDOW_SIZE,
        max_length=WINDOW_SIZE,
    )

    source: str = Field(
        default="api",
        min_length=1,
        max_length=64,
    )

    persist: bool = True


class DemoRequest(BaseModel):
    scenario: str = "database_exhaustion"
    seed: int | None = None


class ReviewRequest(BaseModel):
    review_status: str


class IncidentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime
    predicted_type: str
    known_scenario: str | None
    detector: str
    confidence: float | None
    review_status: str
    source: str
    top_signals: list[str]
    suggested_checks: list[str]
    telemetry: list[dict]


# ==================================================
# EXPERIMENT RESULT HELPERS
# ==================================================

def load_experiment_result(filename: str):
    """Read a saved ML evaluation result from disk.

    Returns None if the file does not exist.
    Raises an error if a saved file is unreadable.
    """

    result_path = ARTIFACTS_DIR / filename

    if not result_path.is_file():
        return None

    try:
        with result_path.open(
            "r",
            encoding="utf-8",
        ) as file:
            return json.load(file)

    except (OSError, json.JSONDecodeError) as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to load experiment result: {filename}",
        ) from exc


# ==================================================
# FASTAPI APPLICATION
# ==================================================

def create_app(database_url: str | None = None) -> FastAPI:

    engine = make_engine(database_url)
    SessionLocal = session_factory(engine)

    # ----------------------------------------------
    # Application lifecycle
    # ----------------------------------------------

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        Base.metadata.create_all(bind=engine)

        yield

        engine.dispose()

    app = FastAPI(
        title="Aegis Incident Research API",
        description=(
            "AI-assisted infrastructure incident detection "
            "and deep-learning research platform."
        ),
        version="0.2.0",
        lifespan=lifespan,
    )

    # ----------------------------------------------
    # CORS configuration
    # ----------------------------------------------

    allowed = [
        origin.strip()
        for origin in os.getenv(
            "AEGIS_CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173",
        ).split(",")
        if origin.strip()
    ]

    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed,
        allow_methods=["GET", "POST", "PATCH"],
        allow_headers=["Content-Type"],
    )

    # ----------------------------------------------
    # Database session dependency
    # ----------------------------------------------

    def get_db():
        with SessionLocal() as db:
            yield db

    # ==================================================
    # INCIDENT ANALYSIS
    # ==================================================

    def analyze(
        window: np.ndarray,
        *,
        source: str,
        db: Session,
        scenario: str | None = None,
        persist: bool = True,
    ):
        """Predict incident type and optionally store it."""

        outcome = predict(window)

        if not persist:
            return {
                **outcome,
                "incident": None,
            }

        incident = Incident(
            predicted_type=outcome["label"],
            detector=outcome["detector"],
            confidence=outcome["confidence"],
            known_scenario=scenario,
            source=source,
            top_signals=outcome["top_signals"],
            suggested_checks=outcome["suggested_checks"],
            telemetry=as_records(window),
            review_status="pending",
        )

        db.add(incident)
        db.commit()
        db.refresh(incident)

        return {
            **outcome,
            "incident": IncidentOut.model_validate(incident),
        }

    # ==================================================
    # SYSTEM HEALTH
    # ==================================================

    @app.get(
        "/api/health",
        tags=["System"],
    )
    def health(db: Session = Depends(get_db)):
        """Check API, database, and model status."""

        db.execute(text("SELECT 1"))

        return {
            "status": "ok",
            "database": "connected",
            "model": model_status(),
        }

    # ==================================================
    # MODEL STATUS
    # ==================================================

    @app.get(
        "/api/model-status",
        tags=["Machine Learning"],
    )
    def status():
        """Return the active incident detection configuration."""

        return model_status()

    # ==================================================
    # SYNTHETIC ML EXPERIMENT RESULTS
    # ==================================================

    @app.get(
        "/api/experiments",
        tags=["Machine Learning"],
    )
    def experiments():
        """Return MLP and 1D-CNN evaluation results.

        Includes original synthetic tests and
        shifted synthetic workload tests.

        This endpoint does not train models.
        """

        models = []

        for name in ("mlp", "1d_cnn"):

            test_results = load_experiment_result(
                f"{name}_results.json"
            )

            shifted_results = load_experiment_result(
                f"{name}_shifted_results.json"
            )

            models.append(
                {
                    "name": name,
                    "test": test_results,
                    "shifted": shifted_results,
                }
            )

        return {
            "source": "synthetic_telemetry",
            "models": models,
            "note": (
                "Synthetic experiments only. "
                "Results do not establish production accuracy."
            ),
        }

    # ==================================================
    # REAL SMD AUTOENCODER RESULTS
    # ==================================================

    @app.get(
        "/api/experiments/smd",
        tags=["Machine Learning"],
    )
    def smd_experiment():
        """Return real SMD anomaly detection results.

        Reads the saved evaluation metrics from:
        artifacts/smd_autoencoder_results.json

        The results are produced by:
        python -m ml.train_smd_autoencoder
        """

        results = load_experiment_result(
            "smd_autoencoder_results.json"
        )

        if results is None:
            raise HTTPException(
                status_code=404,
                detail=(
                    "SMD autoencoder results not found. "
                    "Run: python -m ml.train_smd_autoencoder"
                ),
            )

        return results

    # ==================================================
    # REAL SMD MODEL COMPARISON — TWO MACHINES
    # ==================================================

    @app.get(
        "/api/experiments/smd/comparison",
        tags=["Machine Learning"],
    )
    def smd_comparison():
        """Return the saved three-model results for both SMD machines.

        The models were retrained on each machine's own normal data.
        This is an offline research comparison, not live detection.
        """

        machine_one_files = {
            "original_autoencoder": "smd_autoencoder_results.json",
            "robust_autoencoder": "smd_autoencoder_robust_results.json",
            "isolation_forest": "smd_baseline_results.json",
        }

        machine_one_models = {}

        for name, filename in machine_one_files.items():
            result = load_experiment_result(filename)

            if result is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Missing SMD experiment result: {filename}",
                )

            machine_one_models[name] = result

        machine_two = load_experiment_result(
            "smd_machine-1-2_comparison.json"
        )

        if machine_two is None:
            raise HTTPException(
                status_code=404,
                detail=(
                    "Machine 1-2 comparison results not found. "
                    "Run: python -m ml.evaluate_smd_machine2"
                ),
            )

        return {
            "machine-1-1": {
                "machine": "machine-1-1",
                "models": machine_one_models,
            },
            "machine-1-2": machine_two,
        }

    # ==================================================
    # INCIDENT HISTORY
    # ==================================================

    @app.get(
        "/api/incidents",
        response_model=list[IncidentOut],
        tags=["Incidents"],
    )
    def incidents(
        limit: int = Query(
            30,
            ge=1,
            le=200,
        ),
        db: Session = Depends(get_db),
    ):
        """Return recent infrastructure incidents."""

        statement = (
            select(Incident)
            .order_by(
                Incident.created_at.desc(),
                Incident.id.desc(),
            )
            .limit(limit)
        )

        return db.scalars(statement).all()

    # ----------------------------------------------
    # Fetch individual incident
    # ----------------------------------------------

    @app.get(
        "/api/incidents/{incident_id}",
        response_model=IncidentOut,
        tags=["Incidents"],
    )
    def get_incident(
        incident_id: int,
        db: Session = Depends(get_db),
    ):

        incident = db.get(
            Incident,
            incident_id,
        )

        if not incident:
            raise HTTPException(
                status_code=404,
                detail="Incident not found",
            )

        return incident

    # ==================================================
    # ANALYZE TELEMETRY
    # ==================================================

    @app.post(
        "/api/analyze",
        tags=["Detection"],
    )
    def api_analyze(
        payload: AnalyzeRequest,
        db: Session = Depends(get_db),
    ):
        """Analyze 32 telemetry readings."""

        window = np.asarray(
            [
                [
                    getattr(row, feature)
                    for feature in FEATURES
                ]
                for row in payload.telemetry
            ],
            dtype=np.float32,
        )

        return analyze(
            window,
            source=payload.source,
            db=db,
            persist=payload.persist,
        )

    # ==================================================
    # SYNTHETIC INCIDENT SIMULATION
    # ==================================================

    @app.post(
        "/api/demo/incidents",
        tags=["Simulation"],
    )
    def demo(
        payload: DemoRequest,
        db: Session = Depends(get_db),
    ):
        """Generate and analyze a simulated failure."""

        if payload.scenario not in SCENARIOS:
            raise HTTPException(
                status_code=422,
                detail=(
                    "Unknown scenario. Choose one of: "
                    + ", ".join(SCENARIOS)
                ),
            )

        seed = (
            payload.seed
            if payload.seed is not None
            else secrets.randbits(32)
        )

        window = generate_window(
            payload.scenario,
            seed=seed,
        )

        return analyze(
            window,
            source="synthetic-demo",
            db=db,
            scenario=payload.scenario,
        )

    # ==================================================
    # HUMAN INCIDENT REVIEW
    # ==================================================

    @app.patch(
        "/api/incidents/{incident_id}/review",
        response_model=IncidentOut,
        tags=["Incidents"],
    )
    def review(
        incident_id: int,
        payload: ReviewRequest,
        db: Session = Depends(get_db),
    ):
        """Update an incident's human review status."""

        valid_statuses = {
            "pending",
            "reviewed",
            "dismissed",
        }

        if payload.review_status not in valid_statuses:
            raise HTTPException(
                status_code=422,
                detail=(
                    "review_status must be pending, "
                    "reviewed, or dismissed"
                ),
            )

        incident = db.get(
            Incident,
            incident_id,
        )

        if not incident:
            raise HTTPException(
                status_code=404,
                detail="Incident not found",
            )

        incident.review_status = payload.review_status

        db.commit()
        db.refresh(incident)

        return incident

    # ----------------------------------------------
    # Application instance
    # ----------------------------------------------

    return app


app = create_app()
