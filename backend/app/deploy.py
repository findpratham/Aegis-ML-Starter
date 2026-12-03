"""Serve the full Aegis application."""

import os
from pathlib import Path

from fastapi.staticfiles import StaticFiles

# Convert Render's PostgreSQL URL to the
# format expected by our psycopg driver.

database_url = os.getenv("AEGIS_DATABASE_URL", "")

if database_url.startswith("postgresql://"):
    os.environ["AEGIS_DATABASE_URL"] = (
        "postgresql+psycopg://"
        + database_url[len("postgresql://"):]
    )

elif database_url.startswith("postgres://"):
    os.environ["AEGIS_DATABASE_URL"] = (
        "postgresql+psycopg://"
        + database_url[len("postgres://"):]
    )

# Load the existing FastAPI application.
from .main import app

# Point to the React production build.
frontend_directory = (
    Path(__file__).resolve().parents[2]
    / "frontend"
    / "dist"
)

# Serve React without changing the API routes.
app.mount(
    "/",
    StaticFiles(
        directory=str(frontend_directory),
        html=True,
    ),
    name="frontend",
)
