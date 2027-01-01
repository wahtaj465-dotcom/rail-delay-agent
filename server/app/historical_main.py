
"""Dedicated entry point for the historical forecasting backend."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI

from app.core.config import Settings
from app.main import create_app

SERVER_ROOT = Path(__file__).resolve().parents[1]

HISTORICAL_ENV_FILE = (
    SERVER_ROOT / ".env.historical.example"
)


def create_historical_app() -> FastAPI:
    """Create the historical application without editing .env."""

    if not HISTORICAL_ENV_FILE.is_file():
        raise RuntimeError(
            "Historical environment template is missing."
        )

    settings = Settings(
        _env_file=HISTORICAL_ENV_FILE,
        app_mode="historical",
        data_dir=SERVER_ROOT / "data_real",
        database_url=None,
        seed_demo=False,
        live_source="disabled",
        live_poll_seconds=0,
        config_dir=SERVER_ROOT / "app" / "config",
        historical_model_dir=(
            SERVER_ROOT
            / "datasets"
            / "models"
            / "real_pilot_v1"
        ),
        llm_provider="fake",
    )

    return create_app(settings=settings)
