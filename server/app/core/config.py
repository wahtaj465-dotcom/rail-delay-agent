
"""Application settings loaded from environment variables and server/.env."""

from __future__ import annotations

from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

SERVER_DIR = Path(__file__).resolve().parents[2]
REPO_DIR = SERVER_DIR.parent

DEMO_DATA_DIR = SERVER_DIR / "data"
HISTORICAL_DATA_DIR = SERVER_DIR / "data_real"

Effort = Literal["low", "medium", "high", "xhigh", "max"]
AppMode = Literal["demo", "historical"]
LiveSourceMode = Literal["simulated", "http", "disabled"]


class Settings(BaseSettings):
    """Typed configuration for the whole backend."""

    model_config = SettingsConfigDict(
        env_file=SERVER_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- App -----------------------------------------------------------------
    app_name: str = "Rail Delay Agent"
    app_mode: AppMode = "demo"

    log_level: str = "INFO"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    seed_demo: bool = True

    # --- Storage -------------------------------------------------------------
    data_dir: Path = DEMO_DATA_DIR
    database_url: str | None = None

    # --- LLM -----------------------------------------------------------------
    llm_provider: Literal["anthropic", "fake"] = "anthropic"
    anthropic_api_key: SecretStr | None = None
    anthropic_model: str = "claude-opus-5-5"
    anthropic_effort: Effort = "medium"
    intent_effort: Effort = "low"
    max_concurrency: int = 4

    # --- Live feed -----------------------------------------------------------
    live_source: LiveSourceMode = "simulated"
    live_poll_seconds: float = 5.0

    live_start: datetime = datetime(2026, 11, 27, 12, 0)
    live_speed: float = 10.0

    running_status_api_url: str | None = None
    running_status_api_key: SecretStr | None = None
    running_status_timeout: float = 10.0

    http_user_agent: str = (
        "rail-delay-agent/0.1 "
        "(+https://github.com/aditya699/rail-delay-agent)"
    )

    # --- Data-driven configuration -------------------------------------------
    config_dir: Path = SERVER_DIR / "app" / "config"
    samples_dir: Path = REPO_DIR / "samples"

    # --- Saved historical forecasting model ----------------------------------
    historical_model_dir: Path = (
        SERVER_DIR / "datasets" / "models" / "real_pilot_v1"
    )

    @field_validator(
        "data_dir",
        "config_dir",
        "samples_dir",
        "historical_model_dir",
        mode="after",
    )
    @classmethod
    def _resolve_relative(cls, value: Path) -> Path:
        """Resolve relative paths against the server directory."""
        if not value.is_absolute():
            value = SERVER_DIR / value

        return value.resolve()

    @model_validator(mode="after")
    def _validate_operating_mode(self) -> Settings:
        """Reject incompatible or unsafe operating configurations."""

        if self.app_mode == "historical":

            if self.data_dir != HISTORICAL_DATA_DIR.resolve():
                raise ValueError(
                    "Historical mode requires DATA_DIR=data_real."
                )

            if self.database_url:
                raise ValueError(
                    "DATABASE_URL overrides are not supported "
                    "in historical pilot mode."
                )

            if self.seed_demo:
                raise ValueError(
                    "Historical mode requires SEED_DEMO=false."
                )

            if self.live_source != "disabled":
                raise ValueError(
                    "Historical mode requires LIVE_SOURCE=disabled."
                )

            if self.live_poll_seconds != 0:
                raise ValueError(
                    "Historical mode requires LIVE_POLL_SECONDS=0."
                )

        else:

            if self.data_dir == HISTORICAL_DATA_DIR.resolve():
                raise ValueError(
                    "Demo mode cannot use the historical data directory."
                )

            if self.live_source == "disabled":
                raise ValueError(
                    "LIVE_SOURCE=disabled is reserved for historical mode."
                )

        return self

    @property
    def is_historical(self) -> bool:
        """Whether the historical forecasting system is selected."""
        return self.app_mode == "historical"

    @property
    def is_demo(self) -> bool:
        """Whether the original simulated application is selected."""
        return self.app_mode == "demo"

    @property
    def network_filename(self) -> str:
        """Select the network configuration for the current mode."""
        return (
            "network_real.json"
            if self.is_historical
            else "network.json"
        )

    @property
    def analysis_filename(self) -> str:
        """Select the analysis configuration for the current mode."""
        return (
            "analysis_real.json"
            if self.is_historical
            else "analysis.json"
        )

    @property
    def network_path(self) -> Path:
        return self.config_dir / self.network_filename

    @property
    def analysis_path(self) -> Path:
        return self.config_dir / self.analysis_filename

    @property
    def sqlalchemy_url(self) -> str:
        """Database URL, defaulting to SQLite inside data_dir."""
        return self.database_url or (
            f"sqlite:///{(self.data_dir / 'rail.db').as_posix()}"
        )

    @property
    def cors_origin_list(self) -> list[str]:
        """CORS_ORIGINS split on commas."""
        return [
            origin.strip()
            for origin in self.cors_origins.split(",")
            if origin.strip()
        ]

    @property
    def model_label(self) -> str:
        """LLM label displayed by the existing application."""
        return (
            self.anthropic_model
            if self.llm_provider == "anthropic"
            else "demo"
        )


@lru_cache
def get_settings() -> Settings:
    """Return the cached process-wide settings."""
    return Settings()
