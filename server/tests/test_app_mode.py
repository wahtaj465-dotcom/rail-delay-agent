
"""Tests for application operating modes and configuration safeguards."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from app.container import build_container
from app.core.config import (
    DEMO_DATA_DIR,
    HISTORICAL_DATA_DIR,
    SERVER_DIR,
    Settings,
)


def historical_settings(**overrides: object) -> Settings:
    """Construct historical settings without reading the local .env."""

    values: dict[str, object] = {
        "app_mode": "historical",
        "data_dir": HISTORICAL_DATA_DIR,
        "database_url": None,
        "seed_demo": False,
        "live_source": "disabled",
        "live_poll_seconds": 0,
        "llm_provider": "fake",
        **overrides,
    }

    return Settings(
        _env_file=None,
        **values,
    )  # type: ignore[arg-type, call-arg]


def test_default_demo_mode() -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="fake",
    )

    assert settings.app_mode == "demo"
    assert settings.is_demo
    assert not settings.is_historical

    assert settings.data_dir == DEMO_DATA_DIR.resolve()
    assert settings.network_filename == "network.json"
    assert settings.analysis_filename == "analysis.json"

    assert settings.seed_demo is True
    assert settings.live_source == "simulated"


def test_valid_historical_mode() -> None:
    settings = historical_settings()

    assert settings.app_mode == "historical"
    assert settings.is_historical
    assert not settings.is_demo

    assert settings.data_dir == HISTORICAL_DATA_DIR.resolve()
    assert settings.seed_demo is False
    assert settings.live_source == "disabled"
    assert settings.live_poll_seconds == 0


def test_historical_configuration_paths() -> None:
    settings = historical_settings()

    assert settings.network_path == (
        SERVER_DIR / "app" / "config" / "network_real.json"
    )

    assert settings.analysis_path == (
        SERVER_DIR / "app" / "config" / "analysis_real.json"
    )

    assert settings.historical_model_dir == (
        SERVER_DIR / "datasets" / "models" / "real_pilot_v1"
    ).resolve()


def test_historical_database_url() -> None:
    settings = historical_settings()

    expected = (
        f"sqlite:///{(HISTORICAL_DATA_DIR / 'rail.db').as_posix()}"
    )

    assert settings.sqlalchemy_url == expected


def test_relative_paths() -> None:
    settings = historical_settings(
        data_dir=Path("data_real"),
        config_dir=Path("app/config"),
        historical_model_dir=Path(
            "datasets/models/real_pilot_v1"
        ),
    )

    assert settings.data_dir == HISTORICAL_DATA_DIR.resolve()

    assert settings.config_dir == (
        SERVER_DIR / "app" / "config"
    ).resolve()

    assert settings.historical_model_dir == (
        SERVER_DIR / "datasets" / "models" / "real_pilot_v1"
    ).resolve()


def test_demo_seeding_rejected_in_historical_mode() -> None:
    with pytest.raises(ValidationError, match="SEED_DEMO=false"):
        historical_settings(seed_demo=True)


@pytest.mark.parametrize("source", ["simulated", "http"])
def test_live_source_rejected_in_historical_mode(
    source: str,
) -> None:
    with pytest.raises(
        ValidationError,
        match="LIVE_SOURCE=disabled",
    ):
        historical_settings(live_source=source)


@pytest.mark.parametrize("seconds", [5, 60, -1])
def test_polling_rejected_in_historical_mode(
    seconds: float,
) -> None:
    with pytest.raises(
        ValidationError,
        match="LIVE_POLL_SECONDS=0",
    ):
        historical_settings(live_poll_seconds=seconds)


def test_demo_database_rejected_in_historical_mode() -> None:
    with pytest.raises(
        ValidationError,
        match="DATA_DIR=data_real",
    ):
        historical_settings(data_dir=DEMO_DATA_DIR)


def test_database_override_rejected_in_historical_mode() -> None:
    with pytest.raises(
        ValidationError,
        match="DATABASE_URL overrides",
    ):
        historical_settings(
            database_url="sqlite:///another_database.db"
        )


def test_historical_directory_rejected_in_demo_mode() -> None:
    with pytest.raises(
        ValidationError,
        match="Demo mode cannot use",
    ):
        Settings(
            _env_file=None,
            app_mode="demo",
            data_dir=HISTORICAL_DATA_DIR,
        )


def test_disabled_source_rejected_in_demo_mode() -> None:
    with pytest.raises(
        ValidationError,
        match="reserved for historical mode",
    ):
        Settings(
            _env_file=None,
            app_mode="demo",
            live_source="disabled",
        )


def test_invalid_application_mode() -> None:
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            app_mode="invalid",  # type: ignore[arg-type]
        )


def test_existing_demo_test_configuration(
    tmp_path: Path,
) -> None:
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "data",
        llm_provider="fake",
        seed_demo=False,
        live_poll_seconds=0,
    )

    assert settings.is_demo
    assert settings.live_source == "simulated"
    assert settings.live_poll_seconds == 0
    assert settings.seed_demo is False


def test_historical_startup_temporarily_blocked() -> None:
    settings = historical_settings()

    with pytest.raises(
        RuntimeError,
        match="Historical backend integration is not enabled yet",
    ):
        build_container(settings)
