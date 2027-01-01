
"""Tests for isolated historical container initialization."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import app.historical_container as module
from app.core.config import HISTORICAL_DATA_DIR, Settings
from app.db.session import build_readonly_engine
from app.historical_container import (
    HistoricalContainer,
    build_historical_container,
)


def historical_settings() -> Settings:

    return Settings(
        _env_file=None,
        app_mode="historical",
        data_dir=HISTORICAL_DATA_DIR,
        database_url=None,
        seed_demo=False,
        live_source="disabled",
        live_poll_seconds=0,
        llm_provider="fake",
    )


@pytest.fixture
def temporary_database(tmp_path: Path) -> Path:

    path = tmp_path / "historical.db"

    with sqlite3.connect(path) as connection:

        connection.execute(
            "CREATE TABLE run_stops "
            "(id INTEGER PRIMARY KEY)"
        )

        connection.execute(
            "CREATE TABLE live_events "
            "(id INTEGER PRIMARY KEY)"
        )

        connection.execute(
            "INSERT INTO run_stops VALUES (1)"
        )

        connection.commit()

    return path


@pytest.fixture
def dependencies(
    monkeypatch: pytest.MonkeyPatch,
    temporary_database: Path,
) -> tuple[MagicMock, MagicMock]:

    engine = build_readonly_engine(
        temporary_database
    )

    engine_builder = MagicMock(
        return_value=engine
    )

    service = MagicMock()
    service.initialize.return_value = True
    service.ready = True

    service_factory = MagicMock(
        return_value=service
    )

    monkeypatch.setattr(
        module,
        "build_readonly_engine",
        engine_builder,
    )

    monkeypatch.setattr(
        module,
        "ForecastService",
        service_factory,
    )

    try:
        yield engine_builder, service_factory
    finally:
        engine.dispose()


def test_demo_mode_rejected() -> None:

    settings = Settings(
        _env_file=None,
        app_mode="demo",
        llm_provider="fake",
    )

    with pytest.raises(
        ValueError,
        match="APP_MODE=historical",
    ):
        build_historical_container(settings)


def test_historical_container_initialization(
    dependencies: tuple[MagicMock, MagicMock],
) -> None:

    container = build_historical_container(
        historical_settings()
    )

    try:
        assert isinstance(
            container,
            HistoricalContainer,
        )

        assert container.ready
        assert container.settings.is_historical

        assert len(container.catalog.network.trains) == 30
        assert len(container.catalog.network.stations) == 269

    finally:
        container.close()


def test_correct_database_selected(
    dependencies: tuple[MagicMock, MagicMock],
) -> None:

    engine_builder, _ = dependencies

    settings = historical_settings()

    container = build_historical_container(settings)

    try:
        engine_builder.assert_called_once_with(
            settings.data_dir / "rail.db"
        )

    finally:
        container.close()


def test_saved_model_paths(
    dependencies: tuple[MagicMock, MagicMock],
) -> None:

    _, service_factory = dependencies

    settings = historical_settings()

    container = build_historical_container(settings)

    try:
        service_factory.assert_called_once_with(
            model_dir=settings.historical_model_dir,
            network_path=settings.network_path,
        )

        container.forecast_service.initialize.assert_called_once()

    finally:
        container.close()


def test_historical_connection_is_readonly(
    dependencies: tuple[MagicMock, MagicMock],
) -> None:

    container = build_historical_container(
        historical_settings()
    )

    try:
        with container.engine.connect() as connection:

            assert connection.exec_driver_sql(
                "PRAGMA query_only"
            ).scalar_one() == 1

    finally:
        container.close()


def test_failed_model_initialization(
    dependencies: tuple[MagicMock, MagicMock],
) -> None:

    _, service_factory = dependencies

    service_factory.return_value.initialize.return_value = False
    service_factory.return_value.ready = False

    with pytest.raises(
        RuntimeError,
        match="forecast initialization failed",
    ):
        build_historical_container(
            historical_settings()
        )


def test_model_not_ready(
    dependencies: tuple[MagicMock, MagicMock],
) -> None:

    _, service_factory = dependencies

    service_factory.return_value.ready = False

    with pytest.raises(
        RuntimeError,
        match="forecast initialization failed",
    ):
        build_historical_container(
            historical_settings()
        )


def test_missing_database_tables(
    dependencies: tuple[MagicMock, MagicMock],
    temporary_database: Path,
) -> None:

    with sqlite3.connect(
        temporary_database
    ) as connection:

        connection.execute(
            "DROP TABLE live_events"
        )

        connection.commit()

    with pytest.raises(
        RuntimeError,
        match="missing tables",
    ):
        build_historical_container(
            historical_settings()
        )


def test_empty_history_rejected(
    dependencies: tuple[MagicMock, MagicMock],
    temporary_database: Path,
) -> None:

    with sqlite3.connect(
        temporary_database
    ) as connection:

        connection.execute(
            "DELETE FROM run_stops"
        )

        connection.commit()

    with pytest.raises(
        RuntimeError,
        match="contains no records",
    ):
        build_historical_container(
            historical_settings()
        )


def test_unexpected_live_events_rejected(
    dependencies: tuple[MagicMock, MagicMock],
    temporary_database: Path,
) -> None:

    with sqlite3.connect(
        temporary_database
    ) as connection:

        connection.execute(
            "INSERT INTO live_events VALUES (1)"
        )

        connection.commit()

    with pytest.raises(
        RuntimeError,
        match="unexpected live events",
    ):
        build_historical_container(
            historical_settings()
        )


def test_container_ready_property(
    dependencies: tuple[MagicMock, MagicMock],
) -> None:

    container = build_historical_container(
        historical_settings()
    )

    try:
        assert container.ready

        container.forecast_service.ready = False

        assert not container.ready

    finally:
        container.close()
