
"""Tests for mode-aware FastAPI startup and shutdown."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from app.core.config import Settings
from app.historical_container import HistoricalContainer
from app.main import create_app

SERVER_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def historical_settings() -> Settings:

    return Settings(
        _env_file=None,
        app_mode="historical",
        data_dir=SERVER_ROOT / "data_real",
        seed_demo=False,
        live_source="disabled",
        live_poll_seconds=0,
        llm_provider="fake",
        log_level="WARNING",
    )


@pytest.fixture
def historical_container(
    historical_settings: Settings,
) -> HistoricalContainer:

    service = MagicMock()

    service.ready = True

    service.health.return_value = {
        "ready": True,
        "status": "ready",
        "model_version": "real_pilot_v1",
        "inference_only": True,
        "live_verified": False,
    }

    service.forecast.return_value = {
        "success": True,
        "status": "ok",
        "train_no": "12635",
        "forecast_count": 1,
        "forecasts": [
            {
                "station_code": "VM",
                "p50_delay_minutes": 16.33,
                "p90_delay_minutes": 23.81,
            }
        ],
        "live_verified": False,
    }

    catalog = MagicMock()

    catalog.network.by_number = {
        "12635": MagicMock(),
    }

    return HistoricalContainer(
        settings=historical_settings,
        catalog=catalog,
        engine=MagicMock(),
        session_factory=MagicMock(),
        forecast_service=service,
    )


@pytest.fixture
def historical_client(
    historical_settings: Settings,
    historical_container: HistoricalContainer,
) -> Iterator[TestClient]:

    with patch(
        "app.main.build_historical_container",
        return_value=historical_container,
    ):

        app = create_app(
            settings=historical_settings
        )

        with TestClient(app) as client:
            yield client


def test_historical_application_mode(
    historical_settings: Settings,
) -> None:

    app = create_app(
        settings=historical_settings
    )

    assert app.state.application_mode == "historical"


def test_historical_startup_uses_correct_container(
    historical_settings: Settings,
    historical_container: HistoricalContainer,
) -> None:

    with (
        patch(
            "app.main.build_historical_container",
            return_value=historical_container,
        ) as historical_builder,
        patch(
            "app.main.build_container"
        ) as demo_builder,
    ):

        app = create_app(
            settings=historical_settings
        )

        with TestClient(app):

            assert (
                app.state.container
                is historical_container
            )

            historical_builder.assert_called_once()

            demo_builder.assert_not_called()


def test_historical_startup_never_seeds_or_trains(
    historical_settings: Settings,
    historical_container: HistoricalContainer,
) -> None:

    with (
        patch(
            "app.main.build_historical_container",
            return_value=historical_container,
        ),
        patch(
            "app.main.seed_demo"
        ) as seed,
        patch(
            "app.main.prepare"
        ) as prepare,
    ):

        app = create_app(
            settings=historical_settings
        )

        with TestClient(app):

            seed.assert_not_called()
            prepare.assert_not_called()


def test_historical_shutdown_disposes_engine(
    historical_settings: Settings,
    historical_container: HistoricalContainer,
) -> None:

    with patch(
        "app.main.build_historical_container",
        return_value=historical_container,
    ):

        app = create_app(
            settings=historical_settings
        )

        with TestClient(app):

            historical_container.engine.dispose.assert_not_called()

        historical_container.engine.dispose.assert_called_once()

        assert app.state.container is None


def test_historical_startup_failure_propagates(
    historical_settings: Settings,
) -> None:

    with patch(
        "app.main.build_historical_container",
        side_effect=RuntimeError(
            "Saved model unavailable"
        ),
    ):

        app = create_app(
            settings=historical_settings
        )

        with (
            pytest.raises(
                RuntimeError,
                match="Saved model unavailable",
            ),
            TestClient(app),
        ):
            pass


@pytest.mark.parametrize(
    "dependency",
    ["llm", "source"],
)
def test_historical_rejects_legacy_dependencies(
    historical_settings: Settings,
    dependency: str,
) -> None:

    with pytest.raises(
        ValueError,
        match="does not accept",
    ):

        create_app(
            settings=historical_settings,
            **{dependency: MagicMock()},
        )


def test_forecast_through_main_application(
    historical_client: TestClient,
) -> None:

    response = historical_client.post(
        "/api/forecast",
        json={
            "train_no": "12635",
            "run_date": "2026-12-31",
            "from_seq": 2,
            "current_delay": 25,
        },
    )

    assert response.status_code == 200

    body = response.json()

    assert body["success"] is True
    assert body["live_verified"] is False
    assert body["forecast_count"] == 1


def test_forecast_health_through_main_application(
    historical_client: TestClient,
) -> None:

    response = historical_client.get(
        "/api/forecast/health"
    )

    assert response.status_code == 200
    assert response.json()["ready"] is True


def test_live_availability_through_main_application(
    historical_client: TestClient,
) -> None:

    response = historical_client.get(
        "/api/live/status"
    )

    assert response.status_code == 200
    assert response.json()["available"] is False


def test_train_status_through_main_application(
    historical_client: TestClient,
) -> None:

    response = historical_client.get(
        "/api/trains/12635/status"
    )

    assert response.status_code == 503

    assert response.json()["error"]["code"] == (
        "LIVE_DATA_UNAVAILABLE"
    )


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/api/live/poll"),
        ("POST", "/api/patterns/rebuild"),
        ("GET", "/api/live/board"),
        ("GET", "/api/live/unusual"),
        ("POST", "/api/chat"),
    ],
)
def test_historical_main_excludes_legacy_routes(
    historical_client: TestClient,
    method: str,
    path: str,
) -> None:

    response = historical_client.request(
        method,
        path,
    )

    assert response.status_code == 404


def test_historical_validation_handler_registered(
    historical_client: TestClient,
) -> None:

    response = historical_client.post(
        "/api/forecast",
        content=(
            '{"train_no":"12635",'
            '"run_date":"2026-12-31",'
            '"from_seq":2,'
            '"current_delay":NaN}'
        ),
        headers={
            "Content-Type": "application/json",
        },
    )

    assert response.status_code == 422

    assert response.json()["error"]["code"] == (
        "INVALID_REQUEST"
    )


def test_demo_application_mode(
    tmp_path: Path,
) -> None:

    settings = Settings(
        _env_file=None,
        app_mode="demo",
        data_dir=tmp_path,
        llm_provider="fake",
        seed_demo=False,
        live_poll_seconds=0,
    )

    app = create_app(settings=settings)

    assert app.state.application_mode == "demo"


def test_demo_router_remains_registered(
    tmp_path: Path,
) -> None:

    settings = Settings(
        _env_file=None,
        app_mode="demo",
        data_dir=tmp_path,
        llm_provider="fake",
        seed_demo=False,
        live_poll_seconds=0,
    )

    app = create_app(settings=settings)

    paths = app.openapi()["paths"]

    assert "/api/health" in paths
    assert "/api/live/poll" in paths
    assert "/api/patterns/rebuild" in paths
    assert "/api/forecast" not in paths


def test_historical_router_registered_exclusively(
    historical_settings: Settings,
) -> None:

    app = create_app(
        settings=historical_settings
    )

    paths = app.openapi()["paths"]

    assert "/api/forecast" in paths
    assert "/api/forecast/health" in paths
    assert "/api/live/status" in paths

    assert "/api/live/poll" not in paths
    assert "/api/patterns/rebuild" not in paths


def test_dedicated_historical_factory() -> None:

    from app.historical_main import create_historical_app

    app = create_historical_app()

    assert app.state.application_mode == "historical"

    assert "/api/forecast" in app.openapi()["paths"]
