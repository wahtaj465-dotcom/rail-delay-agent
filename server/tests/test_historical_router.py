
"""HTTP integration tests for the historical forecasting router."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import date
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.historical_errors import (
    register_historical_error_handlers,
)
from app.api.routes.historical import router
from app.core.errors import register_error_handlers
from app.historical_container import HistoricalContainer


def valid_payload(**overrides: object) -> dict:

    return {
        "train_no": "12635",
        "run_date": "2026-12-31",
        "from_seq": 2,
        "current_delay": 25,
        **overrides,
    }


@pytest.fixture
def historical_container() -> HistoricalContainer:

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
        "03407": MagicMock(),
    }

    return HistoricalContainer(
        settings=MagicMock(),
        catalog=catalog,
        engine=MagicMock(),
        session_factory=MagicMock(),
        forecast_service=service,
    )


@pytest.fixture
def historical_client(
    historical_container: HistoricalContainer,
) -> Iterator[TestClient]:

    app = FastAPI()

    app.state.container = historical_container

    register_error_handlers(app)
    register_historical_error_handlers(app)

    app.include_router(router)

    with TestClient(app) as client:
        yield client


def test_successful_forecast(
    historical_client: TestClient,
    historical_container: HistoricalContainer,
) -> None:

    response = historical_client.post(
        "/api/forecast",
        json=valid_payload(),
    )

    assert response.status_code == 200

    body = response.json()

    assert body["success"] is True
    assert body["forecast_count"] == 1
    assert body["live_verified"] is False

    historical_container.forecast_service.forecast.assert_called_once_with(
        train_no="12635",
        run_date=date(2026, 12, 31),
        from_seq=2,
        current_delay=25.0,
    )


def test_leading_zero_preserved(
    historical_client: TestClient,
    historical_container: HistoricalContainer,
) -> None:

    response = historical_client.post(
        "/api/forecast",
        json=valid_payload(train_no="03407"),
    )

    assert response.status_code == 200

    kwargs = (
        historical_container
        .forecast_service
        .forecast.call_args.kwargs
    )

    assert kwargs["train_no"] == "03407"


def test_terminal_station(
    historical_client: TestClient,
    historical_container: HistoricalContainer,
) -> None:

    historical_container.forecast_service.forecast.return_value = {
        "success": True,
        "status": "terminal_station",
        "forecast_count": 0,
        "forecasts": [],
        "live_verified": False,
    }

    response = historical_client.post(
        "/api/forecast",
        json=valid_payload(from_seq=11),
    )

    assert response.status_code == 200
    assert response.json()["status"] == "terminal_station"
    assert response.json()["forecasts"] == []


@pytest.mark.parametrize(
    ("error_code", "expected_status"),
    [
        ("INVALID_OBSERVATION", 422),
        ("SERVICE_UNAVAILABLE", 503),
        ("FORECAST_UNAVAILABLE", 500),
        ("UNKNOWN_ERROR", 500),
    ],
)
def test_forecast_error_mapping(
    historical_client: TestClient,
    historical_container: HistoricalContainer,
    error_code: str,
    expected_status: int,
) -> None:

    historical_container.forecast_service.forecast.return_value = {
        "success": False,
        "status": "error",
        "error": {
            "code": error_code,
            "message": "Test service error",
        },
        "forecast_count": 0,
        "forecasts": [],
        "live_verified": False,
    }

    response = historical_client.post(
        "/api/forecast",
        json=valid_payload(),
    )

    assert response.status_code == expected_status
    assert response.json()["error"]["code"] == error_code
    assert response.json()["forecasts"] == []


@pytest.mark.parametrize(
    "overrides",
    [
        {"train_no": 12635},
        {"train_no": "ABCDE"},
        {"run_date": "2026-02-30"},
        {"from_seq": -1},
        {"from_seq": True},
        {"current_delay": "25"},
        {"current_delay": True},
        {"live_verified": True},
    ],
)
def test_invalid_request_rejected(
    historical_client: TestClient,
    historical_container: HistoricalContainer,
    overrides: dict,
) -> None:

    response = historical_client.post(
        "/api/forecast",
        json=valid_payload(**overrides),
    )

    assert response.status_code == 422

    body = response.json()

    assert body["error"]["code"] == "INVALID_REQUEST"
    assert body["forecasts"] == []
    assert body["live_verified"] is False

    historical_container.forecast_service.forecast.assert_not_called()


@pytest.mark.parametrize(
    "invalid_number",
    ["NaN", "Infinity", "-Infinity", "1e999"],
)
def test_nonfinite_json_rejected_safely(
    historical_client: TestClient,
    historical_container: HistoricalContainer,
    invalid_number: str,
) -> None:

    body = (
        '{"train_no":"12635",'
        '"run_date":"2026-12-31",'
        '"from_seq":2,'
        f'"current_delay":{invalid_number}'
        '}'
    )

    response = historical_client.post(
        "/api/forecast",
        content=body,
        headers={
            "Content-Type": "application/json",
        },
    )

    assert response.status_code == 422

    assert response.json()["error"]["code"] == (
        "INVALID_REQUEST"
    )

    historical_container.forecast_service.forecast.assert_not_called()


def test_malformed_json(
    historical_client: TestClient,
    historical_container: HistoricalContainer,
) -> None:

    response = historical_client.post(
        "/api/forecast",
        content='{"train_no":',
        headers={
            "Content-Type": "application/json",
        },
    )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "INVALID_REQUEST"

    historical_container.forecast_service.forecast.assert_not_called()


def test_missing_request_body(
    historical_client: TestClient,
    historical_container: HistoricalContainer,
) -> None:

    response = historical_client.post(
        "/api/forecast"
    )

    assert response.status_code == 422

    historical_container.forecast_service.forecast.assert_not_called()


def test_forecast_health_ready(
    historical_client: TestClient,
) -> None:

    response = historical_client.get(
        "/api/forecast/health"
    )

    assert response.status_code == 200

    body = response.json()

    assert body["ready"] is True
    assert body["model_version"] == "real_pilot_v1"
    assert body["application_mode"] == "historical"
    assert body["inference_only"] is True


def test_forecast_health_unavailable(
    historical_client: TestClient,
    historical_container: HistoricalContainer,
) -> None:

    historical_container.forecast_service.health.return_value = {
        "ready": False,
        "status": "unavailable",
        "model_version": None,
    }

    response = historical_client.get(
        "/api/forecast/health"
    )

    assert response.status_code == 503
    assert response.json()["ready"] is False


def test_general_live_availability(
    historical_client: TestClient,
) -> None:

    response = historical_client.get(
        "/api/live/status"
    )

    assert response.status_code == 200

    body = response.json()

    assert body["available"] is False
    assert body["source"] == "disabled"
    assert body["live_verified"] is False
    assert body["polling_enabled"] is False
    assert body["historical_forecasting_available"] is True


def test_supported_train_live_unavailable(
    historical_client: TestClient,
    historical_container: HistoricalContainer,
) -> None:

    response = historical_client.get(
        "/api/trains/12635/status"
    )

    assert response.status_code == 503

    body = response.json()

    assert body["status"] == "unavailable"
    assert body["current_station"] is None
    assert body["current_delay_minutes"] is None
    assert body["forecasts"] == []

    assert body["error"]["code"] == (
        "LIVE_DATA_UNAVAILABLE"
    )

    historical_container.forecast_service.forecast.assert_not_called()


def test_unsupported_train(
    historical_client: TestClient,
) -> None:

    response = historical_client.get(
        "/api/trains/99999/status"
    )

    assert response.status_code == 404

    assert response.json()["error"]["code"] == (
        "TRAIN_NOT_SUPPORTED"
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
def test_legacy_routes_not_exposed(
    historical_client: TestClient,
    method: str,
    path: str,
) -> None:

    response = historical_client.request(
        method,
        path,
    )

    assert response.status_code == 404


def test_missing_container_returns_503() -> None:

    app = FastAPI()

    register_error_handlers(app)
    register_historical_error_handlers(app)

    app.include_router(router)

    with TestClient(app) as client:

        response = client.post(
            "/api/forecast",
            json=valid_payload(),
        )

        assert response.status_code == 503

        assert response.json()["error"]["code"] == (
            "not_ready"
        )


def test_openapi_forecast_schema(
    historical_client: TestClient,
) -> None:

    response = historical_client.get(
        "/openapi.json"
    )

    assert response.status_code == 200

    schema = response.json()

    assert "/api/forecast" in schema["paths"]

    request_schema = schema["components"]["schemas"][
        "HistoricalForecastRequest"
    ]

    assert request_schema["additionalProperties"] is False

    assert set(request_schema["required"]) == {
        "train_no",
        "run_date",
        "from_seq",
        "current_delay",
    }


def test_forecast_does_not_initialize_model_again(
    historical_client: TestClient,
    historical_container: HistoricalContainer,
) -> None:

    response = historical_client.post(
        "/api/forecast",
        json=valid_payload(),
    )

    assert response.status_code == 200

    historical_container.forecast_service.initialize.assert_not_called()

    historical_container.session_factory.assert_not_called()
