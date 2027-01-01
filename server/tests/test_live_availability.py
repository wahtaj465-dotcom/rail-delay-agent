
"""Tests for historical live-data availability protection."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from unittest.mock import MagicMock

import pytest

from app.historical_container import HistoricalContainer
from app.services.live_availability import HistoricalLiveAvailability


@pytest.fixture
def availability() -> HistoricalLiveAvailability:
    return HistoricalLiveAvailability()


def test_live_data_unavailable(
    availability: HistoricalLiveAvailability,
) -> None:

    assert availability.available is False


def test_live_health_status(
    availability: HistoricalLiveAvailability,
) -> None:

    health = availability.health()

    assert health["available"] is False
    assert health["status"] == "disabled"
    assert health["source"] == "disabled"
    assert health["live_verified"] is False


def test_polling_and_ingestion_disabled(
    availability: HistoricalLiveAvailability,
) -> None:

    health = availability.health()

    assert health["polling_enabled"] is False
    assert health["ingestion_enabled"] is False
    assert health["authorized_provider_connected"] is False


def test_unavailable_train_response(
    availability: HistoricalLiveAvailability,
) -> None:

    response = availability.unavailable_response("12635")

    assert response["success"] is False
    assert response["status"] == "unavailable"
    assert response["train_no"] == "12635"

    assert (
        response["error"]["code"]
        == "LIVE_DATA_UNAVAILABLE"
    )


def test_no_fabricated_observation(
    availability: HistoricalLiveAvailability,
) -> None:

    response = availability.unavailable_response("12635")

    assert response["current_station"] is None
    assert response["current_delay_minutes"] is None
    assert response["last_observation_at"] is None
    assert response["observation_available"] is False
    assert response["live_verified"] is False


def test_no_fabricated_forecast(
    availability: HistoricalLiveAvailability,
) -> None:

    response = availability.unavailable_response("12635")

    assert response["forecast_count"] == 0
    assert response["forecasts"] == []


def test_no_incorrect_train_state(
    availability: HistoricalLiveAvailability,
) -> None:

    response = availability.unavailable_response("12635")

    assert response["status"] not in {
        "running",
        "arrived",
        "not_started",
        "cancelled",
    }


def test_general_live_unavailability(
    availability: HistoricalLiveAvailability,
) -> None:

    response = availability.unavailable_response()

    assert response["train_no"] is None
    assert response["status"] == "unavailable"


def test_forecast_requirements(
    availability: HistoricalLiveAvailability,
) -> None:

    response = availability.unavailable_response("12635")

    assert set(response["forecast_requirements"]) == {
        "train_no",
        "run_date",
        "from_seq",
        "current_delay",
    }


def test_no_ingestion_methods(
    availability: HistoricalLiveAvailability,
) -> None:

    prohibited_methods = [
        "fetch",
        "store",
        "poll_once",
        "start",
    ]

    for method in prohibited_methods:
        assert not hasattr(availability, method)


def test_response_is_json_serializable(
    availability: HistoricalLiveAvailability,
) -> None:

    response = availability.unavailable_response("12635")

    encoded = json.dumps(
        response,
        allow_nan=False,
    )

    assert json.loads(encoded) == response


def test_availability_policy_is_immutable(
    availability: HistoricalLiveAvailability,
) -> None:

    with pytest.raises(
        (FrozenInstanceError, AttributeError, TypeError)
    ):
        availability.available = True


def test_responses_are_independent(
    availability: HistoricalLiveAvailability,
) -> None:

    first = availability.unavailable_response("12635")
    second = availability.unavailable_response("12075")

    first["forecasts"].append("invalid")

    assert second["forecasts"] == []
    assert second["train_no"] == "12075"


@pytest.mark.parametrize("ready", [True, False])
def test_container_reports_forecast_readiness(
    ready: bool,
) -> None:

    service = MagicMock()
    service.ready = ready

    container = HistoricalContainer(
        settings=MagicMock(),
        catalog=MagicMock(),
        engine=MagicMock(),
        session_factory=MagicMock(),
        forecast_service=service,
    )

    response = container.live_status("12635")

    assert response["status"] == "unavailable"
    assert response["live_verified"] is False

    assert (
        response["historical_forecasting_available"]
        is ready
    )

    service.forecast.assert_not_called()
