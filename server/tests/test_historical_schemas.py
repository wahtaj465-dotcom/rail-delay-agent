
"""Tests for historical forecast request validation."""

from __future__ import annotations

from datetime import date, datetime

import pytest
from pydantic import ValidationError

from app.schemas.historical import HistoricalForecastRequest


def valid_payload(**overrides: object) -> dict:

    return {
        "train_no": "12635",
        "run_date": "2026-12-31",
        "from_seq": 2,
        "current_delay": 25,
        **overrides,
    }


def test_valid_forecast_request() -> None:

    request = HistoricalForecastRequest.model_validate(
        valid_payload()
    )

    assert request.train_no == "12635"
    assert request.run_date == date(2026, 12, 31)
    assert request.from_seq == 2
    assert request.current_delay == 25.0


def test_leading_zero_preserved() -> None:

    request = HistoricalForecastRequest.model_validate(
        valid_payload(train_no="03407")
    )

    assert request.train_no == "03407"


def test_negative_delay_accepted() -> None:

    request = HistoricalForecastRequest.model_validate(
        valid_payload(current_delay=-5)
    )

    assert request.current_delay == -5.0


def test_zero_delay_accepted() -> None:

    request = HistoricalForecastRequest.model_validate(
        valid_payload(current_delay=0)
    )

    assert request.current_delay == 0.0


def test_fractional_delay_accepted() -> None:

    request = HistoricalForecastRequest.model_validate(
        valid_payload(current_delay=12.5)
    )

    assert request.current_delay == 12.5


def test_origin_sequence_accepted() -> None:

    request = HistoricalForecastRequest.model_validate(
        valid_payload(from_seq=0)
    )

    assert request.from_seq == 0


def test_python_date_accepted() -> None:

    request = HistoricalForecastRequest.model_validate(
        valid_payload(
            run_date=date(2026, 12, 31)
        )
    )

    assert request.run_date == date(2026, 12, 31)


@pytest.mark.parametrize(
    "value",
    [
        "",
        "1234",
        "123456",
        "ABCDE",
        "12A35",
        " 12635",
        "12635 ",
        12635,
        True,
        None,
        "१२६३५",
    ],
)
def test_invalid_train_numbers(value: object) -> None:

    with pytest.raises(ValidationError):
        HistoricalForecastRequest.model_validate(
            valid_payload(train_no=value)
        )


@pytest.mark.parametrize(
    "value",
    [
        "2026-02-30",
        "2026-13-01",
        "31-12-2026",
        "2026-12-31T14:35:00",
        "20261231",
        "2026-1-1",
        1798675200,
        datetime(2026, 12, 31),
        None,
    ],
)
def test_invalid_run_dates(value: object) -> None:

    with pytest.raises(ValidationError):
        HistoricalForecastRequest.model_validate(
            valid_payload(run_date=value)
        )


@pytest.mark.parametrize(
    "value",
    [
        -1,
        2.5,
        2.0,
        "2",
        True,
        False,
        None,
    ],
)
def test_invalid_station_sequences(value: object) -> None:

    with pytest.raises(ValidationError):
        HistoricalForecastRequest.model_validate(
            valid_payload(from_seq=value)
        )


@pytest.mark.parametrize(
    "value",
    [
        "25",
        True,
        False,
        None,
        float("nan"),
        float("inf"),
        float("-inf"),
        [],
        {},
        10**400,
    ],
)
def test_invalid_delay_values(value: object) -> None:

    with pytest.raises(ValidationError):
        HistoricalForecastRequest.model_validate(
            valid_payload(current_delay=value)
        )


@pytest.mark.parametrize(
    "field",
    [
        "train_no",
        "run_date",
        "from_seq",
        "current_delay",
    ],
)
def test_missing_required_fields(field: str) -> None:

    payload = valid_payload()
    payload.pop(field)

    with pytest.raises(ValidationError):
        HistoricalForecastRequest.model_validate(
            payload
        )


def test_unknown_fields_rejected() -> None:

    with pytest.raises(ValidationError):
        HistoricalForecastRequest.model_validate(
            valid_payload(live_verified=True)
        )


def test_request_json_serialization() -> None:

    request = HistoricalForecastRequest.model_validate(
        valid_payload()
    )

    assert request.model_dump(mode="json") == {
        "train_no": "12635",
        "run_date": "2026-12-31",
        "from_seq": 2,
        "current_delay": 25.0,
    }


def test_schema_does_not_enforce_model_cutoff() -> None:

    request = HistoricalForecastRequest.model_validate(
        valid_payload(run_date="2026-10-01")
    )

    assert request.run_date == date(2026, 10, 1)


def test_schema_does_not_enforce_route_length() -> None:

    request = HistoricalForecastRequest.model_validate(
        valid_payload(from_seq=100)
    )

    assert request.from_seq == 100


def test_outside_screening_range_accepted() -> None:

    request = HistoricalForecastRequest.model_validate(
        valid_payload(current_delay=800)
    )

    assert request.current_delay == 800.0
