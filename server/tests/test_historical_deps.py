
"""Tests for historical FastAPI dependency injection."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from app.api.historical_deps import (
    HistoricalContainerDep,
    get_historical_container,
)
from app.core.errors import (
    NotReadyError,
    register_error_handlers,
)
from app.historical_container import HistoricalContainer


@pytest.fixture
def historical_container() -> HistoricalContainer:

    return HistoricalContainer(
        settings=MagicMock(),
        catalog=MagicMock(),
        engine=MagicMock(),
        session_factory=MagicMock(),
        forecast_service=MagicMock(),
    )


def make_request(app: FastAPI) -> Request:

    return Request(
        {
            "type": "http",
            "app": app,
        }
    )


def test_historical_container_retrieved(
    historical_container: HistoricalContainer,
) -> None:

    app = FastAPI()
    app.state.container = historical_container

    request = make_request(app)

    result = get_historical_container(request)

    assert result is historical_container


def test_missing_container_rejected() -> None:

    app = FastAPI()

    with pytest.raises(
        NotReadyError,
        match="Historical application container",
    ):
        get_historical_container(
            make_request(app)
        )


def test_wrong_container_type_rejected() -> None:

    app = FastAPI()
    app.state.container = object()

    with pytest.raises(NotReadyError):
        get_historical_container(
            make_request(app)
        )


def test_none_container_rejected() -> None:

    app = FastAPI()
    app.state.container = None

    with pytest.raises(NotReadyError):
        get_historical_container(
            make_request(app)
        )


def test_dependency_http_success(
    historical_container: HistoricalContainer,
) -> None:

    app = FastAPI()
    app.state.container = historical_container

    @app.get("/probe")
    def probe(
        container: HistoricalContainerDep,
    ) -> dict:

        return {
            "historical": isinstance(
                container,
                HistoricalContainer,
            )
        }

    with TestClient(app) as client:

        response = client.get("/probe")

        assert response.status_code == 200
        assert response.json() == {
            "historical": True,
        }


def test_dependency_http_unavailable() -> None:

    app = FastAPI()

    register_error_handlers(app)

    @app.get("/probe")
    def probe(
        container: HistoricalContainerDep,
    ) -> dict:

        return {
            "historical": isinstance(
                container,
                HistoricalContainer,
            )
        }

    with TestClient(app) as client:

        response = client.get("/probe")

        assert response.status_code == 503

        assert response.json()["error"]["code"] == (
            "not_ready"
        )


def test_dependency_does_not_invoke_forecasting(
    historical_container: HistoricalContainer,
) -> None:

    app = FastAPI()
    app.state.container = historical_container

    get_historical_container(
        make_request(app)
    )

    historical_container.forecast_service.forecast.assert_not_called()

    historical_container.forecast_service.initialize.assert_not_called()
