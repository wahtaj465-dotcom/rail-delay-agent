
"""FastAPI dependencies for the historical application."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Request

from app.core.errors import NotReadyError
from app.historical_container import HistoricalContainer


def get_historical_container(
    request: Request,
) -> HistoricalContainer:
    """Retrieve the initialized historical application container."""

    container = getattr(
        request.app.state,
        "container",
        None,
    )

    if not isinstance(
        container,
        HistoricalContainer,
    ):
        raise NotReadyError(
            "Historical application container is unavailable."
        )

    return container


HistoricalContainerDep = Annotated[
    HistoricalContainer,
    Depends(get_historical_container),
]
