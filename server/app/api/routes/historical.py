
"""REST endpoints for saved historical railway forecasting.

These endpoints do not perform model training, database writes,
live polling or simulated observation generation.
"""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.api.historical_deps import HistoricalContainerDep
from app.schemas.historical import HistoricalForecastRequest

router = APIRouter(
    prefix="/api",
    tags=["historical forecasting"],
)


FORECAST_ERROR_STATUS = {
    "INVALID_OBSERVATION": 422,
    "SERVICE_UNAVAILABLE": 503,
    "FORECAST_UNAVAILABLE": 500,
}


@router.post(
    "/forecast",
    responses={
        422: {"description": "Invalid forecast request"},
        503: {"description": "Forecast service unavailable"},
        500: {"description": "Forecast generation failed"},
    },
)
def forecast(
    payload: HistoricalForecastRequest,
    container: HistoricalContainerDep,
) -> JSONResponse:
    """Generate downstream forecasts from a supplied observation."""

    result = container.forecast_service.forecast(
        train_no=payload.train_no,
        run_date=payload.run_date,
        from_seq=payload.from_seq,
        current_delay=payload.current_delay,
    )

    if result.get("success") is True:
        return JSONResponse(
            status_code=200,
            content=result,
        )

    error_code = result.get(
        "error", {}
    ).get("code")

    status_code = FORECAST_ERROR_STATUS.get(
        error_code,
        500,
    )

    return JSONResponse(
        status_code=status_code,
        content=result,
    )


@router.get(
    "/forecast/health",
    responses={
        503: {"description": "Saved forecast service unavailable"},
    },
)
def forecast_health(
    container: HistoricalContainerDep,
) -> JSONResponse:
    """Report saved-model readiness without retraining."""

    health = container.forecast_service.health()

    return JSONResponse(
        status_code=200 if health["ready"] else 503,
        content={
            **health,
            "application_mode": "historical",
        },
    )


@router.get("/live/status")
def live_availability(
    container: HistoricalContainerDep,
) -> dict:
    """Describe whether verified live railway data is available."""

    return {
        **container.live_availability.health(),
        "application_mode": "historical",
        "historical_forecasting_available": container.ready,
    }


@router.get(
    "/trains/{number}/status",
    responses={
        404: {"description": "Train not supported"},
        503: {"description": "Verified live data unavailable"},
    },
)
def train_live_status(
    number: str,
    container: HistoricalContainerDep,
) -> JSONResponse:
    """Report unavailable live status without inventing observations."""

    if number not in container.catalog.network.by_number:
        return JSONResponse(
            status_code=404,
            content={
                "success": False,
                "status": "error",
                "train_no": number,
                "live_verified": False,
                "forecast_count": 0,
                "forecasts": [],
                "error": {
                    "code": "TRAIN_NOT_SUPPORTED",
                    "message": (
                        "Train is not included in the "
                        "historical forecasting network."
                    ),
                },
            },
        )

    return JSONResponse(
        status_code=503,
        content=container.live_status(number),
    )
