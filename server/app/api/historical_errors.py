
"""HTTP error handling for the historical forecasting API."""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


def register_historical_error_handlers(
    app: FastAPI,
) -> None:
    """Register safe validation responses for historical mode."""

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:

        details = [
            {
                "location": list(error["loc"]),
                "message": error["msg"],
                "type": error["type"],
            }
            for error in exc.errors()
        ]

        return JSONResponse(
            status_code=422,
            content={
                "success": False,
                "status": "error",
                "error": {
                    "code": "INVALID_REQUEST",
                    "message": (
                        "Request validation failed."
                    ),
                    "details": details,
                },
                "forecast_count": 0,
                "forecasts": [],
                "live_verified": False,
            },
        )
