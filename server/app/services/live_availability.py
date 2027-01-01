
"""Live-data availability policy for historical forecasting.

Historical records and model forecasts must never be
represented as verified current railway observations.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class HistoricalLiveAvailability:
    """Explicitly represent unavailable live railway data."""

    @property
    def available(self) -> bool:
        return False

    def health(self) -> dict:
        """Describe the current live-data capability."""

        return {
            "available": False,
            "status": "disabled",
            "source": "disabled",
            "live_verified": False,
            "polling_enabled": False,
            "ingestion_enabled": False,
            "authorized_provider_connected": False,
            "reason_code": "LIVE_SOURCE_DISABLED",
            "message": (
                "No authorized live railway data provider "
                "is connected to the historical application."
            ),
        }

    def unavailable_response(
        self,
        train_no: str | None = None,
    ) -> dict:
        """Return an explicit unavailable-data response."""

        return {
            "success": False,
            "status": "unavailable",
            "train_no": train_no,
            "live_verified": False,
            "source": "disabled",
            "observation_available": False,
            "current_station": None,
            "current_delay_minutes": None,
            "last_observation_at": None,
            "forecast_count": 0,
            "forecasts": [],
            "error": {
                "code": "LIVE_DATA_UNAVAILABLE",
                "message": (
                    "Verified live railway information "
                    "is currently unavailable."
                ),
            },
            "historical_forecasting_available": True,
            "forecast_requirements": {
                "train_no": "Supported train number",
                "run_date": "Journey origin date",
                "from_seq": "Zero-based departure station sequence",
                "current_delay": "Caller-supplied delay in minutes",
            },
            "warnings": [
                (
                    "Historical records do not establish "
                    "the current position of a train."
                ),
                (
                    "A missing live observation does not "
                    "mean that a train has not departed."
                ),
                (
                    "Historical forecasts are not verified "
                    "live railway information."
                ),
            ],
        }

