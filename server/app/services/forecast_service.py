from __future__ import annotations

import json
import logging
import time
from datetime import date
from pathlib import Path

import pandas as pd

from app.analysis.eta_consistency import (
    apply_eta_consistency,
    audit_eta_consistency,
)
from app.analysis.runtime_features import (
    DEFAULT_NETWORK,
    RuntimeFeatureBuilder,
)
from app.analysis.saved_forecaster import (
    DEFAULT_MODEL_DIR,
    FeatureValidationError,
    ModelArtifactError,
)

logger = logging.getLogger(__name__)


class ForecastService:
    """
    Application-level forecasting service.

    Responsibilities:
    - Load trained model artifacts.
    - Generate runtime features.
    - Execute saved models.
    - Enforce chronological ETA consistency.
    - Return JSON-compatible responses.
    - Handle invalid observations gracefully.

    Does not retrain models or fetch live train data.
    """

    def __init__(
        self,
        model_dir: Path | str = DEFAULT_MODEL_DIR,
        network_path: Path | str = DEFAULT_NETWORK,
    ):

        self.runtime = RuntimeFeatureBuilder(
            model_dir=model_dir,
            network_path=network_path,
        )

        self.initialization_error = None

    @property
    def ready(self):

        return self.runtime.ready

    def initialize(self) -> bool:

        if self.ready:
            return True

        try:

            self.runtime.load()

            self.initialization_error = None

            logger.info(
                "Forecast service initialized: %s",
                self.runtime.forecaster.model_version,
            )

            return True

        except Exception as exc:

            self.initialization_error = (
                type(exc).__name__
            )

            logger.exception(
                "Forecast service initialization failed"
            )

            return False

    def health(self) -> dict:

        return {
            "ready": self.ready,
            "status": (
                "ready"
                if self.ready
                else "unavailable"
            ),
            "model_version": (
                self.runtime.forecaster.model_version
                if self.ready
                else None
            ),
            "initialization_error": (
                self.initialization_error
            ),
            "supported_trains": (
                len(self.runtime.network.by_number)
                if self.ready
                else 0
            ),
            "supported_stations": (
                len(self.runtime.network.by_code)
                if self.ready
                else 0
            ),
            "profile_cutoff": (
                str(self.runtime.profile_cutoff)
                if self.ready
                else None
            ),
            "timezone": "Asia/Kolkata",
            "inference_only": True,
            "live_verified": False,
            "production_deployed": False,
        }

    @staticmethod
    def error_response(
        code: str,
        message: str,
        started: float,
    ) -> dict:

        return {
            "success": False,
            "status": "error",
            "error": {
                "code": code,
                "message": message,
            },
            "forecast_count": 0,
            "forecasts": [],
            "live_verified": False,
            "execution_ms": round(
                (time.perf_counter() - started)
                * 1000,
                3,
            ),
        }

    @staticmethod
    def format_timestamp(value):

        return pd.Timestamp(value).isoformat()

    @staticmethod
    def format_minutes(value):

        return round(float(value), 2)

    def format_forecast_row(
        self,
        row,
    ) -> dict:

        station = (
            self.runtime.network.by_code[
                row.target_station
            ]
        )

        return {
            "seq": int(row.seq_j),
            "station_code": str(
                row.target_station
            ),
            "station_name": str(station.name),
            "stops_ahead": int(
                row.stops_ahead
            ),
            "remaining_distance_km": round(
                float(row.km_ahead),
                2,
            ),
            "distance_type": (
                "approximate_route_distance"
            ),
            "scheduled_arrival": (
                self.format_timestamp(
                    row.target_scheduled_arrival
                )
            ),
            "p50_delay_minutes": (
                self.format_minutes(
                    row.pred_p50
                )
            ),
            "p90_delay_minutes": (
                self.format_minutes(
                    row.pred_p90
                )
            ),
            "eta_p50": self.format_timestamp(
                row.eta_p50
            ),
            "eta_p90": self.format_timestamp(
                row.eta_p90
            ),
            "raw_p50_delay_minutes": (
                self.format_minutes(
                    row.raw_pred_p50
                )
            ),
            "raw_p90_delay_minutes": (
                self.format_minutes(
                    row.raw_pred_p90
                )
            ),
            "raw_eta_p50": (
                self.format_timestamp(
                    row.raw_eta_p50
                )
            ),
            "raw_eta_p90": (
                self.format_timestamp(
                    row.raw_eta_p90
                )
            ),
            "eta_adjusted": bool(
                row.eta_adjusted
            ),
            "p50_adjustment_minutes": (
                self.format_minutes(
                    row.p50_adjustment_minutes
                )
            ),
            "p90_adjustment_minutes": (
                self.format_minutes(
                    row.p90_adjustment_minutes
                )
            ),
            "is_terminal": bool(
                row.is_terminal
            ),
        }

    def forecast(
        self,
        train_no: str,
        run_date: date | str,
        from_seq: int,
        current_delay: float,
    ) -> dict:

        started = time.perf_counter()

        if not self.ready:

            return self.error_response(
                "SERVICE_UNAVAILABLE",
                "Forecasting service is not initialized.",
                started,
            )

        observation_validated = False
        try:

            (
                train,
                journey_date,
                origin_seq,
                delay,
            ) = self.runtime.validate_observation(
                train_no,
                run_date,
                from_seq,
                current_delay,
            )

            observation_validated = True
            origin_station = (
                train.stops[origin_seq].station
            )

            base_response = {
                "success": True,
                "train_no": train_no.strip(),
                "train_name": train.name,
                "run_date": (
                    journey_date.isoformat()
                ),
                "origin_seq": origin_seq,
                "origin_station": origin_station,
                "current_delay_minutes": delay,
                "model_version": (
                    self.runtime.forecaster
                    .model_version
                ),
                "profile_cutoff": str(
                    self.runtime.profile_cutoff
                ),
                "schedule_source": (
                    "historical_network_snapshot"
                ),
                "observation_source": (
                    "caller_supplied"
                ),
                "timezone": "Asia/Kolkata",
                "live_verified": False,
                "fallback_used": False,
            }

            # Terminal station: no downstream targets.

            if origin_seq == len(train.stops) - 1:

                return {
                    **base_response,
                    "status": "terminal_station",
                    "forecast_count": 0,
                    "forecasts": [],
                    "adjusted_rows": 0,
                    "warnings": [
                        "No downstream stations remain."
                    ],
                    "execution_ms": round(
                        (
                            time.perf_counter()
                            - started
                        ) * 1000,
                        3,
                    ),
                }

            # Generate raw runtime predictions.

            raw = self.runtime.forecast(
                train_no=train_no,
                run_date=journey_date,
                from_seq=origin_seq,
                current_delay=delay,
            )

            expected_sequences = list(range(origin_seq + 1, len(train.stops)))
            expected_stations = [train.stops[i].station for i in expected_sequences]
            if (
                raw["seq_j"].tolist() != expected_sequences
                or raw["target_station"].tolist() != expected_stations
            ):
                raise RuntimeError("Incomplete or incorrect downstream forecasts")

            # Apply chronological constraints.

            corrected = apply_eta_consistency(
                raw
            )

            if (
                corrected["seq_j"].tolist() != expected_sequences
                or corrected["target_station"].tolist() != expected_stations
            ):
                raise RuntimeError("ETA correction changed forecast targets")

            audit = audit_eta_consistency(
                corrected
            )

            if not audit["passed"]:

                raise RuntimeError(
                    "Forecast consistency check failed"
                )

            adjusted_rows = int(
                corrected["eta_adjusted"].sum()
            )

            forecasts = [
                self.format_forecast_row(row)
                for row in corrected.itertuples(
                    index=False
                )
            ]

            json.dumps(forecasts, allow_nan=False)

            warnings = [
                (
                    "Forecast uses a historical timetable "
                    "snapshot, not a verified live schedule."
                ),
                (
                    "P90 is a model-estimated upper "
                    "quantile, not a guaranteed arrival time."
                ),
                (
                    "Chronological constraints do not "
                    "enforce minimum segment travel times."
                ),
            ]

            if adjusted_rows:

                warnings.append(
                    f"{adjusted_rows} forecast rows "
                    "required chronological adjustment."
                )

            if delay < -120 or delay > 720:

                warnings.append(
                    "Departure delay is outside the "
                    "pilot data screening range."
                )

            return {
                **base_response,
                "status": "ok",
                "prediction_time": (
                    self.format_timestamp(
                        corrected[
                            "prediction_time"
                        ].iloc[0]
                    )
                ),
                "forecast_count": len(forecasts),
                "forecasts": forecasts,
                "adjusted_rows": adjusted_rows,
                "eta_consistency_passed": True,
                "eta_consistency_policy": (
                    "forward_cumulative_max_v1"
                ),
                "warnings": warnings,
                "execution_ms": round(
                    (
                        time.perf_counter()
                        - started
                    ) * 1000,
                    3,
                ),
            }

        except FeatureValidationError as exc:

            if observation_validated:
                logger.exception("Internal feature validation failed")
                return self.error_response(
                    "FORECAST_UNAVAILABLE",
                    "A reliable forecast could not be generated.",
                    started,
                )

            return self.error_response(
                "INVALID_OBSERVATION",
                str(exc),
                started,
            )

        except ModelArtifactError:

            logger.exception(
                "Model artifact unavailable"
            )

            return self.error_response(
                "SERVICE_UNAVAILABLE",
                "Required model artifacts are unavailable.",
                started,
            )

        except Exception:

            logger.exception(
                "Unexpected forecasting failure"
            )

            return self.error_response(
                "FORECAST_UNAVAILABLE",
                "A reliable forecast could not be generated.",
                started,
            )
