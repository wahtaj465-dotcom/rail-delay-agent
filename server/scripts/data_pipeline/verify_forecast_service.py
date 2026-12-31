from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

SERVER_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SERVER_ROOT))

from app.analysis.saved_forecaster import (
    FeatureValidationError,
    checksum,
)
from app.services.forecast_service import (
    ForecastService,
)

OUTPUT = (
    SERVER_ROOT
    / "datasets"
    / "reports"
    / "forecast_service_verification.json"
)


def require(condition, message):

    if not condition:
        raise ValueError(message)


def main():

    print("=" * 75)
    print("FORECAST SERVICE VERIFICATION")
    print("=" * 75)

    service = ForecastService()

    results = {}

    # TEST 1: Uninitialized service.

    response = service.forecast(
        "03407",
        "2026-12-31",
        0,
        15.0,
    )

    require(
        response["error"]["code"]
        == "SERVICE_UNAVAILABLE",
        "Uninitialized service not rejected",
    )

    results["uninitialized_service"] = True

    print("[PASS] Uninitialized service handled")

    # TEST 2: Initialize service.

    require(
        service.initialize(),
        "Service initialization failed",
    )

    require(
        service.health()["ready"],
        "Service is not ready",
    )

    results["initialization"] = True

    print("[PASS] Service initialization")

    protected_paths = [
        service.runtime.network_path,
        service.runtime.profile_path,
        service.runtime.forecaster.metadata_path,
        service.runtime.forecaster.p50_path,
        service.runtime.forecaster.p90_path,
    ]

    original_hashes = {
        path: checksum(path)
        for path in protected_paths
    }

    # TEST 3: Forecast all 30 pilot trains.

    total_predictions = 0

    for train_no, train in (
        service.runtime.network.by_number.items()
    ):

        response = service.forecast(
            train_no,
            "2026-12-31",
            0,
            15.0,
        )

        require(
            response["success"],
            f"Forecast failed: {train_no}",
        )

        require(
            response["forecast_count"]
            == len(train.stops) - 1,
            f"Unexpected forecast count: {train_no}",
        )

        require(
            response["eta_consistency_passed"],
            f"ETA consistency failed: {train_no}",
        )

        require(
            not response["live_verified"],
            "Unverified forecast labeled live",
        )

        json.dumps(
            response,
            allow_nan=False,
        )

        total_predictions += (
            response["forecast_count"]
        )

    results["all_pilot_trains"] = True

    print("[PASS] All 30 pilot trains")

    print(
        f"Total predictions: {total_predictions:,}"
    )

    # TEST 4: Positive, zero and negative delays.

    for delay in [
        -15.0,
        -5.0,
        0.0,
        15.0,
        60.0,
        180.0,
    ]:

        response = service.forecast(
            "03407",
            "2026-12-31",
            0,
            delay,
        )

        require(
            response["success"],
            f"Delay scenario failed: {delay}",
        )

        require(
            response["current_delay_minutes"]
            == delay,
            "Current delay modified",
        )

    results["delay_scenarios"] = True

    print("[PASS] Delay scenarios")

    # TEST 5: Terminal station.

    train = (
        service.runtime.network.by_number[
            "03407"
        ]
    )

    response = service.forecast(
        "03407",
        "2026-12-31",
        len(train.stops) - 1,
        15.0,
    )

    require(
        response["success"]
        and response["status"]
        == "terminal_station"
        and response["forecast_count"] == 0,
        "Terminal station handling failed",
    )

    results["terminal_station"] = True

    print("[PASS] Terminal station handling")

    # TEST 6: Invalid observations.

    invalid_cases = [
        (
            "unknown_train",
            "99999",
            "2026-12-31",
            0,
            15.0,
        ),
        (
            "invalid_sequence",
            "03407",
            "2026-12-31",
            999,
            15.0,
        ),
        (
            "negative_sequence",
            "03407",
            "2026-12-31",
            -1,
            15.0,
        ),
        (
            "invalid_date",
            "03407",
            "not-a-date",
            0,
            15.0,
        ),
        (
            "historical_cutoff",
            "03407",
            "2026-10-15",
            0,
            15.0,
        ),
        (
            "nan_delay",
            "03407",
            "2026-12-31",
            0,
            float("nan"),
        ),
        (
            "infinite_delay",
            "03407",
            "2026-12-31",
            0,
            float("inf"),
        ),
        (
            "invalid_delay",
            "03407",
            "2026-12-31",
            0,
            "invalid",
        ),
        (
            "boolean_sequence",
            "03407",
            "2026-12-31",
            True,
            15.0,
        ),
    ]

    for name, train_no, day, seq, delay in (
        invalid_cases
    ):

        response = service.forecast(
            train_no,
            day,
            seq,
            delay,
        )

        require(
            not response["success"],
            f"Invalid input accepted: {name}",
        )

        require(
            response["error"]["code"]
            == "INVALID_OBSERVATION",
            f"Unexpected error response: {name}",
        )

        require(
            response["forecast_count"] == 0,
            "Invalid input produced forecasts",
        )

        json.dumps(
            response,
            allow_nan=False,
        )

        results[name] = True

        print(f"[PASS] {name}")

    # TEST 7: Missing model artifacts.

    with tempfile.TemporaryDirectory() as tmp:

        unavailable = ForecastService(
            model_dir=Path(tmp)
        )

        require(
            not unavailable.initialize(),
            "Missing artifacts accepted",
        )

        response = unavailable.forecast(
            "03407",
            "2026-12-31",
            0,
            15.0,
        )

        require(
            response["error"]["code"]
            == "SERVICE_UNAVAILABLE",
            "Missing artifact fallback failed",
        )

    results["missing_artifacts"] = True

    print("[PASS] Missing model artifacts handled")

    # TEST 8: Chronological ordering.

    response = service.forecast(
        "03407",
        "2026-12-31",
        0,
        15.0,
    )

    require(
        response["success"],
        "Chronological test forecast failed",
    )

    forecasts = pd.DataFrame(
        response["forecasts"]
    )

    p50 = pd.to_datetime(
        forecasts["eta_p50"],
        format="ISO8601",
    )

    p90 = pd.to_datetime(
        forecasts["eta_p90"],
        format="ISO8601",
    )

    observation = pd.Timestamp(
        response["prediction_time"]
    )

    require(
        p50.is_monotonic_increasing,
        "P50 ETA sequence inconsistent",
    )

    require(
        p90.is_monotonic_increasing,
        "P90 ETA sequence inconsistent",
    )

    require(
        (p90 >= p50).all(),
        "Quantile ordering failed",
    )

    require(
        (p50 >= observation).all(),
        "ETA before departure",
    )

    results["chronological_ordering"] = True

    print("[PASS] Chronological ETA ordering")

    # TEST 9: Preserve raw predictions.

    raw = service.runtime.forecast(
        "03407",
        "2026-12-31",
        0,
        15.0,
    )

    expected = [
        round(float(value), 2)
        for value in raw["pred_p50"]
    ]

    observed = [
        row["raw_p50_delay_minutes"]
        for row in response["forecasts"]
    ]

    require(
        expected == observed,
        "Raw P50 predictions not preserved",
    )

    expected_p90 = [
        round(float(value), 2)
        for value in raw["pred_p90"]
    ]

    observed_p90 = [
        row["raw_p90_delay_minutes"]
        for row in response["forecasts"]
    ]

    require(
        expected_p90 == observed_p90,
        "Raw P90 predictions not preserved",
    )

    results["raw_prediction_preservation"] = True

    print("[PASS] Raw predictions preserved")

    # Fault injection: patches are automatically restored after each request.
    args = ("03407", "2026-12-31", 0, 15.0)
    baseline = service.forecast(*args)
    model = service.runtime.forecaster.models[0.50]
    faults = [
        ("model_exception", patch.object(model, "predict", side_effect=RuntimeError()),
         "FORECAST_UNAVAILABLE"),
        ("feature_exception", patch.object(service.runtime, "build_features",
         side_effect=FeatureValidationError("Injected internal failure")), "FORECAST_UNAVAILABLE"),
        ("nan_prediction", patch.object(model, "predict",
         return_value=np.full(len(raw), np.nan)), "SERVICE_UNAVAILABLE"),
        ("infinite_prediction", patch.object(model, "predict",
         return_value=np.full(len(raw), np.inf)), "SERVICE_UNAVAILABLE"),
        ("wrong_prediction_shape", patch.object(model, "predict",
         return_value=np.zeros((len(raw), 1))), "SERVICE_UNAVAILABLE"),
        ("wrong_prediction_length", patch.object(model, "predict",
         return_value=np.zeros(1)), "SERVICE_UNAVAILABLE"),
        ("partial_forecast", patch.object(service.runtime, "forecast",
         return_value=raw.iloc[:-1]), "FORECAST_UNAVAILABLE"),
        ("eta_exception", patch("app.services.forecast_service.apply_eta_consistency",
         side_effect=RuntimeError()), "FORECAST_UNAVAILABLE"),
        ("serialization_exception", patch.object(service, "format_forecast_row",
         side_effect=RuntimeError()), "FORECAST_UNAVAILABLE"),
    ]
    for name, fault, expected_code in faults:
        with fault:
            failed = service.forecast(*args)
        require(not failed["success"], f"Fault accepted: {name}")
        require(failed["error"]["code"] == expected_code, f"Wrong error: {name}")
        require(failed["forecast_count"] == 0 and failed["forecasts"] == [],
                f"Partial response: {name}")
        json.dumps(failed, allow_nan=False)
        recovered = service.forecast(*args)
        require(recovered["success"] and service.ready, f"Recovery failed: {name}")
        require(recovered["forecasts"] == baseline["forecasts"], f"Recovery changed: {name}")
        results[name] = True
        print(f"[PASS] {name} and recovery")

    # TEST 10: Artifact integrity.

    for path in protected_paths:

        require(
            checksum(path)
            == original_hashes[path],
            f"Artifact modified: {path}",
        )

    results["artifact_integrity"] = True

    print("[PASS] Original artifacts unchanged")

    # Save verification report.

    summary = {
        "status": "passed",
        "model_version": (
            service.runtime.forecaster.model_version
        ),
        "tests_passed": len(results),
        "tests": results,
        "supported_trains": 30,
        "supported_stations": 269,
        "all_train_test_predictions": (
            total_predictions
        ),
        "models_retrained": False,
        "live_verified": False,
        "backend_integrated": False,
        "production_deployed": False,
    }

    OUTPUT.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT.write_text(
        json.dumps(
            summary,
            indent=4,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 75)
    print("FINAL FORECAST SERVICE SUMMARY")
    print("=" * 75)

    print(json.dumps(summary, indent=4))

    print(
        "\nPHASE 1H.8B.2 "
        "FORECAST SERVICE VERIFICATION PASSED"
    )


if __name__ == "__main__":
    main()
