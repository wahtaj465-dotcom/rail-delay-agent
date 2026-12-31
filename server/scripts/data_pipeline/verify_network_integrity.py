
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

SERVER_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SERVER_ROOT))

from app.analysis.runtime_features import (
    DEFAULT_NETWORK,
    REAL_NETWORK_SHA256,
    RuntimeFeatureBuilder,
)
from app.analysis.saved_forecaster import (
    ModelArtifactError,
    checksum,
)
from app.services.forecast_service import ForecastService

OUTPUT = (
    SERVER_ROOT
    / "datasets"
    / "reports"
    / "network_integrity_verification.json"
)


def require(condition, message):

    if not condition:
        raise ValueError(message)


def verify_rejection(path, expected_message):

    runtime = RuntimeFeatureBuilder(
        network_path=path
    )

    try:

        runtime.load()

    except ModelArtifactError as exc:

        require(
            expected_message in str(exc),
            f"Unexpected error: {exc}",
        )

        require(
            not runtime.ready,
            "Rejected runtime marked ready",
        )

    else:

        raise ValueError(
            "Invalid network was accepted"
        )

    service = ForecastService(
        network_path=path
    )

    require(
        not service.initialize(),
        "Invalid network initialized",
    )

    response = service.forecast(
        "03407",
        "2026-12-31",
        0,
        15.0,
    )

    require(
        not response["success"],
        "Invalid network produced forecasts",
    )

    require(
        response["error"]["code"]
        == "SERVICE_UNAVAILABLE",
        "Incorrect service error code",
    )

    require(
        response["forecast_count"] == 0
        and response["forecasts"] == [],
        "Invalid network returned partial forecasts",
    )

    json.dumps(response, allow_nan=False)


def main():

    print("=" * 75)
    print("NETWORK INTEGRITY VERIFICATION")
    print("=" * 75)

    results = {}

    # TEST 1: Verify original network checksum.

    original_hash = checksum(DEFAULT_NETWORK)

    require(
        original_hash == REAL_NETWORK_SHA256,
        "Original network checksum mismatch",
    )

    original_bytes = DEFAULT_NETWORK.read_bytes()

    results["original_checksum"] = True

    print("[PASS] Original network checksum")

    # TEST 2: Initialize original runtime.

    runtime = RuntimeFeatureBuilder()
    runtime.load()

    require(
        runtime.ready,
        "Original runtime initialization failed",
    )

    require(
        runtime.info()["network_sha256"]
        == REAL_NETWORK_SHA256,
        "Runtime checksum mismatch",
    )

    require(
        runtime.info()["expected_network_sha256"]
        == REAL_NETWORK_SHA256,
        "Expected checksum mismatch",
    )

    results["original_initialization"] = True

    print("[PASS] Original runtime initialization")

    protected_paths = [
        DEFAULT_NETWORK,
        runtime.profile_path,
        runtime.forecaster.metadata_path,
        runtime.forecaster.p50_path,
        runtime.forecaster.p90_path,
    ]

    original_hashes = {
        path: checksum(path)
        for path in protected_paths
    }

    # TEST 3: Original service forecast.

    service = ForecastService()

    require(
        service.initialize(),
        "Original service initialization failed",
    )

    baseline = service.forecast(
        "03407",
        "2026-12-31",
        0,
        15.0,
    )

    require(
        baseline["success"],
        "Original forecast failed",
    )

    require(
        baseline["forecast_count"] > 0,
        "Original forecast is empty",
    )

    results["original_forecast"] = True

    print("[PASS] Original forecast")

    # All corruption tests use temporary copies.

    with tempfile.TemporaryDirectory() as tmp:

        temporary_network = (
            Path(tmp) / "network_real.json"
        )

        # TEST 4: Modified station coordinates.

        data = json.loads(original_bytes)

        data["stations"][0]["lat"] += 0.01

        temporary_network.write_text(
            json.dumps(data),
            encoding="utf-8",
        )

        verify_rejection(
            temporary_network,
            "Railway network checksum mismatch",
        )

        results["modified_coordinates"] = True

        print("[PASS] Modified coordinates rejected")

        # TEST 5: Modified train timetable.

        data = json.loads(original_bytes)

        data["trains"][0]["stops"][0]["dep"] = (
            "23:59"
        )

        temporary_network.write_text(
            json.dumps(data),
            encoding="utf-8",
        )

        verify_rejection(
            temporary_network,
            "Railway network checksum mismatch",
        )

        results["modified_timetable"] = True

        print("[PASS] Modified timetable rejected")

        # TEST 6: Modified train route.

        data = json.loads(original_bytes)

        data["trains"][0]["stops"].reverse()

        temporary_network.write_text(
            json.dumps(data),
            encoding="utf-8",
        )

        verify_rejection(
            temporary_network,
            "Railway network checksum mismatch",
        )

        results["modified_route"] = True

        print("[PASS] Modified route rejected")

        # TEST 7: Missing network file.

        temporary_network.unlink()

        verify_rejection(
            temporary_network,
            "Missing runtime artifact",
        )

        results["missing_network"] = True

        print("[PASS] Missing network rejected")

        # TEST 8: Restore exact original bytes.

        temporary_network.write_bytes(
            original_bytes
        )

        restored = ForecastService(
            network_path=temporary_network
        )

        require(
            restored.initialize(),
            "Restored network initialization failed",
        )

        response = restored.forecast(
            "03407",
            "2026-12-31",
            0,
            15.0,
        )

        require(
            response["success"],
            "Restored network forecast failed",
        )

        require(
            response["forecasts"]
            == baseline["forecasts"],
            "Restored predictions differ",
        )

        results["restored_network"] = True

        print("[PASS] Restored network accepted")
        print("[PASS] Restored predictions match")

    # TEST 9: Original artifact integrity.

    for path in protected_paths:

        require(
            checksum(path) == original_hashes[path],
            f"Original artifact modified: {path}",
        )

        print(f"[PASS] Unchanged: {path.name}")

    results["artifact_integrity"] = True

    summary = {
        "status": "passed",
        "model_version": (
            runtime.forecaster.model_version
        ),
        "tests_passed": len(results),
        "tests": results,
        "network_sha256": original_hash,
        "expected_network_sha256": (
            REAL_NETWORK_SHA256
        ),
        "network_size_bytes": len(original_bytes),
        "supported_trains": len(
            runtime.network.by_number
        ),
        "supported_stations": len(
            runtime.network.by_code
        ),
        "network_checksum_enforced": True,
        "original_artifacts_unchanged": True,
        "temporary_corruption_tests": True,
        "models_retrained": False,
        "live_verified": False,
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
    print("FINAL NETWORK INTEGRITY SUMMARY")
    print("=" * 75)

    print(json.dumps(summary, indent=4))

    print(
        "\nPHASE 1H.8B.3 "
        "NETWORK INTEGRITY VERIFICATION PASSED"
    )


if __name__ == "__main__":
    main()
