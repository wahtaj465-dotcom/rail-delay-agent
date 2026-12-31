
from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

SERVER_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SERVER_ROOT))

from app.analysis.predict import FEATURES
from app.analysis.saved_forecaster import (
    FeatureValidationError,
    ModelArtifactError,
    SavedQuantileForecaster,
    checksum,
)

REPORTS = SERVER_ROOT / "datasets" / "reports"

REFERENCE_FILE = (
    REPORTS
    / "final_test"
    / "final_test_predictions.parquet"
)

OUTPUT_FILE = (
    REPORTS / "saved_inference_verification.json"
)

EXPECTED_ROWS = 34124

KEYS = [
    "train_no",
    "run_date",
    "seq_k",
    "seq_j",
]


def heading(title):

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def require(condition, message):

    if not condition:
        raise ValueError(message)


def expect_error(label, error_type, action):

    try:
        action()

    except error_type:

        print(f"[PASS] {label}")

        return True

    raise AssertionError(
        f"Expected error was not raised: {label}"
    )


def main():

    heading("SAVED MODEL INFERENCE VERIFICATION")

    forecaster = SavedQuantileForecaster()

    artifact_paths = [
        forecaster.metadata_path,
        forecaster.p50_path,
        forecaster.p90_path,
        REFERENCE_FILE,
    ]

    for path in artifact_paths:

        require(
            path.is_file(),
            f"Missing required file: {path}",
        )

    original_hashes = {
        str(path): checksum(path)
        for path in artifact_paths
    }

    # --------------------------------------------------------
    # 1. MODEL LOADING
    # --------------------------------------------------------

    heading("STEP 1: LOAD SAVED MODELS")

    start = time.perf_counter()

    forecaster.load()

    load_seconds = time.perf_counter() - start

    require(
        forecaster.ready,
        "Forecaster is not ready",
    )

    print(
        json.dumps(
            forecaster.info(),
            indent=4,
        )
    )

    print(
        f"Model loading time: {load_seconds:.6f} seconds"
    )

    print("[PASS] Saved models loaded successfully")

    # --------------------------------------------------------
    # 2. LOAD REFERENCE PREDICTIONS
    # --------------------------------------------------------

    heading("STEP 2: LOAD OFFLINE REFERENCE PREDICTIONS")

    reference = pd.read_parquet(REFERENCE_FILE)

    require(
        len(reference) == EXPECTED_ROWS,
        "Unexpected reference row count",
    )

    require(
        not reference.duplicated(KEYS).any(),
        "Duplicate reference prediction pairs",
    )

    X = reference[list(FEATURES)].copy()

    print(f"Reference predictions: {len(reference):,}")
    print(f"Input features: {len(FEATURES)}")

    # --------------------------------------------------------
    # 3. BATCH INFERENCE
    # --------------------------------------------------------

    heading("STEP 3: GENERATE BATCH PREDICTIONS")

    start = time.perf_counter()

    predictions = forecaster.predict_frame(X)

    batch_seconds = time.perf_counter() - start

    require(
        len(predictions) == len(reference),
        "Prediction count mismatch",
    )

    require(
        (
            predictions["pred_p90"]
            >= predictions["pred_p50"]
        ).all(),
        "Quantile ordering violation",
    )

    print(f"Predictions generated: {len(predictions):,}")
    print(f"Batch inference time: {batch_seconds:.6f} seconds")

    print(
        f"Throughput: "
        f"{len(X) / max(batch_seconds, 1e-9):,.2f} pairs/sec"
    )

    print("[PASS] Batch inference successful")

    # --------------------------------------------------------
    # 4. OFFLINE INFERENCE PARITY
    # --------------------------------------------------------

    heading("STEP 4: VERIFY OFFLINE PREDICTION PARITY")

    columns = [
        "pred_p50",
        "pred_p90_raw",
        "pred_p90",
        "p50_p90_width",
    ]

    maximum_differences = {}

    for column in columns:

        expected = reference[column].to_numpy()
        observed = predictions[column].to_numpy()

        np.testing.assert_allclose(
            observed,
            expected,
            rtol=0,
            atol=1e-10,
        )

        max_difference = float(
            np.max(
                np.abs(observed - expected)
            )
        )

        maximum_differences[column] = max_difference

        print(
            f"[PASS] {column}: "
            f"max difference = {max_difference:.12f}"
        )

    np.testing.assert_array_equal(
        predictions["quantile_crossing"].to_numpy(),
        reference["quantile_crossing"].to_numpy(),
    )

    print("[PASS] Quantile crossing flags match")

    # --------------------------------------------------------
    # 5. SINGLE-ROW INFERENCE
    # --------------------------------------------------------

    heading("STEP 5: SINGLE-ROW INFERENCE")

    indices = np.linspace(
        0,
        len(X) - 1,
        num=50,
        dtype=int,
    )

    latencies = []

    for index in indices:

        single = X.iloc[[index]]

        start = time.perf_counter()

        p50, p90 = forecaster.predict(single)

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        latencies.append(elapsed_ms)

        np.testing.assert_allclose(
            p50,
            [reference.iloc[index]["pred_p50"]],
            rtol=0,
            atol=1e-10,
        )

        np.testing.assert_allclose(
            p90,
            [reference.iloc[index]["pred_p90"]],
            rtol=0,
            atol=1e-10,
        )

    print("Single-row predictions tested: 50")

    print(
        f"Mean inference latency: "
        f"{np.mean(latencies):.4f} ms"
    )

    print(
        f"P95 inference latency: "
        f"{np.quantile(latencies, 0.95):.4f} ms"
    )

    print("[PASS] Single-row and batch predictions match")

    # --------------------------------------------------------
    # 6. FEATURE ORDER VALIDATION
    # --------------------------------------------------------

    heading("STEP 6: FEATURE ORDER VALIDATION")

    reversed_features = X.iloc[:100][
        list(reversed(FEATURES))
    ]

    reordered = forecaster.predict_frame(
        reversed_features
    )

    np.testing.assert_allclose(
        reordered["pred_p50"],
        predictions["pred_p50"].iloc[:100],
        rtol=0,
        atol=1e-10,
    )

    np.testing.assert_allclose(
        reordered["pred_p90"],
        predictions["pred_p90"].iloc[:100],
        rtol=0,
        atol=1e-10,
    )

    print("[PASS] Feature order automatically corrected")

    # --------------------------------------------------------
    # 7. INVALID INPUT TESTS
    # --------------------------------------------------------

    heading("STEP 7: ERROR HANDLING")

    sample = X.iloc[:5].copy()

    missing = sample.drop(
        columns=[FEATURES[0]]
    )

    nan_input = sample.copy()
    nan_input.iloc[0, 0] = np.nan

    inf_input = sample.astype(float).copy()
    inf_input.iloc[0, 0] = np.inf

    text_input = sample.astype(object).copy()
    text_input.iloc[0, 0] = "invalid"

    duplicate_input = pd.concat(
        [sample, sample[[FEATURES[0]]]],
        axis=1,
    )

    unloaded = SavedQuantileForecaster()

    error_tests = {}

    error_tests["missing_feature"] = expect_error(
        "Missing feature rejected",
        FeatureValidationError,
        lambda: forecaster.predict(missing),
    )

    error_tests["nan_input"] = expect_error(
        "NaN feature rejected",
        FeatureValidationError,
        lambda: forecaster.predict(nan_input),
    )

    error_tests["infinite_input"] = expect_error(
        "Infinite feature rejected",
        FeatureValidationError,
        lambda: forecaster.predict(inf_input),
    )

    error_tests["non_numeric_input"] = expect_error(
        "Non-numeric feature rejected",
        FeatureValidationError,
        lambda: forecaster.predict(text_input),
    )

    error_tests["duplicate_features"] = expect_error(
        "Duplicate features rejected",
        FeatureValidationError,
        lambda: forecaster.predict(duplicate_input),
    )

    error_tests["unloaded_model"] = expect_error(
        "Unloaded model rejected",
        ModelArtifactError,
        lambda: unloaded.predict(sample),
    )

    with tempfile.TemporaryDirectory() as directory:

        missing_model = SavedQuantileForecaster(
            Path(directory)
        )

        error_tests["missing_artifacts"] = expect_error(
            "Missing model artifacts rejected",
            ModelArtifactError,
            missing_model.load,
        )

    empty_p50, empty_p90 = forecaster.predict(
        X.iloc[:0]
    )

    require(
        len(empty_p50) == 0
        and len(empty_p90) == 0,
        "Empty input handling failed",
    )

    print("[PASS] Empty input handled correctly")

    # --------------------------------------------------------
    # 8. VERIFY INPUT INTEGRITY
    # --------------------------------------------------------

    heading("STEP 8: VERIFY ARTIFACT INTEGRITY")

    for path in artifact_paths:

        require(
            checksum(path) == original_hashes[str(path)],
            f"Original file modified: {path}",
        )

        print(f"[PASS] Unchanged: {path.name}")

    # --------------------------------------------------------
    # 9. SAVE VERIFICATION REPORT
    # --------------------------------------------------------

    heading("STEP 9: SAVE VERIFICATION REPORT")

    summary = {
        "status": "passed",
        "model_version": forecaster.model_version,
        "reference_rows": len(reference),
        "feature_count": len(FEATURES),
        "features": list(FEATURES),
        "model_load_seconds": load_seconds,
        "batch_inference_seconds": batch_seconds,
        "batch_pairs_per_second": (
            len(X) / max(batch_seconds, 1e-9)
        ),
        "single_row_tests": len(indices),
        "mean_single_row_latency_ms": float(
            np.mean(latencies)
        ),
        "p95_single_row_latency_ms": float(
            np.quantile(latencies, 0.95)
        ),
        "maximum_prediction_differences": (
            maximum_differences
        ),
        "error_handling_tests": error_tests,
        "feature_order_test_passed": True,
        "empty_input_test_passed": True,
        "quantile_ordering_passed": True,
        "original_artifacts_unchanged": True,
        "models_retrained": False,
        "runtime_feature_generation_verified": False,
        "production_deployed": False,
    }

    REPORTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_FILE.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8",
    )

    print(f"[CREATED] {OUTPUT_FILE.name}")

    heading("FINAL INFERENCE VERIFICATION SUMMARY")

    print("[PASS] Saved model loading")
    print("[PASS] Batch prediction parity")
    print("[PASS] Single-row prediction parity")
    print("[PASS] Feature order validation")
    print("[PASS] Invalid input handling")
    print("[PASS] Original model artifacts unchanged")

    print(
        "\nPHASE 1H.7B SAVED MODEL INFERENCE PASSED"
    )


if __name__ == "__main__":
    main()
