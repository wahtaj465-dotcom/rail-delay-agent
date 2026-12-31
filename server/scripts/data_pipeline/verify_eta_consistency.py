from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SERVER_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SERVER_ROOT))

from app.analysis.eta_consistency import (
    GROUP_KEYS,
    apply_eta_consistency,
    audit_eta_consistency,
)
from app.analysis.saved_forecaster import checksum

SOURCE = (
    SERVER_ROOT
    / "datasets"
    / "reports"
    / "runtime_parity"
    / "runtime_generated_predictions.parquet"
)

MODEL_DIR = (
    SERVER_ROOT
    / "datasets"
    / "models"
    / "real_pilot_v1"
)

OUTPUT = (
    SERVER_ROOT
    / "datasets"
    / "reports"
    / "eta_consistency"
)

EXPECTED_ROWS = 34455
EXPECTED_VIOLATIONS = 77


def heading(title):

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def require(condition, message):

    if not condition:
        raise ValueError(message)


def main():

    heading("ETA CONSISTENCY VERIFICATION")

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    protected_paths = [
        SOURCE,
        MODEL_DIR / "model_metadata.json",
        MODEL_DIR / "quantile_p50.joblib",
        MODEL_DIR / "quantile_p90.joblib",
        MODEL_DIR / "frozen_profiles.json",
    ]

    original_hashes = {
        path: checksum(path)
        for path in protected_paths
    }

    # STEP 1: Load existing runtime predictions.

    heading("STEP 1: LOAD RUNTIME PREDICTIONS")

    original = pd.read_parquet(SOURCE)

    require(
        len(original) == EXPECTED_ROWS,
        "Unexpected prediction count",
    )

    original = original.sort_values(
        [*GROUP_KEYS, "seq_j"]
    ).reset_index(drop=True)

    # Remove stale diagnostic flags from
    # the previous audit.

    original = original.drop(
        columns=[
            "p50_before_observation",
            "p90_before_observation",
            "p50_non_monotonic",
            "p90_non_monotonic",
            "quantile_order_violation",
        ],
        errors="ignore",
    )

    print(f"Prediction rows: {len(original):,}")

    # STEP 2: Audit original forecasts.

    heading("STEP 2: AUDIT ORIGINAL FORECASTS")

    before = audit_eta_consistency(original)

    print(json.dumps(before, indent=4))

    require(
        before["affected_rows"]
        == EXPECTED_VIOLATIONS,
        "Original violation count changed",
    )

    # STEP 3: Apply consistency constraints.

    heading("STEP 3: APPLY ETA CORRECTIONS")

    started = time.perf_counter()

    corrected = apply_eta_consistency(
        original
    )

    elapsed = time.perf_counter() - started

    print(
        f"Correction execution time: "
        f"{elapsed:.6f} seconds"
    )

    require(
        len(corrected) == len(original),
        "Prediction rows were lost",
    )

    # STEP 4: Audit corrected forecasts.

    heading("STEP 4: AUDIT CORRECTED FORECASTS")

    after = audit_eta_consistency(corrected)

    print(json.dumps(after, indent=4))

    require(
        after["passed"],
        "ETA violations remain after correction",
    )

    print(
        "[PASS] All chronological constraints satisfied"
    )

    # STEP 5: Verify raw prediction preservation.

    heading("STEP 5: VERIFY RAW PREDICTIONS")

    for quantile in ["p50", "p90"]:

        require(
            np.array_equal(
                corrected[f"raw_pred_{quantile}"],
                original[f"pred_{quantile}"],
            ),
            f"Raw {quantile} prediction changed",
        )

        require(
            corrected[f"raw_eta_{quantile}"].equals(
                original[f"eta_{quantile}"]
            ),
            f"Raw {quantile} ETA changed",
        )

        require(
            corrected[
                f"{quantile}_adjustment_minutes"
            ].ge(0).all(),
            "Unexpected backward adjustment",
        )

        print(
            f"[PASS] Raw {quantile.upper()} "
            f"predictions preserved"
        )

    # STEP 6: Verify unchanged rows.

    heading("STEP 6: VERIFY UNAFFECTED FORECASTS")

    unchanged = ~corrected["eta_adjusted"]

    for quantile in ["p50", "p90"]:

        require(
            np.array_equal(
                corrected.loc[
                    unchanged,
                    f"pred_{quantile}",
                ],
                original.loc[
                    unchanged,
                    f"pred_{quantile}",
                ],
            ),
            "Unaffected prediction was modified",
        )

    print(
        f"Unchanged rows: "
        f"{unchanged.sum():,}"
    )

    # STEP 7: Adjustment statistics.

    heading("STEP 7: ADJUSTMENT STATISTICS")

    adjustments = []

    for quantile in ["p50", "p90"]:

        values = corrected[
            f"{quantile}_adjustment_minutes"
        ]

        positive = values[values > 0]

        adjustments.append({
            "quantile": quantile,
            "adjusted_rows": len(positive),
            "mean_adjustment_minutes": (
                float(positive.mean())
                if len(positive) else 0.0
            ),
            "median_adjustment_minutes": (
                float(positive.median())
                if len(positive) else 0.0
            ),
            "maximum_adjustment_minutes": (
                float(positive.max())
                if len(positive) else 0.0
            ),
        })

    adjustment_report = pd.DataFrame(
        adjustments
    )

    print(
        adjustment_report.round(4)
        .to_string(index=False)
    )

    adjusted_rows = int(
        corrected["eta_adjusted"].sum()
    )

    print(
        f"\nTotal adjusted rows: "
        f"{adjusted_rows:,}"
    )

    print(
        f"Adjusted percentage: "
        f"{adjusted_rows / len(corrected) * 100:.4f}%"
    )

    # STEP 8: Verify idempotence.

    heading("STEP 8: VERIFY IDEMPOTENCE")

    repeated = apply_eta_consistency(
        corrected
    )

    pd.testing.assert_frame_equal(
        repeated, corrected, check_exact=True
    )

    require(
        int(repeated["eta_adjusted"].sum()) == EXPECTED_VIOLATIONS,
        "Repeated correction lost adjustment flags",
    )

    print("[PASS] Full DataFrame idempotence, including raw metadata")

    # STEP 9: Verify original artifacts.

    heading("STEP 9: VERIFY ARTIFACT INTEGRITY")

    for path in protected_paths:

        require(
            checksum(path)
            == original_hashes[path],
            f"Original artifact modified: {path}",
        )

        print(f"[PASS] Unchanged: {path.name}")

    # STEP 10: Save reports.

    heading("STEP 10: SAVE REPORTS")

    corrected.to_parquet(
        OUTPUT / "corrected_runtime_predictions.parquet",
        index=False,
    )

    corrected[
        corrected["eta_adjusted"]
    ].to_csv(
        OUTPUT / "adjusted_forecasts.csv",
        index=False,
    )

    adjustment_report.to_csv(
        OUTPUT / "adjustment_statistics.csv",
        index=False,
    )

    pd.DataFrame([
        {"stage": "before", **before},
        {"stage": "after", **after},
    ]).to_csv(
        OUTPUT / "before_after_consistency.csv",
        index=False,
    )

    summary = {
        "status": "passed",
        "model_version": "real_pilot_v1",
        "policy": "forward_cumulative_max_v1",
        "total_predictions": len(corrected),
        "before": before,
        "after": after,
        "adjusted_rows": adjusted_rows,
        "adjusted_percentage": (
            adjusted_rows / len(corrected) * 100
        ),
        "unchanged_rows": int(unchanged.sum()),
        "adjustment_statistics": adjustments,
        "execution_seconds": elapsed,
        "raw_predictions_preserved": True,
        "original_artifacts_unchanged": True,
        "idempotence_passed": True,
        "metadata_idempotence_passed": True,
        "models_retrained": False,
        "fresh_accuracy_evaluation": False,
        "minimum_travel_time_enforced": False,
        "production_deployed": False,
    }

    (
        OUTPUT / "eta_consistency_summary.json"
    ).write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8",
    )

    heading("FINAL ETA CONSISTENCY SUMMARY")

    print(json.dumps(summary, indent=4))

    print(
        "\nPHASE 1H.7E.1 "
        "ETA CONSISTENCY VERIFICATION PASSED"
    )


if __name__ == "__main__":
    main()
