
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SERVER_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SERVER_ROOT))

from app.analysis.predict import FEATURES
from app.analysis.runtime_features import (
    RuntimeFeatureBuilder,
)
from app.analysis.saved_forecaster import checksum

REFERENCE = (
    SERVER_ROOT
    / "datasets"
    / "reports"
    / "final_test"
    / "final_test_predictions.parquet"
)

OUTPUT_DIR = (
    SERVER_ROOT
    / "datasets"
    / "reports"
    / "runtime_parity"
)

EXPECTED_ROWS = 34124

KEYS = [
    "train_no",
    "run_date",
    "seq_k",
    "seq_j",
]

TOLERANCE = 1e-9


def heading(title):

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def require(condition, message):

    if not condition:
        raise ValueError(message)


def main():

    heading("END-TO-END RUNTIME PARITY VERIFICATION")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -----------------------------------------------------
    # STEP 1: LOAD RUNTIME ENGINE
    # -----------------------------------------------------

    heading("STEP 1: INITIALIZE RUNTIME ENGINE")

    runtime = RuntimeFeatureBuilder()
    runtime.load()

    print(
        json.dumps(
            runtime.info(),
            indent=4,
        )
    )

    protected_paths = [
        REFERENCE,
        runtime.network_path,
        runtime.profile_path,
        runtime.forecaster.metadata_path,
        runtime.forecaster.p50_path,
        runtime.forecaster.p90_path,
    ]

    original_hashes = {
        str(path): checksum(path)
        for path in protected_paths
    }

    # -----------------------------------------------------
    # STEP 2: LOAD REFERENCE PREDICTIONS
    # -----------------------------------------------------

    heading("STEP 2: LOAD HISTORICAL REFERENCE")

    reference = pd.read_parquet(REFERENCE)

    reference["train_no"] = (
        reference["train_no"].astype(str)
    )

    reference["run_date"] = pd.to_datetime(
        reference["run_date"]
    ).dt.normalize()

    reference["target_scheduled_arrival"] = (
        pd.to_datetime(
            reference["target_scheduled_arrival"]
        )
    )

    require(
        len(reference) == EXPECTED_ROWS,
        "Unexpected reference row count",
    )

    require(
        not reference.duplicated(KEYS).any(),
        "Duplicate reference prediction keys",
    )

    observations = reference[
        [
            "train_no",
            "run_date",
            "seq_k",
            "current_delay",
        ]
    ].drop_duplicates()

    require(
        not observations.duplicated(
            ["train_no", "run_date", "seq_k"]
        ).any(),
        "Conflicting departure observations",
    )

    print(f"Reference pairs: {len(reference):,}")

    print(
        f"Historical journeys: "
        f"{len(reference[['train_no', 'run_date']].drop_duplicates()):,}"
    )

    print(
        f"Unique departure observations: "
        f"{len(observations):,}"
    )

    print(
        f"Trains: "
        f"{reference['train_no'].nunique()}"
    )

    # -----------------------------------------------------
    # STEP 3: GENERATE RUNTIME PREDICTIONS
    # -----------------------------------------------------

    heading("STEP 3: GENERATE RUNTIME FORECASTS")

    frames = []
    failures = []
    latencies = []

    started = time.perf_counter()

    total = len(observations)

    for i, row in enumerate(
        observations.itertuples(index=False),
        start=1,
    ):

        request_started = time.perf_counter()

        try:

            forecast = runtime.forecast(
                train_no=row.train_no,
                run_date=row.run_date.date(),
                from_seq=int(row.seq_k),
                current_delay=float(
                    row.current_delay
                ),
            )

            require(
                not forecast.empty,
                "Unexpected empty runtime forecast",
            )

            frames.append(forecast)

            latencies.append(
                (
                    time.perf_counter()
                    - request_started
                ) * 1000
            )

        except Exception as exc:

            failures.append({
                "train_no": row.train_no,
                "run_date": str(row.run_date),
                "seq_k": int(row.seq_k),
                "error_type": type(exc).__name__,
                "error": str(exc),
            })

        if i % 500 == 0 or i == total:

            print(
                f"Processed {i:,}/{total:,} "
                f"observations | "
                f"Failures: {len(failures):,}"
            )

    elapsed = time.perf_counter() - started

    pd.DataFrame(
        failures,
        columns=[
            "train_no",
            "run_date",
            "seq_k",
            "error_type",
            "error",
        ],
    ).to_csv(
        OUTPUT_DIR / "runtime_failures.csv",
        index=False,
    )

    require(
        bool(frames),
        "No runtime forecasts generated",
    )

    generated = pd.concat(
        frames,
        ignore_index=True,
    )

    generated["run_date"] = pd.to_datetime(
        generated["run_date"]
    ).dt.normalize()

    require(
        not generated.duplicated(KEYS).any(),
        "Duplicate runtime prediction keys",
    )

    print(
        f"Runtime predictions generated: "
        f"{len(generated):,}"
    )

    print(
        f"Successful observations: "
        f"{len(latencies):,}"
    )

    print(
        f"Failed observations: "
        f"{len(failures):,}"
    )

    print(f"Total execution time: {elapsed:.2f}s")

    print(
        f"Mean forecast latency: "
        f"{np.mean(latencies):.2f} ms"
    )

    print(
        f"P95 forecast latency: "
        f"{np.percentile(latencies, 95):.2f} ms"
    )

    # -----------------------------------------------------
    # STEP 4: RECONCILE PREDICTION KEYS
    # -----------------------------------------------------

    heading("STEP 4: RECONCILE PREDICTION KEYS")

    comparison_columns = [
        "origin_station",
        "target_station",
        "prediction_time",
        "target_scheduled_arrival",
        *FEATURES,
        "pred_p50",
        "pred_p90",
    ]

    merged = reference[
        KEYS + comparison_columns
    ].merge(
        generated[KEYS + comparison_columns],
        on=KEYS,
        how="outer",
        suffixes=("_reference", "_runtime"),
        indicator=True,
        validate="one_to_one",
    )

    matched = merged[
        merged["_merge"] == "both"
    ].copy()

    missing = merged[
        merged["_merge"] == "left_only"
    ].copy()

    extra = merged[
        merged["_merge"] == "right_only"
    ].copy()

    print(f"Matched pairs: {len(matched):,}")

    print(
        f"Missing reference pairs: "
        f"{len(missing):,}"
    )

    print(
        f"Additional runtime pairs: "
        f"{len(extra):,}"
    )

    missing.to_csv(
        OUTPUT_DIR / "missing_reference_pairs.csv",
        index=False,
    )

    extra.to_csv(
        OUTPUT_DIR / "additional_runtime_pairs.csv",
        index=False,
    )

    require(
        not matched.empty,
        "No matching prediction pairs",
    )

    # -----------------------------------------------------
    # STEP 5: VERIFY STATION AND TIMETABLE PARITY
    # -----------------------------------------------------

    heading("STEP 5: VERIFY ROUTE AND TIMETABLE")

    matched["origin_station_match"] = (
        matched["origin_station_reference"]
        == matched["origin_station_runtime"]
    )

    matched["target_station_match"] = (
        matched["target_station_reference"]
        == matched["target_station_runtime"]
    )

    matched["route_match"] = (
        matched["origin_station_match"]
        & matched["target_station_match"]
    )

    matched["schedule_difference_minutes"] = (
        (
            pd.to_datetime(
                matched[
                    "target_scheduled_arrival_runtime"
                ]
            )
            - pd.to_datetime(
                matched[
                    "target_scheduled_arrival_reference"
                ]
            )
        ).dt.total_seconds() / 60
    )

    matched["observation_time_difference_minutes"] = (
        (
            pd.to_datetime(
                matched["prediction_time_runtime"]
            )
            - pd.to_datetime(
                matched["prediction_time_reference"]
            )
        ).dt.total_seconds() / 60
    )

    matched["schedule_match"] = np.isclose(
        matched["schedule_difference_minutes"],
        0,
        atol=TOLERANCE,
        rtol=0,
    )

    matched["observation_time_match"] = np.isclose(
        matched[
            "observation_time_difference_minutes"
        ],
        0,
        atol=TOLERANCE,
        rtol=0,
    )

    print(
        f"Route matches: "
        f"{matched['route_match'].sum():,}"
    )

    print(
        f"Exact arrival schedule matches: "
        f"{matched['schedule_match'].sum():,}"
    )

    print(
        f"Exact observation time matches: "
        f"{matched['observation_time_match'].sum():,}"
    )

    print(
        f"Maximum absolute schedule difference: "
        f"{matched['schedule_difference_minutes'].abs().max():.2f} min"
    )

    # -----------------------------------------------------
    # STEP 6: VERIFY ALL NINE FEATURES
    # -----------------------------------------------------

    heading("STEP 6: VERIFY FEATURE PARITY")

    feature_summary = []
    feature_flags = []

    for feature in FEATURES:

        expected = matched[
            f"{feature}_reference"
        ].to_numpy(dtype=float)

        observed = matched[
            f"{feature}_runtime"
        ].to_numpy(dtype=float)

        require(
            np.isfinite(observed).all(),
            f"Non-finite runtime feature: {feature}",
        )

        difference = np.abs(
            observed - expected
        )

        flag = f"{feature}_match"

        matched[flag] = np.isclose(
            observed,
            expected,
            atol=TOLERANCE,
            rtol=0,
        )

        matched[
            f"{feature}_absolute_difference"
        ] = difference

        feature_flags.append(flag)

        count = int(matched[flag].sum())

        percentage = (
            count / len(matched) * 100
        )

        feature_summary.append({
            "feature": feature,
            "matched_rows": count,
            "different_rows": len(matched) - count,
            "match_pct": percentage,
            "mean_absolute_difference": float(
                difference.mean()
            ),
            "max_absolute_difference": float(
                difference.max()
            ),
        })

        print(
            f"{feature:25s} "
            f"{percentage:8.4f}% match | "
            f"max diff: {difference.max():.8f}"
        )

    matched["all_features_match"] = (
        matched[feature_flags].all(axis=1)
    )

    feature_report = pd.DataFrame(
        feature_summary
    )

    feature_report.to_csv(
        OUTPUT_DIR / "runtime_feature_parity.csv",
        index=False,
    )

    # -----------------------------------------------------
    # STEP 7: VERIFY PREDICTION PARITY
    # -----------------------------------------------------

    heading("STEP 7: VERIFY MODEL PREDICTIONS")

    for prediction in ["pred_p50", "pred_p90"]:

        matched[
            f"{prediction}_absolute_difference"
        ] = (
            matched[f"{prediction}_runtime"]
            - matched[f"{prediction}_reference"]
        ).abs()

        matched[f"{prediction}_match"] = (
            np.isclose(
                matched[f"{prediction}_runtime"],
                matched[f"{prediction}_reference"],
                atol=TOLERANCE,
                rtol=0,
            )
        )

        print(
            f"{prediction}: "
            f"{matched[f'{prediction}_match'].mean() * 100:.4f}% match"
        )

    matched["both_predictions_match"] = (
        matched["pred_p50_match"]
        & matched["pred_p90_match"]
    )

    identical_features = matched[
        matched["all_features_match"]
    ]

    require(
        not identical_features.empty,
        "No identical feature rows available",
    )

    require(
        identical_features[
            "both_predictions_match"
        ].all(),
        "Identical features produced different predictions",
    )

    print(
        "[PASS] Identical features produce "
        "identical model predictions"
    )

    print(
        f"Exact feature parity rows: "
        f"{len(identical_features):,}"
    )

    print(
        f"Exact prediction parity rows: "
        f"{matched['both_predictions_match'].sum():,}"
    )

    # -----------------------------------------------------
    # STEP 8: CLASSIFY DISCREPANCIES
    # -----------------------------------------------------

    heading("STEP 8: CLASSIFY DISCREPANCIES")

    conditions = [
        ~matched["route_match"],

        matched["route_match"]
        & ~matched["schedule_match"],

        matched["route_match"]
        & matched["schedule_match"]
        & ~matched["observation_time_match"],

        matched["route_match"]
        & matched["schedule_match"]
        & matched["observation_time_match"]
        & ~matched["all_features_match"],
    ]

    categories = [
        "route_mismatch",
        "arrival_schedule_mismatch",
        "observation_time_mismatch",
        "unexplained_feature_mismatch",
    ]

    matched["discrepancy_category"] = np.select(
        conditions,
        categories,
        default="exact_parity",
    )

    discrepancy_summary = (
        matched["discrepancy_category"]
        .value_counts()
        .rename_axis("category")
        .reset_index(name="rows")
    )

    discrepancy_summary["percentage"] = (
        discrepancy_summary["rows"]
        / len(matched)
        * 100
    )

    print(
        discrepancy_summary.to_string(
            index=False
        )
    )

    discrepancy_summary.to_csv(
        OUTPUT_DIR / "discrepancy_summary.csv",
        index=False,
    )

    # -----------------------------------------------------
    # STEP 9: VERIFY ETA CONSISTENCY
    # -----------------------------------------------------

    heading("STEP 9: AUDIT ETA CONSISTENCY")

    generated = generated.sort_values(
        ["train_no", "run_date", "seq_k", "seq_j"]
    ).reset_index(drop=True)

    group_keys = [
        "train_no",
        "run_date",
        "seq_k",
    ]

    generated["p50_before_observation"] = (
        generated["eta_p50"]
        < generated["prediction_time"]
    )

    generated["p90_before_observation"] = (
        generated["eta_p90"]
        < generated["prediction_time"]
    )

    generated["p50_non_monotonic"] = (
        generated.groupby(group_keys)["eta_p50"]
        .diff()
        .dt.total_seconds()
        .lt(0)
    )

    generated["p90_non_monotonic"] = (
        generated.groupby(group_keys)["eta_p90"]
        .diff()
        .dt.total_seconds()
        .lt(0)
    )

    generated["quantile_order_violation"] = (
        generated["pred_p90"]
        < generated["pred_p50"]
    )

    eta_columns = [
        "p50_before_observation",
        "p90_before_observation",
        "p50_non_monotonic",
        "p90_non_monotonic",
        "quantile_order_violation",
    ]

    eta_summary = []

    for column in eta_columns:

        count = int(
            generated[column].sum()
        )

        percentage = (
            count / len(generated) * 100
        )

        eta_summary.append({
            "check": column,
            "violations": count,
            "percentage": percentage,
        })

        print(
            f"{column:30s} "
            f"{count:,} ({percentage:.4f}%)"
        )

    require(
        not generated[
            "quantile_order_violation"
        ].any(),
        "P90 prediction is below P50",
    )

    pd.DataFrame(
        eta_summary
    ).to_csv(
        OUTPUT_DIR / "eta_consistency_summary.csv",
        index=False,
    )

    generated[
        generated[eta_columns].any(axis=1)
    ].to_csv(
        OUTPUT_DIR / "eta_consistency_violations.csv",
        index=False,
    )

    # -----------------------------------------------------
    # STEP 10: TRAIN-WISE PARITY REPORT
    # -----------------------------------------------------

    heading("STEP 10: TRAIN-WISE PARITY")

    train_summary = (
        matched.groupby("train_no")
        .agg(
            pairs=("seq_j", "size"),
            route_match_pct=("route_match", "mean"),
            schedule_match_pct=("schedule_match", "mean"),
            feature_match_pct=("all_features_match", "mean"),
            prediction_match_pct=("both_predictions_match", "mean"),
            mean_p50_difference=(
                "pred_p50_absolute_difference",
                "mean",
            ),
            mean_p90_difference=(
                "pred_p90_absolute_difference",
                "mean",
            ),
        )
        .reset_index()
    )

    percentage_columns = [
        "route_match_pct",
        "schedule_match_pct",
        "feature_match_pct",
        "prediction_match_pct",
    ]

    train_summary[percentage_columns] *= 100

    train_summary = train_summary.sort_values(
        "feature_match_pct"
    )

    print(
        train_summary.round(4).to_string(
            index=False
        )
    )

    train_summary.to_csv(
        OUTPUT_DIR / "runtime_train_parity.csv",
        index=False,
    )

    # -----------------------------------------------------
    # STEP 11: VERIFY ARTIFACT INTEGRITY
    # -----------------------------------------------------

    heading("STEP 11: VERIFY ARTIFACT INTEGRITY")

    for path in protected_paths:

        require(
            checksum(path)
            == original_hashes[str(path)],
            f"Original artifact modified: {path}",
        )

        print(f"[PASS] Unchanged: {path.name}")

    # -----------------------------------------------------
    # STEP 12: SAVE REPORTS
    # -----------------------------------------------------

    heading("STEP 12: SAVE VERIFICATION REPORTS")

    matched.to_parquet(
        OUTPUT_DIR / "runtime_parity_comparison.parquet",
        index=False,
    )

    generated.to_parquet(
        OUTPUT_DIR / "runtime_generated_predictions.parquet",
        index=False,
    )

    matched[
        matched["discrepancy_category"]
        != "exact_parity"
    ].to_csv(
        OUTPUT_DIR / "runtime_discrepancies.csv",
        index=False,
    )

    unexplained = int(
        (
            matched["discrepancy_category"]
            == "unexplained_feature_mismatch"
        ).sum()
    )

    route_mismatches = int(
        (~matched["route_match"]).sum()
    )

    eta_violations = int(
        generated[eta_columns]
        .any(axis=1)
        .sum()
    )

    needs_review = bool(
        failures
        or len(missing)
        or route_mismatches
        or unexplained
        or not matched["schedule_match"].all()
        or not matched["observation_time_match"].all()
        or not matched["all_features_match"].all()
        or eta_violations
    )

    summary = {
        "status": (
            "review_required"
            if needs_review
            else "passed"
        ),
        "model_version": (
            runtime.forecaster.model_version
        ),
        "reference_pairs": len(reference),
        "departure_observations": total,
        "successful_observations": len(latencies),
        "failed_observations": len(failures),
        "runtime_generated_pairs": len(generated),
        "matched_pairs": len(matched),
        "missing_reference_pairs": len(missing),
        "additional_runtime_pairs": len(extra),
        "route_mismatches": route_mismatches,
        "arrival_schedule_matches": int(
            matched["schedule_match"].sum()
        ),
        "observation_time_matches": int(
            matched["observation_time_match"].sum()
        ),
        "exact_feature_matches": int(
            matched["all_features_match"].sum()
        ),
        "exact_feature_match_pct": float(
            matched["all_features_match"].mean()
            * 100
        ),
        "exact_prediction_matches": int(
            matched["both_predictions_match"].sum()
        ),
        "exact_prediction_match_pct": float(
            matched["both_predictions_match"].mean()
            * 100
        ),
        "unexplained_feature_mismatches": unexplained,
        "identical_features_prediction_parity": True,
        "eta_consistency_violations": eta_violations,
        "eta_checks": eta_summary,
        "mean_forecast_latency_ms": float(
            np.mean(latencies)
        ),
        "p95_forecast_latency_ms": float(
            np.percentile(latencies, 95)
        ),
        "execution_seconds": elapsed,
        "original_artifacts_unchanged": True,
        "models_retrained": False,
        "schedule_source": (
            "historical_network_snapshot"
        ),
        "live_verified": False,
        "production_deployed": False,
    }

    (
        OUTPUT_DIR
        / "runtime_parity_summary.json"
    ).write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8",
    )

    heading("FINAL RUNTIME PARITY SUMMARY")

    print(json.dumps(summary, indent=4))

    print(
        "\n[PASS] Identical features prediction parity"
    )

    print("[PASS] Original artifacts unchanged")

    if needs_review:

        print(
            "\nPHASE 1H.7D AUDIT COMPLETED "
            "- REVIEW REQUIRED"
        )

    else:

        print(
            "\nPHASE 1H.7D "
            "RUNTIME PARITY PASSED"
        )


if __name__ == "__main__":
    main()
