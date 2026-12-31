
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SERVER_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SERVER_ROOT))

from app.analysis.saved_forecaster import (
    DEFAULT_MODEL_DIR,
    checksum,
)

REPORTS = SERVER_ROOT / "datasets" / "reports"
FINAL_TEST = REPORTS / "final_test"
MODEL_DIR = DEFAULT_MODEL_DIR

OUTPUT_DIR = REPORTS / "model_uncertainty"

VALIDATION_METRICS = (
    REPORTS / "quantile_validation_metrics.csv"
)

TEST_METRICS = (
    FINAL_TEST / "final_quantile_metrics.csv"
)

VALIDATION_CALIBRATION = (
    REPORTS / "quantile_calibration.csv"
)

TEST_CALIBRATION = (
    FINAL_TEST / "final_quantile_calibration.csv"
)

HORIZON_METRICS = (
    FINAL_TEST / "final_ml_horizon_metrics.csv"
)

TRAIN_METRICS = (
    FINAL_TEST / "final_ml_train_metrics.csv"
)

COMPARISON_FILE = (
    FINAL_TEST / "validation_vs_test.csv"
)

FINAL_SUMMARY = (
    FINAL_TEST / "final_test_summary.json"
)

ETA_SUMMARY = (
    REPORTS
    / "eta_consistency"
    / "eta_consistency_summary.json"
)

TEMPORAL_SUMMARY = (
    REPORTS
    / "temporal_integrity"
    / "temporal_integrity_summary.json"
)

MODEL_METADATA = MODEL_DIR / "model_metadata.json"

EXPECTED_MODEL = "real_pilot_v1"

P50_TARGET = 50.0
P90_TARGET = 90.0

# Descriptive review thresholds only.
# These are not statistically validated decision rules.

P90_REVIEW_THRESHOLD = 80.0
MAE_REVIEW_THRESHOLD = 15.0

EXPECTED_HORIZONS = [
    "1 stop",
    "2-3 stops",
    "4-6 stops",
    "7+ stops",
]

REQUIRED_METRICS = [
    "prediction_pairs",
    "journeys",
    "mae",
    "rmse",
    "median_absolute_error",
    "mean_signed_error",
    "p50_coverage_pct",
    "p90_coverage_pct",
    "raw_p90_coverage_pct",
    "p50_p90_band_coverage_pct",
    "mean_p50_p90_width",
    "raw_quantile_crossing_pct",
    "persistence_mae",
    "hourly_profile_mae",
    "improvement_over_persistence_pct",
    "improvement_over_hourly_pct",
]


def heading(message):

    print("\n" + "=" * 75)
    print(message)
    print("=" * 75)


def require(condition, message):

    if not condition:
        raise ValueError(message)


def read_json(path):

    require(
        path.is_file(),
        f"Missing JSON file: {path}",
    )

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def write_json(path, data):

    path.write_text(
        json.dumps(
            data,
            indent=4,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def load_metrics(path, single_row=False):

    require(
        path.is_file(),
        f"Missing metrics file: {path}",
    )

    frame = pd.read_csv(
        path,
        dtype={"train_no": str},
    )

    require(
        not frame.empty,
        f"Empty metrics file: {path.name}",
    )

    missing = (
        set(REQUIRED_METRICS)
        - set(frame.columns)
    )

    require(
        not missing,
        f"Missing metrics: {missing}",
    )

    if single_row:

        require(
            len(frame) == 1,
            f"Expected one row: {path.name}",
        )

    require(
        np.isfinite(
            frame[REQUIRED_METRICS]
            .to_numpy(dtype=float)
        ).all(),
        f"Non-finite metrics: {path.name}",
    )

    require(
        (frame["prediction_pairs"] > 0).all(),
        f"Invalid prediction count: {path.name}",
    )

    require(
        (frame["journeys"] > 0).all(),
        f"Invalid journey count: {path.name}",
    )

    for column in [
        "p50_coverage_pct",
        "p90_coverage_pct",
        "raw_p90_coverage_pct",
        "p50_p90_band_coverage_pct",
        "raw_quantile_crossing_pct",
    ]:

        require(
            frame[column].between(0, 100).all(),
            f"Invalid percentage: {column}",
        )

    print(f"[PASS] Loaded {path.name}")

    return frame


def verify_calibration(path, metrics):

    frame = pd.read_csv(path)

    expected = {
        "P50": (
            P50_TARGET,
            metrics["p50_coverage_pct"],
        ),
        "P90_raw": (
            P90_TARGET,
            metrics["raw_p90_coverage_pct"],
        ),
        "P90_ordered": (
            P90_TARGET,
            metrics["p90_coverage_pct"],
        ),
    }

    require(
        len(frame) == 3
        and set(frame["quantile"]) == set(expected),
        f"Unexpected calibration rows: {path.name}",
    )

    for row in frame.itertuples(index=False):

        target, observed = expected[row.quantile]

        require(
            np.isclose(
                row.expected_coverage_pct,
                target,
            ),
            f"Nominal coverage mismatch: {row.quantile}",
        )

        require(
            np.isclose(
                row.observed_coverage_pct,
                observed,
            ),
            f"Observed coverage mismatch: {row.quantile}",
        )

        require(
            np.isclose(
                row.coverage_error_pp,
                observed - target,
            ),
            f"Coverage error mismatch: {row.quantile}",
        )

    print(f"[PASS] Calibration consistency: {path.name}")


def build_overall_assessment(validation, test):

    records = []

    for name, metrics in [
        ("validation", validation),
        ("test", test),
    ]:

        p50 = float(
            metrics["p50_coverage_pct"]
        )

        p90 = float(
            metrics["p90_coverage_pct"]
        )

        records.append({
            "split": name,
            "prediction_pairs": int(
                metrics["prediction_pairs"]
            ),
            "journeys": int(metrics["journeys"]),
            "mae_minutes": float(metrics["mae"]),
            "rmse_minutes": float(metrics["rmse"]),
            "mean_signed_error_minutes": float(
                metrics["mean_signed_error"]
            ),
            "p50_nominal_coverage_pct": P50_TARGET,
            "p50_observed_coverage_pct": p50,
            "p50_coverage_error_pp": (
                p50 - P50_TARGET
            ),
            "p90_nominal_coverage_pct": P90_TARGET,
            "p90_observed_coverage_pct": p90,
            "p90_coverage_error_pp": (
                p90 - P90_TARGET
            ),
            "p90_exceedance_pct": 100.0 - p90,
            "p90_nominal_exceedance_pct": 10.0,
            "p90_exceedance_ratio": (
                (100.0 - p90) / 10.0
            ),
            "p90_undercoverage": p90 < P90_TARGET,
            "p50_p90_band_coverage_pct": float(
                metrics["p50_p90_band_coverage_pct"]
            ),
            "mean_band_width_minutes": float(
                metrics["mean_p50_p90_width"]
            ),
            "raw_quantile_crossing_pct": float(
                metrics["raw_quantile_crossing_pct"]
            ),
        })

    return pd.DataFrame(records)


def build_group_assessment(frame, group_column):

    columns = [
        group_column,
        "prediction_pairs",
        "journeys",
        "mae",
        "rmse",
        "mean_signed_error",
        "p50_coverage_pct",
        "p90_coverage_pct",
        "mean_p50_p90_width",
        "hourly_profile_mae",
        "persistence_mae",
        "improvement_over_hourly_pct",
        "improvement_over_persistence_pct",
    ]

    result = frame[columns].copy()

    result["p50_coverage_error_pp"] = (
        result["p50_coverage_pct"] - P50_TARGET
    )

    result["p90_coverage_error_pp"] = (
        result["p90_coverage_pct"] - P90_TARGET
    )

    result["p90_exceedance_pct"] = (
        100.0 - result["p90_coverage_pct"]
    )

    result["p90_undercoverage"] = (
        result["p90_coverage_pct"] < P90_TARGET
    )

    result["low_coverage_review"] = (
        result["p90_coverage_pct"]
        < P90_REVIEW_THRESHOLD
    )

    result["high_mae_review"] = (
        result["mae"] > MAE_REVIEW_THRESHOLD
    )

    result["hourly_baseline_better"] = (
        result["hourly_profile_mae"]
        < result["mae"]
    )

    result["negative_mean_error"] = (
        result["mean_signed_error"] < 0
    )

    result["review_required"] = (
        result["low_coverage_review"]
        | result["high_mae_review"]
        | result["hourly_baseline_better"]
    )

    return result


def verify_group_aggregation(frame, overall, name):

    require(
        int(frame["prediction_pairs"].sum())
        == int(overall["prediction_pairs"]),
        f"Prediction count mismatch: {name}",
    )

    weights = frame["prediction_pairs"]

    for metric in [
        "mae",
        "mean_signed_error",
        "p50_coverage_pct",
        "p90_coverage_pct",
    ]:

        weighted = np.average(
            frame[metric],
            weights=weights,
        )

        require(
            np.isclose(
                weighted,
                overall[metric],
                atol=1e-8,
                rtol=0,
            ),
            f"Weighted metric mismatch: {name}/{metric}",
        )

    print(f"[PASS] Group aggregation: {name}")


def build_display_policy(test):

    return {
        "model_version": EXPECTED_MODEL,
        "assessment_type": (
            "historical_offline_evaluation"
        ),
        "calibration_status": (
            "undercovered_on_historical_test"
            if test["p90_coverage_pct"] < P90_TARGET
            else "nominal_coverage_met_on_test"
        ),
        "p50": {
            "display_label": "Median ETA estimate",
            "nominal_quantile": 0.5,
            "historical_coverage_pct": round(
                float(test["p50_coverage_pct"]),
                4,
            ),
        },
        "p90": {
            "display_label": "Upper ETA estimate (P90)",
            "nominal_quantile": 0.9,
            "historical_coverage_pct": round(
                float(test["p90_coverage_pct"]),
                4,
            ),
            "guaranteed": False,
            "calibrated_for_live_use": False,
        },
        "frontend_warning": (
            "Historical model estimate, not a verified "
            "live arrival time. Actual arrival may be "
            "later than the upper ETA estimate."
        ),
        "chatbot_warning": (
            "The upper ETA estimate is not a guaranteed "
            "arrival time. Historical test coverage was "
            f"{test['p90_coverage_pct']:.2f}% rather "
            "than the nominal 90%."
        ),
        "long_horizon_warning": (
            "Longer-horizon forecasts showed greater "
            "historical prediction error and weaker "
            "uncertainty calibration."
        ),
        "schedule_warning": (
            "Schedules originate from a historical "
            "network snapshot, not a verified current "
            "railway timetable."
        ),
        "eta_correction_warning": (
            "Chronological corrections do not guarantee "
            "physically feasible travel times."
        ),
        "prohibited_claims": [
            "Guaranteed arrival time",
            "Verified live train location",
            "Guaranteed 90% confidence",
            "90% confidence interval from P50 to P90",
            "Official railway arrival prediction",
        ],
        "coverage_scope": (
            "Aggregate historical prediction-pair "
            "coverage before runtime ETA correction"
        ),
        "display_policy_implemented_in_ui": False,
        "display_policy_implemented_in_chatbot": False,
        "live_verified": False,
        "production_deployed": False,
    }


def build_recommendations():

    return [
        {
            "priority": 1,
            "improvement": (
                "Independent chronological calibration"
            ),
            "method": (
                "Estimate residual-based quantile "
                "corrections using a dedicated future "
                "calibration period."
            ),
            "evaluation": (
                "Evaluate the corrected model on a "
                "fresh untouched test period."
            ),
        },
        {
            "priority": 2,
            "improvement": (
                "Horizon-aware forecasting"
            ),
            "method": (
                "Compare historical baselines and ML "
                "models across prediction horizons "
                "using future validation data."
            ),
            "evaluation": (
                "Compare MAE, pinball loss and coverage "
                "on a fresh chronological test set."
            ),
        },
        {
            "priority": 3,
            "improvement": (
                "Additional predictive features"
            ),
            "method": (
                "Evaluate weather, dwell time, recent "
                "delay trends and segment congestion "
                "where reliable data is available."
            ),
            "evaluation": (
                "Perform chronological feature "
                "ablation experiments."
            ),
        },
        {
            "priority": 4,
            "improvement": (
                "Journey-aware uncertainty evaluation"
            ),
            "method": (
                "Account for correlated predictions "
                "within journeys using grouped or "
                "time-block evaluation."
            ),
            "evaluation": (
                "Report uncertainty around aggregate "
                "performance and coverage estimates."
            ),
        },
        {
            "priority": 5,
            "improvement": (
                "Post-processing evaluation"
            ),
            "method": (
                "Evaluate the complete runtime ETA "
                "correction pipeline and introduce "
                "verified minimum travel constraints."
            ),
            "evaluation": (
                "Measure accuracy, coverage and "
                "physical consistency together."
            ),
        },
        {
            "priority": 6,
            "improvement": (
                "Live-data validation"
            ),
            "method": (
                "Collect authorized live observations "
                "with event and ingestion timestamps."
            ),
            "evaluation": (
                "Perform prospective forecasting "
                "and compare against observed arrivals."
            ),
        },
    ]


def write_research_document(
    summary,
    horizons,
    trains,
    display_policy,
):

    lines = [
        "# Model Uncertainty Assessment",
        "",
        "Model version: real_pilot_v1",
        "",
        "## Evaluation scope",
        "",
        (
            "This assessment uses previously recorded "
            "chronological offline evaluation results."
        ),
        (
            "No models were retrained, recalibrated "
            "or selected using the consumed test set."
        ),
        "",
        "## Overall results",
        "",
        (
            f"- Validation MAE: "
            f"{summary['validation_mae']:.4f} minutes"
        ),
        (
            f"- Test MAE: "
            f"{summary['test_mae']:.4f} minutes"
        ),
        (
            f"- Test P50 coverage: "
            f"{summary['test_p50_coverage_pct']:.4f}%"
        ),
        (
            f"- Test P90 coverage: "
            f"{summary['test_p90_coverage_pct']:.4f}%"
        ),
        (
            f"- P90 coverage shortfall: "
            f"{summary['test_p90_shortfall_pp']:.4f} "
            "percentage points"
        ),
        "",
        "## Horizon-wise performance",
        "",
        "| Horizon | Pairs | MAE | P90 coverage |",
        "|---|---:|---:|---:|",
    ]

    for row in horizons.itertuples(index=False):

        lines.append(
            f"| {row.horizon} "
            f"| {row.prediction_pairs} "
            f"| {row.mae:.2f} "
            f"| {row.p90_coverage_pct:.2f}% |"
        )

    lines.extend([
        "",
        "## Train-level descriptive review",
        "",
        "| Train | Journeys | MAE | P90 coverage |",
        "|---|---:|---:|---:|",
    ])

    weakest = trains.sort_values(
        "p90_coverage_pct"
    ).head(5)

    for row in weakest.itertuples(index=False):

        lines.append(
            f"| {row.train_no} "
            f"| {row.journeys} "
            f"| {row.mae:.2f} "
            f"| {row.p90_coverage_pct:.2f}% |"
        )

    lines.extend([
        "",
        "## Interpretation",
        "",
        (
            "The model outperformed the evaluated "
            "baselines on overall test MAE."
        ),
        (
            "However, P90 coverage was below its "
            "nominal target and varied by horizon "
            "and train."
        ),
        (
            "The hourly historical baseline performed "
            "better for next-station predictions."
        ),
        (
            "These findings are descriptive and must "
            "not be used to tune the existing test set."
        ),
        "",
        "## Runtime ETA correction",
        "",
        (
            f"- Runtime forecasts assessed: "
            f"{summary['eta_total_predictions']}"
        ),
        (
            f"- Adjusted forecasts: "
            f"{summary['eta_adjusted_rows']}"
        ),
        (
            f"- Remaining chronological violations: "
            f"{summary['eta_remaining_violations']}"
        ),
        (
            "- Post-correction accuracy and coverage "
            "have not been separately evaluated."
        ),
        (
            "- Minimum physical travel times are "
            "not enforced by the current policy."
        ),
        "",
        "## User-facing uncertainty",
        "",
        display_policy["frontend_warning"],
        "",
        display_policy["chatbot_warning"],
        "",
        "## Research limitations",
        "",
    ])

    for limitation in summary["limitations"]:

        lines.append(f"- {limitation}")

    lines.extend([
        "",
        "## Future improvement methodology",
        "",
    ])

    for item in build_recommendations():

        lines.extend([
            (
                f"### {item['priority']}. "
                f"{item['improvement']}"
            ),
            "",
            item["method"],
            "",
            item["evaluation"],
            "",
        ])

    path = OUTPUT_DIR / "uncertainty_assessment.md"

    path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def main():

    heading("MODEL UNCERTAINTY ASSESSMENT")

    tests = {}

    protected_paths = [
        VALIDATION_METRICS,
        TEST_METRICS,
        VALIDATION_CALIBRATION,
        TEST_CALIBRATION,
        HORIZON_METRICS,
        TRAIN_METRICS,
        COMPARISON_FILE,
        FINAL_SUMMARY,
        ETA_SUMMARY,
        TEMPORAL_SUMMARY,
        MODEL_METADATA,
        MODEL_DIR / "quantile_p50.joblib",
        MODEL_DIR / "quantile_p90.joblib",
        MODEL_DIR / "frozen_profiles.json",
    ]

    original_hashes = {
        path: checksum(path)
        for path in protected_paths
    }

    # STEP 1: Load evaluation reports.

    heading("STEP 1: LOAD EVALUATION REPORTS")

    validation_frame = load_metrics(
        VALIDATION_METRICS,
        single_row=True,
    )

    test_frame = load_metrics(
        TEST_METRICS,
        single_row=True,
    )

    horizon_frame = load_metrics(
        HORIZON_METRICS
    )

    train_frame = load_metrics(
        TRAIN_METRICS
    )

    validation = validation_frame.iloc[0]
    test = test_frame.iloc[0]

    final = read_json(FINAL_SUMMARY)
    eta = read_json(ETA_SUMMARY)
    temporal = read_json(TEMPORAL_SUMMARY)
    metadata = read_json(MODEL_METADATA)

    comparison = pd.read_csv(COMPARISON_FILE)

    tests["reports_loaded"] = True

    # STEP 2: Verify evaluation scope.

    heading("STEP 2: VERIFY EVALUATION SCOPE")

    for report in [
        final,
        eta,
        temporal,
        metadata,
    ]:

        require(
            report["model_version"]
            == EXPECTED_MODEL,
            "Model version mismatch",
        )

    for report in [final, eta, temporal]:

        require(
            report["status"] == "passed",
            "Previous verification did not pass",
        )

    require(
        final["test_evaluated"],
        "Final test has not been evaluated",
    )

    require(
        not final["models_retrained"],
        "Unexpected final-test retraining",
    )

    require(
        int(validation["prediction_pairs"])
        == 35777,
        "Unexpected validation size",
    )

    require(
        int(test["prediction_pairs"]) == 34124,
        "Unexpected test size",
    )

    require(
        final["test_pairs"]
        == int(test["prediction_pairs"]),
        "Final test pair count mismatch",
    )

    require(
        final["test_journeys"]
        == int(test["journeys"]),
        "Final test journey count mismatch",
    )

    require(
        final["test_trains"] == len(train_frame),
        "Final test train count mismatch",
    )

    require(
        temporal["tests_passed"] == 11,
        "Temporal integrity checks incomplete",
    )

    for metric in REQUIRED_METRICS:

        require(
            np.isclose(
                final["ml_metrics"][metric],
                test[metric],
            ),
            f"Final summary mismatch: {metric}",
        )

    tests["evaluation_scope"] = True

    print("[PASS] Evaluation scope and model version")

    # STEP 3: Verify calibration reports.

    heading("STEP 3: VERIFY CALIBRATION REPORTS")

    verify_calibration(
        VALIDATION_CALIBRATION,
        validation,
    )

    verify_calibration(
        TEST_CALIBRATION,
        test,
    )

    tests["calibration_consistency"] = True

    # STEP 4: Verify group aggregation.

    heading("STEP 4: VERIFY GROUP AGGREGATION")

    require(
        len(horizon_frame) == 4
        and set(horizon_frame["horizon"])
        == set(EXPECTED_HORIZONS),
        "Unexpected horizon groups",
    )

    require(
        not train_frame["train_no"].duplicated().any(),
        "Duplicate train groups",
    )

    verify_group_aggregation(
        horizon_frame,
        test,
        "horizons",
    )

    verify_group_aggregation(
        train_frame,
        test,
        "trains",
    )

    tests["group_aggregation"] = True

    # STEP 5: Verify validation-test comparison.

    heading("STEP 5: VERIFY PERFORMANCE COMPARISON")

    model_row = comparison[
        comparison["model"]
        == "hist_gradient_boosting_p50_p90"
    ]

    require(
        len(model_row) == 1,
        "Missing model comparison row",
    )

    model_row = model_row.iloc[0]

    mae_change = (
        float(test["mae"])
        - float(validation["mae"])
    )

    mae_change_pct = (
        mae_change / float(validation["mae"])
    ) * 100.0

    require(
        np.isclose(
            model_row["mae_change_pct"],
            mae_change_pct,
        ),
        "Validation-test MAE change mismatch",
    )

    require(
        np.isclose(
            model_row["mae_validation"],
            validation["mae"],
        ),
        "Validation comparison mismatch",
    )

    require(
        np.isclose(
            model_row["mae_test"],
            test["mae"],
        ),
        "Test comparison mismatch",
    )

    tests["performance_comparison"] = True

    print("[PASS] Validation-test comparison")

    # STEP 6: Build uncertainty assessments.

    heading("STEP 6: BUILD UNCERTAINTY ASSESSMENTS")

    overall = build_overall_assessment(
        validation,
        test,
    )

    horizons = build_group_assessment(
        horizon_frame,
        "horizon",
    )

    trains = build_group_assessment(
        train_frame,
        "train_no",
    )

    trains = trains.sort_values(
        "p90_coverage_pct"
    ).reset_index(drop=True)

    tests["uncertainty_assessments"] = True

    print(
        overall[
            [
                "split",
                "mae_minutes",
                "p50_observed_coverage_pct",
                "p90_observed_coverage_pct",
                "p90_coverage_error_pp",
            ]
        ].to_string(index=False)
    )

    print("\nHorizon assessment:")

    print(
        horizons[
            [
                "horizon",
                "mae",
                "p90_coverage_pct",
                "hourly_baseline_better",
            ]
        ].to_string(index=False)
    )

    print("\nLowest train-level P90 coverage:")

    print(
        trains[
            [
                "train_no",
                "journeys",
                "mae",
                "p90_coverage_pct",
            ]
        ].head(5).to_string(index=False)
    )

    # STEP 7: Verify ETA correction scope.

    heading("STEP 7: VERIFY ETA CORRECTION SCOPE")

    require(
        eta["after"]["passed"],
        "ETA consistency checks failed",
    )

    require(
        eta["after"]["affected_rows"] == 0,
        "Remaining ETA violations",
    )

    require(
        eta["adjusted_rows"]
        + eta["unchanged_rows"]
        == eta["total_predictions"],
        "ETA correction count mismatch",
    )

    require(
        eta["raw_predictions_preserved"],
        "Raw ETA predictions were not preserved",
    )

    require(
        eta["metadata_idempotence_passed"],
        "ETA metadata idempotence failed",
    )

    require(
        not eta["fresh_accuracy_evaluation"],
        "Unexpected ETA evaluation scope",
    )

    tests["eta_correction_scope"] = True

    print("[PASS] ETA correction scope verified")

    # STEP 8: Build display policy.

    heading("STEP 8: BUILD DISPLAY POLICY")

    display_policy = build_display_policy(test)

    require(
        not display_policy["p90"]["guaranteed"],
        "Unsafe P90 guarantee",
    )

    require(
        not display_policy["live_verified"],
        "Unexpected live verification claim",
    )

    tests["display_policy"] = True

    print("[PASS] User-facing uncertainty policy")

    # STEP 9: Verify protected artifacts.

    heading("STEP 9: VERIFY PROTECTED ARTIFACTS")

    for filename, expected in (
        metadata["artifact_checksums"].items()
    ):

        require(
            checksum(MODEL_DIR / filename)
            == expected,
            f"Model checksum mismatch: {filename}",
        )

    for path, expected in original_hashes.items():

        require(
            checksum(path) == expected,
            f"Protected file changed: {path.name}",
        )

        print(f"[PASS] Unchanged: {path.name}")

    tests["protected_artifacts"] = True

    # STEP 10: Generate reports.

    heading("STEP 10: GENERATE UNCERTAINTY REPORTS")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    overall.to_csv(
        OUTPUT_DIR / "overall_calibration.csv",
        index=False,
    )

    horizons.to_csv(
        OUTPUT_DIR / "horizon_uncertainty.csv",
        index=False,
    )

    trains.to_csv(
        OUTPUT_DIR / "train_uncertainty.csv",
        index=False,
    )

    trains[trains["review_required"]].to_csv(
        OUTPUT_DIR / "train_review_candidates.csv",
        index=False,
    )

    write_json(
        OUTPUT_DIR / "forecast_display_policy.json",
        display_policy,
    )

    write_json(
        OUTPUT_DIR / "future_calibration_plan.json",
        build_recommendations(),
    )

    worst_coverage = trains.iloc[0]

    worst_mae = trains.loc[
        trains["mae"].idxmax()
    ]

    limitations = [
        (
            "Historical test coverage is aggregate "
            "prediction-pair coverage, not a guarantee "
            "for individual forecasts."
        ),
        (
            "Prediction pairs within journeys "
            "are correlated."
        ),
        (
            "Only 27 of 30 pilot trains were "
            "represented in the test period."
        ),
        (
            "Pilot train and route selection used "
            "the full historical period."
        ),
        (
            "Train-level sample sizes are limited."
        ),
        (
            "Historical timetable and event "
            "availability are assumed."
        ),
        (
            "Route distances are approximate."
        ),
        (
            "Post-correction ETA accuracy and "
            "calibration remain unevaluated."
        ),
        (
            "Minimum physical travel times are "
            "not enforced."
        ),
        (
            "No authorized live-data evaluation "
            "has been completed."
        ),
        (
            "Review thresholds are descriptive, "
            "not validated decision rules."
        ),
        (
            "The consumed test set must not be "
            "used for further model tuning."
        ),
    ]

    summary = {
        "status": "passed",
        "model_version": EXPECTED_MODEL,
        "tests_passed": len(tests),
        "tests": tests,
        "validation_pairs": int(
            validation["prediction_pairs"]
        ),
        "test_pairs": int(
            test["prediction_pairs"]
        ),
        "test_journeys": int(test["journeys"]),
        "test_trains": len(trains),
        "validation_mae": float(validation["mae"]),
        "test_mae": float(test["mae"]),
        "test_rmse": float(test["rmse"]),
        "mae_change_pct": mae_change_pct,
        "test_mean_signed_error": float(
            test["mean_signed_error"]
        ),
        "validation_p90_coverage_pct": float(
            validation["p90_coverage_pct"]
        ),
        "test_p50_coverage_pct": float(
            test["p50_coverage_pct"]
        ),
        "test_p90_coverage_pct": float(
            test["p90_coverage_pct"]
        ),
        "test_p90_shortfall_pp": (
            P90_TARGET
            - float(test["p90_coverage_pct"])
        ),
        "test_p90_exceedance_pct": (
            100.0
            - float(test["p90_coverage_pct"])
        ),
        "test_p90_undercoverage": bool(
            test["p90_coverage_pct"] < P90_TARGET
        ),
        "test_p90_guaranteed": False,
        "test_improvement_over_persistence_pct": float(
            test["improvement_over_persistence_pct"]
        ),
        "test_improvement_over_hourly_pct": float(
            test["improvement_over_hourly_pct"]
        ),
        "horizons_below_nominal_p90": int(
            horizons["p90_undercoverage"].sum()
        ),
        "trains_below_nominal_p90": int(
            trains["p90_undercoverage"].sum()
        ),
        "train_review_candidates": int(
            trains["review_required"].sum()
        ),
        "lowest_coverage_train": str(
            worst_coverage["train_no"]
        ),
        "lowest_train_p90_coverage_pct": float(
            worst_coverage["p90_coverage_pct"]
        ),
        "highest_mae_train": str(
            worst_mae["train_no"]
        ),
        "highest_train_mae": float(
            worst_mae["mae"]
        ),
        "eta_total_predictions": (
            eta["total_predictions"]
        ),
        "eta_adjusted_rows": eta["adjusted_rows"],
        "eta_adjusted_percentage": (
            eta["adjusted_percentage"]
        ),
        "eta_remaining_violations": (
            eta["after"]["affected_rows"]
        ),
        "eta_post_correction_accuracy_evaluated": False,
        "minimum_travel_time_enforced": (
            eta["minimum_travel_time_enforced"]
        ),
        "protected_files_unchanged": True,
        "protected_file_count": len(protected_paths),
        "models_retrained": False,
        "models_recalibrated": False,
        "fresh_accuracy_evaluation": False,
        "test_set_reused_for_tuning": False,
        "display_policy_implemented": False,
        "live_verified": False,
        "production_deployed": False,
        "limitations": limitations,
    }

    write_research_document(
        summary,
        horizons,
        trains,
        display_policy,
    )

    write_json(
        OUTPUT_DIR / "uncertainty_summary.json",
        summary,
    )

    heading("FINAL MODEL UNCERTAINTY SUMMARY")

    print(json.dumps(summary, indent=4))

    print(
        "\nPHASE 1H.8B.5 "
        "MODEL UNCERTAINTY ASSESSMENT PASSED"
    )


if __name__ == "__main__":
    main()
