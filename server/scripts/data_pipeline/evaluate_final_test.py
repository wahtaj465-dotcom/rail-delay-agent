
from __future__ import annotations

import json
from pathlib import Path

import evaluate_baselines as baseline
import joblib
import numpy as np
import pandas as pd
import sklearn
import train_quantile_models as quantile

# ============================================================
# 1. PROJECT PATHS
# ============================================================

SERVER_ROOT = Path(__file__).resolve().parents[2]

SPLITS = SERVER_ROOT / "datasets" / "processed" / "ml_splits"
REPORTS = SERVER_ROOT / "datasets" / "reports"
MODELS = SERVER_ROOT / "datasets" / "models" / "real_pilot_v1"

TRAIN_FILE = SPLITS / "train_pairs.parquet"
VALIDATION_FILE = SPLITS / "validation_pairs.parquet"
TEST_FILE = SPLITS / "test_pairs.parquet"

P50_FILE = MODELS / "quantile_p50.joblib"
P90_FILE = MODELS / "quantile_p90.joblib"
METADATA_FILE = MODELS / "model_metadata.json"

OUTPUT = REPORTS / "final_test"

EXPECTED_TEST_ROWS = 34124
EXPECTED_TEST_JOURNEYS = 377
EXPECTED_TEST_TRAINS = 27

TEST_START = pd.Timestamp("2026-12-13")
TEST_END = pd.Timestamp("2026-12-26")

FEATURES = list(quantile.FEATURES)
KEYS = ["train_no", "run_date", "seq_k", "seq_j"]
TARGET = "arr_delay"

MODEL_NAME = "hist_gradient_boosting_p50_p90"

heading = quantile.heading
require = quantile.require
checksum = quantile.checksum


# ============================================================
# 2. VERIFY SAVED MODEL INTEGRITY
# ============================================================

def load_models():

    heading("STEP 1: VERIFY SAVED MODEL ARTIFACTS")

    metadata = json.loads(
        METADATA_FILE.read_text(encoding="utf-8")
    )

    require(
        metadata["features"] == FEATURES,
        "Model feature order mismatch",
    )

    require(
        metadata["sklearn_version"] == sklearn.__version__,
        "Scikit-learn version mismatch",
    )

    require(
        metadata["training_rows"] == 129773,
        "Unexpected model training size",
    )

    require(
        metadata["model_version"] == "real_pilot_v1",
        "Unexpected model version",
    )

    for path in [P50_FILE, P90_FILE]:

        expected = metadata["artifact_checksums"][path.name]

        require(
            checksum(path) == expected,
            f"Model checksum mismatch: {path.name}",
        )

        print(f"[PASS] Checksum verified: {path.name}")

    for name, expected in metadata["source_checksums"].items():

        path = Path(name)

        require(
            path.is_file(),
            f"Missing original training input: {path}",
        )

        require(
            checksum(path) == expected,
            f"Training input changed: {path}",
        )

    # Load only locally generated and verified model files.
    p50 = joblib.load(P50_FILE)
    p90 = joblib.load(P90_FILE)

    for model in [p50, p90]:

        require(
            list(model.feature_names_in_) == FEATURES,
            "Saved model feature order mismatch",
        )

    require(
        p50.quantile == 0.50 and p90.quantile == 0.90,
        "Incorrect model quantiles",
    )

    print("[PASS] Original training inputs unchanged")
    print("[PASS] Both frozen models loaded successfully")
    print("[PASS] No model retraining performed")

    return p50, p90, metadata


# ============================================================
# 3. LOAD AND VALIDATE FINAL TEST DATA
# ============================================================

def load_data():

    heading("STEP 2: VALIDATE FINAL TEST DATASET")

    train = pd.read_parquet(TRAIN_FILE)
    validation = pd.read_parquet(VALIDATION_FILE)
    test = pd.read_parquet(TEST_FILE)

    required_columns = KEYS + FEATURES + [
        TARGET,
        "origin_station",
        "target_station",
        "prediction_time",
        "profile_cutoff",
        "target_actual_arrival",
    ]

    require(
        set(required_columns).issubset(test.columns),
        "Missing required test columns",
    )

    require(
        not test[required_columns].isna().any().any(),
        "Missing required test values",
    )

    require(
        len(test) == EXPECTED_TEST_ROWS,
        "Unexpected test row count",
    )

    require(
        test["train_no"].nunique() == EXPECTED_TEST_TRAINS,
        "Unexpected test train count",
    )

    require(
        not test.duplicated(KEYS).any(),
        "Duplicate test prediction pairs",
    )

    require(
        np.isfinite(
            test[[*FEATURES, TARGET]].to_numpy(dtype=float)
        ).all(),
        "Non-finite test features or targets",
    )

    require(
        test["run_date"].min() == TEST_START,
        "Incorrect test start date",
    )

    require(
        test["run_date"].max() == TEST_END,
        "Incorrect test end date",
    )

    require(
        train["run_date"].max()
        < validation["run_date"].min(),
        "Training-validation chronology violation",
    )

    require(
        validation["run_date"].max()
        < test["run_date"].min(),
        "Validation-test chronology violation",
    )

    require(
        (
            test["profile_cutoff"]
            <= test["prediction_time"]
        ).all(),
        "Historical profile cutoff violation",
    )

    require(
        (
            test["target_actual_arrival"]
            >= test["prediction_time"]
        ).all(),
        "Target arrival occurs before prediction time",
    )

    def journey_keys(frame):

        return set(
            frame[["train_no", "run_date"]]
            .drop_duplicates()
            .itertuples(index=False, name=None)
        )

    train_keys = journey_keys(train)
    validation_keys = journey_keys(validation)
    test_keys = journey_keys(test)

    require(
        len(test_keys) == EXPECTED_TEST_JOURNEYS,
        "Unexpected test journey count",
    )

    require(
        not train_keys.intersection(test_keys),
        "Training-test journey overlap",
    )

    require(
        not validation_keys.intersection(test_keys),
        "Validation-test journey overlap",
    )

    print(f"Training pairs: {len(train):,}")
    print(f"Validation pairs: {len(validation):,}")
    print(f"Test pairs: {len(test):,}")
    print(f"Test journeys: {len(test_keys):,}")
    print(f"Test trains: {test['train_no'].nunique()}")

    print(
        f"Test period: "
        f"{test['run_date'].min().date()} to "
        f"{test['run_date'].max().date()}"
    )

    print("[PASS] Chronological separation")
    print("[PASS] No overlapping journeys")
    print("[PASS] Test features validated")

    missing_trains = sorted(
        set(train["train_no"]) - set(test["train_no"])
    )

    print("Training trains absent from test:", missing_trains)

    return train, validation, test


# ============================================================
# 4. GENERATE ALL TEST PREDICTIONS
# ============================================================

def generate_test_predictions(train, test, p50, p90):

    heading("STEP 3: GENERATE FINAL TEST PREDICTIONS")

    # Keep historical median baselines fitted on the
    # original training period for a frozen comparison.
    profiles = baseline.fit_historical_baselines(train)

    predictions = baseline.generate_predictions(
        test,
        profiles,
    )

    ml_predictions = quantile.generate_predictions(
        test,
        p50,
        p90,
    )

    pd.testing.assert_frame_equal(
        predictions[KEYS].reset_index(drop=True),
        ml_predictions[KEYS].reset_index(drop=True),
    )

    ml_columns = [
        "pred_p50",
        "pred_p90_raw",
        "pred_p90",
        "quantile_crossing",
        "absolute_error_p50",
        "signed_error_p50",
        "p50_p90_width",
    ]

    for column in ml_columns:

        predictions[column] = ml_predictions[column].to_numpy()

    predictions[MODEL_NAME] = predictions["pred_p50"]

    require(
        len(predictions) == EXPECTED_TEST_ROWS,
        "Test prediction count mismatch",
    )

    print("[PASS] All seven baselines generated")
    print("[PASS] Frozen P50 and P90 predictions generated")
    print("[PASS] Identical evaluation samples for all models")

    return predictions


# ============================================================
# 5. COMPARE ALL EIGHT MODELS
# ============================================================

def evaluate_models(predictions):

    heading("STEP 4: FINAL TEST MODEL LEADERBOARD")

    model_names = [*baseline.BASELINES, MODEL_NAME]

    rows = []

    for name in model_names:

        metrics = baseline.calculate_metrics(
            predictions,
            name,
        )

        metrics["split"] = "test"

        rows.append(metrics)

    leaderboard = (
        pd.DataFrame(rows)
        .sort_values("mae")
        .reset_index(drop=True)
    )

    leaderboard.insert(
        0,
        "rank",
        np.arange(1, len(leaderboard) + 1),
    )

    display_columns = [
        "rank",
        "model",
        "mae",
        "rmse",
        "median_absolute_error",
        "within_10_min_pct",
        "journey_macro_mae",
        "improvement_over_persistence_pct",
    ]

    print(
        leaderboard[display_columns]
        .round(4)
        .to_string(index=False)
    )

    return leaderboard


# ============================================================
# 6. QUANTILE CALIBRATION
# ============================================================

def evaluate_quantiles(predictions):

    heading("STEP 5: FINAL QUANTILE PERFORMANCE")

    metrics = quantile.calculate_metrics(predictions)

    metrics["model"] = MODEL_NAME
    metrics["split"] = "test"

    calibration = quantile.build_calibration_report(
        metrics
    )

    calibration["split"] = "test"

    for key, value in metrics.items():

        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    return metrics, calibration


# ============================================================
# 7. HORIZON AND TRAIN-SPECIFIC COMPARISON
# ============================================================

def evaluate_groups(predictions):

    heading("STEP 6: GROUP-SPECIFIC TEST PERFORMANCE")

    model_names = [*baseline.BASELINES, MODEL_NAME]

    horizons = [
        ("1 stop", 1, 1),
        ("2-3 stops", 2, 3),
        ("4-6 stops", 4, 6),
        ("7+ stops", 7, np.inf),
    ]

    horizon_rows = []

    for label, lower, upper in horizons:

        group = predictions[
            predictions["stops_ahead"].between(
                lower, upper
            )
        ]

        if group.empty:
            continue

        for name in model_names:

            metrics = baseline.calculate_metrics(
                group, name
            )

            metrics["horizon"] = label
            metrics["split"] = "test"

            horizon_rows.append(metrics)

    horizon_metrics = pd.DataFrame(horizon_rows)

    print("\nMAE BY FORECAST HORIZON")

    print(
        horizon_metrics.pivot(
            index="model",
            columns="horizon",
            values="mae",
        )
        .round(4)
        .to_string()
    )

    train_rows = []

    for train_no, group in predictions.groupby("train_no"):

        for name in model_names:

            metrics = baseline.calculate_metrics(
                group, name
            )

            metrics["train_no"] = train_no
            metrics["split"] = "test"

            train_rows.append(metrics)

    train_metrics = pd.DataFrame(train_rows)

    ml_horizons, ml_trains = quantile.evaluate_groups(
        predictions
    )

    ml_horizons["split"] = "test"
    ml_trains["split"] = "test"

    print(
        f"Train-model combinations: {len(train_metrics)}"
    )

    return (
        horizon_metrics,
        train_metrics,
        ml_horizons,
        ml_trains,
    )


# ============================================================
# 8. VALIDATION VS TEST COMPARISON
# ============================================================

def compare_validation_test(test_leaderboard):

    heading("STEP 7: VALIDATION VS TEST GENERALIZATION")

    validation = pd.read_csv(
        REPORTS / "model_baseline_comparison.csv"
    )

    columns = [
        "model",
        "mae",
        "rmse",
        "within_10_min_pct",
        "journey_macro_mae",
    ]

    comparison = validation[columns].merge(
        test_leaderboard[columns],
        on="model",
        suffixes=("_validation", "_test"),
        validate="one_to_one",
    )

    comparison["mae_change_min"] = (
        comparison["mae_test"]
        - comparison["mae_validation"]
    )

    comparison["mae_change_pct"] = (
        100
        * comparison["mae_change_min"]
        / comparison["mae_validation"]
    )

    print(
        comparison[
            [
                "model",
                "mae_validation",
                "mae_test",
                "mae_change_min",
                "mae_change_pct",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    return comparison


# ============================================================
# 9. DAILY MODEL PERFORMANCE
# ============================================================

def evaluate_daily(predictions):

    heading("STEP 8: DAILY TEST PERFORMANCE")

    rows = []

    for date, group in predictions.groupby("run_date"):

        metrics = quantile.calculate_metrics(group)

        metrics["run_date"] = date
        metrics["split"] = "test"

        rows.append(metrics)

    daily = pd.DataFrame(rows)

    print(
        daily[
            [
                "run_date",
                "prediction_pairs",
                "mae",
                "persistence_mae",
                "hourly_profile_mae",
                "p90_coverage_pct",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )

    return daily


# ============================================================
# 10. SAVE RESEARCH REPORTS
# ============================================================

def save_reports(
    predictions,
    leaderboard,
    metrics,
    calibration,
    horizon_metrics,
    train_metrics,
    ml_horizons,
    ml_trains,
    comparison,
    daily,
    source_hashes,
):

    heading("STEP 9: SAVE FINAL TEST REPORTS")

    OUTPUT.mkdir(parents=True, exist_ok=True)

    reports = {
        "final_model_leaderboard.csv": leaderboard,
        "final_quantile_metrics.csv": pd.DataFrame([metrics]),
        "final_quantile_calibration.csv": calibration,
        "final_horizon_metrics.csv": horizon_metrics,
        "final_train_metrics.csv": train_metrics,
        "final_ml_horizon_metrics.csv": ml_horizons,
        "final_ml_train_metrics.csv": ml_trains,
        "validation_vs_test.csv": comparison,
        "final_daily_metrics.csv": daily,
    }

    for filename, frame in reports.items():

        frame.to_csv(
            OUTPUT / filename,
            index=False,
        )

        print(f"[CREATED] {filename}")

    predictions.to_parquet(
        OUTPUT / "final_test_predictions.parquet",
        index=False,
        compression="snappy",
    )

    print("[CREATED] final_test_predictions.parquet")

    best_baseline = leaderboard[
        leaderboard["model"] != MODEL_NAME
    ].iloc[0]

    ml_result = leaderboard[
        leaderboard["model"] == MODEL_NAME
    ].iloc[0]

    validation_ml = comparison[
        comparison["model"] == MODEL_NAME
    ].iloc[0]

    summary = {
        "status": "passed",
        "model_version": "real_pilot_v1",
        "evaluation_split": "test",
        "test_evaluated": True,
        "production_deployed": False,
        "models_retrained": False,
        "test_start": str(TEST_START.date()),
        "test_end": str(TEST_END.date()),
        "test_pairs": len(predictions),
        "test_journeys": EXPECTED_TEST_JOURNEYS,
        "test_trains": EXPECTED_TEST_TRAINS,
        "models_compared": len(leaderboard),
        "validation_selected_model": MODEL_NAME,
        "best_observed_test_model": str(
            leaderboard.iloc[0]["model"]
        ),
        "best_observed_test_baseline": str(
            best_baseline["model"]
        ),
        "best_test_baseline_mae": float(
            best_baseline["mae"]
        ),
        "ml_test_rank": int(ml_result["rank"]),
        "ml_test_mae": float(ml_result["mae"]),
        "ml_validation_mae": float(
            validation_ml["mae_validation"]
        ),
        "ml_mae_change_pct": float(
            validation_ml["mae_change_pct"]
        ),
        "ml_metrics": metrics,
        "source_checksums": source_hashes,
        "limitations": [
            "Pilot train and route selection used the full period.",
            "Only 27 of 30 pilot trains occur in the test set.",
            "Historical distances are approximate.",
            "Prediction pairs within journeys are correlated.",
            "Reported event availability is assumed.",
            "Historical profile updates follow the prepared split policy.",
            "Test results must not be used for further model tuning.",
            "The model has not been validated on live API data.",
        ],
    }

    (OUTPUT / "final_test_summary.json").write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8",
    )

    print("[CREATED] final_test_summary.json")


# ============================================================
# 11. MAIN PIPELINE
# ============================================================

def main():

    heading("REAL RAILWAY FINAL HELD-OUT TEST EVALUATION")

    inputs = [
        TRAIN_FILE,
        VALIDATION_FILE,
        TEST_FILE,
        P50_FILE,
        P90_FILE,
        METADATA_FILE,
        REPORTS / "model_baseline_comparison.csv",
    ]

    for path in inputs:

        require(
            path.is_file(),
            f"Missing required file: {path}",
        )

    source_hashes = {
        str(path): checksum(path)
        for path in inputs
    }

    p50, p90, _metadata = load_models()

    train, _validation, test = load_data()

    predictions = generate_test_predictions(
        train, test, p50, p90
    )

    leaderboard = evaluate_models(predictions)

    metrics, calibration = evaluate_quantiles(
        predictions
    )

    (
        horizon_metrics,
        train_metrics,
        ml_horizons,
        ml_trains,
    ) = evaluate_groups(predictions)

    comparison = compare_validation_test(
        leaderboard
    )

    daily = evaluate_daily(predictions)

    require(
        len(leaderboard) == 8,
        "Incorrect number of evaluated models",
    )

    require(
        len(train_metrics) == 27 * 8,
        "Incorrect train-model comparison count",
    )

    for path in inputs:

        require(
            checksum(path) == source_hashes[str(path)],
            f"Original input changed: {path}",
        )

    save_reports(
        predictions,
        leaderboard,
        metrics,
        calibration,
        horizon_metrics,
        train_metrics,
        ml_horizons,
        ml_trains,
        comparison,
        daily,
        source_hashes,
    )

    heading("FINAL HELD-OUT TEST SUMMARY")

    print(f"Test MAE: {metrics['mae']:.4f} min")
    print(f"Test RMSE: {metrics['rmse']:.4f} min")

    print(
        f"P90 coverage: "
        f"{metrics['p90_coverage_pct']:.4f}%"
    )

    print(
        f"Improvement over persistence: "
        f"{metrics['improvement_over_persistence_pct']:.4f}%"
    )

    print(
        f"Improvement over hourly profile: "
        f"{metrics['improvement_over_hourly_pct']:.4f}%"
    )

    print(
        "Best observed test model:",
        leaderboard.iloc[0]["model"],
    )

    print("\n[PASS] Original datasets unchanged")
    print("[PASS] Original trained models unchanged")
    print("[PASS] No model retraining performed")
    print("[PASS] All eight models evaluated")

    print(
        "\nPHASE 1H.6 FINAL HELD-OUT TEST EVALUATION PASSED"
    )


if __name__ == "__main__":
    main()
