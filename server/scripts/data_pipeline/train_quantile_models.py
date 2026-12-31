
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_pinball_loss,
    mean_squared_error,
    median_absolute_error,
)

# ============================================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================================

SERVER_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SERVER_ROOT))

from app.analysis.predict import FEATURES
from app.core.catalog import AnalysisConfig

SPLITS = SERVER_ROOT / "datasets" / "processed" / "ml_splits"
REPORTS = SERVER_ROOT / "datasets" / "reports"
MODELS = SERVER_ROOT / "datasets" / "models" / "real_pilot_v1"

TRAIN_FILE = SPLITS / "train_pairs.parquet"
VALIDATION_FILE = SPLITS / "validation_pairs.parquet"

CONFIG_FILE = (
    SERVER_ROOT / "app" / "config" / "analysis_real.json"
)

BASELINE_FILE = REPORTS / "baseline_metrics.csv"

P50_FILE = MODELS / "quantile_p50.joblib"
P90_FILE = MODELS / "quantile_p90.joblib"
METADATA_FILE = MODELS / "model_metadata.json"

METRICS_FILE = REPORTS / "quantile_validation_metrics.csv"
COMPARISON_FILE = REPORTS / "model_baseline_comparison.csv"
HORIZON_FILE = REPORTS / "quantile_horizon_metrics.csv"
TRAIN_METRICS_FILE = REPORTS / "quantile_train_metrics.csv"
CALIBRATION_FILE = REPORTS / "quantile_calibration.csv"
PREDICTIONS_FILE = REPORTS / "quantile_validation_predictions.parquet"
SUMMARY_FILE = REPORTS / "quantile_training_summary.json"

TRAIN_CUTOFF = pd.Timestamp("2026-11-29 00:00:00")

EXPECTED_TRAIN_ROWS = 129892
EXPECTED_ELIGIBLE_ROWS = 129773
EXPECTED_VALIDATION_ROWS = 35777

TARGET = "arr_delay"

KEYS = [
    "train_no",
    "run_date",
    "seq_k",
    "seq_j",
]


# ============================================================
# 2. UTILITIES
# ============================================================

def heading(title: str) -> None:
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def checksum(path: Path) -> str:
    sha = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            sha.update(block)

    return sha.hexdigest()


# ============================================================
# 3. LOAD AND VALIDATE TRAINING DATA
# ============================================================

def load_data():

    heading("STEP 1: LOAD AND VALIDATE ML DATASETS")

    train = pd.read_parquet(TRAIN_FILE)
    validation = pd.read_parquet(VALIDATION_FILE)

    require(
        len(train) == EXPECTED_TRAIN_ROWS,
        "Unexpected training dataset size",
    )

    require(
        len(validation) == EXPECTED_VALIDATION_ROWS,
        "Unexpected validation dataset size",
    )

    require(
        len(FEATURES) == 9,
        "Unexpected model feature count",
    )

    required_columns = KEYS + list(FEATURES) + [
        TARGET,
        "prediction_time",
        "target_actual_arrival",
        "profile_cutoff",
    ]

    for name, frame in [
        ("train", train),
        ("validation", validation),
    ]:

        require(
            set(required_columns).issubset(frame.columns),
            f"Missing required columns in {name}",
        )

        require(
            not frame[required_columns].isna().any().any(),
            f"Missing required values in {name}",
        )

        require(
            not frame.duplicated(KEYS).any(),
            f"Duplicate prediction pairs in {name}",
        )

        require(
            np.isfinite(
                frame[list(FEATURES)].to_numpy(dtype=float)
            ).all(),
            f"Invalid model features in {name}",
        )

        require(
            np.isfinite(
                frame[TARGET].to_numpy(dtype=float)
            ).all(),
            f"Invalid targets in {name}",
        )

        require(
            (
                frame["profile_cutoff"]
                <= frame["prediction_time"]
            ).all(),
            f"Historical profile leakage in {name}",
        )

    require(
        train["run_date"].max()
        < validation["run_date"].min(),
        "Chronological split violation",
    )

    train_journeys = set(
        train[["train_no", "run_date"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )

    validation_journeys = set(
        validation[["train_no", "run_date"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )

    require(
        not train_journeys.intersection(validation_journeys),
        "Journey overlap detected",
    )

    # Remove training targets not yet available
    # when the validation period begins.
    eligible = train[
        train["target_actual_arrival"] < TRAIN_CUTOFF
    ].copy()

    require(
        len(eligible) == EXPECTED_ELIGIBLE_ROWS,
        "Unexpected eligible training row count",
    )

    print(f"Original training pairs: {len(train):,}")
    print(f"Eligible training pairs: {len(eligible):,}")
    print(f"Excluded pairs: {len(train) - len(eligible):,}")
    print(f"Validation pairs: {len(validation):,}")

    print("\nMODEL FEATURES")

    for index, feature in enumerate(FEATURES, start=1):
        print(f"{index}. {feature}")

    print("\n[PASS] Training label availability verified")
    print("[PASS] No journey overlap")
    print("[PASS] All model features are finite")
    print("[PASS] Final test dataset not loaded")

    return eligible, validation


# ============================================================
# 4. TRAIN QUANTILE GRADIENT BOOSTING
# ============================================================

def train_model(
    X_train,
    y_train,
    quantile,
    config,
):

    heading(f"TRAINING P{int(quantile * 100)} MODEL")

    model = HistGradientBoostingRegressor(
        loss="quantile",
        quantile=quantile,
        max_iter=config.model.max_iter,
        learning_rate=config.model.learning_rate,
        max_leaf_nodes=config.model.max_leaf_nodes,
        random_state=config.model.seed,
        early_stopping=False,
    )

    start = time.perf_counter()

    model.fit(X_train, y_train)

    elapsed = time.perf_counter() - start

    print(f"Training samples: {len(X_train):,}")
    print(f"Quantile: {quantile}")
    print(f"Iterations completed: {model.n_iter_}")
    print(f"Training time: {elapsed:.2f} seconds")

    require(
        model.n_features_in_ == len(FEATURES),
        "Model feature count mismatch",
    )

    print("[PASS] Model training completed")

    return model, elapsed


# ============================================================
# 5. GENERATE VALIDATION PREDICTIONS
# ============================================================

def generate_predictions(
    validation,
    p50_model,
    p90_model,
):

    heading("STEP 3: GENERATE VALIDATION PREDICTIONS")

    X_validation = validation[list(FEATURES)]

    out = validation.copy()

    out["pred_p50"] = p50_model.predict(X_validation)
    out["pred_p90_raw"] = p90_model.predict(X_validation)

    require(
        np.isfinite(out["pred_p50"]).all(),
        "Invalid P50 predictions",
    )

    require(
        np.isfinite(out["pred_p90_raw"]).all(),
        "Invalid P90 predictions",
    )

    # Quantile crossing occurs when the independently
    # trained P90 model predicts below the P50 model.
    out["quantile_crossing"] = (
        out["pred_p90_raw"] < out["pred_p50"]
    )

    crossing_count = int(
        out["quantile_crossing"].sum()
    )

    # Preserve P50 and enforce ordered quantiles.
    out["pred_p90"] = np.maximum(
        out["pred_p90_raw"],
        out["pred_p50"],
    )

    out["absolute_error_p50"] = (
        out["pred_p50"] - out[TARGET]
    ).abs()

    out["signed_error_p50"] = (
        out["pred_p50"] - out[TARGET]
    )

    out["p50_p90_width"] = (
        out["pred_p90"] - out["pred_p50"]
    )

    out["persistence"] = out["current_delay"]

    out["hourly_profile"] = (
        out["current_delay"]
        + out["exp_added_hour"]
    )

    require(
        (out["pred_p90"] >= out["pred_p50"]).all(),
        "Quantile ordering failed",
    )

    print(f"P50 predictions: {len(out):,}")
    print(f"P90 predictions: {len(out):,}")

    print(
        f"Raw quantile crossings: {crossing_count:,}"
    )

    print(
        "Raw crossing percentage: "
        f"{100 * crossing_count / len(out):.4f}%"
    )

    print("[PASS] All predictions are finite")
    print("[PASS] Final quantile ordering verified")

    return out


# ============================================================
# 6. CALCULATE REGRESSION AND QUANTILE METRICS
# ============================================================

def calculate_metrics(frame):

    actual = frame[TARGET].to_numpy(dtype=float)
    p50 = frame["pred_p50"].to_numpy(dtype=float)
    p90 = frame["pred_p90"].to_numpy(dtype=float)
    p90_raw = frame["pred_p90_raw"].to_numpy(dtype=float)

    error = p50 - actual
    absolute_error = np.abs(error)

    mae = mean_absolute_error(actual, p50)

    persistence_mae = mean_absolute_error(
        actual,
        frame["persistence"],
    )

    hourly_mae = mean_absolute_error(
        actual,
        frame["hourly_profile"],
    )

    journey_mae = (
        frame.assign(_error=absolute_error)
        .groupby(["train_no", "run_date"])["_error"]
        .mean()
        .mean()
    )

    return {
        "prediction_pairs": len(frame),

        "journeys": len(
            frame[["train_no", "run_date"]]
            .drop_duplicates()
        ),

        "mae": float(mae),

        "rmse": float(
            np.sqrt(mean_squared_error(actual, p50))
        ),

        "median_absolute_error": float(
            median_absolute_error(actual, p50)
        ),

        "mean_signed_error": float(error.mean()),

        "p90_absolute_error": float(
            np.quantile(absolute_error, 0.90)
        ),

        "within_5_min_pct": float(
            100 * (absolute_error <= 5).mean()
        ),

        "within_10_min_pct": float(
            100 * (absolute_error <= 10).mean()
        ),

        "within_15_min_pct": float(
            100 * (absolute_error <= 15).mean()
        ),

        "journey_macro_mae": float(journey_mae),

        "p50_pinball_loss": float(
            mean_pinball_loss(actual, p50, alpha=0.50)
        ),

        "p90_pinball_loss": float(
            mean_pinball_loss(actual, p90, alpha=0.90)
        ),

        "raw_p90_pinball_loss": float(
            mean_pinball_loss(
                actual,
                p90_raw,
                alpha=0.90,
            )
        ),

        "p50_coverage_pct": float(
            100 * (actual <= p50).mean()
        ),

        "p90_coverage_pct": float(
            100 * (actual <= p90).mean()
        ),

        "raw_p90_coverage_pct": float(
            100 * (actual <= p90_raw).mean()
        ),

        "p50_p90_band_coverage_pct": float(
            100 * (
                (actual >= p50)
                & (actual <= p90)
            ).mean()
        ),

        "mean_p50_p90_width": float(
            (p90 - p50).mean()
        ),

        "raw_quantile_crossing_pct": float(
            100 * frame["quantile_crossing"].mean()
        ),

        "persistence_mae": float(persistence_mae),

        "hourly_profile_mae": float(hourly_mae),

        "improvement_over_persistence_pct": float(
            100 * (persistence_mae - mae) / persistence_mae
            if persistence_mae > 0
            else np.nan
        ),

        "improvement_over_hourly_pct": float(
            100 * (hourly_mae - mae) / hourly_mae
            if hourly_mae > 0
            else np.nan
        ),
    }


# ============================================================
# 7. OVERALL EVALUATION
# ============================================================

def evaluate_overall(predictions):

    heading("STEP 4: OVERALL VALIDATION PERFORMANCE")

    metrics = calculate_metrics(predictions)

    metrics["model"] = "hist_gradient_boosting_p50_p90"
    metrics["split"] = "validation"

    for key, value in metrics.items():

        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    return metrics


# ============================================================
# 8. HORIZON AND TRAIN-SPECIFIC EVALUATION
# ============================================================

def evaluate_groups(predictions):

    heading("STEP 5: HORIZON AND TRAIN EVALUATION")

    horizons = [
        ("1 stop", 1, 1),
        ("2-3 stops", 2, 3),
        ("4-6 stops", 4, 6),
        ("7+ stops", 7, np.inf),
    ]

    horizon_rows = []

    for label, lower, upper in horizons:

        selected = predictions[
            predictions["stops_ahead"].between(
                lower,
                upper,
            )
        ]

        if selected.empty:
            continue

        metrics = calculate_metrics(selected)
        metrics["horizon"] = label

        horizon_rows.append(metrics)

    horizon_metrics = pd.DataFrame(horizon_rows)

    columns = [
        "horizon",
        "prediction_pairs",
        "mae",
        "persistence_mae",
        "hourly_profile_mae",
        "p90_coverage_pct",
    ]

    print(
        horizon_metrics[columns]
        .round(4)
        .to_string(index=False)
    )

    train_rows = []

    for train_no, group in predictions.groupby("train_no"):

        metrics = calculate_metrics(group)
        metrics["train_no"] = train_no

        train_rows.append(metrics)

    train_metrics = pd.DataFrame(train_rows)

    print(
        f"\nTrain-specific reports: {len(train_metrics)}"
    )

    return horizon_metrics, train_metrics


# ============================================================
# 9. COMPARE AGAINST ALL SEVEN BASELINES
# ============================================================

def compare_baselines(metrics):

    heading("STEP 6: BASELINE COMPARISON")

    baselines = pd.read_csv(BASELINE_FILE)

    require(
        len(baselines) == 7,
        "Unexpected baseline count",
    )

    require(
        (baselines["split"] == "validation").all(),
        "Incorrect baseline evaluation split",
    )

    require(
        (
            baselines["prediction_pairs"]
            == EXPECTED_VALIDATION_ROWS
        ).all(),
        "Baseline prediction count mismatch",
    )

    columns = [
        "model",
        "mae",
        "rmse",
        "median_absolute_error",
        "mean_signed_error",
        "within_10_min_pct",
        "journey_macro_mae",
        "improvement_over_persistence_pct",
    ]

    ml_row = {
        column: metrics[column]
        for column in columns
    }

    comparison = pd.concat(
        [
            baselines[columns],
            pd.DataFrame([ml_row]),
        ],
        ignore_index=True,
    )

    comparison = comparison.sort_values(
        "mae"
    ).reset_index(drop=True)

    comparison.insert(
        0,
        "rank",
        np.arange(1, len(comparison) + 1),
    )

    print(
        comparison.round(4).to_string(index=False)
    )

    return comparison


# ============================================================
# 10. QUANTILE CALIBRATION REPORT
# ============================================================

def build_calibration_report(metrics):

    heading("STEP 7: QUANTILE CALIBRATION")

    calibration = pd.DataFrame([
        {
            "quantile": "P50",
            "expected_coverage_pct": 50.0,
            "observed_coverage_pct": (
                metrics["p50_coverage_pct"]
            ),
            "pinball_loss": (
                metrics["p50_pinball_loss"]
            ),
        },
        {
            "quantile": "P90_raw",
            "expected_coverage_pct": 90.0,
            "observed_coverage_pct": (
                metrics["raw_p90_coverage_pct"]
            ),
            "pinball_loss": (
                metrics["raw_p90_pinball_loss"]
            ),
        },
        {
            "quantile": "P90_ordered",
            "expected_coverage_pct": 90.0,
            "observed_coverage_pct": (
                metrics["p90_coverage_pct"]
            ),
            "pinball_loss": (
                metrics["p90_pinball_loss"]
            ),
        },
    ])

    calibration["coverage_error_pp"] = (
        calibration["observed_coverage_pct"]
        - calibration["expected_coverage_pct"]
    )

    print(
        calibration.round(4).to_string(index=False)
    )

    return calibration


# ============================================================
# 11. SAVE MODEL ARTIFACTS AND VERIFY RELOADING
# ============================================================

def save_models(
    p50_model,
    p90_model,
    validation,
    predictions,
    config,
    source_hashes,
    training_rows,
    p50_seconds,
    p90_seconds,
):

    heading("STEP 8: SAVE AND VERIFY MODEL ARTIFACTS")

    MODELS.mkdir(
        parents=True,
        exist_ok=True,
    )

    joblib.dump(
        p50_model,
        P50_FILE,
        compress=3,
    )

    joblib.dump(
        p90_model,
        P90_FILE,
        compress=3,
    )

    loaded_p50 = joblib.load(P50_FILE)
    loaded_p90 = joblib.load(P90_FILE)

    X_validation = validation[list(FEATURES)]

    np.testing.assert_allclose(
        loaded_p50.predict(X_validation),
        predictions["pred_p50"],
        rtol=0,
        atol=1e-10,
    )

    np.testing.assert_allclose(
        loaded_p90.predict(X_validation),
        predictions["pred_p90_raw"],
        rtol=0,
        atol=1e-10,
    )

    metadata = {
        "model_version": "real_pilot_v1",
        "status": "validation_candidate",
        "algorithm": "HistGradientBoostingRegressor",
        "loss": "quantile",
        "quantiles": [0.50, 0.90],
        "features": list(FEATURES),
        "target": TARGET,
        "training_rows": training_rows,
        "validation_rows": len(validation),
        "training_label_cutoff": str(TRAIN_CUTOFF),
        "test_evaluated": False,
        "production_deployed": False,
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "hyperparameters": {
            "max_iter": config.model.max_iter,
            "learning_rate": config.model.learning_rate,
            "max_leaf_nodes": config.model.max_leaf_nodes,
            "random_state": config.model.seed,
            "early_stopping": False,
        },
        "training_time_seconds": {
            "p50": p50_seconds,
            "p90": p90_seconds,
        },
        "quantile_crossing_policy": (
            "P90 = max(raw P90, P50)"
        ),
        "source_checksums": source_hashes,
        "artifact_checksums": {
            P50_FILE.name: checksum(P50_FILE),
            P90_FILE.name: checksum(P90_FILE),
        },
    }

    METADATA_FILE.write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8",
    )

    print(f"[CREATED] {P50_FILE.name}")
    print(f"[CREATED] {P90_FILE.name}")
    print(f"[CREATED] {METADATA_FILE.name}")

    print("[PASS] Saved models reload successfully")
    print("[PASS] Reloaded predictions match original predictions")


# ============================================================
# 12. SAVE VALIDATION REPORTS
# ============================================================

def save_reports(
    predictions,
    metrics,
    comparison,
    horizon_metrics,
    train_metrics,
    calibration,
    p50_seconds,
    p90_seconds,
):

    heading("STEP 9: SAVE VALIDATION REPORTS")

    REPORTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    pd.DataFrame([metrics]).to_csv(
        METRICS_FILE,
        index=False,
    )

    comparison.to_csv(
        COMPARISON_FILE,
        index=False,
    )

    horizon_metrics.to_csv(
        HORIZON_FILE,
        index=False,
    )

    train_metrics.to_csv(
        TRAIN_METRICS_FILE,
        index=False,
    )

    calibration.to_csv(
        CALIBRATION_FILE,
        index=False,
    )

    predictions.to_parquet(
        PREDICTIONS_FILE,
        index=False,
        compression="snappy",
    )

    summary = {
        "status": "passed",
        "model_version": "real_pilot_v1",
        "evaluation_split": "validation",
        "test_evaluated": False,
        "production_deployed": False,
        "training_rows": EXPECTED_ELIGIBLE_ROWS,
        "validation_rows": len(predictions),
        "training_time_seconds": {
            "p50": p50_seconds,
            "p90": p90_seconds,
        },
        "best_validation_model": str(
            comparison.iloc[0]["model"]
        ),
        "ml_metrics": metrics,
        "limitations": [
            "Validation results are not final test results.",
            "Pilot train and route selection used the full period.",
            "Historical distances are approximate.",
            "Prediction pairs within journeys are correlated.",
            "Reported event availability is assumed.",
            "Quantile crossing correction is not calibration.",
            "Only October and November occur in training.",
            "Model artifacts are not integrated into the API yet.",
        ],
    }

    SUMMARY_FILE.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8",
    )

    for path in [
        METRICS_FILE,
        COMPARISON_FILE,
        HORIZON_FILE,
        TRAIN_METRICS_FILE,
        CALIBRATION_FILE,
        PREDICTIONS_FILE,
        SUMMARY_FILE,
    ]:

        print(f"[CREATED] {path.name}")


# ============================================================
# 13. MAIN TRAINING PIPELINE
# ============================================================

def main():

    heading("REAL RAILWAY QUANTILE MODEL TRAINING")

    inputs = [
        TRAIN_FILE,
        VALIDATION_FILE,
        CONFIG_FILE,
        BASELINE_FILE,
    ]

    for path in inputs:

        require(
            path.is_file(),
            f"Missing input: {path}",
        )

    source_hashes = {
        str(path): checksum(path)
        for path in inputs
    }

    config = AnalysisConfig.model_validate_json(
        CONFIG_FILE.read_text(encoding="utf-8")
    )

    train, validation = load_data()

    require(
        len(train) <= config.model.max_train_rows,
        "Training sample limit exceeded",
    )

    X_train = train[list(FEATURES)]
    y_train = train[TARGET]

    heading("STEP 2: TRAIN P50 AND P90 MODELS")

    p50_model, p50_seconds = train_model(
        X_train,
        y_train,
        0.50,
        config,
    )

    p90_model, p90_seconds = train_model(
        X_train,
        y_train,
        0.90,
        config,
    )

    predictions = generate_predictions(
        validation,
        p50_model,
        p90_model,
    )

    metrics = evaluate_overall(predictions)

    horizon_metrics, train_metrics = evaluate_groups(
        predictions
    )

    comparison = compare_baselines(metrics)

    calibration = build_calibration_report(metrics)

    save_models(
        p50_model,
        p90_model,
        validation,
        predictions,
        config,
        source_hashes,
        len(train),
        p50_seconds,
        p90_seconds,
    )

    save_reports(
        predictions,
        metrics,
        comparison,
        horizon_metrics,
        train_metrics,
        calibration,
        p50_seconds,
        p90_seconds,
    )

    for path in inputs:

        require(
            checksum(path) == source_hashes[str(path)],
            f"Input file changed: {path}",
        )

    heading("FINAL MODEL TRAINING SUMMARY")

    print(f"P50 MAE: {metrics['mae']:.4f} min")
    print(f"P50 RMSE: {metrics['rmse']:.4f} min")

    print(
        "P90 coverage: "
        f"{metrics['p90_coverage_pct']:.4f}%"
    )

    print(
        "Improvement over persistence: "
        f"{metrics['improvement_over_persistence_pct']:.4f}%"
    )

    print(
        "Improvement over hourly baseline: "
        f"{metrics['improvement_over_hourly_pct']:.4f}%"
    )

    print(
        "Best validation model:",
        comparison.iloc[0]["model"],
    )

    print("\n[PASS] All input files unchanged")
    print("[PASS] Model persistence verified")
    print("[PASS] Final test dataset remains untouched")

    print(
        "\nPHASE 1H.5 QUANTILE MODEL TRAINING PASSED"
    )


if __name__ == "__main__":
    main()
