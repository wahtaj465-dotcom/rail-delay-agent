
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_pinball_loss,
    mean_squared_error,
    median_absolute_error,
)

# ============================================================
# 1. PROJECT PATHS
# ============================================================

SERVER_ROOT = Path(__file__).resolve().parents[2]

SPLITS = SERVER_ROOT / "datasets" / "processed" / "ml_splits"
REPORTS = SERVER_ROOT / "datasets" / "reports"

TRAIN_FILE = SPLITS / "train_pairs.parquet"
VALIDATION_FILE = SPLITS / "validation_pairs.parquet"

METRICS_FILE = REPORTS / "baseline_metrics.csv"
HORIZON_FILE = REPORTS / "baseline_horizon_metrics.csv"
TRAIN_METRICS_FILE = REPORTS / "baseline_train_metrics.csv"
PREDICTIONS_FILE = REPORTS / "baseline_validation_predictions.parquet"
SUMMARY_FILE = REPORTS / "baseline_evaluation_summary.json"

TRAIN_CUTOFF = pd.Timestamp("2026-11-29 00:00:00")

EXPECTED_TRAIN_ROWS = 129892
EXPECTED_VALIDATION_ROWS = 35777

KEYS = ["train_no", "run_date", "seq_k", "seq_j"]
TARGET = "arr_delay"

MIN_HISTORICAL_OBSERVATIONS = 5

BASELINES = [
    "zero_delay",
    "persistence",
    "global_median",
    "train_station_median",
    "monthly_profile",
    "hourly_profile",
    "train_propagation",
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
            lambda: handle.read(1024 * 1024), b""
        ):
            sha.update(block)

    return sha.hexdigest()


# ============================================================
# 3. LOAD AND VALIDATE DATASETS
# ============================================================

def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:

    heading("STEP 1: LOAD TRAINING AND VALIDATION DATA")

    train = pd.read_parquet(TRAIN_FILE)
    validation = pd.read_parquet(VALIDATION_FILE)

    require(
        len(train) == EXPECTED_TRAIN_ROWS,
        "Unexpected training row count",
    )

    require(
        len(validation) == EXPECTED_VALIDATION_ROWS,
        "Unexpected validation row count",
    )

    required_columns = [
        *KEYS,
        TARGET,
        "target_station",
        "target_actual_arrival",
        "current_delay",
        "stops_ahead",
        "exp_added_month",
        "exp_added_hour",
        "train_added_per_stop",
        "prediction_time",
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
            (frame["profile_cutoff"]
             <= frame["prediction_time"]).all(),
            f"Invalid historical profile cutoff in {name}",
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
        "Journey leakage detected",
    )

    print(f"Training pairs: {len(train):,}")
    print(f"Validation pairs: {len(validation):,}")

    print("[PASS] Chronological validation")
    print("[PASS] No overlapping journeys")
    print("[PASS] Test dataset not loaded")

    return train, validation


# ============================================================
# 4. FIT HISTORICAL BASELINES
# ============================================================

def fit_historical_baselines(
    train: pd.DataFrame,
) -> dict:

    heading("STEP 2: FIT HISTORICAL BASELINES")

    # Only use targets observed before validation begins.
    eligible = train[
        train["target_actual_arrival"] < TRAIN_CUTOFF
    ].copy()

    require(
        not eligible.empty,
        "No eligible historical observations",
    )

    # A single arrival may appear in several prediction pairs.
    # Deduplicate it before calculating historical medians.
    observations = eligible.drop_duplicates(
        ["train_no", "run_date", "seq_j"]
    )

    global_median = float(
        observations[TARGET].median()
    )

    station_stats = (
        observations.groupby("target_station")[TARGET]
        .agg(["median", "count"])
    )

    station_stats = station_stats[
        station_stats["count"]
        >= MIN_HISTORICAL_OBSERVATIONS
    ]

    train_station_stats = (
        observations.groupby(
            ["train_no", "target_station"]
        )[TARGET]
        .agg(["median", "count"])
    )

    train_station_stats = train_station_stats[
        train_station_stats["count"]
        >= MIN_HISTORICAL_OBSERVATIONS
    ]

    print(f"Eligible training pairs: {len(eligible):,}")
    print(
        "Pairs excluded by label cutoff:",
        len(train) - len(eligible),
    )
    print(f"Unique arrival observations: {len(observations):,}")
    print(f"Global median delay: {global_median:.4f} min")
    print(f"Station profiles: {len(station_stats):,}")
    print(
        f"Train-station profiles: "
        f"{len(train_station_stats):,}"
    )

    print("[PASS] Historical medians fitted on training only")

    return {
        "global_median": global_median,
        "station_medians": station_stats["median"].to_dict(),
        "train_station_medians": (
            train_station_stats["median"].to_dict()
        ),
        "unique_arrivals": len(observations),
        "eligible_training_pairs": len(eligible),
    }


# ============================================================
# 5. GENERATE BASELINE PREDICTIONS
# ============================================================

def generate_predictions(
    validation: pd.DataFrame,
    profiles: dict,
) -> pd.DataFrame:

    heading("STEP 3: GENERATE BASELINE PREDICTIONS")

    out = validation.copy()

    # B1: Always on time.
    out["zero_delay"] = 0.0

    # B2: Current delay remains unchanged.
    out["persistence"] = out["current_delay"]

    # B3: Global historical arrival median.
    out["global_median"] = profiles["global_median"]

    # B4: Train-station historical arrival median.
    # Fallback: station median, then global median.
    historical_predictions = []
    fallback_counts = {
        "train_station": 0,
        "station": 0,
        "global": 0,
    }

    for train_no, station in zip(
        out["train_no"],
        out["target_station"],
        strict=False,
    ):

        key = (train_no, station)

        if key in profiles["train_station_medians"]:

            prediction = profiles[
                "train_station_medians"
            ][key]

            fallback_counts["train_station"] += 1

        elif station in profiles["station_medians"]:

            prediction = profiles[
                "station_medians"
            ][station]

            fallback_counts["station"] += 1

        else:

            prediction = profiles["global_median"]
            fallback_counts["global"] += 1

        historical_predictions.append(prediction)

    out["train_station_median"] = historical_predictions

    # B5: Current delay + historical monthly adjustment.
    out["monthly_profile"] = (
        out["current_delay"]
        + out["exp_added_month"]
    )

    # B6: Current delay + historical hourly adjustment.
    out["hourly_profile"] = (
        out["current_delay"]
        + out["exp_added_hour"]
    )

    # B7: Average train delay propagation.
    out["train_propagation"] = (
        out["current_delay"]
        + out["train_added_per_stop"]
        * out["stops_ahead"]
    )

    for model in BASELINES:

        require(
            np.isfinite(
                out[model].to_numpy(dtype=float)
            ).all(),
            f"Invalid predictions from {model}",
        )

        out[f"{model}_absolute_error"] = (
            out[model] - out[TARGET]
        ).abs()

        print(f"[PASS] {model}: {len(out):,} predictions")

    print("\nHistorical median fallback counts:")

    for key, value in fallback_counts.items():
        print(f"  {key}: {value:,}")

    return out


# ============================================================
# 6. REGRESSION EVALUATION METRICS
# ============================================================

def calculate_metrics(
    frame: pd.DataFrame,
    model: str,
) -> dict:

    actual = frame[TARGET].to_numpy(dtype=float)
    predicted = frame[model].to_numpy(dtype=float)

    error = predicted - actual
    absolute_error = np.abs(error)

    mae = mean_absolute_error(actual, predicted)

    persistence_mae = mean_absolute_error(
        actual,
        frame["persistence"],
    )

    improvement = (
        100 * (persistence_mae - mae) / persistence_mae
        if persistence_mae > 0
        else np.nan
    )

    # Each journey receives equal weight in this metric.
    journey_mae = (
        frame.assign(_absolute_error=absolute_error)
        .groupby(["train_no", "run_date"])["_absolute_error"]
        .mean()
        .mean()
    )

    return {
        "model": model,
        "prediction_pairs": len(frame),
        "journeys": len(
            frame[["train_no", "run_date"]]
            .drop_duplicates()
        ),
        "mae": float(mae),
        "rmse": float(
            np.sqrt(
                mean_squared_error(actual, predicted)
            )
        ),
        "median_absolute_error": float(
            median_absolute_error(actual, predicted)
        ),
        "mean_signed_error": float(error.mean()),
        "p90_absolute_error": float(
            np.quantile(absolute_error, 0.90)
        ),
        "p50_pinball_loss": float(
            mean_pinball_loss(
                actual,
                predicted,
                alpha=0.50,
            )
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
        "improvement_over_persistence_pct": float(
            improvement
        ),
    }


# ============================================================
# 7. OVERALL BASELINE COMPARISON
# ============================================================

def evaluate_overall(
    predictions: pd.DataFrame,
) -> pd.DataFrame:

    heading("STEP 4: OVERALL BASELINE PERFORMANCE")

    results = []

    for model in BASELINES:

        metrics = calculate_metrics(
            predictions,
            model,
        )

        metrics["split"] = "validation"

        results.append(metrics)

    result = (
        pd.DataFrame(results)
        .sort_values("mae")
        .reset_index(drop=True)
    )

    result.insert(
        0,
        "rank",
        np.arange(1, len(result) + 1),
    )

    display_columns = [
        "rank",
        "model",
        "mae",
        "rmse",
        "median_absolute_error",
        "mean_signed_error",
        "within_10_min_pct",
        "improvement_over_persistence_pct",
    ]

    print(
        result[display_columns]
        .round(4)
        .to_string(index=False)
    )

    return result


# ============================================================
# 8. FORECASTING HORIZON EVALUATION
# ============================================================

def evaluate_horizons(
    predictions: pd.DataFrame,
) -> pd.DataFrame:

    heading("STEP 5: FORECASTING HORIZON EVALUATION")

    horizons = [
        ("1 stop", 1, 1),
        ("2-3 stops", 2, 3),
        ("4-6 stops", 4, 6),
        ("7+ stops", 7, np.inf),
    ]

    rows = []

    for label, lower, upper in horizons:

        selected = predictions[
            predictions["stops_ahead"].between(
                lower, upper
            )
        ]

        if selected.empty:
            continue

        print(f"\n{label}: {len(selected):,} pairs")

        for model in BASELINES:

            metrics = calculate_metrics(
                selected,
                model,
            )

            metrics["horizon"] = label
            metrics["split"] = "validation"

            rows.append(metrics)

    result = pd.DataFrame(rows)

    pivot = result.pivot(
        index="model",
        columns="horizon",
        values="mae",
    )

    print("\nMAE BY FORECASTING HORIZON")
    print(pivot.round(4).to_string())

    return result


# ============================================================
# 9. TRAIN-SPECIFIC EVALUATION
# ============================================================

def evaluate_by_train(
    predictions: pd.DataFrame,
) -> pd.DataFrame:

    heading("STEP 6: TRAIN-SPECIFIC PERFORMANCE")

    rows = []

    for train_no, group in predictions.groupby("train_no"):

        for model in BASELINES:

            metrics = calculate_metrics(
                group,
                model,
            )

            metrics["train_no"] = train_no
            metrics["split"] = "validation"

            rows.append(metrics)

    result = pd.DataFrame(rows)

    print(
        f"Trains evaluated: "
        f"{predictions['train_no'].nunique()}"
    )

    print(f"Train-model combinations: {len(result):,}")

    return result


# ============================================================
# 10. SAVE REPORTS
# ============================================================

def save_results(
    predictions: pd.DataFrame,
    overall: pd.DataFrame,
    horizons: pd.DataFrame,
    train_metrics: pd.DataFrame,
    profiles: dict,
    source_hashes: dict,
) -> None:

    heading("STEP 7: SAVE EVALUATION REPORTS")

    REPORTS.mkdir(parents=True, exist_ok=True)

    overall.to_csv(
        METRICS_FILE,
        index=False,
    )

    horizons.to_csv(
        HORIZON_FILE,
        index=False,
    )

    train_metrics.to_csv(
        TRAIN_METRICS_FILE,
        index=False,
    )

    predictions.to_parquet(
        PREDICTIONS_FILE,
        index=False,
        compression="snappy",
    )

    best = overall.iloc[0]

    persistence = overall[
        overall["model"] == "persistence"
    ].iloc[0]

    summary = {
        "status": "passed",
        "evaluation_split": "validation",
        "test_dataset_evaluated": False,
        "baseline_count": len(BASELINES),
        "validation_prediction_pairs": len(predictions),
        "validation_trains": int(
            predictions["train_no"].nunique()
        ),
        "validation_journeys": len(
            predictions[["train_no", "run_date"]]
            .drop_duplicates()
        ),
        "eligible_historical_training_pairs": (
            profiles["eligible_training_pairs"]
        ),
        "unique_historical_arrivals": (
            profiles["unique_arrivals"]
        ),
        "historical_label_cutoff": str(TRAIN_CUTOFF),
        "minimum_historical_observations": (
            MIN_HISTORICAL_OBSERVATIONS
        ),
        "global_historical_median": (
            profiles["global_median"]
        ),
        "best_baseline": str(best["model"]),
        "best_baseline_mae": float(best["mae"]),
        "best_baseline_rmse": float(best["rmse"]),
        "persistence_mae": float(persistence["mae"]),
        "improvement_over_persistence_pct": float(
            best["improvement_over_persistence_pct"]
        ),
        "source_checksums": source_hashes,
        "limitations": [
            "Baseline selection uses validation data only.",
            "Final test evaluation is deferred.",
            "Prediction pairs within journeys are correlated.",
            "Pilot train selection used the full historical period.",
            "Historical profile features assume reported event availability.",
            "Early arrivals and departures are preserved.",
        ],
    }

    SUMMARY_FILE.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8",
    )

    for path in [
        METRICS_FILE,
        HORIZON_FILE,
        TRAIN_METRICS_FILE,
        PREDICTIONS_FILE,
        SUMMARY_FILE,
    ]:
        print(f"[CREATED] {path.name}")

    heading("FINAL BASELINE SUMMARY")

    print(f"Best baseline: {best['model']}")
    print(f"Best baseline MAE: {best['mae']:.4f} min")
    print(f"Best baseline RMSE: {best['rmse']:.4f} min")
    print(
        f"Persistence MAE: "
        f"{persistence['mae']:.4f} min"
    )
    print(
        "Improvement over persistence: "
        f"{best['improvement_over_persistence_pct']:.4f}%"
    )


# ============================================================
# 11. MAIN PIPELINE
# ============================================================

def main() -> None:

    heading("REAL RAILWAY BASELINE MODEL EVALUATION")

    for path in [TRAIN_FILE, VALIDATION_FILE]:

        require(
            path.is_file(),
            f"Missing dataset: {path}",
        )

    source_hashes = {
        str(path): checksum(path)
        for path in [TRAIN_FILE, VALIDATION_FILE]
    }

    train, validation = load_data()

    profiles = fit_historical_baselines(train)

    predictions = generate_predictions(
        validation,
        profiles,
    )

    overall = evaluate_overall(predictions)

    horizons = evaluate_horizons(predictions)

    train_metrics = evaluate_by_train(predictions)

    require(
        len(predictions) == EXPECTED_VALIDATION_ROWS,
        "Validation prediction count mismatch",
    )

    require(
        len(overall) == len(BASELINES),
        "Baseline evaluation count mismatch",
    )

    for path in [TRAIN_FILE, VALIDATION_FILE]:

        require(
            checksum(path) == source_hashes[str(path)],
            f"Source dataset changed: {path}",
        )

    save_results(
        predictions,
        overall,
        horizons,
        train_metrics,
        profiles,
        source_hashes,
    )

    print("\n[PASS] Original ML datasets unchanged")
    print("[PASS] Final test dataset remains unevaluated")
    print("[PASS] All seven baselines evaluated")

    print(
        "\nPHASE 1H.4 BASELINE MODEL EVALUATION PASSED"
    )


if __name__ == "__main__":
    main()
