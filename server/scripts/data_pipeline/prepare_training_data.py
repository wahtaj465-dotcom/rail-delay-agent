from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

# ============================================================
# 1. PROJECT PATHS
# ============================================================

SERVER_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SERVER_ROOT))

from app.analysis.dataset import (
    RAW_COLUMNS,
    arrivals,
    load_history,
    prepare,
    read_history_csv,
)
from app.core.catalog import Network

DATASETS_DIR = SERVER_ROOT / "datasets"
PROCESSED_DIR = DATASETS_DIR / "processed"
REPORTS_DIR = DATASETS_DIR / "reports"

REAL_DB = SERVER_ROOT / "data_real" / "rail.db"
DEMO_DB = SERVER_ROOT / "data" / "rail.db"

NETWORK_FILE = SERVER_ROOT / "app" / "config" / "network_real.json"
HISTORY_FILE = PROCESSED_DIR / "real_history.csv.gz"

FEATURE_FILE = PROCESSED_DIR / "prepared_training_stops.parquet"

SUMMARY_FILE = REPORTS_DIR / "training_data_summary.csv"
TRAIN_FILE = REPORTS_DIR / "training_data_by_train.csv"
DAILY_FILE = REPORTS_DIR / "training_data_by_date.csv"
PAIR_FILE = REPORTS_DIR / "prediction_pair_inventory.csv"
MISSING_FILE = REPORTS_DIR / "training_missing_values.csv"
POLICY_FILE = REPORTS_DIR / "training_data_methodology.json"

KEYS = ["train_no", "run_date"]

EXPECTED = {
    "records": 30999,
    "trains": 30,
    "stations": 269,
    "journeys": 2249,
    "observed_arrivals": 28448,
    "observed_departures": 28438,
    "valid_segment_observations": 28160,
}


# ============================================================
# 2. UTILITY FUNCTIONS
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


def normalize_raw(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame[RAW_COLUMNS].copy()

    for column in [
        "run_date",
        "sched_arr",
        "act_arr",
        "sched_dep",
        "act_dep",
    ]:
        out[column] = pd.to_datetime(
            out[column],
            errors="raise",
        ).astype("datetime64[ns]")

    return out.sort_values(
        ["train_no", "run_date", "seq"]
    ).reset_index(drop=True)


def percentage(numerator: int, denominator: int) -> float:
    if denominator == 0:
        return 0.0

    return round(100 * numerator / denominator, 4)


# ============================================================
# 3. LOAD REAL HISTORICAL DATABASE
# ============================================================

def load_real_database() -> pd.DataFrame:

    heading("STEP 1: REAL DATABASE EXTRACTION")

    require(
        REAL_DB.is_file(),
        f"Real database not found: {REAL_DB}",
    )

    require(
        REAL_DB.resolve() != DEMO_DB.resolve(),
        "Real database points to demo database",
    )

    require(
        not REAL_DB.samefile(DEMO_DB),
        "Real and demo databases are the same file",
    )

    database_uri = REAL_DB.resolve().as_uri() + "?mode=ro"

    engine = create_engine(
        "sqlite://",
        creator=lambda: sqlite3.connect(
            database_uri,
            uri=True,
        ),
    )

    try:

        with engine.connect() as connection:

            integrity = connection.execute(
                text("PRAGMA integrity_check")
            ).scalars().all()

            live_count = connection.execute(
                text("SELECT COUNT(*) FROM live_events")
            ).scalar_one()

            sources = connection.execute(
                text("SELECT DISTINCT source FROM run_stops")
            ).scalars().all()

        require(
            integrity == ["ok"],
            "Database integrity check failed",
        )

        require(
            live_count == 0,
            "Unexpected live events in pilot database",
        )

        require(
            set(sources) == {"history"},
            f"Unexpected source values: {sources}",
        )

        raw = load_history(engine)

    finally:
        engine.dispose()

    print(f"Database: {REAL_DB}")
    print(f"Extracted records: {len(raw):,}")

    require(
        len(raw) == EXPECTED["records"],
        "Unexpected historical record count",
    )

    print("[PASS] Read-only database extraction")
    print("[PASS] SQLite integrity")
    print("[PASS] No simulated live events")

    return raw


# ============================================================
# 4. VERIFY RAW HISTORICAL RECORDS
# ============================================================

def validate_raw(raw: pd.DataFrame, network: Network) -> None:

    heading("STEP 2: RAW HISTORY VALIDATION")

    require(
        not raw[
            ["train_no", "run_date", "seq", "station"]
        ].isna().any().any(),
        "Missing historical identifiers",
    )

    require(
        not raw.duplicated(
            ["train_no", "run_date", "seq"]
        ).any(),
        "Duplicate historical records",
    )

    require(
        set(raw["train_no"]) == set(network.by_number),
        "Train registry mismatch",
    )

    require(
        set(raw["station"]) == set(network.by_code),
        "Station registry mismatch",
    )

    original = read_history_csv(HISTORY_FILE)

    pd.testing.assert_frame_equal(
        normalize_raw(raw),
        normalize_raw(original),
        check_dtype=False,
        check_exact=True,
    )

    print("[PASS] Database records match validated source CSV")
    print("[PASS] No duplicate records")
    print("[PASS] All train and station identifiers are valid")

    for (train_no, run_date), group in raw.groupby(KEYS):

        group = group.sort_values("seq")

        require(
            group["seq"].tolist() == list(range(len(group))),
            f"Invalid sequence: {train_no}, {run_date}",
        )

        require(
            group["station"].tolist()
            == network.by_number[train_no].codes,
            f"Invalid route: {train_no}, {run_date}",
        )

    print("[PASS] All journeys match canonical routes")


# ============================================================
# 5. REUSE EXISTING FEATURE ENGINEERING
# ============================================================

def prepare_features(
    raw: pd.DataFrame,
    network: Network,
) -> pd.DataFrame:

    heading("STEP 3: EXISTING FEATURE ENGINEERING")

    stops = prepare(raw, network)

    require(
        len(stops) == len(raw),
        "Records lost during feature preparation",
    )

    # Additional descriptive fields.
    # These do not change the original model's feature list.

    stops["day_of_week"] = stops["run_date"].dt.dayofweek

    stops["is_weekend"] = stops["day_of_week"].isin(
        [5, 6]
    )

    stops["is_origin"] = stops["seq"] == 0

    stops["arrival_observed"] = stops["arr_delay"].notna()

    stops["departure_observed"] = stops["dep_delay"].notna()

    stops["valid_segment_observation"] = (
        (stops["seq"] > 0)
        & stops["arr_delay"].notna()
        & stops["inherited"].notna()
    )

    runs = stops.groupby(KEYS, sort=False)

    previous_scheduled_departure = runs["sched_dep"].shift(1)

    stops["scheduled_segment_minutes"] = (
        stops["sched_arr"] - previous_scheduled_departure
    ).dt.total_seconds() / 60

    stops["scheduled_dwell_minutes"] = (
        stops["sched_dep"] - stops["sched_arr"]
    ).dt.total_seconds() / 60

    print(f"Prepared rows: {len(stops):,}")
    print(f"Prepared columns: {len(stops.columns)}")

    print("\nFeature columns:")

    for column in stops.columns:
        print(f"  - {column}")

    return stops


# ============================================================
# 6. VALIDATE PREPARED FEATURES
# ============================================================

def validate_features(stops: pd.DataFrame) -> dict:

    heading("STEP 4: FEATURE VALIDATION")

    metrics = {
        "records": int(len(stops)),
        "trains": int(stops["train_no"].nunique()),
        "stations": int(stops["station"].nunique()),
        "journeys": int(
            stops[KEYS].drop_duplicates().shape[0]
        ),
        "observed_arrivals": int(
            stops["arr_delay"].notna().sum()
        ),
        "observed_departures": int(
            stops["dep_delay"].notna().sum()
        ),
        "valid_segment_observations": int(
            len(arrivals(stops))
        ),
    }

    for key, expected in EXPECTED.items():

        require(
            metrics[key] == expected,
            f"{key}: expected {expected}, got {metrics[key]}",
        )

        print(f"[PASS] {key}: {metrics[key]:,}")

    require(
        stops["month"].between(1, 12).all(),
        "Invalid month feature",
    )

    require(
        stops["hour"].between(0, 23).all(),
        "Invalid hour feature",
    )

    require(
        stops["day_of_week"].between(0, 6).all(),
        "Invalid day-of-week feature",
    )

    require(
        np.isfinite(stops["km"]).all(),
        "Non-finite distance feature",
    )

    require(
        (stops["km"] >= 0).all(),
        "Negative distance feature",
    )

    require(
        (stops.loc[stops["is_origin"], "km"] == 0).all(),
        "Origin distance must be zero",
    )

    require(
        stops.loc[
            stops["is_origin"], "arr_delay"
        ].isna().all(),
        "Unexpected origin arrival delays",
    )

    require(
        stops.loc[
            stops["is_last"], "dep_delay"
        ].isna().all(),
        "Unexpected destination departure delays",
    )

    segment_rows = arrivals(stops)

    np.testing.assert_allclose(
        segment_rows["added"].to_numpy(),
        (
            segment_rows["arr_delay"]
            - segment_rows["inherited"]
        ).to_numpy(),
    )

    durations = stops[
        "scheduled_segment_minutes"
    ].dropna()

    require(
        (durations >= 0).all(),
        "Negative scheduled segment duration",
    )

    dwell = stops[
        "scheduled_dwell_minutes"
    ].dropna()

    require(
        (dwell >= 0).all(),
        "Negative scheduled dwell duration",
    )

    first_date = stops["run_date"].min()
    last_date = stops["run_date"].max()

    metrics["first_date"] = first_date.strftime("%Y-%m-%d")
    metrics["last_date"] = last_date.strftime("%Y-%m-%d")

    metrics["calendar_days"] = int(
        (last_date - first_date).days + 1
    )

    metrics["observed_run_dates"] = int(
        stops["run_date"].nunique()
    )

    metrics["feature_columns"] = len(stops.columns)

    metrics["mean_arrival_delay_min"] = round(
        float(stops["arr_delay"].mean()), 4
    )

    metrics["median_arrival_delay_min"] = round(
        float(stops["arr_delay"].median()), 4
    )

    metrics["mean_departure_delay_min"] = round(
        float(stops["dep_delay"].mean()), 4
    )

    metrics["mean_added_delay_min"] = round(
        float(segment_rows["added"].mean()), 4
    )

    print("[PASS] Calendar features")
    print("[PASS] Distance feature sanity checks")
    print("[PASS] Missing endpoint observations preserved")
    print("[PASS] Added delay calculations")
    print("[PASS] Scheduled duration calculations")

    return metrics


# ============================================================
# 7. COUNT POTENTIAL ML PREDICTION PAIRS
# ============================================================

def build_pair_inventory(stops: pd.DataFrame) -> pd.DataFrame:

    heading("STEP 5: PREDICTION PAIR INVENTORY")

    inventory = []

    for (train_no, run_date), group in stops.groupby(
        KEYS,
        sort=False,
    ):

        group = group.sort_values("seq")

        n = len(group)

        seq = group["seq"].to_numpy()

        observed_departure = (
            group["dep_delay"].notna()
            & ~group["is_last"]
        ).to_numpy()

        observed_arrival = (
            group["arr_delay"].notna()
            & (group["seq"] > 0)
        ).to_numpy()

        # Matrix of all possible downstream station pairs.
        downstream = seq[None, :] > seq[:, None]

        # Existing build_pairs() requires observed departure.
        candidate_mask = (
            downstream
            & observed_departure[:, None]
        )

        # Supervised learning additionally requires a target.
        usable_mask = (
            candidate_mask
            & observed_arrival[None, :]
        )

        horizon = seq[None, :] - seq[:, None]

        maximum_pairs = n * (n - 1) // 2

        candidate_pairs = int(candidate_mask.sum())
        usable_pairs = int(usable_mask.sum())

        inventory.append({
            "train_no": train_no,
            "run_date": run_date,
            "stop_records": n,
            "maximum_pairs": maximum_pairs,
            "candidate_pairs": candidate_pairs,
            "usable_pairs": usable_pairs,
            "missing_departure_pairs": (
                maximum_pairs - candidate_pairs
            ),
            "missing_target_pairs": (
                candidate_pairs - usable_pairs
            ),
            "one_stop_pairs": int(
                (usable_mask & (horizon == 1)).sum()
            ),
            "two_three_stop_pairs": int(
                (
                    usable_mask
                    & (horizon >= 2)
                    & (horizon <= 3)
                ).sum()
            ),
            "four_six_stop_pairs": int(
                (
                    usable_mask
                    & (horizon >= 4)
                    & (horizon <= 6)
                ).sum()
            ),
            "seven_plus_stop_pairs": int(
                (usable_mask & (horizon >= 7)).sum()
            ),
        })

    result = pd.DataFrame(inventory)

    require(
        len(result) == EXPECTED["journeys"],
        "Prediction pair inventory journey count mismatch",
    )

    require(
        (result["usable_pairs"] <= result["maximum_pairs"]).all(),
        "Invalid prediction pair count",
    )

    horizon_total = result[
        [
            "one_stop_pairs",
            "two_three_stop_pairs",
            "four_six_stop_pairs",
            "seven_plus_stop_pairs",
        ]
    ].sum(axis=1)

    require(
        (horizon_total == result["usable_pairs"]).all(),
        "Prediction horizon counts do not reconcile",
    )

    print(f"Historical journeys: {len(result):,}")

    for column in [
        "maximum_pairs",
        "candidate_pairs",
        "usable_pairs",
        "missing_departure_pairs",
        "missing_target_pairs",
        "one_stop_pairs",
        "two_three_stop_pairs",
        "four_six_stop_pairs",
        "seven_plus_stop_pairs",
    ]:
        print(f"{column:30}: {result[column].sum():,}")

    print("[PASS] Prediction pair inventory generated")

    return result


# ============================================================
# 8. GENERATE REPORTS
# ============================================================

def generate_reports(
    stops: pd.DataFrame,
    pairs: pd.DataFrame,
    metrics: dict,
) -> None:

    heading("STEP 6: REPORT GENERATION")

    maximum_pairs = int(pairs["maximum_pairs"].sum())
    usable_pairs = int(pairs["usable_pairs"].sum())

    metrics["maximum_prediction_pairs"] = maximum_pairs

    metrics["candidate_prediction_pairs"] = int(
        pairs["candidate_pairs"].sum()
    )

    metrics["usable_prediction_pairs"] = usable_pairs

    metrics["usable_pair_coverage_pct"] = percentage(
        usable_pairs,
        maximum_pairs,
    )

    summary = pd.DataFrame([
        {"metric": key, "value": value}
        for key, value in metrics.items()
    ])

    summary.to_csv(SUMMARY_FILE, index=False)

    train_summary = (
        stops.groupby("train_no", as_index=False)
        .agg(
            stop_records=("seq", "size"),
            journeys=("run_date", "nunique"),
            stations=("station", "nunique"),
            mean_arrival_delay=("arr_delay", "mean"),
            median_arrival_delay=("arr_delay", "median"),
            mean_departure_delay=("dep_delay", "mean"),
            mean_added_delay=("added", "mean"),
            observed_arrivals=("arrival_observed", "sum"),
            observed_departures=("departure_observed", "sum"),
        )
    )

    train_pairs = (
        pairs.groupby("train_no", as_index=False)
        .agg(
            maximum_pairs=("maximum_pairs", "sum"),
            usable_pairs=("usable_pairs", "sum"),
        )
    )

    train_summary = train_summary.merge(
        train_pairs,
        on="train_no",
        validate="one_to_one",
    )

    train_summary.to_csv(TRAIN_FILE, index=False)

    daily_summary = (
        stops.groupby("run_date", as_index=False)
        .agg(
            stop_records=("seq", "size"),
            trains=("train_no", "nunique"),
            mean_arrival_delay=("arr_delay", "mean"),
            median_arrival_delay=("arr_delay", "median"),
            observed_arrivals=("arrival_observed", "sum"),
            observed_departures=("departure_observed", "sum"),
        )
    )

    daily_pairs = (
        pairs.groupby("run_date", as_index=False)
        .agg(
            journeys=("train_no", "size"),
            usable_pairs=("usable_pairs", "sum"),
        )
    )

    daily_summary = daily_summary.merge(
        daily_pairs,
        on="run_date",
        validate="one_to_one",
    )

    daily_summary.to_csv(DAILY_FILE, index=False)

    pairs.to_csv(PAIR_FILE, index=False)

    missing = pd.DataFrame({
        "column": stops.columns,
        "missing_count": stops.isna().sum().to_numpy(),
        "missing_pct": (
            stops.isna().mean() * 100
        ).round(4).to_numpy(),
    })

    missing.to_csv(MISSING_FILE, index=False)

    for path in [
        SUMMARY_FILE,
        TRAIN_FILE,
        DAILY_FILE,
        PAIR_FILE,
        MISSING_FILE,
    ]:
        print(f"[CREATED] {path.name}")


# ============================================================
# 9. MAIN PIPELINE
# ============================================================

def main() -> None:

    heading("REAL RAILWAY ML TRAINING DATA PREPARATION")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    for path in [
        REAL_DB,
        DEMO_DB,
        NETWORK_FILE,
        HISTORY_FILE,
    ]:
        require(path.is_file(), f"Missing file: {path}")

    protected_files = [
        REAL_DB,
        DEMO_DB,
        NETWORK_FILE,
        HISTORY_FILE,
    ]

    checksums_before = {
        str(path): checksum(path)
        for path in protected_files
    }

    network = Network.model_validate_json(
        NETWORK_FILE.read_text(encoding="utf-8")
    )

    raw = load_real_database()

    validate_raw(raw, network)

    stops = prepare_features(raw, network)

    metrics = validate_features(stops)

    pairs = build_pair_inventory(stops)

    heading("SAVING PREPARED TRAINING FEATURES")

    stops.to_parquet(
        FEATURE_FILE,
        index=False,
        compression="snappy",
    )

    reloaded = pd.read_parquet(FEATURE_FILE)

    pd.testing.assert_frame_equal(
        stops,
        reloaded,
        check_dtype=False,
        check_exact=True,
    )

    print(f"[CREATED] {FEATURE_FILE.name}")
    print(f"Size: {FEATURE_FILE.stat().st_size:,} bytes")
    print("[PASS] Parquet round-trip validation")

    generate_reports(stops, pairs, metrics)

    heading("SOURCE FILE PROTECTION")

    for path in protected_files:

        require(
            checksum(path) == checksums_before[str(path)],
            f"Protected file changed: {path}",
        )

        print(f"[PASS] Unchanged: {path}")

    methodology = {
        "status": "passed",
        "database_access": "read-only",
        "source": "validated real railway history",
        "existing_functions_reused": [
            "load_history",
            "prepare",
            "arrivals",
        ],
        "metrics": metrics,
        "distance_policy": (
            "Existing network.segment_km approximation. "
            "Not verified railway track distance."
        ),
        "missing_value_policy": (
            "Preserve missing actual timestamps and delays. "
            "Do not impute unobserved targets."
        ),
        "prediction_pair_policy": (
            "Observed departure at an earlier stop and "
            "observed arrival at a downstream stop."
        ),
        "historical_profiles_fitted": False,
        "chronological_split_completed": False,
        "model_training_completed": False,
        "additional_descriptive_features": [
            "day_of_week",
            "is_weekend",
            "is_origin",
            "arrival_observed",
            "departure_observed",
            "valid_segment_observation",
            "scheduled_segment_minutes",
            "scheduled_dwell_minutes",
        ],
        "source_checksums": checksums_before,
        "limitations": [
            "Pilot train and route selection used the full period.",
            "Prediction pairs within journeys are correlated.",
            "Actual railway track distances are unavailable.",
            "Prepared data contains targets and retrospective fields.",
            "Only prediction-time features may be passed to the model.",
            "Historical profiles must be fitted after chronological splitting.",
        ],
    }

    POLICY_FILE.write_text(
        json.dumps(methodology, indent=4),
        encoding="utf-8",
    )

    print(f"[CREATED] {POLICY_FILE.name}")

    heading("FINAL TRAINING DATA SUMMARY")

    for key, value in metrics.items():
        print(f"{key:35}: {value}")

    print("\nPHASE 1H.2 TRAINING DATA PREPARATION PASSED")


if __name__ == "__main__":
    main()