from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ============================================================
# 1. PROJECT PATHS
# ============================================================

SERVER_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SERVER_ROOT))

from app.analysis.predict import (
    FEATURES,
    Profiles,
    build_pairs,
)
from app.core.catalog import AnalysisConfig

PROCESSED = SERVER_ROOT / "datasets" / "processed"
REPORTS = SERVER_ROOT / "datasets" / "reports"

SOURCE = PROCESSED / "prepared_training_stops.parquet"

INVENTORY = REPORTS / "prediction_pair_inventory.csv"

CONFIG = SERVER_ROOT / "app" / "config" / "analysis_real.json"

OUTPUT_DIR = PROCESSED / "ml_splits"

SUMMARY_FILE = REPORTS / "chronological_split_summary.csv"
HORIZON_FILE = REPORTS / "split_horizon_summary.csv"
TRAIN_FILE = REPORTS / "split_train_coverage.csv"
AUDIT_FILE = REPORTS / "historical_profile_audit.csv"
POLICY_FILE = REPORTS / "chronological_split_policy.json"

KEYS = ["train_no", "run_date"]

FIRST_DATE = pd.Timestamp("2026-10-07")
LAST_DATE = pd.Timestamp("2026-12-26")

WARMUP_END = pd.Timestamp("2026-10-13")
TRAIN_END = pd.Timestamp("2026-11-28")
VALIDATION_END = pd.Timestamp("2026-12-12")

EXPECTED_ROWS = 30999
EXPECTED_JOURNEYS = 2249
EXPECTED_PAIRS = 216404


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


def completed_history(
    stops: pd.DataFrame,
    cutoff: pd.Timestamp,
) -> pd.DataFrame:
    """
    Return journeys whose recorded events and scheduled
    events are strictly earlier than the cutoff.

    This prevents overnight journeys from contributing
    observations that were not yet available.
    """

    time_columns = [
        "sched_arr",
        "sched_dep",
        "act_arr",
        "act_dep",
    ]

    event_end = stops[time_columns].max(axis=1)

    temporary = stops[KEYS].copy()
    temporary["event_end"] = event_end

    journey_end = temporary.groupby(
        KEYS,
        sort=False,
    )["event_end"].transform("max")

    mask = (
        (stops["run_date"] < cutoff)
        & (journey_end < cutoff)
    )

    return stops.loc[mask].copy()


# ============================================================
# 3. LOAD AND VALIDATE PREPARED DATA
# ============================================================

def load_data() -> pd.DataFrame:

    heading("STEP 1: LOAD PREPARED HISTORICAL DATA")

    stops = pd.read_parquet(SOURCE)

    stops["run_date"] = pd.to_datetime(
        stops["run_date"]
    ).dt.normalize()

    stops = stops.sort_values(
        ["train_no", "run_date", "seq"]
    ).reset_index(drop=True)

    require(
        len(stops) == EXPECTED_ROWS,
        "Unexpected prepared record count",
    )

    require(
        len(stops[KEYS].drop_duplicates())
        == EXPECTED_JOURNEYS,
        "Unexpected journey count",
    )

    require(
        stops["run_date"].min() == FIRST_DATE,
        "Unexpected first historical date",
    )

    require(
        stops["run_date"].max() == LAST_DATE,
        "Unexpected last historical date",
    )

    require(
        not stops.duplicated(
            [*KEYS, "seq"]
        ).any(),
        "Duplicate historical stop records",
    )

    print(f"Records: {len(stops):,}")
    print(f"Trains: {stops['train_no'].nunique()}")
    print(f"Stations: {stops['station'].nunique()}")
    print(f"Journeys: {EXPECTED_JOURNEYS:,}")

    print("[PASS] Prepared dataset validation")

    return stops


# ============================================================
# 4. CHRONOLOGICAL SPLIT
# ============================================================

def split_stops(stops: pd.DataFrame) -> dict:

    heading("STEP 2: CHRONOLOGICAL SPLITTING")

    dates = stops["run_date"]

    splits = {
        "warmup": stops[
            dates <= WARMUP_END
        ].copy(),

        "train": stops[
            (dates > WARMUP_END)
            & (dates <= TRAIN_END)
        ].copy(),

        "validation": stops[
            (dates > TRAIN_END)
            & (dates <= VALIDATION_END)
        ].copy(),

        "test": stops[
            dates > VALIDATION_END
        ].copy(),
    }

    all_keys = set()

    for name, frame in splits.items():

        require(
            not frame.empty,
            f"Empty split: {name}",
        )

        journey_keys = set(
            frame[KEYS]
            .drop_duplicates()
            .itertuples(index=False, name=None)
        )

        require(
            not all_keys.intersection(journey_keys),
            f"Journey leakage in {name}",
        )

        all_keys.update(journey_keys)

        print(f"\n{name.upper()}")
        print(
            "  Dates:",
            frame["run_date"].min().date(),
            "to",
            frame["run_date"].max().date(),
        )
        print(f"  Stop records: {len(frame):,}")
        print(f"  Journeys: {len(journey_keys):,}")
        print(f"  Trains: {frame['train_no'].nunique()}")

    require(
        sum(len(frame) for frame in splits.values())
        == len(stops),
        "Historical records lost during splitting",
    )

    require(
        len(all_keys) == EXPECTED_JOURNEYS,
        "Journey count mismatch",
    )

    print("\n[PASS] All historical records accounted for")
    print("[PASS] No journey overlap between splits")

    return splits


# ============================================================
# 5. BUILD SUPERVISED PREDICTION PAIRS
# ============================================================

def supervised_pairs(
    stops: pd.DataFrame,
    profiles: Profiles,
) -> pd.DataFrame:

    pairs = build_pairs(stops, profiles)

    pairs = pairs[
        pairs["arr_delay"].notna()
    ].copy()

    pairs = pairs.rename(
        columns={"station": "target_station"}
    )

    origin_lookup = stops[
        [*KEYS, "seq", "station", "act_dep"]
    ].rename(
        columns={
            "seq": "seq_k",
            "station": "origin_station",
            "act_dep": "prediction_time",
        }
    )

    target_lookup = stops[
        [*KEYS, "seq", "act_arr", "sched_arr"]
    ].rename(
        columns={
            "seq": "seq_j",
            "act_arr": "target_actual_arrival",
            "sched_arr": "target_scheduled_arrival",
        }
    )

    pairs = pairs.merge(
        origin_lookup,
        on=[*KEYS, "seq_k"],
        how="left",
        validate="many_to_one",
    )

    pairs = pairs.merge(
        target_lookup,
        on=[*KEYS, "seq_j"],
        how="left",
        validate="many_to_one",
    )

    require(
        pairs["prediction_time"].notna().all(),
        "Missing prediction timestamps",
    )

    require(
        pairs["target_actual_arrival"].notna().all(),
        "Missing target arrival timestamps",
    )

    require(
        (
            pairs["target_actual_arrival"]
            >= pairs["prediction_time"]
        ).all(),
        "Target arrival precedes prediction time",
    )

    columns = [
        "train_no",
        "run_date",
        "seq_k",
        "seq_j",
        "origin_station",
        "target_station",
        "prediction_time",
        "target_scheduled_arrival",
        "target_actual_arrival",
        *FEATURES,
        "arr_delay",
    ]

    return pairs[columns].reset_index(drop=True)


# ============================================================
# 6. EXPANDING-WINDOW TRAINING FEATURES
# ============================================================

def generate_training_pairs(
    all_stops: pd.DataFrame,
    training_stops: pd.DataFrame,
) -> tuple[pd.DataFrame, list]:

    heading("STEP 3: EXPANDING-WINDOW TRAINING FEATURES")

    frames = []
    audit = []

    days = sorted(
        training_stops["run_date"].unique()
    )

    for day in days:

        day = pd.Timestamp(day)

        past = completed_history(
            all_stops,
            cutoff=day,
        )

        current = training_stops[
            training_stops["run_date"] == day
        ]

        require(
            not past.empty,
            f"No historical profile data for {day}",
        )

        require(
            past["run_date"].max() < day,
            "Future observations in training profiles",
        )

        profiles = Profiles.fit(past)

        pairs = supervised_pairs(
            current,
            profiles,
        )

        pairs["profile_cutoff"] = day
        pairs["split"] = "train"

        frames.append(pairs)

        audit.append({
            "split": "train",
            "prediction_date": day,
            "profile_cutoff": day,
            "profile_first_date": past["run_date"].min(),
            "profile_last_date": past["run_date"].max(),
            "profile_stop_records": len(past),
            "profile_journeys": len(
                past[KEYS].drop_duplicates()
            ),
            "profile_stations": past["station"].nunique(),
            "prediction_pairs": len(pairs),
        })

        print(
            f"{day.date()} | "
            f"history={len(past):,} | "
            f"pairs={len(pairs):,}"
        )

    result = pd.concat(
        frames,
        ignore_index=True,
    )

    print(
        f"\nTraining prediction pairs: {len(result):,}"
    )

    print("[PASS] Past-only training profiles generated")

    return result, audit


# ============================================================
# 7. VALIDATION AND TEST FEATURES
# ============================================================

def generate_evaluation_pairs(
    all_stops: pd.DataFrame,
    splits: dict,
) -> tuple[dict, list]:

    heading("STEP 4: VALIDATION AND TEST FEATURES")

    cutoff = TRAIN_END + pd.Timedelta(days=1)

    history = completed_history(
        all_stops,
        cutoff=cutoff,
    )

    require(
        history["run_date"].max() <= TRAIN_END,
        "Evaluation profile contains future history",
    )

    profiles = Profiles.fit(history)

    results = {}
    audit = []

    for name in ["validation", "test"]:

        current = splits[name]

        pairs = supervised_pairs(
            current,
            profiles,
        )

        pairs["profile_cutoff"] = cutoff
        pairs["split"] = name

        results[name] = pairs

        audit.append({
            "split": name,
            "prediction_date": current["run_date"].min(),
            "profile_cutoff": cutoff,
            "profile_first_date": history["run_date"].min(),
            "profile_last_date": history["run_date"].max(),
            "profile_stop_records": len(history),
            "profile_journeys": len(
                history[KEYS].drop_duplicates()
            ),
            "profile_stations": history["station"].nunique(),
            "prediction_pairs": len(pairs),
        })

        print(f"\n{name.upper()}")
        print(f"  Prediction pairs: {len(pairs):,}")
        print(f"  Profile records: {len(history):,}")
        print(f"  Profile cutoff: {cutoff}")
        print("  Profiles fitted on training history only")

    print("\n[PASS] Validation and test features generated")

    return results, audit


# ============================================================
# 8. VALIDATE ALL ML DATASETS
# ============================================================

def validate_datasets(
    datasets: dict,
    splits: dict,
) -> None:

    heading("STEP 5: ML DATASET VALIDATION")

    inventory = pd.read_csv(
        INVENTORY,
        dtype={"train_no": str},
        parse_dates=["run_date"],
    )

    require(
        inventory["usable_pairs"].sum() == EXPECTED_PAIRS,
        "Prediction inventory mismatch",
    )

    seen_journeys = set()

    for name, frame in datasets.items():

        require(
            not frame.empty,
            f"Empty prediction dataset: {name}",
        )

        require(
            not frame.duplicated(
                [*KEYS, "seq_k", "seq_j"]
            ).any(),
            f"Duplicate prediction pairs in {name}",
        )

        require(
            not frame[FEATURES].isna().any().any(),
            f"Missing model features in {name}",
        )

        require(
            np.isfinite(
                frame[FEATURES].to_numpy(dtype=float)
            ).all(),
            f"Non-finite model features in {name}",
        )

        require(
            np.isfinite(
                frame["arr_delay"].to_numpy(dtype=float)
            ).all(),
            f"Invalid target values in {name}",
        )

        require(
            (frame["seq_j"] > frame["seq_k"]).all(),
            "Invalid downstream prediction pair",
        )

        require(
            (frame["stops_ahead"] >= 1).all(),
            "Invalid forecasting horizon",
        )

        require(
            (frame["km_ahead"] >= -1e-9).all(),
            "Negative remaining distance",
        )

        require(
            (
                frame["profile_cutoff"]
                <= frame["prediction_time"]
            ).all(),
            f"Future profile cutoff in {name}",
        )

        keys = set(
            frame[KEYS]
            .drop_duplicates()
            .itertuples(index=False, name=None)
        )

        require(
            not seen_journeys.intersection(keys),
            "Prediction journey leakage",
        )

        seen_journeys.update(keys)

        split_keys = splits[name][KEYS].drop_duplicates()

        expected = inventory.merge(
            split_keys,
            on=KEYS,
            how="inner",
            validate="one_to_one",
        )["usable_pairs"].sum()

        require(
            len(frame) == expected,
            f"{name}: expected {expected} pairs, "
            f"received {len(frame)}",
        )

        # Check target delay calculation.
        computed_delay = (
            frame["target_actual_arrival"]
            - frame["target_scheduled_arrival"]
        ).dt.total_seconds() / 60

        np.testing.assert_allclose(
            computed_delay.to_numpy(),
            frame["arr_delay"].to_numpy(),
        )

        print(f"\n[PASS] {name.upper()}")
        print(f"  Prediction pairs: {len(frame):,}")
        print(f"  Model features: {len(FEATURES)}")
        print("  No duplicate pairs")
        print("  No missing or infinite model features")
        print("  Target delay calculations verified")
        print("  Prediction chronology verified")

    warmup_keys = splits["warmup"][KEYS].drop_duplicates()

    warmup_pairs = inventory.merge(
        warmup_keys,
        on=KEYS,
        how="inner",
        validate="one_to_one",
    )["usable_pairs"].sum()

    generated_pairs = sum(
        len(frame) for frame in datasets.values()
    )

    require(
        generated_pairs + warmup_pairs == EXPECTED_PAIRS,
        "Total prediction pair reconciliation failed",
    )

    print("\nPAIR RECONCILIATION")
    print(f"Warm-up pairs: {warmup_pairs:,}")
    print(f"Generated ML pairs: {generated_pairs:,}")
    print(f"Total available pairs: {EXPECTED_PAIRS:,}")

    print("[PASS] All prediction pairs accounted for")
    print("[PASS] No journey overlap across ML datasets")


# ============================================================
# 9. SAVE DATASETS AND REPORTS
# ============================================================

def save_results(
    datasets: dict,
    splits: dict,
    audit: list,
    source_hash: str,
) -> None:

    heading("STEP 6: SAVE ML DATASETS AND REPORTS")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary = []
    horizon_summary = []
    train_summary = []

    for name, frame in datasets.items():

        path = OUTPUT_DIR / f"{name}_pairs.parquet"

        frame.to_parquet(
            path,
            index=False,
            compression="snappy",
        )

        reloaded = pd.read_parquet(path)

        pd.testing.assert_frame_equal(
            frame,
            reloaded,
            check_dtype=False,
            check_exact=True,
        )

        summary.append({
            "split": name,
            "first_date": frame["run_date"].min(),
            "last_date": frame["run_date"].max(),
            "observed_dates": frame["run_date"].nunique(),
            "stop_records": len(splits[name]),
            "journeys": len(
                frame[KEYS].drop_duplicates()
            ),
            "trains": frame["train_no"].nunique(),
            "prediction_pairs": len(frame),
            "model_features": len(FEATURES),
            "mean_target_delay": frame["arr_delay"].mean(),
            "median_target_delay": frame["arr_delay"].median(),
        })

        for label, lower, upper in [
            ("1 stop", 1, 1),
            ("2-3 stops", 2, 3),
            ("4-6 stops", 4, 6),
            ("7+ stops", 7, np.inf),
        ]:

            selected = frame[
                frame["stops_ahead"].between(
                    lower,
                    upper,
                )
            ]

            horizon_summary.append({
                "split": name,
                "horizon": label,
                "prediction_pairs": len(selected),
                "mean_target_delay": (
                    selected["arr_delay"].mean()
                ),
            })

        coverage = (
            frame.groupby("train_no", as_index=False)
            .agg(
                prediction_pairs=("arr_delay", "size"),
                journeys=("run_date", "nunique"),
            )
        )

        coverage["split"] = name

        train_summary.append(coverage)

        print(
            f"[CREATED] {path.name} "
            f"({len(frame):,} rows)"
        )

    pd.DataFrame(summary).to_csv(
        SUMMARY_FILE,
        index=False,
    )

    pd.DataFrame(horizon_summary).to_csv(
        HORIZON_FILE,
        index=False,
    )

    pd.concat(
        train_summary,
        ignore_index=True,
    ).to_csv(
        TRAIN_FILE,
        index=False,
    )

    pd.DataFrame(audit).to_csv(
        AUDIT_FILE,
        index=False,
    )

    policy = {
        "status": "passed",
        "source_sha256": source_hash,
        "warmup_start": str(FIRST_DATE.date()),
        "warmup_end": str(WARMUP_END.date()),
        "training_end": str(TRAIN_END.date()),
        "validation_end": str(VALIDATION_END.date()),
        "test_end": str(LAST_DATE.date()),
        "features": FEATURES,
        "target": "arr_delay",
        "training_profile_strategy": (
            "Daily expanding window using completed "
            "journeys before each prediction date."
        ),
        "evaluation_profile_strategy": (
            "Frozen profiles fitted on completed "
            "training-period journeys only."
        ),
        "warmup_policy": (
            "First seven calendar days used for "
            "historical profiles, not supervised training."
        ),
        "model_training_completed": False,
        "limitations": [
            "Pilot train and route selection used "
            "the full historical period.",
            "Distance features are approximations.",
            "Historical schedules are assumed available "
            "at prediction time.",
            "Prediction pairs within journeys are correlated.",
            "Evaluation uses reported timestamps rather "
            "than independently verified real-time availability.",
        ],
    }

    POLICY_FILE.write_text(
        json.dumps(policy, indent=4),
        encoding="utf-8",
    )

    for path in [
        SUMMARY_FILE,
        HORIZON_FILE,
        TRAIN_FILE,
        AUDIT_FILE,
        POLICY_FILE,
    ]:
        print(f"[CREATED] {path.name}")

    heading("FINAL CHRONOLOGICAL SPLIT SUMMARY")

    print(
        pd.DataFrame(summary).to_string(index=False)
    )


# ============================================================
# 10. MAIN
# ============================================================

def main() -> None:

    heading("REAL RAILWAY CHRONOLOGICAL ML PIPELINE")

    for path in [SOURCE, INVENTORY, CONFIG]:

        require(
            path.is_file(),
            f"Missing input file: {path}",
        )

    source_hash = checksum(SOURCE)

    config = AnalysisConfig.model_validate_json(
        CONFIG.read_text(encoding="utf-8")
    )

    print(f"Configured test days: {config.model.test_days}")
    print(
        "Maximum training rows:",
        config.model.max_train_rows,
    )

    require(
        config.model.test_days == 14,
        "Unexpected test window configuration",
    )

    stops = load_data()

    splits = split_stops(stops)

    train_pairs, train_audit = generate_training_pairs(
        stops,
        splits["train"],
    )

    evaluation, evaluation_audit = (
        generate_evaluation_pairs(
            stops,
            splits,
        )
    )

    datasets = {
        "train": train_pairs,
        "validation": evaluation["validation"],
        "test": evaluation["test"],
    }

    validate_datasets(
        datasets,
        splits,
    )

    save_results(
        datasets,
        splits,
        train_audit + evaluation_audit,
        source_hash,
    )

    require(
        checksum(SOURCE) == source_hash,
        "Prepared source dataset was modified",
    )

    print("\n[PASS] Original prepared dataset unchanged")

    print(
        "\nPHASE 1H.3 CHRONOLOGICAL "
        "FEATURE GENERATION PASSED"
    )


if __name__ == "__main__":
    main()