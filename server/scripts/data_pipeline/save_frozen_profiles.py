
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SERVER_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SERVER_ROOT))

from build_training_splits import completed_history

from app.analysis.predict import (
    FEATURES,
    Profiles,
    build_pairs,
)
from app.analysis.saved_forecaster import (
    SavedQuantileForecaster,
    checksum,
)

SOURCE = (
    SERVER_ROOT
    / "datasets"
    / "processed"
    / "prepared_training_stops.parquet"
)

SPLITS = (
    SERVER_ROOT
    / "datasets"
    / "processed"
    / "ml_splits"
)

MODEL_DIR = (
    SERVER_ROOT
    / "datasets"
    / "models"
    / "real_pilot_v1"
)

REPORTS = SERVER_ROOT / "datasets" / "reports"

OUTPUT = MODEL_DIR / "frozen_profiles.json"

REPORT = REPORTS / "frozen_profile_verification.json"

CUTOFF = pd.Timestamp("2026-11-29 00:00:00")

KEYS = [
    "train_no",
    "run_date",
    "seq_k",
    "seq_j",
]

EXPECTED_HISTORY_ROWS = 20681
EXPECTED_HISTORY_JOURNEYS = 1484
EXPECTED_VALIDATION_ROWS = 35777
EXPECTED_TEST_ROWS = 34124


def heading(title):

    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)


def require(condition, message):

    if not condition:
        raise ValueError(message)


def serialize_profiles(profiles):

    return {
        "station_month": [
            {
                "station": str(station),
                "month": int(month),
                "value": float(value),
            }
            for (station, month), value
            in sorted(profiles.station_month.items())
        ],

        "station_hour": [
            {
                "station": str(station),
                "hour": int(hour),
                "value": float(value),
            }
            for (station, hour), value
            in sorted(profiles.station_hour.items())
        ],

        "station": {
            str(key): float(value)
            for key, value
            in sorted(profiles.station.items())
        },

        "train": {
            str(key): float(value)
            for key, value
            in sorted(profiles.train.items())
        },
    }


def deserialize_profiles(data):

    return Profiles(

        station_month={
            (row["station"], int(row["month"])):
                float(row["value"])
            for row in data["station_month"]
        },

        station_hour={
            (row["station"], int(row["hour"])):
                float(row["value"])
            for row in data["station_hour"]
        },

        station={
            str(key): float(value)
            for key, value
            in data["station"].items()
        },

        train={
            str(key): float(value)
            for key, value
            in data["train"].items()
        },
    )


def verify_split(
    name,
    stops,
    profiles,
    expected_rows,
):

    heading(f"VERIFY {name.upper()} FEATURE PARITY")

    reference = pd.read_parquet(
        SPLITS / f"{name}_pairs.parquet"
    )

    require(
        len(reference) == expected_rows,
        f"Unexpected {name} reference count",
    )

    require(
        (
            pd.to_datetime(reference["profile_cutoff"])
            == CUTOFF
        ).all(),
        f"Unexpected {name} profile cutoff",
    )

    journey_keys = reference[
        ["train_no", "run_date"]
    ].drop_duplicates()

    current = stops.merge(
        journey_keys,
        on=["train_no", "run_date"],
        how="inner",
        validate="many_to_one",
    )

    current = current.sort_values(
        ["train_no", "run_date", "seq"]
    ).reset_index(drop=True)

    generated = build_pairs(
        current,
        profiles,
    )

    generated = generated[
        generated["arr_delay"].notna()
    ].copy()

    require(
        not generated.duplicated(KEYS).any(),
        "Duplicate generated prediction pairs",
    )

    require(
        len(generated) == len(reference),
        f"{name}: prediction count mismatch",
    )

    merged = reference[
        KEYS + FEATURES
    ].merge(
        generated[KEYS + FEATURES],
        on=KEYS,
        how="inner",
        suffixes=("_reference", "_generated"),
        validate="one_to_one",
    )

    require(
        len(merged) == expected_rows,
        "Prediction key reconciliation failed",
    )

    differences = {}

    for feature in FEATURES:

        expected = merged[
            f"{feature}_reference"
        ].to_numpy(dtype=float)

        observed = merged[
            f"{feature}_generated"
        ].to_numpy(dtype=float)

        require(
            np.isfinite(observed).all(),
            f"Invalid feature: {feature}",
        )

        np.testing.assert_allclose(
            observed,
            expected,
            rtol=0,
            atol=1e-9,
        )

        difference = float(
            np.max(np.abs(observed - expected))
        )

        differences[feature] = difference

        print(
            f"[PASS] {feature}: "
            f"max difference = {difference:.12f}"
        )

    print(f"Verified prediction pairs: {len(merged):,}")

    return {
        "rows": len(merged),
        "maximum_feature_differences": differences,
        "feature_parity_passed": True,
    }


def main():

    heading("FROZEN HISTORICAL PROFILE GENERATION")

    forecaster = SavedQuantileForecaster(
        MODEL_DIR
    )

    forecaster.load()

    protected_paths = [
        SOURCE,
        forecaster.metadata_path,
        forecaster.p50_path,
        forecaster.p90_path,
        SPLITS / "validation_pairs.parquet",
        SPLITS / "test_pairs.parquet",
    ]

    original_hashes = {
        str(path): checksum(path)
        for path in protected_paths
    }

    require(
        pd.Timestamp(
            forecaster.metadata["training_label_cutoff"]
        ) == CUTOFF,
        "Model cutoff does not match profile cutoff",
    )

    # --------------------------------------------------------
    # 1. LOAD PREPARED HISTORICAL RECORDS
    # --------------------------------------------------------

    heading("STEP 1: LOAD HISTORICAL DATA")

    stops = pd.read_parquet(SOURCE)

    stops["train_no"] = stops["train_no"].astype(str)

    stops["run_date"] = pd.to_datetime(
        stops["run_date"]
    ).dt.normalize()

    stops = stops.sort_values(
        ["train_no", "run_date", "seq"]
    ).reset_index(drop=True)

    print(f"Total stop records: {len(stops):,}")
    print(f"Profile cutoff: {CUTOFF}")

    # --------------------------------------------------------
    # 2. SELECT COMPLETED HISTORICAL JOURNEYS
    # --------------------------------------------------------

    heading("STEP 2: SELECT ELIGIBLE HISTORY")

    history = completed_history(
        stops,
        cutoff=CUTOFF,
    )

    journey_count = len(
        history[
            ["train_no", "run_date"]
        ].drop_duplicates()
    )

    require(
        len(history) == EXPECTED_HISTORY_ROWS,
        "Historical profile row count mismatch",
    )

    require(
        journey_count == EXPECTED_HISTORY_JOURNEYS,
        "Historical profile journey count mismatch",
    )

    require(
        (history["run_date"] < CUTOFF).all(),
        "Future records found in historical profiles",
    )

    timestamp_columns = [
        "sched_arr",
        "sched_dep",
        "act_arr",
        "act_dep",
    ]

    latest_timestamp = history[
        timestamp_columns
    ].max().max()

    require(
        latest_timestamp < CUTOFF,
        "Future timestamps found in profile history",
    )

    print(f"Eligible records: {len(history):,}")
    print(f"Eligible journeys: {journey_count:,}")
    print(f"Trains: {history['train_no'].nunique()}")
    print(f"Stations: {history['station'].nunique()}")
    print(f"Latest historical timestamp: {latest_timestamp}")

    print("[PASS] Historical cutoff verified")

    # --------------------------------------------------------
    # 3. FIT HISTORICAL PROFILES
    # --------------------------------------------------------

    heading("STEP 3: FIT FROZEN PROFILES")

    profiles = Profiles.fit(history)

    profile_data = serialize_profiles(profiles)

    counts = {
        "station_month": len(profiles.station_month),
        "station_hour": len(profiles.station_hour),
        "station": len(profiles.station),
        "train": len(profiles.train),
    }

    for name, count in counts.items():

        require(
            count > 0,
            f"Empty profile group: {name}",
        )

        print(f"{name}: {count:,}")

    payload = {
        "schema_version": 1,
        "model_version": forecaster.model_version,
        "profile_cutoff": str(CUTOFF),
        "timezone": "Asia/Kolkata",
        "strategy": "frozen_completed_journeys",
        "history_records": len(history),
        "history_journeys": journey_count,
        "history_first_date": str(
            history["run_date"].min().date()
        ),
        "history_last_date": str(
            history["run_date"].max().date()
        ),
        "source_sha256": original_hashes[str(SOURCE)],
        "model_metadata_sha256": original_hashes[
            str(forecaster.metadata_path)
        ],
        "features": list(FEATURES),
        "profile_counts": counts,
        "profiles": profile_data,
    }

    # Verify JSON serialization before writing.
    serialized = json.dumps(
        payload,
        indent=2,
        allow_nan=False,
    )

    restored = deserialize_profiles(
        json.loads(serialized)["profiles"]
    )

    require(
        restored.station_month == profiles.station_month,
        "Station-month serialization mismatch",
    )

    require(
        restored.station_hour == profiles.station_hour,
        "Station-hour serialization mismatch",
    )

    require(
        restored.station == profiles.station,
        "Station serialization mismatch",
    )

    require(
        restored.train == profiles.train,
        "Train serialization mismatch",
    )

    print("[PASS] Profile serialization round-trip")

    # --------------------------------------------------------
    # 4. VERIFY FEATURE PARITY
    # --------------------------------------------------------

    validation_result = verify_split(
        "validation",
        stops,
        restored,
        EXPECTED_VALIDATION_ROWS,
    )

    test_result = verify_split(
        "test",
        stops,
        restored,
        EXPECTED_TEST_ROWS,
    )

    # --------------------------------------------------------
    # 5. VERIFY ORIGINAL ARTIFACT INTEGRITY
    # --------------------------------------------------------

    heading("STEP 5: VERIFY ORIGINAL ARTIFACTS")

    for path in protected_paths:

        require(
            checksum(path) == original_hashes[str(path)],
            f"Original artifact modified: {path}",
        )

        print(f"[PASS] Unchanged: {path.name}")

    # --------------------------------------------------------
    # 6. SAVE FROZEN PROFILE ARTIFACT
    # --------------------------------------------------------

    heading("STEP 6: SAVE FROZEN PROFILE ARTIFACT")

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = OUTPUT.with_suffix(".json.tmp")

    temporary.write_text(
        serialized,
        encoding="utf-8",
    )

    temporary.replace(OUTPUT)

    profile_hash = checksum(OUTPUT)

    print(f"[CREATED] {OUTPUT.name}")
    print(f"File size: {OUTPUT.stat().st_size:,} bytes")
    print(f"SHA256: {profile_hash}")

    summary = {
        "status": "passed",
        "model_version": forecaster.model_version,
        "profile_cutoff": str(CUTOFF),
        "historical_stop_records": len(history),
        "historical_journeys": journey_count,
        "profile_counts": counts,
        "profile_artifact": str(OUTPUT),
        "profile_sha256": profile_hash,
        "validation_verification": validation_result,
        "test_verification": test_result,
        "total_verified_pairs": (
            validation_result["rows"]
            + test_result["rows"]
        ),
        "serialization_roundtrip_passed": True,
        "original_artifacts_unchanged": True,
        "models_retrained": False,
        "runtime_timetable_verified": False,
        "production_deployed": False,
    }

    REPORTS.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT.write_text(
        json.dumps(summary, indent=4),
        encoding="utf-8",
    )

    print(f"[CREATED] {REPORT.name}")

    heading("FINAL FROZEN PROFILE SUMMARY")

    print("[PASS] Historical cutoff verified")
    print("[PASS] Frozen profiles generated")
    print("[PASS] JSON serialization verified")
    print("[PASS] Validation feature parity")
    print("[PASS] Test feature parity")
    print("[PASS] Original artifacts unchanged")

    print(
        "\nPHASE 1H.7C.1 FROZEN PROFILE GENERATION PASSED"
    )


if __name__ == "__main__":
    main()
