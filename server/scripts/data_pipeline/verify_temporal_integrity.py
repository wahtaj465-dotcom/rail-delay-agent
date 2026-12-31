
from __future__ import annotations

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

SERVER_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SERVER_ROOT))

from app.analysis.predict import FEATURES
from app.analysis.runtime_features import (
    DEFAULT_NETWORK,
    REAL_NETWORK_SHA256,
)
from app.analysis.saved_forecaster import (
    DEFAULT_MODEL_DIR,
    checksum,
)

DATASETS = SERVER_ROOT / "datasets"
SPLITS = DATASETS / "processed" / "ml_splits"
REPORTS = DATASETS / "reports"
MODEL_DIR = DEFAULT_MODEL_DIR

OUTPUT_DIR = REPORTS / "temporal_integrity"

TRAIN_FILE = SPLITS / "train_pairs.parquet"
VALIDATION_FILE = SPLITS / "validation_pairs.parquet"
TEST_FILE = SPLITS / "test_pairs.parquet"

METADATA_FILE = MODEL_DIR / "model_metadata.json"
PROFILE_FILE = MODEL_DIR / "frozen_profiles.json"

PROFILE_REPORT = REPORTS / "frozen_profile_verification.json"
SPLIT_POLICY = REPORTS / "chronological_split_policy.json"

TRAIN_START = pd.Timestamp("2026-10-14")
VALIDATION_START = pd.Timestamp("2026-11-29")
TEST_START = pd.Timestamp("2026-12-13")
TEST_END_EXCLUSIVE = pd.Timestamp("2026-12-27")

EXPECTED_ROWS = {
    "train": 129892,
    "validation": 35777,
    "test": 34124,
}

EXPECTED_TRAINING_ROWS = 129773
EXPECTED_EXCLUDED_ROWS = 119

JOURNEY_KEYS = ["train_no", "run_date"]

PAIR_KEYS = [
    "train_no",
    "run_date",
    "seq_k",
    "seq_j",
]

TIMESTAMP_COLUMNS = [
    "run_date",
    "prediction_time",
    "target_actual_arrival",
    "target_scheduled_arrival",
    "profile_cutoff",
]

REQUIRED_COLUMNS = {
    *PAIR_KEYS,
    *TIMESTAMP_COLUMNS,
    *FEATURES,
    "origin_station",
    "target_station",
    "arr_delay",
    "split",
}


def heading(message):

    print("\n" + "=" * 75)
    print(message)
    print("=" * 75)


def require(condition, message):

    if not condition:
        raise ValueError(message)


def read_json(path):

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def journey_set(frame):

    return set(
        frame[JOURNEY_KEYS]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )


def load_split(name, path):

    require(
        path.is_file(),
        f"Missing dataset: {path}",
    )

    frame = pd.read_parquet(path)

    require(
        len(frame) == EXPECTED_ROWS[name],
        f"Unexpected row count: {name}",
    )

    missing = REQUIRED_COLUMNS - set(frame.columns)

    require(
        not missing,
        f"Missing columns in {name}: {missing}",
    )

    for column in TIMESTAMP_COLUMNS:

        frame[column] = pd.to_datetime(
            frame[column],
            errors="raise",
        )

        require(
            frame[column].notna().all(),
            f"Missing timestamps: {name}/{column}",
        )

        require(
            frame[column].dt.tz is None,
            f"Unexpected timezone: {name}/{column}",
        )

    require(
        (frame["split"] == name).all(),
        f"Incorrect split labels: {name}",
    )

    require(
        not frame[PAIR_KEYS].isna().any().any(),
        f"Missing pair identifiers: {name}",
    )

    require(
        not frame.duplicated(PAIR_KEYS).any(),
        f"Duplicate prediction pairs: {name}",
    )

    print(f"[PASS] {name}: {len(frame):,} pairs")

    return frame


def verify_date_range(frame, start, end, name):

    require(
        (
            (frame["run_date"] >= start)
            & (frame["run_date"] < end)
        ).all(),
        f"Journey date outside {name} period",
    )


def verify_prediction_timestamps(frame, name):

    require(
        (
            frame["target_actual_arrival"]
            >= frame["prediction_time"]
        ).all(),
        f"Target arrival before prediction: {name}",
    )

    require(
        (
            frame["profile_cutoff"]
            <= frame["prediction_time"]
        ).all(),
        f"Future profile cutoff: {name}",
    )

    require(
        (frame["seq_j"] > frame["seq_k"]).all(),
        f"Invalid downstream sequence: {name}",
    )

    require(
        (
            frame["stops_ahead"]
            == frame["seq_j"] - frame["seq_k"]
        ).all(),
        f"Incorrect prediction horizon: {name}",
    )

    print(
        f"[PASS] Timestamp and sequence checks: {name}"
    )


def verify_features(frame, name):

    features = frame[list(FEATURES)]

    require(
        np.isfinite(
            features.to_numpy(dtype=float)
        ).all(),
        f"Non-finite features: {name}",
    )

    require(
        np.isfinite(
            frame["arr_delay"].to_numpy(dtype=float)
        ).all(),
        f"Non-finite target: {name}",
    )

    calculated_delay = (
        frame["target_actual_arrival"]
        - frame["target_scheduled_arrival"]
    ).dt.total_seconds() / 60.0

    require(
        np.allclose(
            calculated_delay,
            frame["arr_delay"],
            atol=1e-6,
            rtol=0,
        ),
        f"Target delay mismatch: {name}",
    )

    require(
        (frame["km_ahead"] >= -1e-9).all(),
        f"Negative remaining distance: {name}",
    )

    print(f"[PASS] Feature and target checks: {name}")


def summarize_split(name, frame, boundary=None):

    crossing = (
        int(
            (
                frame["target_actual_arrival"]
                >= boundary
            ).sum()
        )
        if boundary is not None
        else None
    )

    return {
        "split": name,
        "pairs": len(frame),
        "journeys": len(journey_set(frame)),
        "trains": int(frame["train_no"].nunique()),
        "journey_start": str(frame["run_date"].min()),
        "journey_end": str(frame["run_date"].max()),
        "earliest_prediction": str(
            frame["prediction_time"].min()
        ),
        "latest_prediction": str(
            frame["prediction_time"].max()
        ),
        "earliest_target_arrival": str(
            frame["target_actual_arrival"].min()
        ),
        "latest_target_arrival": str(
            frame["target_actual_arrival"].max()
        ),
        "labels_crossing_boundary": crossing,
        "targets_before_prediction": int(
            (
                frame["target_actual_arrival"]
                < frame["prediction_time"]
            ).sum()
        ),
        "profiles_after_prediction": int(
            (
                frame["profile_cutoff"]
                > frame["prediction_time"]
            ).sum()
        ),
    }


def main():

    heading("TEMPORAL INTEGRITY VERIFICATION")

    tests = {}

    protected_paths = [
        TRAIN_FILE,
        VALIDATION_FILE,
        TEST_FILE,
        METADATA_FILE,
        PROFILE_FILE,
        MODEL_DIR / "quantile_p50.joblib",
        MODEL_DIR / "quantile_p90.joblib",
        PROFILE_REPORT,
        SPLIT_POLICY,
        DEFAULT_NETWORK,
    ]

    original_hashes = {
        path: checksum(path)
        for path in protected_paths
    }

    metadata = read_json(METADATA_FILE)
    profile = read_json(PROFILE_FILE)
    profile_report = read_json(PROFILE_REPORT)
    split_policy = read_json(SPLIT_POLICY)

    # STEP 1: Load datasets.

    heading("STEP 1: LOAD CHRONOLOGICAL DATASETS")

    train = load_split("train", TRAIN_FILE)

    validation = load_split(
        "validation",
        VALIDATION_FILE,
    )

    test = load_split("test", TEST_FILE)

    frames = {
        "train": train,
        "validation": validation,
        "test": test,
    }

    tests["dataset_schema_and_counts"] = True

    # STEP 2: Verify journey date boundaries.

    heading("STEP 2: VERIFY CHRONOLOGICAL BOUNDARIES")

    verify_date_range(
        train,
        TRAIN_START,
        VALIDATION_START,
        "train",
    )

    verify_date_range(
        validation,
        VALIDATION_START,
        TEST_START,
        "validation",
    )

    verify_date_range(
        test,
        TEST_START,
        TEST_END_EXCLUSIVE,
        "test",
    )

    tests["chronological_boundaries"] = True

    print("[PASS] All journey date boundaries")

    # STEP 3: Verify journey separation.

    heading("STEP 3: VERIFY JOURNEY SEPARATION")

    journey_sets = {
        name: journey_set(frame)
        for name, frame in frames.items()
    }

    overlap_report = []

    for left, right in combinations(frames, 2):

        overlap = journey_sets[left].intersection(
            journey_sets[right]
        )

        require(
            not overlap,
            f"Journey overlap: {left}/{right}",
        )

        overlap_report.append({
            "left_split": left,
            "right_split": right,
            "overlapping_journeys": len(overlap),
        })

        print(
            f"[PASS] {left}/{right}: "
            f"{len(overlap)} overlapping journeys"
        )

    tests["journey_separation"] = True

    # STEP 4: Verify training label cutoff.

    heading("STEP 4: VERIFY TRAINING LABEL CUTOFF")

    cutoff = pd.Timestamp(
        metadata["training_label_cutoff"]
    )

    require(
        cutoff == VALIDATION_START,
        "Unexpected training label cutoff",
    )

    excluded = train[
        train["target_actual_arrival"] >= cutoff
    ].copy()

    eligible = train[
        train["target_actual_arrival"] < cutoff
    ].copy()

    require(
        len(excluded) == EXPECTED_EXCLUDED_ROWS,
        "Unexpected excluded training row count",
    )

    require(
        len(eligible) == EXPECTED_TRAINING_ROWS,
        "Unexpected eligible training row count",
    )

    require(
        len(eligible) == metadata["training_rows"],
        "Training metadata row count mismatch",
    )

    require(
        (eligible["prediction_time"] < cutoff).all(),
        "Eligible training prediction after cutoff",
    )

    require(
        (
            eligible["target_actual_arrival"]
            < cutoff
        ).all(),
        "Eligible training label after cutoff",
    )

    tests["training_label_cutoff"] = True

    print(f"Original training pairs: {len(train):,}")
    print(f"Excluded late labels: {len(excluded):,}")
    print(f"Eligible training pairs: {len(eligible):,}")
    print("[PASS] Training cutoff and metadata counts")

    # STEP 5: Verify validation-to-test boundary.

    heading("STEP 5: VERIFY VALIDATION LABEL CUTOFF")

    validation_crossing = validation[
        validation["target_actual_arrival"]
        >= TEST_START
    ].copy()

    require(
        validation_crossing.empty,
        "Validation labels cross into test period",
    )

    require(
        (
            validation["prediction_time"]
            < TEST_START
        ).all(),
        "Validation predictions cross test boundary",
    )

    require(
        len(validation) == metadata["validation_rows"],
        "Validation metadata row count mismatch",
    )

    tests["validation_label_cutoff"] = True

    print(
        "Validation labels crossing test boundary: "
        f"{len(validation_crossing):,}"
    )

    print("[PASS] Validation label cutoff")

    # STEP 6: Verify timestamps.

    heading("STEP 6: VERIFY PREDICTION TIMESTAMPS")

    for name, frame in frames.items():

        verify_prediction_timestamps(
            frame,
            name,
        )

    tests["prediction_timestamp_consistency"] = True

    # STEP 7: Verify historical profile cutoffs.

    heading("STEP 7: VERIFY PROFILE CUTOFFS")

    require(
        (
            train["profile_cutoff"]
            == train["run_date"]
        ).all(),
        "Training daily profile cutoff mismatch",
    )

    require(
        pd.Timestamp(profile["profile_cutoff"])
        == VALIDATION_START,
        "Frozen profile cutoff mismatch",
    )

    for name in ["validation", "test"]:

        require(
            (
                frames[name]["profile_cutoff"]
                == VALIDATION_START
            ).all(),
            f"Frozen cutoff mismatch: {name}",
        )

        print(
            f"[PASS] Frozen profile cutoff: {name}"
        )

    tests["profile_cutoffs"] = True

    # STEP 8: Verify feature schema.

    heading("STEP 8: VERIFY FEATURE SCHEMA")

    expected_features = list(FEATURES)

    require(
        metadata["features"] == expected_features,
        "Model feature schema mismatch",
    )

    require(
        profile["features"] == expected_features,
        "Profile feature schema mismatch",
    )

    require(
        split_policy["features"] == expected_features,
        "Split policy feature schema mismatch",
    )

    require(
        metadata["target"] == "arr_delay",
        "Unexpected model target",
    )

    prohibited_features = {
        "arr_delay",
        "target_actual_arrival",
        "act_arr",
        "act_dep",
        "target_delay",
    }

    require(
        not prohibited_features.intersection(
            expected_features
        ),
        "Target or future timestamp in feature schema",
    )

    for name, frame in frames.items():

        verify_features(frame, name)

    tests["feature_schema_and_targets"] = True

    print("[PASS] Explicit target excluded from features")

    # STEP 9: Verify source and artifact checksums.

    heading("STEP 9: VERIFY ARTIFACT CHECKSUMS")

    for filename, expected in (
        metadata["artifact_checksums"].items()
    ):

        require(
            checksum(MODEL_DIR / filename) == expected,
            f"Model checksum mismatch: {filename}",
        )

        print(f"[PASS] Model artifact: {filename}")

    for path in [TRAIN_FILE, VALIDATION_FILE]:

        expected = [
            value
            for key, value
            in metadata["source_checksums"].items()
            if key.replace("\\", "/").endswith(
                "/" + path.name
            )
        ]

        require(
            len(expected) == 1,
            f"Missing source checksum: {path.name}",
        )

        require(
            checksum(path) == expected[0],
            f"Source checksum mismatch: {path.name}",
        )

        print(f"[PASS] Source dataset: {path.name}")

    require(
        checksum(METADATA_FILE)
        == profile["model_metadata_sha256"],
        "Frozen profile model binding mismatch",
    )

    require(
        checksum(DEFAULT_NETWORK)
        == REAL_NETWORK_SHA256,
        "Network checksum mismatch",
    )

    require(
        checksum(PROFILE_FILE)
        == profile_report["profile_sha256"],
        "Frozen profile checksum mismatch",
    )

    tests["artifact_checksum_validation"] = True

    print("[PASS] Network and frozen profile binding")

    # STEP 10: Verify frozen feature parity report.

    heading("STEP 10: VERIFY FROZEN PROFILE REPORT")

    require(
        profile_report["status"] == "passed",
        "Frozen profile verification did not pass",
    )

    for name in ["validation", "test"]:

        result = profile_report[
            f"{name}_verification"
        ]

        require(
            result["feature_parity_passed"],
            f"Feature parity failed: {name}",
        )

        require(
            result["rows"] == len(frames[name]),
            f"Feature parity count mismatch: {name}",
        )

        differences = result[
            "maximum_feature_differences"
        ]

        require(
            set(differences) == set(FEATURES),
            f"Incomplete feature parity report: {name}",
        )

        require(
            all(
                value == 0.0
                for value in differences.values()
            ),
            f"Feature differences detected: {name}",
        )

        print(f"[PASS] Recorded feature parity: {name}")

    require(
        profile_report["total_verified_pairs"]
        == len(validation) + len(test),
        "Total frozen profile pair count mismatch",
    )

    tests["frozen_profile_report"] = True

    # STEP 11: Verify protected files unchanged.

    heading("STEP 11: VERIFY ORIGINAL FILE INTEGRITY")

    for path, expected in original_hashes.items():

        require(
            checksum(path) == expected,
            f"Protected file changed: {path.name}",
        )

        print(f"[PASS] Unchanged: {path.name}")

    tests["original_files_unchanged"] = True

    # STEP 12: Generate reports.

    heading("STEP 12: GENERATE AUDIT REPORTS")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    summaries = [
        summarize_split(
            "train",
            train,
            VALIDATION_START,
        ),
        summarize_split(
            "eligible_train",
            eligible,
            VALIDATION_START,
        ),
        summarize_split(
            "validation",
            validation,
            TEST_START,
        ),
        summarize_split(
            "test",
            test,
        ),
    ]

    pd.DataFrame(summaries).to_csv(
        OUTPUT_DIR / "temporal_split_summary.csv",
        index=False,
    )

    pd.DataFrame(overlap_report).to_csv(
        OUTPUT_DIR / "journey_overlap_audit.csv",
        index=False,
    )

    excluded.to_csv(
        OUTPUT_DIR / "excluded_training_labels.csv",
        index=False,
    )

    validation_crossing.to_csv(
        OUTPUT_DIR / "validation_boundary_violations.csv",
        index=False,
    )

    limitations = [
        (
            "Pilot train and canonical route selection "
            "used the full historical period."
        ),
        (
            "Historical timetable availability at each "
            "prediction time is assumed."
        ),
        (
            "Actual event timestamps do not prove when "
            "records became available to the system."
        ),
        (
            "Daily historical dataset publication delays "
            "are not simulated in this evaluation."
        ),
        (
            "Distance features use approximate route "
            "distances rather than verified rail distances."
        ),
        (
            "Prediction pairs within the same journey "
            "are statistically correlated."
        ),
        (
            "Feature schema checks do not independently "
            "prove every feature's historical provenance."
        ),
        (
            "Training row counts and source checksums "
            "corroborate the recorded training policy, "
            "but do not independently reconstruct fitting."
        ),
        (
            "The final test period has already been "
            "evaluated and must not be reused for tuning."
        ),
        (
            "Frozen profile parity is verified from the "
            "existing report, not recomputed by this audit."
        ),
    ]

    summary = {
        "status": "passed",
        "model_version": metadata["model_version"],
        "tests_passed": len(tests),
        "tests": tests,
        "training_pairs_before_filter": len(train),
        "excluded_training_labels": len(excluded),
        "eligible_training_pairs": len(eligible),
        "validation_pairs": len(validation),
        "test_pairs": len(test),
        "validation_labels_crossing_test_boundary": (
            len(validation_crossing)
        ),
        "training_label_cutoff": str(cutoff),
        "test_period_start": str(TEST_START),
        "frozen_profile_cutoff": (
            profile["profile_cutoff"]
        ),
        "frozen_profile_verified_pairs": (
            profile_report["total_verified_pairs"]
        ),
        "protected_files_unchanged": True,
        "timestamp_boundary_checks_passed": True,
        "feature_schema_checks_passed": True,
        "complete_leakage_freedom_claimed": False,
        "models_retrained": False,
        "datasets_regenerated": False,
        "live_verified": False,
        "production_deployed": False,
        "limitations": limitations,
    }

    output_file = (
        OUTPUT_DIR
        / "temporal_integrity_summary.json"
    )

    output_file.write_text(
        json.dumps(
            summary,
            indent=4,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    heading("FINAL TEMPORAL INTEGRITY SUMMARY")

    print(json.dumps(summary, indent=4))

    print(
        "\nPHASE 1H.8B.4 "
        "TEMPORAL INTEGRITY VERIFICATION PASSED"
    )


if __name__ == "__main__":
    main()
