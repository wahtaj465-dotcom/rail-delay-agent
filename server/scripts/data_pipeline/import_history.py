from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
from sqlalchemy import func, select, text


# ============================================================
# 1. PROJECT PATHS
# ============================================================

SERVER_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(SERVER_ROOT))

from app.analysis.dataset import RAW_COLUMNS, read_history_csv
from app.core.catalog import Network
from app.db.models import RunStop, LiveEvent
from app.db.session import (
    build_engine,
    build_session_factory,
    create_schema,
    session_scope,
)
from app.services.history import HistoryService


DATASETS_DIR = SERVER_ROOT / "datasets"
PROCESSED_DIR = DATASETS_DIR / "processed"
REPORTS_DIR = DATASETS_DIR / "reports"

HISTORY_FILE = PROCESSED_DIR / "real_history.csv.gz"
AUDIT_FILE = PROCESSED_DIR / "real_history_audit.parquet"

NETWORK_FILE = SERVER_ROOT / "app" / "config" / "network_real.json"

DEMO_DB = SERVER_ROOT / "data" / "rail.db"

REAL_DATA_DIR = SERVER_ROOT / "data_real"
REAL_DB = REAL_DATA_DIR / "rail.db"

SUMMARY_FILE = REPORTS_DIR / "database_import_summary.csv"
TRAIN_REPORT_FILE = REPORTS_DIR / "database_train_summary.csv"
VALIDATION_FILE = REPORTS_DIR / "database_validation.json"

KEY_COLUMNS = ["train_no", "run_date", "seq"]

TIME_COLUMNS = [
    "run_date",
    "sched_arr",
    "act_arr",
    "sched_dep",
    "act_dep",
]

EXPECTED = {
    "records": 30999,
    "trains": 30,
    "stations": 269,
    "journeys": 2249,
    "actual_arrivals": 28448,
    "actual_departures": 28438,
    "first_date": "2026-10-07",
    "last_date": "2026-12-26",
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
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(block)

    return sha.hexdigest()


def demo_database_snapshot() -> dict:
    """
    Record checksums of the demo database and its SQLite
    sidecar files without opening a database connection.
    """

    result = {}

    for suffix in ["", "-wal", "-shm"]:
        path = Path(str(DEMO_DB) + suffix)

        if path.exists():
            result[path.name] = checksum(path)

    return result


def normalize_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize database and CSV representations before
    performing exact record-by-record comparison.
    """

    out = frame[RAW_COLUMNS].copy()

    for column in TIME_COLUMNS:
        out[column] = pd.to_datetime(
            out[column],
            errors="raise",
        ).astype("datetime64[ns]")

    out["run_date"] = out["run_date"].dt.normalize()

    out["train_no"] = out["train_no"].astype(str)
    out["station"] = out["station"].astype(str)
    out["seq"] = out["seq"].astype(int)

    return (
        out.sort_values(KEY_COLUMNS)
        .reset_index(drop=True)
    )


def calculate_metrics(frame: pd.DataFrame) -> dict:
    return {
        "records": int(len(frame)),
        "trains": int(frame["train_no"].nunique()),
        "stations": int(frame["station"].nunique()),
        "journeys": int(
            frame[["train_no", "run_date"]]
            .drop_duplicates()
            .shape[0]
        ),
        "actual_arrivals": int(frame["act_arr"].notna().sum()),
        "actual_departures": int(frame["act_dep"].notna().sum()),
        "first_date": frame["run_date"].min().strftime("%Y-%m-%d"),
        "last_date": frame["run_date"].max().strftime("%Y-%m-%d"),
    }


def validate_expected_metrics(metrics: dict) -> None:
    for key, expected in EXPECTED.items():
        actual = metrics[key]

        require(
            actual == expected,
            f"{key}: expected {expected}, received {actual}",
        )

        print(f"[PASS] {key}: {actual}")


# ============================================================
# 3. INPUT VALIDATION
# ============================================================

def validate_inputs() -> None:
    heading("STEP 1: INPUT FILE VALIDATION")

    for path in [
        HISTORY_FILE,
        AUDIT_FILE,
        NETWORK_FILE,
        DEMO_DB,
    ]:
        require(path.is_file(), f"Missing required file: {path}")

        print(f"[PASS] {path.name}")
        print(f"       Size: {path.stat().st_size:,} bytes")

    require(
        REAL_DB.resolve() != DEMO_DB.resolve(),
        "Real database points to the demo database!",
    )

    if REAL_DB.exists():
        require(
            not REAL_DB.samefile(DEMO_DB),
            "Real and demo database refer to the same file!",
        )

    REAL_DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("\n[PASS] Real and demo database paths are isolated")


# ============================================================
# 4. NETWORK AND HISTORY VALIDATION
# ============================================================

def load_network() -> Network:
    heading("STEP 2: REAL NETWORK VALIDATION")

    payload = json.loads(
        NETWORK_FILE.read_text(encoding="utf-8")
    )

    network = Network.model_validate(payload)

    require(
        len(network.by_number) == EXPECTED["trains"],
        "Unexpected network train count",
    )

    require(
        len(network.by_code) == EXPECTED["stations"],
        "Unexpected network station count",
    )

    print(f"Network trains   : {len(network.by_number)}")
    print(f"Network stations : {len(network.by_code)}")

    print("[PASS] Real network schema is valid")

    return network


def load_history(network: Network) -> pd.DataFrame:
    heading("STEP 3: HISTORICAL DATA VALIDATION")

    frame = normalize_frame(
        read_history_csv(HISTORY_FILE)
    )

    require(
        not frame[KEY_COLUMNS + ["station"]].isna().any().any(),
        "Missing historical identifiers",
    )

    duplicates = int(
        frame.duplicated(KEY_COLUMNS).sum()
    )

    require(
        duplicates == 0,
        f"Found {duplicates} duplicate historical stop keys",
    )

    unknown_trains = (
        set(frame["train_no"]) - set(network.by_number)
    )

    unknown_stations = (
        set(frame["station"]) - set(network.by_code)
    )

    require(
        not unknown_trains,
        f"Unknown trains: {unknown_trains}",
    )

    require(
        not unknown_stations,
        f"Unknown stations: {unknown_stations}",
    )

    for (train_no, run_date), journey in frame.groupby(
        ["train_no", "run_date"],
        sort=False,
    ):
        journey = journey.sort_values("seq")

        expected_sequence = list(range(len(journey)))

        require(
            journey["seq"].tolist() == expected_sequence,
            f"Invalid sequence: {train_no}, {run_date}",
        )

        expected_route = network.by_number[train_no].codes

        require(
            journey["station"].tolist() == expected_route,
            f"Route mismatch: {train_no}, {run_date}",
        )

    metrics = calculate_metrics(frame)

    validate_expected_metrics(metrics)

    print("[PASS] No duplicate stop keys")
    print("[PASS] No unknown trains or stations")
    print("[PASS] All journeys match canonical network routes")

    return frame


# ============================================================
# 5. DATABASE READBACK
# ============================================================

def read_database(session_factory) -> pd.DataFrame:
    columns = [
        RunStop.run_date,
        RunStop.train_no,
        RunStop.seq,
        RunStop.station,
        RunStop.sched_arr,
        RunStop.act_arr,
        RunStop.sched_dep,
        RunStop.act_dep,
    ]

    with session_scope(session_factory) as session:
        rows = session.execute(
            select(*columns)
        ).all()

    frame = pd.DataFrame(
        rows,
        columns=RAW_COLUMNS,
    )

    return normalize_frame(frame)


def compare_records(
    expected: pd.DataFrame,
    actual: pd.DataFrame,
) -> None:

    pd.testing.assert_frame_equal(
        expected,
        actual,
        check_dtype=False,
        check_exact=True,
    )

    print("[PASS] Exact record-by-record comparison")


# ============================================================
# 6. DATABASE INTEGRITY VALIDATION
# ============================================================

def validate_database(
    engine,
    session_factory,
    expected_frame: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:

    heading("STEP 6: DATABASE INTEGRITY VALIDATION")

    actual_frame = read_database(session_factory)

    metrics = calculate_metrics(actual_frame)

    validate_expected_metrics(metrics)

    duplicates = int(
        actual_frame.duplicated(KEY_COLUMNS).sum()
    )

    require(
        duplicates == 0,
        f"Database contains {duplicates} duplicate records",
    )

    compare_records(expected_frame, actual_frame)

    with session_scope(session_factory) as session:

        live_events = int(
            session.scalar(
                select(func.count(LiveEvent.id))
            ) or 0
        )

        sources = session.scalars(
            select(RunStop.source).distinct()
        ).all()

    require(
        live_events == 0,
        "Unexpected live events in real historical database",
    )

    require(
        set(sources) == {"history"},
        f"Unexpected history source values: {sources}",
    )

    with engine.connect() as connection:

        integrity = connection.execute(
            text("PRAGMA integrity_check")
        ).scalars().all()

        foreign_key_errors = connection.execute(
            text("PRAGMA foreign_key_check")
        ).all()

    require(
        integrity == ["ok"],
        f"SQLite integrity check failed: {integrity}",
    )

    require(
        not foreign_key_errors,
        f"Foreign key violations: {foreign_key_errors}",
    )

    metrics["duplicate_records"] = duplicates
    metrics["live_events"] = live_events
    metrics["sqlite_integrity"] = "ok"
    metrics["foreign_key_errors"] = len(foreign_key_errors)
    metrics["record_comparison_passed"] = True

    print("[PASS] SQLite integrity check")
    print("[PASS] No duplicate records")
    print("[PASS] No foreign key violations")
    print("[PASS] No simulated live events")
    print("[PASS] Historical source values verified")

    return actual_frame, metrics


# ============================================================
# 7. REPORT GENERATION
# ============================================================

def generate_reports(
    frame: pd.DataFrame,
    metrics: dict,
    validation: dict,
) -> None:

    heading("STEP 8: REPORT GENERATION")

    summary = pd.DataFrame(
        [
            {"metric": key, "value": value}
            for key, value in metrics.items()
        ]
    )

    summary.to_csv(
        SUMMARY_FILE,
        index=False,
    )

    report = frame.copy()

    report["arrival_observed"] = report["act_arr"].notna()
    report["departure_observed"] = report["act_dep"].notna()

    report["arrival_applicable"] = report["sched_arr"].notna()
    report["departure_applicable"] = report["sched_dep"].notna()

    train_summary = (
        report.groupby("train_no", as_index=False)
        .agg(
            stop_records=("seq", "size"),
            journeys=("run_date", "nunique"),
            stations=("station", "nunique"),
            first_date=("run_date", "min"),
            last_date=("run_date", "max"),
            observed_arrivals=("arrival_observed", "sum"),
            observed_departures=("departure_observed", "sum"),
            applicable_arrivals=("arrival_applicable", "sum"),
            applicable_departures=("departure_applicable", "sum"),
        )
    )

    train_summary["arrival_coverage_pct"] = (
        100
        * train_summary["observed_arrivals"]
        / train_summary["applicable_arrivals"]
    ).round(4)

    train_summary["departure_coverage_pct"] = (
        100
        * train_summary["observed_departures"]
        / train_summary["applicable_departures"]
    ).round(4)

    train_summary.to_csv(
        TRAIN_REPORT_FILE,
        index=False,
    )

    VALIDATION_FILE.write_text(
        json.dumps(validation, indent=4),
        encoding="utf-8",
    )

    for path in [
        SUMMARY_FILE,
        TRAIN_REPORT_FILE,
        VALIDATION_FILE,
    ]:
        print(f"[CREATED] {path.name}")


# ============================================================
# 8. MAIN DATABASE IMPORT PIPELINE
# ============================================================

def main() -> None:

    heading("REAL RAILWAY HISTORICAL DATABASE IMPORT")

    validate_inputs()

    demo_before = demo_database_snapshot()

    history_before = checksum(HISTORY_FILE)
    audit_before = checksum(AUDIT_FILE)
    network_before = checksum(NETWORK_FILE)

    network = load_network()

    expected_frame = load_history(network)

    heading("STEP 4: REAL DATABASE INITIALIZATION")

    database_url = f"sqlite:///{REAL_DB.as_posix()}"

    print(f"Database path: {REAL_DB}")

    engine = build_engine(database_url)

    try:

        create_schema(engine)

        session_factory = build_session_factory(engine)

        history_service = HistoryService(
            session_factory,
            network,
        )

        existing_count = history_service.count()

        print(f"Existing historical records: {existing_count}")

        with session_scope(session_factory) as session:
            existing_live_events = int(
                session.scalar(
                    select(func.count(LiveEvent.id))
                ) or 0
            )

        require(
            existing_live_events == 0,
            "Existing database contains live events. "
            "Import stopped to protect existing data.",
        )

        if existing_count > 0:

            require(
                existing_count == EXPECTED["records"],
                "Existing database has unexpected or partial data. "
                "Import stopped without replacing records.",
            )

            existing_frame = read_database(session_factory)

            compare_records(
                expected_frame,
                existing_frame,
            )

            print("[PASS] Existing database matches input dataset")

        heading("STEP 5: HISTORICAL RECORD IMPORT")

        import_report = history_service.import_file(
            HISTORY_FILE,
            replace=False,
        )

        print(
            json.dumps(
                import_report.model_dump(),
                indent=4,
            )
        )

        expected_inserted = (
            EXPECTED["records"] if existing_count == 0 else 0
        )

        require(
            import_report.inserted == expected_inserted,
            "Unexpected number of inserted records",
        )

        require(
            import_report.skipped_unknown == 0,
            "Importer skipped unknown records",
        )

        actual_frame, metrics = validate_database(
            engine,
            session_factory,
            expected_frame,
        )

        heading("STEP 7: REPEAT IMPORT AND DUPLICATE TEST")

        count_before = history_service.count()

        repeat_report = history_service.import_file(
            HISTORY_FILE,
            replace=False,
        )

        count_after = history_service.count()

        print(f"Records before repeat : {count_before}")
        print(f"Records inserted      : {repeat_report.inserted}")
        print(f"Records after repeat  : {count_after}")

        require(
            repeat_report.inserted == 0,
            "Repeat import inserted duplicate records",
        )

        require(
            repeat_report.skipped_unknown == 0,
            "Repeat import skipped unknown records",
        )

        require(
            count_before == count_after,
            "Database count changed during repeat import",
        )

        compare_records(
            expected_frame,
            read_database(session_factory),
        )

        print("[PASS] Repeat import is idempotent")

        metrics["records_inserted_this_run"] = import_report.inserted
        metrics["repeat_import_inserted"] = repeat_report.inserted
        metrics["skipped_unknown"] = import_report.skipped_unknown
        metrics["repeat_import_passed"] = True

    finally:
        engine.dispose()

    heading("SOURCE AND DEMO DATABASE PROTECTION")

    require(
        demo_database_snapshot() == demo_before,
        "Original demo database files changed",
    )

    require(
        checksum(HISTORY_FILE) == history_before,
        "Historical input file changed",
    )

    require(
        checksum(AUDIT_FILE) == audit_before,
        "Historical audit file changed",
    )

    require(
        checksum(NETWORK_FILE) == network_before,
        "Real network configuration changed",
    )

    print("[PASS] Original demo database unchanged")
    print("[PASS] Historical input unchanged")
    print("[PASS] Audit dataset unchanged")
    print("[PASS] Network configuration unchanged")

    metrics["demo_database_unchanged"] = True
    metrics["source_files_unchanged"] = True
    metrics["database_size_bytes"] = REAL_DB.stat().st_size

    validation = {
        "status": "passed",
        "database": str(REAL_DB),
        "metrics": metrics,
        "initial_import": import_report.model_dump(),
        "repeat_import": repeat_report.model_dump(),
        "input_checksums": {
            "history_sha256": history_before,
            "audit_sha256": audit_before,
            "network_sha256": network_before,
        },
        "demo_database_checksums": demo_before,
        "policies": {
            "database_isolation": True,
            "replace_existing_journeys": False,
            "preserve_null_timestamps": True,
            "timestamp_convention": "Timezone-naive IST",
            "live_api_integrated": False,
            "synthetic_live_events": False,
            "model_training_completed": False,
        },
    }

    generate_reports(
        actual_frame,
        metrics,
        validation,
    )

    heading("FINAL DATABASE IMPORT SUMMARY")

    for key, value in metrics.items():
        print(f"{key:35} : {value}")

    print("\nReal database:")
    print(REAL_DB)

    print("\nPHASE 1G DATABASE IMPORT AND VALIDATION PASSED")


if __name__ == "__main__":
    main()