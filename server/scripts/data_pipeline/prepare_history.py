
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

SERVER_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(SERVER_ROOT))

from app.core.catalog import Network
from app.analysis.dataset import (
    RAW_COLUMNS,
    read_history_csv,
    parse_raw,
)


DATASETS = SERVER_ROOT / "datasets"
PROCESSED_DIR = DATASETS / "processed"
REPORT_DIR = DATASETS / "reports"
CONFIG_DIR = SERVER_ROOT / "app" / "config"

INPUT_FILE = (
    PROCESSED_DIR / "canonical_route_history.parquet"
)

NETWORK_FILE = CONFIG_DIR / "network_real.json"

OUTPUT_CSV = PROCESSED_DIR / "real_history.csv.gz"

AUDIT_FILE = PROCESSED_DIR / "real_history_audit.parquet"

SUMMARY_FILE = REPORT_DIR / "history_preparation_summary.csv"

QUALITY_FILE = REPORT_DIR / "history_quality_by_train.csv"

POLICY_FILE = REPORT_DIR / "history_transformation_policy.json"

EXPECTED_ROWS = 30999
EXPECTED_TRAINS = 30
EXPECTED_JOURNEYS = 2249
EXPECTED_STATIONS = 269

TIMEZONE = "Asia/Kolkata"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def require(condition, message):
    if not condition:
        raise ValueError(message)


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def to_naive_ist(series):
    """
    Convert timezone-aware timestamps to IST,
    then remove timezone information.

    Never silently interpret naive timestamps
    as UTC.
    """

    require(
        isinstance(series.dtype, pd.DatetimeTZDtype),
        f"Expected timezone-aware timestamps: {series.name}"
    )

    return (
        series.dt.tz_convert(TIMEZONE)
        .dt.tz_localize(None)
    )


def percentage(numerator, denominator):

    if denominator == 0:
        return None

    return round(
        numerator / denominator * 100,
        4
    )


# ============================================================
# 3. LOAD HISTORICAL DATA AND NETWORK
# ============================================================

print("=" * 70)
print("REAL HISTORICAL DATA PREPARATION")
print("=" * 70)

for path in [INPUT_FILE, NETWORK_FILE]:

    if not path.exists():
        raise FileNotFoundError(path)


input_checksum = checksum(INPUT_FILE)

source = pd.read_parquet(INPUT_FILE)

network = Network.model_validate_json(
    NETWORK_FILE.read_text(encoding="utf-8")
)

network_json = json.loads(
    NETWORK_FILE.read_text(encoding="utf-8")
)

print("Input historical records:", len(source))
print("Source columns:", len(source.columns))
print("Network trains:", len(network.trains))
print("Network stations:", len(network.stations))

require(
    len(source) == EXPECTED_ROWS,
    "Unexpected historical row count"
)

required_columns = [
    "train_number",
    "start_date",
    "seq",
    "station_code",
    "scheduled_arrival",
    "scheduled_departure",
    "actual_arrival",
    "actual_departure",
    "arrival_reported",
    "departure_reported",
    "arrival_delay_min",
    "departure_delay_min",
    "run_quality",
    "status",
    "validation_status",
    "is_canonical_route",
]

missing_columns = [
    column
    for column in required_columns
    if column not in source.columns
]

require(
    not missing_columns,
    f"Missing source columns: {missing_columns}"
)


# ============================================================
# 4. VALIDATE SOURCE DATA
# ============================================================

print("\nValidating source historical records...")

require(
    source["status"].eq("completed").all(),
    "Non-completed journeys found"
)

require(
    source["validation_status"].eq("valid").all(),
    "Invalid journeys found"
)

require(
    source["is_canonical_route"].eq(True).all(),
    "Non-canonical routes found"
)

key_columns = [
    "train_number",
    "start_date",
    "seq",
    "station_code"
]

require(
    not source[key_columns].isna().any().any(),
    "Missing historical identifiers"
)

source["train_number"] = (
    source["train_number"]
    .astype(str)
    .str.strip()
)

source["station_code"] = (
    source["station_code"]
    .astype(str)
    .str.strip()
    .str.upper()
)

source["start_date"] = (
    pd.to_datetime(source["start_date"])
    .dt.normalize()
)

require(
    source["train_number"].str.fullmatch(r"\d{5}").all(),
    "Invalid train number format"
)

require(
    not source.duplicated(
        ["train_number", "start_date", "seq"]
    ).any(),
    "Duplicate historical stop keys found"
)

source = source.sort_values(
    ["train_number", "start_date", "seq"]
).reset_index(drop=True)

source_trains = set(source["train_number"])

source_stations = set(source["station_code"])

known_trains = set(network.by_number)

known_stations = set(network.by_code)

require(
    source_trains == known_trains,
    "Historical train identifiers do not match network"
)

require(
    source_stations == known_stations,
    "Historical station identifiers do not match network"
)

require(
    len(source_trains) == EXPECTED_TRAINS,
    "Unexpected train count"
)

require(
    len(source_stations) == EXPECTED_STATIONS,
    "Unexpected station count"
)

print("Source record validation: PASSED")
print("Train identifier validation: PASSED")
print("Station identifier validation: PASSED")
print("Duplicate stop validation: PASSED")


# ============================================================
# 5. VALIDATE EVERY HISTORICAL JOURNEY
# ============================================================

print("\nValidating historical journey sequences...")

route_lookup = {
    train["number"]: [
        stop["station"]
        for stop in train["stops"]
    ]
    for train in network_json["trains"]
}

journey_count = 0

for (train_number, run_date), journey in source.groupby(
    ["train_number", "start_date"],
    sort=False
):

    journey = journey.sort_values("seq")

    sequences = journey["seq"].astype(int).tolist()

    expected_sequences = list(
        range(1, len(journey) + 1)
    )

    require(
        sequences == expected_sequences,
        f"Invalid source sequence: {train_number} {run_date}"
    )

    actual_route = journey["station_code"].tolist()

    require(
        actual_route == route_lookup[train_number],
        f"Route mismatch: {train_number} {run_date}"
    )

    journey_count += 1


require(
    journey_count == EXPECTED_JOURNEYS,
    f"Unexpected journey count: {journey_count}"
)

print("Historical journeys validated:", journey_count)


# ============================================================
# 6. CREATE APPLICATION-COMPATIBLE DATASET
# ============================================================

print("\nTransforming historical schema...")

arrival_reported = (
    source["arrival_reported"]
    .eq(True)
    .fillna(False)
)

departure_reported = (
    source["departure_reported"]
    .eq(True)
    .fillna(False)
)

scheduled_arrival = to_naive_ist(
    source["scheduled_arrival"]
)

scheduled_departure = to_naive_ist(
    source["scheduled_departure"]
)

original_actual_arrival = to_naive_ist(
    source["actual_arrival"]
)

original_actual_departure = to_naive_ist(
    source["actual_departure"]
)

# Count actual timestamps that exist but
# are not marked as reported.

unreported_arrivals_masked = int(
    (
        original_actual_arrival.notna()
        & ~arrival_reported
    ).sum()
)

unreported_departures_masked = int(
    (
        original_actual_departure.notna()
        & ~departure_reported
    ).sum()
)

# Preserve only reported actual observations
# in the application-compatible dataset.

observed_arrival = original_actual_arrival.where(
    arrival_reported & scheduled_arrival.notna()
)

observed_departure = original_actual_departure.where(
    departure_reported & scheduled_departure.notna()
)

application = pd.DataFrame({

    "run_date": source["start_date"],

    "train_no": source["train_number"],

    "seq": source["seq"].astype(int) - 1,

    "station": source["station_code"],

    "sched_arr": scheduled_arrival,

    "act_arr": observed_arrival,

    "sched_dep": scheduled_departure,

    "act_dep": observed_departure,
})

application = application[RAW_COLUMNS]

print("Application columns:", list(application.columns))

print(
    "Sequence range:",
    application["seq"].min(),
    "to",
    application["seq"].max()
)

print(
    "Unreported arrival timestamps masked:",
    unreported_arrivals_masked
)

print(
    "Unreported departure timestamps masked:",
    unreported_departures_masked
)


# ============================================================
# 7. VALIDATE TIMESTAMPS AND DELAYS
# ============================================================

print("\nValidating timestamp transformation...")

time_columns = [
    "sched_arr",
    "act_arr",
    "sched_dep",
    "act_dep"
]

for column in time_columns:

    require(
        not isinstance(
            application[column].dtype,
            pd.DatetimeTZDtype
        ),
        f"Timezone not removed: {column}"
    )

arrival_delay = (
    application["act_arr"]
    - application["sched_arr"]
).dt.total_seconds() / 60

departure_delay = (
    application["act_dep"]
    - application["sched_dep"]
).dt.total_seconds() / 60

source_arrival_delay = pd.to_numeric(
    source["arrival_delay_min"],
    errors="coerce"
)

source_departure_delay = pd.to_numeric(
    source["departure_delay_min"],
    errors="coerce"
)

arrival_comparable = (
    arrival_delay.notna()
    & source_arrival_delay.notna()
)

departure_comparable = (
    departure_delay.notna()
    & source_departure_delay.notna()
)

arrival_mismatch = (
    (
        arrival_delay[arrival_comparable]
        - source_arrival_delay[arrival_comparable]
    ).abs() > 1
)

departure_mismatch = (
    (
        departure_delay[departure_comparable]
        - source_departure_delay[departure_comparable]
    ).abs() > 1
)

require(
    not arrival_mismatch.any(),
    "Arrival delay changed during transformation"
)

require(
    not departure_mismatch.any(),
    "Departure delay changed during transformation"
)

print("Timezone conversion: PASSED")
print("Arrival delay consistency: PASSED")
print("Departure delay consistency: PASSED")


# ============================================================
# 8. VALIDATE ENDPOINTS
# ============================================================

journey_keys = ["train_no", "run_date"]

groups = application.groupby(
    journey_keys,
    sort=False
)

origin_mask = application["seq"].eq(0)

destination_mask = application["seq"].eq(
    groups["seq"].transform("max")
)

require(
    int(origin_mask.sum()) == EXPECTED_JOURNEYS,
    "Origin count mismatch"
)

require(
    int(destination_mask.sum()) == EXPECTED_JOURNEYS,
    "Destination count mismatch"
)

require(
    application.loc[
        origin_mask, "sched_dep"
    ].notna().all(),
    "Missing origin departure schedule"
)

require(
    application.loc[
        destination_mask, "sched_arr"
    ].notna().all(),
    "Missing destination arrival schedule"
)

require(
    application.loc[
        ~origin_mask, "sched_arr"
    ].notna().all(),
    "Missing required scheduled arrivals"
)

require(
    application.loc[
        ~destination_mask, "sched_dep"
    ].notna().all(),
    "Missing required scheduled departures"
)

require(
    application.loc[
        origin_mask, "act_arr"
    ].isna().all(),
    "Unexpected actual origin arrivals"
)

require(
    application.loc[
        destination_mask, "act_dep"
    ].isna().all(),
    "Unexpected actual destination departures"
)

print("Journey endpoint validation: PASSED")


# ============================================================
# 9. CALCULATE REPORTING COVERAGE
# ============================================================

applicable_arrivals = ~origin_mask

applicable_departures = ~destination_mask

reported_arrivals = (
    applicable_arrivals
    & application["act_arr"].notna()
)

reported_departures = (
    applicable_departures
    & application["act_dep"].notna()
)

previous_departure = groups["act_dep"].shift(1)

reported_segment_pairs = (
    ~origin_mask
    & application["act_arr"].notna()
    & previous_departure.notna()
)

total_segments = len(application) - journey_count

print("\nOBSERVATION COVERAGE")

print(
    "Applicable arrivals:",
    int(applicable_arrivals.sum())
)

print(
    "Observed arrivals:",
    int(reported_arrivals.sum())
)

print(
    "Applicable departures:",
    int(applicable_departures.sum())
)

print(
    "Observed departures:",
    int(reported_departures.sum())
)

print(
    "Reported consecutive segment pairs:",
    int(reported_segment_pairs.sum())
)


# ============================================================
# 10. VALIDATE WITH ORIGINAL APPLICATION PARSER
# ============================================================

print("\nTesting original application parser...")

parsed = parse_raw(application.copy())

require(
    len(parsed) == EXPECTED_ROWS,
    "Original parser changed row count"
)

require(
    list(parsed.columns) == list(RAW_COLUMNS),
    "Original parser schema mismatch"
)

require(
    parsed["seq"].min() == 0,
    "Application sequence must start at zero"
)

require(
    set(parsed["train_no"]) == source_trains,
    "Train identifiers changed during parsing"
)

print("Original application parser: PASSED")


# ============================================================
# 11. SAVE COMPRESSED APPLICATION CSV
# ============================================================

print("\nSaving application-compatible historical data...")

temporary_csv = (
    PROCESSED_DIR / "real_history.tmp.csv.gz"
)

application.to_csv(
    temporary_csv,
    index=False,
    compression={
        "method": "gzip",
        "compresslevel": 6,
        "mtime": 0
    },
    date_format="%Y-%m-%d %H:%M:%S.%f",
    na_rep=""
)

# Read the actual compressed file using
# the original application's CSV reader.


reloaded = read_history_csv(temporary_csv)

# Create independent copies for comparison.
parsed_check = parsed.reset_index(drop=True).copy()
reloaded_check = reloaded.reset_index(drop=True).copy()

# Normalize datetime precision before comparison.
datetime_columns = [
    "run_date",
    "sched_arr",
    "act_arr",
    "sched_dep",
    "act_dep"
]

for column in datetime_columns:

    parsed_check[column] = (
        pd.to_datetime(
            parsed_check[column],
            errors="raise"
        ).astype("datetime64[ns]")
    )

    reloaded_check[column] = (
        pd.to_datetime(
            reloaded_check[column],
            errors="raise"
        ).astype("datetime64[ns]")
    )

# Compare actual values after precision normalization.
pd.testing.assert_frame_equal(
    parsed_check,
    reloaded_check,
    check_dtype=False,
    check_exact=True
)

print("Datetime precision normalization: PASSED")

temporary_csv.replace(OUTPUT_CSV)

print("Compressed CSV round-trip validation: PASSED")



# ============================================================
# 12. SAVE AUDIT DATASET
# ============================================================

audit = source.copy()

audit["application_seq"] = application["seq"]

audit["application_sched_arr"] = application["sched_arr"]

audit["application_act_arr"] = application["act_arr"]

audit["application_sched_dep"] = application["sched_dep"]

audit["application_act_dep"] = application["act_dep"]

audit["application_arrival_delay_min"] = arrival_delay

audit["application_departure_delay_min"] = departure_delay

audit["arrival_used_by_application"] = (
    application["act_arr"].notna()
)

audit["departure_used_by_application"] = (
    application["act_dep"].notna()
)

audit["reported_segment_pair"] = reported_segment_pairs

audit["is_origin"] = origin_mask

audit["is_destination"] = destination_mask

audit.to_parquet(
    AUDIT_FILE,
    index=False,
    engine="pyarrow",
    compression="snappy"
)

print("Audit dataset saved:", len(audit), "records")


# ============================================================
# 13. GENERATE TRAIN-LEVEL QUALITY REPORT
# ============================================================

quality_records = []

for train_number, train_data in application.groupby(
    "train_no",
    sort=True
):

    indices = train_data.index

    arrivals_expected = int(
        applicable_arrivals.loc[indices].sum()
    )

    departures_expected = int(
        applicable_departures.loc[indices].sum()
    )

    arrivals_available = int(
        reported_arrivals.loc[indices].sum()
    )

    departures_available = int(
        reported_departures.loc[indices].sum()
    )

    pairs_available = int(
        reported_segment_pairs.loc[indices].sum()
    )

    quality_records.append({

        "train_number": train_number,

        "historical_journeys":
            train_data["run_date"].nunique(),

        "historical_stop_records":
            len(train_data),

        "applicable_arrivals":
            arrivals_expected,

        "reported_arrivals":
            arrivals_available,

        "arrival_coverage_percent":
            percentage(
                arrivals_available,
                arrivals_expected
            ),

        "applicable_departures":
            departures_expected,

        "reported_departures":
            departures_available,

        "departure_coverage_percent":
            percentage(
                departures_available,
                departures_expected
            ),

        "reported_segment_pairs":
            pairs_available,

        "segment_coverage_percent":
            percentage(
                pairs_available,
                arrivals_expected
            ),

        "mean_observed_arrival_delay_min":
            arrival_delay.loc[indices].mean(),

        "mean_observed_departure_delay_min":
            departure_delay.loc[indices].mean()
    })

quality_df = pd.DataFrame(quality_records)

quality_df.to_csv(
    QUALITY_FILE,
    index=False
)

print("\nTRAIN-LEVEL QUALITY REPORT")

print(
    quality_df[[
        "train_number",
        "historical_journeys",
        "arrival_coverage_percent",
        "departure_coverage_percent",
        "segment_coverage_percent"
    ]].to_string(index=False)
)


# ============================================================
# 14. SAVE TRANSFORMATION METHODOLOGY
# ============================================================

policy = {

    "source_dataset":
        "canonical_route_history.parquet",

    "application_dataset":
        "real_history.csv.gz",

    "source_sha256":
        input_checksum,

    "source_timezone":
        TIMEZONE,

    "application_timezone":
        "Naive IST",

    "sequence_policy":
        "Source sequence minus one",

    "train_identifier_policy":
        "Preserve five-character train numbers as strings",

    "actual_timestamp_policy":
        "Use reported observations with scheduled counterparts",

    "missing_value_policy":
        "Preserve missing timestamps; no zero-delay imputation",

    "schedule_policy":
        "Preserve each historical journey's own schedule",

    "provenance_policy":
        "Retain source timestamps and reporting flags in audit parquet",

    "evaluation_policy":
        "Use chronological splits and training-only aggregates",

    "geographical_feature_policy":
        "Actual railway track distances remain unavailable",

    "source_selection_limitation":
        "Selected high-reporting canonical journeys are not representative of all trains",

    "live_data_available":
        False
}

POLICY_FILE.write_text(
    json.dumps(
        policy,
        indent=4,
        ensure_ascii=False
    ),
    encoding="utf-8"
)


# ============================================================
# 15. FINAL VALIDATION AND SUMMARY
# ============================================================

require(
    checksum(INPUT_FILE) == input_checksum,
    "Original historical source was modified"
)

require(
    len(application) == len(source),
    "Historical records were lost"
)

summary = {

    "source_records": len(source),

    "application_records": len(application),

    "audit_records": len(audit),

    "records_lost": len(source) - len(application),

    "unique_trains": len(source_trains),

    "unique_stations": len(source_stations),

    "historical_journeys": journey_count,

    "first_run_date":
        application["run_date"].min().date().isoformat(),

    "last_run_date":
        application["run_date"].max().date().isoformat(),

    "minimum_sequence":
        int(application["seq"].min()),

    "maximum_sequence":
        int(application["seq"].max()),

    "applicable_arrivals":
        int(applicable_arrivals.sum()),

    "observed_arrivals":
        int(reported_arrivals.sum()),

    "arrival_coverage_percent":
        percentage(
            int(reported_arrivals.sum()),
            int(applicable_arrivals.sum())
        ),

    "applicable_departures":
        int(applicable_departures.sum()),

    "observed_departures":
        int(reported_departures.sum()),

    "departure_coverage_percent":
        percentage(
            int(reported_departures.sum()),
            int(applicable_departures.sum())
        ),

    "historical_segments":
        total_segments,

    "reported_segment_pairs":
        int(reported_segment_pairs.sum()),

    "segment_coverage_percent":
        percentage(
            int(reported_segment_pairs.sum()),
            total_segments
        ),

    "unreported_arrivals_masked":
        unreported_arrivals_masked,

    "unreported_departures_masked":
        unreported_departures_masked,

    "application_parser_validation":
        "passed",

    "csv_round_trip_validation":
        "passed",

    "source_unchanged":
        True
}

pd.DataFrame([summary]).to_csv(
    SUMMARY_FILE,
    index=False
)

print("\n" + "=" * 70)
print("HISTORICAL DATA PREPARATION SUMMARY")
print("=" * 70)

for key, value in summary.items():
    print(f"{key}: {value}")

print("\nFIRST FIVE APPLICATION RECORDS")

print(
    application.head(5).to_string(index=False)
)

print("\nGenerated files:")

for path in [
    OUTPUT_CSV,
    AUDIT_FILE,
    SUMMARY_FILE,
    QUALITY_FILE,
    POLICY_FILE
]:
    print(path)

print(
    "\nHistorical data preparation "
    "completed successfully."
)
