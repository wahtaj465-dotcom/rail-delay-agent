
from pathlib import Path
import argparse
import json
from collections import Counter

import duckdb
import pandas as pd


# ==========================================
# 1. CONFIGURATION
# ==========================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--min-quality",
    type=float,
    default=0.80
)

args = parser.parse_args()

if not 0 <= args.min_quality <= 1:
    parser.error("--min-quality must be between 0 and 1")

SERVER_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = SERVER_ROOT / "datasets" / "processed"

REPORT_DIR = SERVER_ROOT / "datasets" / "reports"

INPUT_FILE = (
    PROCESSED_DIR / "recent_ntes_clean.parquet"
)

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Cleaned dataset not found: {INPUT_FILE}"
    )

REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("RAILWAY JOURNEY AND ROUTE VALIDATION")
print("=" * 70)


# ==========================================
# 2. LOAD CLEANED DATASET
# ==========================================

con = duckdb.connect()

con.execute("SET memory_limit = '2GB'")
con.execute("SET threads = 2")
con.execute("SET TimeZone = 'Asia/Kolkata'")

df = con.read_parquet(
    str(INPUT_FILE)
).df()

df["train_number"] = (
    df["train_number"].astype(str)
)

df["station_code"] = (
    df["station_code"].astype(str)
)

df = df.sort_values(
    ["train_number", "start_date", "seq"]
).reset_index(drop=True)

print(f"Input records: {len(df):,}")

print(
    "Unique trains:",
    df["train_number"].nunique()
)

print(
    "Unique stations:",
    df["station_code"].nunique()
)


# ==========================================
# 3. TIMESTAMP STANDARDIZATION
# ==========================================

timestamp_columns = [
    "scheduled_arrival",
    "scheduled_departure",
    "actual_arrival",
    "actual_departure"
]

for column in timestamp_columns:

    df[column] = pd.to_datetime(
        df[column],
        errors="coerce",
        utc=True
    ).dt.tz_convert("Asia/Kolkata")

df["start_date"] = pd.to_datetime(
    df["start_date"]
).dt.normalize()


# ==========================================
# 4. VALIDATION HELPER FUNCTIONS
# ==========================================

def timestamps_are_ordered(
    group,
    arrival_column,
    departure_column
):
    """
    Check chronological ordering across
    all available journey timestamps.
    """

    previous_time = None

    for _, row in group.iterrows():

        for column in [
            arrival_column,
            departure_column
        ]:

            current_time = row[column]

            if pd.isna(current_time):
                continue

            if (
                previous_time is not None
                and current_time < previous_time
            ):
                return False

            previous_time = current_time

    return True


def count_delay_mismatches(
    group,
    actual_column,
    scheduled_column,
    delay_column
):
    """
    Compare calculated delay with the
    delay supplied by the dataset.
    """

    calculated_delay = (
        group[actual_column]
        - group[scheduled_column]
    ).dt.total_seconds() / 60

    supplied_delay = pd.to_numeric(
        group[delay_column],
        errors="coerce"
    )

    comparable = (
        calculated_delay.notna()
        & supplied_delay.notna()
    )

    difference = (
        calculated_delay - supplied_delay
    ).abs()

    # Allow one minute for rounding.
    mismatches = (
        comparable & (difference > 1)
    )

    return int(mismatches.sum())


# ==========================================
# 5. VALIDATE EACH JOURNEY
# ==========================================

journey_reports = []

valid_journeys = []

rejected_journeys = []

route_observations = []

grouped = df.groupby(
    ["train_number", "start_date"],
    sort=False
)

print(f"Total journeys: {grouped.ngroups:,}")

print("\nValidating individual journeys...")

for (train_number, run_date), group in grouped:

    group = group.sort_values("seq").copy()

    reasons = []

    stop_count = len(group)

    sequences = group["seq"].astype(int).tolist()

    expected_sequences = list(
        range(1, stop_count + 1)
    )

    # --------------------------------------
    # A. Station sequence validation
    # --------------------------------------

    if stop_count < 2:
        reasons.append("insufficient_stops")

    if sequences != expected_sequences:
        reasons.append("invalid_station_sequence")

    # --------------------------------------
    # B. Scheduled timestamp validation
    # --------------------------------------

    if not timestamps_are_ordered(
        group,
        "scheduled_arrival",
        "scheduled_departure"
    ):
        reasons.append("invalid_scheduled_order")

    # --------------------------------------
    # C. Actual timestamp validation
    # --------------------------------------

    if not timestamps_are_ordered(
        group,
        "actual_arrival",
        "actual_departure"
    ):
        reasons.append("invalid_actual_order")

    # --------------------------------------
    # D. Expected and unexpected null values
    # --------------------------------------

    expected_arrival = group.iloc[1:]

    expected_departure = group.iloc[:-1]

    missing_scheduled_arrivals = int(
        expected_arrival[
            "scheduled_arrival"
        ].isna().sum()
    )

    missing_scheduled_departures = int(
        expected_departure[
            "scheduled_departure"
        ].isna().sum()
    )

    unexpected_missing_arrivals = int(
        expected_arrival[
            "actual_arrival"
        ].isna().sum()
    )

    unexpected_missing_departures = int(
        expected_departure[
            "actual_departure"
        ].isna().sum()
    )

    if missing_scheduled_arrivals > 0:
        reasons.append(
            "missing_scheduled_arrivals"
        )

    if missing_scheduled_departures > 0:
        reasons.append(
            "missing_scheduled_departures"
        )

    # --------------------------------------
    # E. Delay consistency validation
    # --------------------------------------

    arrival_mismatches = count_delay_mismatches(
        group,
        "actual_arrival",
        "scheduled_arrival",
        "arrival_delay_min"
    )

    departure_mismatches = count_delay_mismatches(
        group,
        "actual_departure",
        "scheduled_departure",
        "departure_delay_min"
    )

    if arrival_mismatches > 0:
        reasons.append("arrival_delay_mismatch")

    if departure_mismatches > 0:
        reasons.append("departure_delay_mismatch")

    # --------------------------------------
    # F. Reporting quality
    # --------------------------------------

    quality = group["run_quality"].mean()

    if pd.isna(quality):
        reasons.append("missing_run_quality")

    elif quality < args.min_quality:
        reasons.append("low_reporting_quality")

    # --------------------------------------
    # G. Previously flagged anomalies
    # --------------------------------------

    if group["extreme_arrival_delay"].any():
        reasons.append("extreme_arrival_delay")

    if group["extreme_departure_delay"].any():
        reasons.append("extreme_departure_delay")

    if group["invalid_stop_time_order"].any():
        reasons.append("invalid_stop_time_order")

    # --------------------------------------
    # H. Available reported segment pairs
    # --------------------------------------

    departure_available = (
        group["actual_departure"].notna()
        & group["scheduled_departure"].notna()
        & group["departure_reported"]
            .fillna(False)
            .astype(bool)
    )

    arrival_available = (
        group["actual_arrival"].notna()
        & group["scheduled_arrival"].notna()
        & group["arrival_reported"]
            .fillna(False)
            .astype(bool)
    )

    valid_segment_pairs = int(
        (
            departure_available.shift(
                1,
                fill_value=False
            )
            & arrival_available
        ).sum()
    )

    if valid_segment_pairs == 0:
        reasons.append(
            "no_reported_segment_pairs"
        )

    # --------------------------------------
    # I. Construct route signature
    # --------------------------------------

    route = group["station_code"].tolist()

    route_signature = ">".join(route)

    is_valid = len(reasons) == 0

    report = {
        "train_number": train_number,
        "train_name": str(
            group["train_name"].iloc[0]
        ),
        "start_date": run_date,
        "stop_count": stop_count,
        "origin": route[0],
        "destination": route[-1],
        "run_quality": quality,
        "unexpected_missing_arrivals":
            unexpected_missing_arrivals,
        "unexpected_missing_departures":
            unexpected_missing_departures,
        "arrival_delay_mismatches":
            arrival_mismatches,
        "departure_delay_mismatches":
            departure_mismatches,
        "valid_segment_pairs":
            valid_segment_pairs,
        "route_signature":
            route_signature,
        "is_valid":
            is_valid,
        "rejection_reason":
            ";".join(reasons)
    }

    journey_reports.append(report)

    group["route_signature"] = route_signature

    group["validation_status"] = (
        "valid" if is_valid else "rejected"
    )

    group["rejection_reason"] = ";".join(reasons)

    if is_valid:

        valid_journeys.append(group)

        route_observations.append({
            "train_number": train_number,
            "train_name": report["train_name"],
            "start_date": run_date,
            "route_signature": route_signature,
            "station_codes": route,
            "stop_count": stop_count
        })

    else:

        rejected_journeys.append(group)


# ==========================================
# 6. GENERATE JOURNEY REPORT
# ==========================================

journey_report_df = pd.DataFrame(
    journey_reports
)

journey_report_df.to_csv(
    REPORT_DIR / "journey_validation.csv",
    index=False
)

valid_journey_count = int(
    journey_report_df["is_valid"].sum()
)

rejected_journey_count = (
    len(journey_report_df)
    - valid_journey_count
)

print("\nJOURNEY VALIDATION SUMMARY")

print(
    f"Total journeys: "
    f"{len(journey_report_df):,}"
)

print(
    f"Valid journeys: "
    f"{valid_journey_count:,}"
)

print(
    f"Rejected journeys: "
    f"{rejected_journey_count:,}"
)

if rejected_journey_count > 0:

    rejection_counts = Counter()

    for report in journey_reports:

        if not report["is_valid"]:

            rejection_counts.update(
                report["rejection_reason"].split(";")
            )

    print("\nREJECTION REASONS")

    for reason, count in (
        rejection_counts.most_common()
    ):

        print(f"{reason}: {count:,}")

if not valid_journeys:
    raise RuntimeError(
        "No valid journeys found. "
        "Check journey_validation.csv."
    )

valid_df = pd.concat(
    valid_journeys,
    ignore_index=True
)

if rejected_journeys:

    rejected_df = pd.concat(
        rejected_journeys,
        ignore_index=True
    )

else:

    rejected_df = valid_df.iloc[0:0].copy()


# ==========================================
# 7. IDENTIFY CANONICAL TRAIN ROUTES
# ==========================================

print("\nIdentifying canonical train routes...")

route_df = pd.DataFrame(
    route_observations
)

canonical_routes = []

for train_number, train_routes in (
    route_df.groupby("train_number")
):

    route_counts = (
        train_routes["route_signature"]
        .value_counts()
    )

    highest_count = int(route_counts.max())

    # Deterministic selection if routes tie.
    top_routes = sorted(
        route_counts[
            route_counts == highest_count
        ].index.tolist()
    )

    canonical_signature = top_routes[0]

    canonical_count = highest_count

    total_valid_runs = len(train_routes)

    canonical_group = train_routes[
        train_routes["route_signature"]
        == canonical_signature
    ]

    latest_run = canonical_group.sort_values(
        "start_date"
    ).iloc[-1]

    stations = latest_run["station_codes"]

    consistency = (
        canonical_count / total_valid_runs
    )

    canonical_routes.append({

        "train_number": train_number,

        "train_name": str(
            latest_run["train_name"]
        ),

        "origin": stations[0],

        "destination": stations[-1],

        "stop_count": len(stations),

        "station_codes": stations,

        "route_signature":
            canonical_signature,

        "total_valid_runs":
            total_valid_runs,

        "canonical_route_runs":
            canonical_count,

        "route_variants":
            len(route_counts),

        "canonical_route_tie":
            len(top_routes) > 1,

        "route_consistency":
            round(consistency, 4)
    })


# ==========================================
# 8. SEPARATE CANONICAL ROUTE RECORDS
# ==========================================

canonical_map = {

    route["train_number"]:
        route["route_signature"]

    for route in canonical_routes
}

valid_df["is_canonical_route"] = (

    valid_df["route_signature"]

    == valid_df["train_number"].map(
        canonical_map
    )
)

canonical_df = valid_df[
    valid_df["is_canonical_route"]
].copy()

variant_df = valid_df[
    ~valid_df["is_canonical_route"]
].copy()

# A valid route variant is not necessarily
# erroneous. Preserve it separately.


# ==========================================
# 9. SAVE VALIDATED DATASETS
# ==========================================

def save_parquet(frame, filename):

    path = PROCESSED_DIR / filename

    frame.to_parquet(
        path,
        index=False,
        engine="pyarrow",
        compression="zstd"
    )

    print(f"Saved: {path.name}")

    print(f"Records: {len(frame):,}")


print("\nSAVING VALIDATED DATASETS")

save_parquet(
    valid_df,
    "validated_journeys.parquet"
)

save_parquet(
    rejected_df,
    "rejected_journeys.parquet"
)

save_parquet(
    canonical_df,
    "canonical_route_history.parquet"
)

save_parquet(
    variant_df,
    "route_variants.parquet"
)


# ==========================================
# 10. SAVE ROUTE REGISTRY
# ==========================================

route_json_path = (
    PROCESSED_DIR / "canonical_routes.json"
)

with open(
    route_json_path,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        canonical_routes,
        file,
        indent=4,
        ensure_ascii=False
    )

route_summary = pd.DataFrame(
    canonical_routes
)

route_summary.drop(
    columns=[
        "station_codes",
        "route_signature"
    ]
).to_csv(
    REPORT_DIR / "route_summary.csv",
    index=False
)

print("\nCANONICAL ROUTE SUMMARY")

display_columns = [

    "train_number",
    "train_name",
    "origin",
    "destination",
    "stop_count",
    "total_valid_runs",
    "canonical_route_runs",
    "route_variants",
    "route_consistency"
]

print(
    route_summary[
        display_columns
    ].to_string(index=False)
)


# ==========================================
# 11. FINAL VALIDATION SUMMARY
# ==========================================

summary = {

    "input_records": len(df),

    "total_journeys":
        len(journey_report_df),

    "valid_journeys":
        valid_journey_count,

    "rejected_journeys":
        rejected_journey_count,

    "valid_records":
        len(valid_df),

    "rejected_records":
        len(rejected_df),

    "canonical_route_records":
        len(canonical_df),

    "route_variant_records":
        len(variant_df),

    "validated_trains":
        valid_df["train_number"].nunique(),

    "canonical_route_stations":
        canonical_df["station_code"].nunique(),

    "minimum_run_quality":
        args.min_quality,

    "average_route_consistency":
        route_summary[
            "route_consistency"
        ].mean()
}

pd.DataFrame(
    [summary]
).to_csv(
    REPORT_DIR / "validation_summary.csv",
    index=False
)

print("\n" + "=" * 70)
print("FINAL VALIDATION SUMMARY")
print("=" * 70)

for key, value in summary.items():

    print(f"{key}: {value}")

assert (
    len(valid_df) + len(rejected_df)
    == len(df)
), "Input record reconciliation failed"

assert (
    len(canonical_df) + len(variant_df)
    == len(valid_df)
), "Route record reconciliation failed"

con.close()

print("\nJourney and route validation completed successfully.")
