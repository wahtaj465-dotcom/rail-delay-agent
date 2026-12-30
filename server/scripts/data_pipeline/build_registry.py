
from pathlib import Path
import json

import pandas as pd


# ==========================================
# 1. CONFIGURATION
# ==========================================

SERVER_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = SERVER_ROOT / "datasets" / "processed"

METADATA_DIR = SERVER_ROOT / "datasets" / "metadata"

REPORT_DIR = SERVER_ROOT / "datasets" / "reports"

METADATA_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

HISTORY_FILE = (
    PROCESSED_DIR / "canonical_route_history.parquet"
)

ROUTES_FILE = (
    PROCESSED_DIR / "canonical_routes.json"
)

DEMO_NETWORK_FILE = (
    SERVER_ROOT / "app" / "config" / "network.json"
)

for path in [HISTORY_FILE, ROUTES_FILE]:

    if not path.exists():
        raise FileNotFoundError(path)

print("=" * 70)
print("REAL RAILWAY REGISTRY GENERATION")
print("=" * 70)


# ==========================================
# 2. LOAD VALIDATED HISTORICAL DATA
# ==========================================

df = pd.read_parquet(HISTORY_FILE)

df["train_number"] = (
    df["train_number"].astype(str)
)

df["station_code"] = (
    df["station_code"].astype(str)
)

df["start_date"] = pd.to_datetime(
    df["start_date"]
).dt.normalize()

timestamp_columns = [
    "scheduled_arrival",
    "scheduled_departure",
    "actual_arrival",
    "actual_departure"
]

for column in timestamp_columns:

    df[column] = pd.to_datetime(
        df[column],
        utc=True,
        errors="coerce"
    ).dt.tz_convert("Asia/Kolkata")

df = df.sort_values(
    ["train_number", "start_date", "seq"]
).reset_index(drop=True)

with open(
    ROUTES_FILE,
    encoding="utf-8"
) as file:

    canonical_routes = json.load(file)

print(f"Historical records: {len(df):,}")

print(
    "Trains:",
    df["train_number"].nunique()
)

print(
    "Stations:",
    df["station_code"].nunique()
)


# ==========================================
# 3. LOAD EXISTING STATION METADATA
# ==========================================

# Reuse available approximate coordinates
# from the original demo network.
# Do not reuse fictional train timetables.

existing_stations = {}

if DEMO_NETWORK_FILE.exists():

    with open(
        DEMO_NETWORK_FILE,
        encoding="utf-8"
    ) as file:

        demo_network = json.load(file)

    for station in demo_network.get(
        "stations", []
    ):

        code = str(
            station["code"]
        ).strip().upper()

        existing_stations[code] = station

print(
    "Existing station metadata entries:",
    len(existing_stations)
)


# ==========================================
# 4. GENERATE TRAIN REGISTRY
# ==========================================

train_registry = []

for route in canonical_routes:

    number = str(route["train_number"])

    train_data = df[
        df["train_number"] == number
    ]

    if train_data.empty:
        continue

    categories = (
        train_data["category"]
        .dropna()
        .mode()
    )

    category = (
        str(categories.iloc[0])
        if not categories.empty
        else ""
    )

    train_registry.append({

        "train_number": number,

        "train_name":
            route["train_name"],

        "category": category,

        "origin":
            route["origin"],

        "destination":
            route["destination"],

        "stop_count":
            route["stop_count"],

        "historical_runs":
            train_data["start_date"].nunique(),

        "first_run_date":
            train_data["start_date"].min().date(),

        "last_run_date":
            train_data["start_date"].max().date(),

        "route_consistency":
            route["route_consistency"],

        "route_variants":
            route["route_variants"],

        "station_sequence":
            ">".join(route["station_codes"]),

        "source": "recent_ntes"
    })

train_registry_df = pd.DataFrame(
    train_registry
)

train_registry_df.to_csv(
    METADATA_DIR / "train_registry.csv",
    index=False
)

print("\nTRAIN REGISTRY GENERATED")

print(
    f"Total trains: "
    f"{len(train_registry_df)}"
)


# ==========================================
# 5. GENERATE STATION REGISTRY
# ==========================================

station_registry = []

for code, group in df.groupby(
    "station_code"
):

    existing = existing_stations.get(
        code, {}
    )

    name = existing.get("name")

    latitude = existing.get("lat")

    longitude = existing.get("lon")

    has_metadata = (

        bool(name)

        and latitude is not None

        and longitude is not None
    )

    station_registry.append({

        "station_code": code,

        "station_name": name,

        "latitude": latitude,

        "longitude": longitude,

        "train_count":
            group["train_number"].nunique(),

        "historical_stop_records":
            len(group),

        "reported_arrivals":
            int(
                group["arrival_reported"]
                .fillna(False).sum()
            ),

        "reported_departures":
            int(
                group["departure_reported"]
                .fillna(False).sum()
            ),

        "metadata_available":
            has_metadata,

        "metadata_source":
            (
                "original_demo_network"
                if has_metadata
                else "pending"
            )
    })

station_registry_df = pd.DataFrame(
    station_registry
)

station_registry_df = (
    station_registry_df.sort_values(
        "station_code"
    )
)

station_registry_df.to_csv(
    METADATA_DIR / "station_registry.csv",
    index=False
)

missing_stations = station_registry_df[
    ~station_registry_df["metadata_available"]
].copy()

missing_stations.to_csv(
    REPORT_DIR / "missing_station_metadata.csv",
    index=False
)

print("\nSTATION REGISTRY GENERATED")

print(
    "Total stations:",
    len(station_registry_df)
)

print(
    "Stations with existing metadata:",
    int(
        station_registry_df[
            "metadata_available"
        ].sum()
    )
)

print(
    "Stations requiring metadata:",
    len(missing_stations)
)


# ==========================================
# 6. TIMETABLE HELPER FUNCTION
# ==========================================

def minutes_from_run_date(
    timestamp,
    run_date
):

    if pd.isna(timestamp):
        return None

    origin_midnight = pd.Timestamp(
        run_date
    ).tz_localize("Asia/Kolkata")

    minutes = (
        timestamp - origin_midnight
    ).total_seconds() / 60

    return int(round(minutes))


def format_schedule(minutes):

    if minutes is None:
        return None

    day_offset = minutes // 1440

    minute_of_day = minutes % 1440

    hour = minute_of_day // 60

    minute = minute_of_day % 60

    return (
        f"D+{day_offset} "
        f"{hour:02d}:{minute:02d}"
    )


# ==========================================
# 7. GENERATE TIMETABLE REGISTRY
# ==========================================

# Use the latest validated canonical run
# as a coherent historical timetable snapshot.
# Do not independently mix schedules
# from different dates.

timetable_registry = []

for number, train_data in df.groupby(
    "train_number"
):

    latest_date = (
        train_data["start_date"].max()
    )

    latest_run = train_data[
        train_data["start_date"] == latest_date
    ].sort_values("seq")

    for _, row in latest_run.iterrows():

        arrival_minutes = (
            minutes_from_run_date(
                row["scheduled_arrival"],
                latest_date
            )
        )

        departure_minutes = (
            minutes_from_run_date(
                row["scheduled_departure"],
                latest_date
            )
        )

        timetable_registry.append({

            "train_number": number,

            "seq": int(row["seq"]),

            "station_code":
                row["station_code"],

            "reference_run_date":
                latest_date.date(),

            "arrival_offset_min":
                arrival_minutes,

            "departure_offset_min":
                departure_minutes,

            "scheduled_arrival":
                format_schedule(arrival_minutes),

            "scheduled_departure":
                format_schedule(departure_minutes),

            "source":
                "historical_timetable_snapshot"
        })

timetable_registry_df = pd.DataFrame(
    timetable_registry
)

for column in [
    "arrival_offset_min",
    "departure_offset_min"
]:

    timetable_registry_df[column] = (
        timetable_registry_df[column]
        .astype("Int64")
    )

timetable_registry_df.to_csv(
    METADATA_DIR / "timetable_registry.csv",
    index=False
)

print("\nTIMETABLE REGISTRY GENERATED")

print(
    "Timetable stops:",
    len(timetable_registry_df)
)


# ==========================================
# 8. GENERATE HISTORICAL SEGMENT RECORDS
# ==========================================

# A segment is the movement between
# two consecutive stations in a journey.

segment_records = []

for (number, run_date), group in df.groupby(
    ["train_number", "start_date"]
):

    group = group.sort_values(
        "seq"
    ).reset_index(drop=True)

    for index in range(1, len(group)):

        previous = group.iloc[index - 1]

        current = group.iloc[index]

        scheduled_departure = (
            previous["scheduled_departure"]
        )

        scheduled_arrival = (
            current["scheduled_arrival"]
        )

        if (
            pd.isna(scheduled_departure)
            or pd.isna(scheduled_arrival)
        ):
            continue

        scheduled_duration = (

            scheduled_arrival
            - scheduled_departure

        ).total_seconds() / 60

        if scheduled_duration < 0:
            continue

        actual_departure = (
            previous["actual_departure"]
        )

        actual_arrival = (
            current["actual_arrival"]
        )

        actual_duration = None

        additional_delay = None

        dep_reported = (
            previous["departure_reported"]
        )

        arr_reported = (
            current["arrival_reported"]
        )

        reported_pair = (

            pd.notna(dep_reported)

            and bool(dep_reported)

            and pd.notna(arr_reported)

            and bool(arr_reported)

            and pd.notna(actual_departure)

            and pd.notna(actual_arrival)
        )

        if reported_pair:

            duration = (

                actual_arrival
                - actual_departure

            ).total_seconds() / 60

            if duration >= 0:

                actual_duration = duration

                additional_delay = (
                    actual_duration
                    - scheduled_duration
                )

        segment_records.append({

            "train_number": number,

            "start_date": run_date,

            "from_seq":
                int(previous["seq"]),

            "to_seq":
                int(current["seq"]),

            "from_station":
                previous["station_code"],

            "to_station":
                current["station_code"],

            "scheduled_duration_min":
                scheduled_duration,

            "actual_duration_min":
                actual_duration,

            "additional_delay_min":
                additional_delay,

            "reported_pair":
                reported_pair
        })

segment_history_df = pd.DataFrame(
    segment_records
)

segment_history_df.to_parquet(
    PROCESSED_DIR / "segment_history.parquet",
    index=False,
    compression="zstd"
)


# ==========================================
# 9. GENERATE SEGMENT REGISTRY
# ==========================================

segment_registry_df = (

    segment_history_df.groupby(

        ["from_station", "to_station"],

        as_index=False

    ).agg(

        historical_observations=(
            "train_number", "size"
        ),

        train_count=(
            "train_number", "nunique"
        ),

        median_scheduled_duration_min=(
            "scheduled_duration_min", "median"
        ),

        median_actual_duration_min=(
            "actual_duration_min", "median"
        ),

        mean_additional_delay_min=(
            "additional_delay_min", "mean"
        ),

        reported_observations=(
            "actual_duration_min", "count"
        )
    )
)

# Railway distances are not available yet.
# Preserve them as missing instead of
# inventing approximate railway distances.

segment_registry_df["rail_distance_km"] = None

segment_registry_df["distance_source"] = "pending"

segment_registry_df.to_csv(
    METADATA_DIR / "segment_registry.csv",
    index=False
)

print("\nSEGMENT REGISTRY GENERATED")

print(
    "Unique directed segments:",
    len(segment_registry_df)
)

print(
    "Historical segment observations:",
    len(segment_history_df)
)

print(
    "Reported segment observations:",
    int(
        segment_history_df[
            "actual_duration_min"
        ].notna().sum()
    )
)


# ==========================================
# 10. VERIFY REGISTRY CONSISTENCY
# ==========================================

assert (
    len(train_registry_df)
    == df["train_number"].nunique()
), "Train registry count mismatch"

assert (
    len(station_registry_df)
    == df["station_code"].nunique()
), "Station registry count mismatch"

assert (
    not timetable_registry_df.duplicated(
        ["train_number", "seq"]
    ).any()
), "Duplicate timetable stops"

known_station_codes = set(
    station_registry_df["station_code"]
)

assert set(
    timetable_registry_df["station_code"]
).issubset(
    known_station_codes
), "Unknown station in timetable"

expected_segments = (

    len(df)

    - df.groupby(
        ["train_number", "start_date"]
    ).ngroups
)

assert (
    len(segment_history_df)
    == expected_segments
), "Segment count mismatch"


# ==========================================
# 11. FINAL SUMMARY
# ==========================================

summary = {

    "trains":
        len(train_registry_df),

    "stations":
        len(station_registry_df),

    "historical_records":
        len(df),

    "historical_journeys":
        df.groupby(
            ["train_number", "start_date"]
        ).ngroups,

    "stations_with_metadata":
        int(
            station_registry_df[
                "metadata_available"
            ].sum()
        ),

    "stations_missing_metadata":
        len(missing_stations),

    "timetable_stops":
        len(timetable_registry_df),

    "unique_directed_segments":
        len(segment_registry_df),

    "historical_segment_records":
        len(segment_history_df),

    "reported_segment_records":
        int(
            segment_history_df[
                "actual_duration_min"
            ].notna().sum()
        )
}

pd.DataFrame(
    [summary]
).to_csv(
    REPORT_DIR / "registry_summary.csv",
    index=False
)

print("\n" + "=" * 70)
print("FINAL REGISTRY SUMMARY")
print("=" * 70)

for key, value in summary.items():

    print(f"{key}: {value}")

print("\nMetadata directory:")
print(METADATA_DIR)

print("\nRegistry generation completed successfully.")
