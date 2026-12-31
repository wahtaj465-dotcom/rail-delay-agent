
import itertools
import math
from pathlib import Path

import pandas as pd

# ==========================================
# 1. CONFIGURATION
# ==========================================

SERVER_ROOT = Path(__file__).resolve().parents[2]

DATASETS = SERVER_ROOT / "datasets"

METADATA_DIR = DATASETS / "metadata"
PROCESSED_DIR = DATASETS / "processed"
REPORT_DIR = DATASETS / "reports"

STATION_FILE = (
    METADATA_DIR / "station_registry_final.csv"
)

HISTORY_FILE = (
    PROCESSED_DIR / "canonical_route_history.parquet"
)

SEGMENT_FILE = (
    METADATA_DIR / "segment_registry.csv"
)

CANDIDATE_FILE = (
    REPORT_DIR / "final_station_candidates.csv"
)

TARGET_TRAIN = "11421"

TARGET_STATIONS = {
    "JNTR",
    "KEU",
    "WSB"
}


# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================

def haversine_km(lat1, lon1, lat2, lon2):

    values = [lat1, lon1, lat2, lon2]

    if any(pd.isna(value) for value in values):
        return None

    radius = 6371.0088

    lat1, lon1, lat2, lon2 = map(
        math.radians,
        map(float, values)
    )

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1)
        * math.cos(lat2)
        * math.sin(dlon / 2) ** 2
    )

    a = min(1.0, max(0.0, a))

    return round(
        2 * radius * math.asin(math.sqrt(a)),
        3
    )


# ==========================================
# 3. LOAD DATA
# ==========================================

print("=" * 70)
print("GEOGRAPHICAL ERROR DIAGNOSIS")
print("=" * 70)

stations = pd.read_csv(

    STATION_FILE,

    dtype={"station_code": str}
)

segments = pd.read_csv(

    SEGMENT_FILE,

    dtype={
        "from_station": str,
        "to_station": str
    }
)

history = pd.read_parquet(
    HISTORY_FILE
)

candidates = pd.read_csv(
    CANDIDATE_FILE
)

history["train_number"] = (
    history["train_number"]
    .astype(str)
    .str.strip()
)

history["station_code"] = (
    history["station_code"]
    .astype(str)
    .str.strip()
)

lookup = stations.set_index(
    "station_code"
).to_dict("index")


# ==========================================
# 4. INSPECT STATION METADATA
# ==========================================

print("\nTARGET STATION METADATA")

target_metadata = stations[

    stations["station_code"].isin(
        TARGET_STATIONS
    )

].copy()

metadata_columns = [

    "station_code",
    "station_name",
    "latitude",
    "longitude",
    "state",
    "metadata_source",
    "candidate_station_code",
    "finalization_status",
    "metadata_review_required"
]

metadata_columns = [

    column
    for column in metadata_columns
    if column in target_metadata.columns
]

print(

    target_metadata[metadata_columns]
    .to_string(index=False)
)


# ==========================================
# 5. INSPECT COMPLETE TRAIN ROUTE
# ==========================================

train = history[

    history["train_number"].eq(
        TARGET_TRAIN
    )

].copy()

if train.empty:

    raise ValueError(
        f"No records for train {TARGET_TRAIN}"
    )

train["start_date"] = pd.to_datetime(
    train["start_date"]
).dt.normalize()

timestamp_columns = [

    "scheduled_arrival",
    "scheduled_departure",
    "actual_arrival",
    "actual_departure"
]

for column in timestamp_columns:

    train[column] = pd.to_datetime(

        train[column],

        errors="coerce",

        utc=True

    ).dt.tz_convert("Asia/Kolkata")

train = train.sort_values(

    ["start_date", "seq"]
)

print("\nTRAIN DETAILS")

print("Train number:", TARGET_TRAIN)

print(
    "Train name:",
    train["train_name"].iloc[0]
)

print(
    "Historical journeys:",
    train["start_date"].nunique()
)

latest_date = train["start_date"].max()

latest = train[

    train["start_date"].eq(
        latest_date
    )

].copy()

print("\nLATEST COMPLETE ROUTE")

route_records = []

previous = None

for _, row in latest.iterrows():

    code = row["station_code"]

    metadata = lookup.get(code, {})

    latitude = metadata.get("latitude")

    longitude = metadata.get("longitude")

    distance = None

    duration = None

    speed = None

    if previous is not None:

        distance = haversine_km(

            previous["latitude"],

            previous["longitude"],

            latitude,

            longitude
        )

        if (

            pd.notna(row["scheduled_arrival"])

            and pd.notna(
                previous["scheduled_departure"]
            )
        ):

            duration = (

                row["scheduled_arrival"]

                - previous["scheduled_departure"]

            ).total_seconds() / 60

        if (

            distance is not None

            and duration is not None

            and duration > 0
        ):

            speed = round(
                distance * 60 / duration,
                2
            )

    route_records.append({

        "seq": row["seq"],

        "station_code": code,

        "station_name": metadata.get(
            "station_name"
        ),

        "latitude": latitude,

        "longitude": longitude,

        "distance_from_previous_km":
            distance,

        "scheduled_duration_min":
            duration,

        "implied_speed_kmph":
            speed
    })

    previous = {

        "latitude": latitude,

        "longitude": longitude,

        "scheduled_departure":
            row["scheduled_departure"]
    }

route_report = pd.DataFrame(
    route_records
)

print(
    route_report.to_string(index=False)
)


# ==========================================
# 6. INSPECT HISTORICAL SEGMENT DURATIONS
# ==========================================

print("\nHISTORICAL SEGMENT ANALYSIS")

segment_records = []

for run_date, journey in train.groupby(
    "start_date"
):

    journey = journey.sort_values("seq")

    rows = list(
        journey.to_dict("records")
    )

    for first, second in itertools.pairwise(rows):

        start = first["station_code"]

        end = second["station_code"]

        if not (

            start in TARGET_STATIONS

            or end in TARGET_STATIONS
        ):

            continue

        scheduled_duration = None

        actual_duration = None

        if (

            pd.notna(
                first["scheduled_departure"]
            )

            and pd.notna(
                second["scheduled_arrival"]
            )
        ):

            scheduled_duration = (

                second["scheduled_arrival"]

                - first["scheduled_departure"]

            ).total_seconds() / 60

        reported_pair = (

            pd.notna(first["departure_reported"])

            and bool(first["departure_reported"])

            and pd.notna(second["arrival_reported"])

            and bool(second["arrival_reported"])
        )

        if (

            reported_pair

            and pd.notna(
                first["actual_departure"]
            )

            and pd.notna(
                second["actual_arrival"]
            )
        ):

            actual_duration = (

                second["actual_arrival"]

                - first["actual_departure"]

            ).total_seconds() / 60

        segment_records.append({

            "run_date": run_date,

            "from_station": start,

            "to_station": end,

            "scheduled_duration_min":
                scheduled_duration,

            "actual_duration_min":
                actual_duration,

            "reported_pair":
                reported_pair
        })

segment_history = pd.DataFrame(
    segment_records
)

duration_summary = (

    segment_history.groupby(

        ["from_station", "to_station"]

    ).agg(

        observations=(
            "run_date", "count"
        ),

        scheduled_minimum=(
            "scheduled_duration_min", "min"
        ),

        scheduled_median=(
            "scheduled_duration_min", "median"
        ),

        scheduled_maximum=(
            "scheduled_duration_min", "max"
        ),

        actual_median=(
            "actual_duration_min", "median"
        ),

        actual_minimum=(
            "actual_duration_min", "min"
        ),

        reported_pairs=(
            "reported_pair", "sum"
        )

    ).reset_index()
)

print(

    duration_summary.to_string(
        index=False
    )
)


# ==========================================
# 7. CHECK ALTERNATIVE KEU COORDINATES
# ==========================================

print("\nALTERNATIVE KEU CANDIDATES")

keu_candidates = candidates[

    candidates["target_code"].eq("KEU")

].copy()

print(

    keu_candidates[

        [
            "candidate_code",
            "station_name",
            "state",
            "latitude_raw",
            "longitude_raw",
            "source"
        ]

    ].drop_duplicates()
    .to_string(index=False)
)


# ==========================================
# 8. CHECK ALL CONNECTED SEGMENTS
# ==========================================

print("\nCONNECTED SEGMENTS")

connected = segments[

    segments["from_station"].isin(
        TARGET_STATIONS
    )

    | segments["to_station"].isin(
        TARGET_STATIONS
    )

].copy()

print(

    connected[

        [
            "from_station",
            "to_station",
            "historical_observations",
            "median_scheduled_duration_min",
            "median_actual_duration_min"
        ]

    ].to_string(index=False)
)


# ==========================================
# 9. SAVE DIAGNOSTIC REPORTS
# ==========================================

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

target_metadata.to_csv(

    REPORT_DIR
    / "geographical_station_diagnostics.csv",

    index=False
)

route_report.to_csv(

    REPORT_DIR
    / "train_11421_route_diagnostics.csv",

    index=False
)

segment_history.to_csv(

    REPORT_DIR
    / "geographical_segment_history.csv",

    index=False
)

duration_summary.to_csv(

    REPORT_DIR
    / "geographical_duration_summary.csv",

    index=False
)

print("\n" + "=" * 70)

print("DIAGNOSTIC SUMMARY")

print("=" * 70)

print("Train:", TARGET_TRAIN)

print(
    "Historical journeys:",
    train["start_date"].nunique()
)

print(
    "Route stations:",
    len(route_report)
)

print(
    "Target stations inspected:",
    len(target_metadata)
)

print(
    "Historical segment records:",
    len(segment_history)
)

print(
    "Connected segments:",
    len(connected)
)

print(
    "\nNo historical records or station "
    "coordinates have been modified."
)

print(
    "\nGeographical diagnosis completed."
)
