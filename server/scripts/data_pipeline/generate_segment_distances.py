
import json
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

SEGMENT_FILE = (
    METADATA_DIR / "segment_registry.csv"
)

HISTORY_FILE = (
    PROCESSED_DIR / "segment_history.parquet"
)

STATION_REVIEW_FILE = (
    REPORT_DIR / "final_station_review.csv"
)

OUTPUT_FILE = (
    METADATA_DIR / "segment_registry_enriched.csv"
)

HISTORY_OUTPUT = (
    PROCESSED_DIR / "segment_history_enriched.parquet"
)

EARTH_RADIUS_KM = 6371.0088

MIN_DISTANCE_KM = 0.1

MAX_IMPLIED_SPEED_KMPH = 180

EXPECTED_SEGMENTS = 352

EXPECTED_HISTORY_ROWS = 28750


# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================

def valid_coordinates(latitude, longitude):

    try:

        latitude = float(latitude)
        longitude = float(longitude)

    except (TypeError, ValueError):

        return False

    return (
        math.isfinite(latitude)
        and math.isfinite(longitude)
        and 6 <= latitude <= 38
        and 68 <= longitude <= 98
    )


def haversine_km(lat1, lon1, lat2, lon2):

    lat1, lon1, lat2, lon2 = map(

        math.radians,

        map(
            float,
            [lat1, lon1, lat2, lon2]
        )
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

    distance = (

        2
        * EARTH_RADIUS_KM
        * math.asin(math.sqrt(a))
    )

    return distance


def calculate_bearing(lat1, lon1, lat2, lon2):

    lat1, lon1, lat2, lon2 = map(

        math.radians,

        map(
            float,
            [lat1, lon1, lat2, lon2]
        )
    )

    dlon = lon2 - lon1

    x = (
        math.sin(dlon)
        * math.cos(lat2)
    )

    y = (

        math.cos(lat1)
        * math.sin(lat2)

        - math.sin(lat1)
        * math.cos(lat2)
        * math.cos(dlon)
    )

    bearing = math.degrees(
        math.atan2(x, y)
    )

    return (bearing + 360) % 360


def calculate_speed(distance, duration):

    if distance is None or pd.isna(distance):

        return None

    if duration is None or pd.isna(duration):

        return None

    if duration <= 0:

        return None

    return distance * 60 / duration


# ==========================================
# 3. LOAD INPUT DATA
# ==========================================

print("=" * 70)
print("SEGMENT DISTANCE AND FEATURE GENERATION")
print("=" * 70)

for path in [

    STATION_FILE,
    SEGMENT_FILE,
    HISTORY_FILE,
    STATION_REVIEW_FILE
]:

    if not path.exists():

        raise FileNotFoundError(path)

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

station_review = pd.read_csv(

    STATION_REVIEW_FILE,

    dtype={"station_code": str}
)

review_codes = set(
    station_review["station_code"]
)

print("Stations:", len(stations))

print("Directed segments:", len(segments))

print("Historical segment rows:", len(history))

print(
    "Stations pending verification:",
    len(review_codes)
)

assert stations["station_code"].is_unique

assert len(segments) == EXPECTED_SEGMENTS

assert len(history) == EXPECTED_HISTORY_ROWS

assert not segments.duplicated(

    ["from_station", "to_station"]

).any()

station_lookup = stations.set_index(

    "station_code"

).to_dict("index")


# ==========================================
# 4. GENERATE SEGMENT FEATURES
# ==========================================

print("\nGenerating geographical features...")

enriched_records = []

for _, row in segments.iterrows():

    start_code = row["from_station"]

    end_code = row["to_station"]

    first = station_lookup.get(start_code)

    second = station_lookup.get(end_code)

    record = row.to_dict()

    flags = []

    distance = None

    bearing = None

    bearing_sin = None

    bearing_cos = None

    scheduled_speed = None

    actual_speed = None

    coordinate_review = (

        start_code in review_codes

        or end_code in review_codes
    )

    scheduled_duration = pd.to_numeric(

        row["median_scheduled_duration_min"],

        errors="coerce"
    )

    actual_duration = pd.to_numeric(

        row["median_actual_duration_min"],

        errors="coerce"
    )

    # --------------------------------------
    # Check station existence
    # --------------------------------------

    if first is None or second is None:

        flags.append("unknown_station")

    elif not (

        valid_coordinates(

            first["latitude"],

            first["longitude"]
        )

        and valid_coordinates(

            second["latitude"],

            second["longitude"]
        )
    ):

        flags.append("invalid_coordinates")

    else:

        # ----------------------------------
        # Calculate geographical distance
        # ----------------------------------

        distance = haversine_km(

            first["latitude"],

            first["longitude"],

            second["latitude"],

            second["longitude"]
        )

        if distance < MIN_DISTANCE_KM:

            flags.append(
                "nearly_identical_coordinates"
            )

        else:

            # ------------------------------
            # Calculate direction of travel
            # ------------------------------

            bearing = calculate_bearing(

                first["latitude"],

                first["longitude"],

                second["latitude"],

                second["longitude"]
            )

            bearing_sin = math.sin(
                math.radians(bearing)
            )

            bearing_cos = math.cos(
                math.radians(bearing)
            )

        # ----------------------------------
        # Calculate implied speeds
        # ----------------------------------

        scheduled_speed = calculate_speed(

            distance,

            scheduled_duration
        )

        actual_speed = calculate_speed(

            distance,

            actual_duration
        )

        if scheduled_speed is None:

            flags.append(
                "invalid_scheduled_duration"
            )

        elif scheduled_speed > MAX_IMPLIED_SPEED_KMPH:

            flags.append(
                "high_scheduled_implied_speed"
            )

        if (

            actual_speed is not None

            and actual_speed > MAX_IMPLIED_SPEED_KMPH
        ):

            flags.append(
                "high_actual_implied_speed"
            )

    # --------------------------------------
    # Historical reporting coverage
    # --------------------------------------

    observations = int(
        row["historical_observations"]
    )

    reported = int(
        row["reported_observations"]
    )

    if not 0 <= reported <= observations:

        raise ValueError(

            f"Invalid reporting counts: "
            f"{start_code} -> {end_code}"
        )

    reporting_coverage = (

        reported / observations

        if observations > 0

        else None
    )

    # --------------------------------------
    # Distance reliability
    # --------------------------------------

    sanity_check_passed = (

        distance is not None

        and not flags
    )

    distance_reliable = (

        sanity_check_passed

        and not coordinate_review
    )

    # Preserve calculated values for auditing.
    # Only expose conservative usable values
    # for downstream modelling.

    usable_distance = (

        distance

        if distance_reliable

        else None
    )

    # --------------------------------------
    # Add features
    # --------------------------------------

    record.update({

        "from_station_name": (

            first["station_name"]

            if first is not None

            else None
        ),

        "to_station_name": (

            second["station_name"]

            if second is not None

            else None
        ),

        "geodesic_distance_km": (

            round(distance, 4)

            if distance is not None

            else None
        ),

        "geodesic_distance_source":
            "haversine_station_coordinates",

        "rail_distance_km": None,

        "distance_source":
            "actual_rail_distance_unavailable",

        "bearing_degrees": (

            round(bearing, 3)

            if bearing is not None

            else None
        ),

        "bearing_sin": (

            round(bearing_sin, 6)

            if bearing_sin is not None

            else None
        ),

        "bearing_cos": (

            round(bearing_cos, 6)

            if bearing_cos is not None

            else None
        ),

        "scheduled_geodesic_speed_kmph": (

            round(scheduled_speed, 3)

            if scheduled_speed is not None

            else None
        ),

        "median_actual_geodesic_speed_kmph": (

            round(actual_speed, 3)

            if actual_speed is not None

            else None
        ),

        "reporting_coverage": (

            round(reporting_coverage, 6)

            if reporting_coverage is not None

            else None
        ),

        "coordinate_review_required":
            coordinate_review,

        "geographical_sanity_check_passed":
            sanity_check_passed,

        "distance_reliable":
            distance_reliable,

        "usable_geodesic_distance_km": (

            round(usable_distance, 4)

            if usable_distance is not None

            else None
        ),

        "geographical_review_reason":

            "; ".join(

                flags + (

                    ["provisional_station_metadata"]

                    if coordinate_review

                    else []
                )
            )
    })

    enriched_records.append(record)


# ==========================================
# 5. BUILD ENRICHED SEGMENT REGISTRY
# ==========================================

enriched = pd.DataFrame(
    enriched_records
)

enriched = enriched.sort_values(

    ["from_station", "to_station"]

).reset_index(drop=True)

assert len(enriched) == len(segments)

assert not enriched.duplicated(

    ["from_station", "to_station"]

).any()

assert enriched["rail_distance_km"].isna().all()

print("\nSEGMENT FEATURES GENERATED")

print("Total segments:", len(enriched))

print(

    "Geographical distances available:",

    enriched["geodesic_distance_km"]
    .notna()
    .sum()
)

print(

    "Sanity checks passed:",

    enriched["geographical_sanity_check_passed"]
    .sum()
)

print(

    "Segments with provisional coordinates:",

    enriched["coordinate_review_required"]
    .sum()
)

print(

    "Conservatively usable distances:",

    enriched["distance_reliable"].sum()
)


# ==========================================
# 6. JOIN STATIC GEOGRAPHICAL FEATURES
#    WITH HISTORICAL SEGMENT OBSERVATIONS
# ==========================================

print("\nEnriching historical segment observations...")

# Do not join full-period historical averages
# into the observation-level ML dataset.
# This avoids introducing obvious future
# information into individual historical rows.

static_features = [

    "from_station",

    "to_station",

    "geodesic_distance_km",

    "usable_geodesic_distance_km",

    "geodesic_distance_source",

    "bearing_degrees",

    "bearing_sin",

    "bearing_cos",

    "coordinate_review_required",

    "distance_reliable"
]

history_enriched = history.merge(

    enriched[static_features],

    on=[
        "from_station",
        "to_station"
    ],

    how="left",

    validate="many_to_one",

    indicator=True
)

unmatched = history_enriched[

    history_enriched["_merge"].ne("both")
]

if not unmatched.empty:

    raise ValueError(

        f"{len(unmatched)} historical rows "
        "could not be matched to segment metadata"
    )

history_enriched = history_enriched.drop(

    columns=["_merge"]
)

assert len(history_enriched) == len(history)

# Mask direction features when coordinates
# are not sufficiently reliable.

unreliable = ~history_enriched["distance_reliable"]

history_enriched.loc[

    unreliable,

    [
        "bearing_degrees",
        "bearing_sin",
        "bearing_cos"
    ]

] = float("nan")

# Calculate speed using each journey's own
# scheduled duration, not full-period medians.

history_enriched["scheduled_geodesic_speed_kmph"] = [

    calculate_speed(distance, duration)

    for distance, duration in zip(

        history_enriched[
            "usable_geodesic_distance_km"
        ],

        history_enriched[
            "scheduled_duration_min"
        ], strict=False
    )
]

# Actual duration and additional delay remain
# historical outcomes, not automatically valid
# prediction-time input features.

print(

    "Original historical rows:",

    len(history)
)

print(

    "Enriched historical rows:",

    len(history_enriched)
)

print(

    "Unmatched historical rows:",

    len(unmatched)
)


# ==========================================
# 7. BUILD REVIEW REPORTS
# ==========================================

suspicious = enriched[

    ~enriched[
        "geographical_sanity_check_passed"
    ]

].copy()

provisional_segments = enriched[

    enriched["coordinate_review_required"]

].copy()

reliable = enriched[

    enriched["distance_reliable"]

].copy()

distance_statistics = enriched[

    "geodesic_distance_km"

].describe()

print("\nDISTANCE STATISTICS")

print(distance_statistics.to_string())

print("\nLONGEST GEOGRAPHICAL SEGMENTS")

display_columns = [

    "from_station",

    "to_station",

    "geodesic_distance_km",

    "median_scheduled_duration_min",

    "scheduled_geodesic_speed_kmph",

    "distance_reliable"
]

print(

    enriched.nlargest(

        10,

        "geodesic_distance_km"

    )[display_columns]

    .to_string(index=False)
)

if not suspicious.empty:

    print("\nSEGMENTS REQUIRING SANITY REVIEW")

    print(

        suspicious[

            [*display_columns, "geographical_review_reason"]

        ].to_string(index=False)
    )


# ==========================================
# 8. SAVE OUTPUT FILES
# ==========================================

METADATA_DIR.mkdir(

    parents=True,

    exist_ok=True
)

REPORT_DIR.mkdir(

    parents=True,

    exist_ok=True
)

enriched.to_csv(

    OUTPUT_FILE,

    index=False
)

history_enriched.to_parquet(

    HISTORY_OUTPUT,

    index=False,

    engine="pyarrow",

    compression="snappy"
)

suspicious.to_csv(

    REPORT_DIR
    / "segment_distance_anomalies.csv",

    index=False
)

provisional_segments.to_csv(

    REPORT_DIR
    / "provisional_coordinate_segments.csv",

    index=False
)

distance_statistics.to_csv(

    REPORT_DIR
    / "segment_distance_statistics.csv",

    header=["value"]
)


# ==========================================
# 9. SAVE METHODOLOGY AND FEATURE POLICY
# ==========================================

methodology = {

    "distance_method": "Haversine formula",

    "earth_radius_km": EARTH_RADIUS_KM,

    "minimum_distance_km": MIN_DISTANCE_KM,

    "maximum_implied_speed_kmph":
        MAX_IMPLIED_SPEED_KMPH,

    "actual_rail_distance_available": False,

    "distance_interpretation": (
        "Geodesic distance is a geographical "
        "proxy, not actual railway track distance."
    ),

    "reliability_policy": (
        "Distance must pass geographical "
        "sanity checks and neither endpoint "
        "may require metadata review."
    ),

    "verification_limitation": (
        "Passing checks does not independently "
        "verify station coordinates."
    ),

    "historical_aggregate_policy": (
        "Full-period historical aggregates are "
        "descriptive only. Recompute aggregates "
        "within training windows for ML evaluation."
    ),

    "prediction_feature_policy": (
        "Actual travel duration and additional "
        "delay must not be used as future inputs "
        "when predicting the same segment."
    ),

    "missing_value_policy": (
        "Unreliable geographical features remain "
        "null rather than being replaced with "
        "invented distances or zeros."
    )
}

with open(

    METADATA_DIR
    / "segment_feature_methodology.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        methodology,

        file,

        indent=4
    )


# ==========================================
# 10. FINAL SUMMARY
# ==========================================

summary = {

    "total_stations": len(stations),

    "total_directed_segments": len(enriched),

    "geographical_distances_available": int(

        enriched["geodesic_distance_km"]
        .notna()
        .sum()
    ),

    "actual_rail_distances_available": int(

        enriched["rail_distance_km"]
        .notna()
        .sum()
    ),

    "segments_passing_sanity_checks": int(

        enriched["geographical_sanity_check_passed"]
        .sum()
    ),

    "segments_requiring_sanity_review":
        len(suspicious),

    "segments_with_provisional_coordinates":
        len(provisional_segments),

    "reliable_distance_segments":
        len(reliable),

    "historical_segment_rows":
        len(history_enriched),

    "reported_segment_observations": int(

        enriched["reported_observations"].sum()
    ),

    "unmatched_historical_rows":
        len(unmatched)
}

pd.DataFrame(

    [summary]

).to_csv(

    REPORT_DIR
    / "segment_feature_summary.csv",

    index=False
)

print("\n" + "=" * 70)

print("SEGMENT FEATURE GENERATION SUMMARY")

print("=" * 70)

for key, value in summary.items():

    print(f"{key}: {value}")

print("\nGenerated files:")

print(OUTPUT_FILE)

print(HISTORY_OUTPUT)

print(

    "\nSegment distance and feature "
    "generation completed successfully."
)
