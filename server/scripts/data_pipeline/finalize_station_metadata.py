
import math
from pathlib import Path

import pandas as pd

# ==========================================
# 1. CONFIGURATION
# ==========================================

SERVER_ROOT = Path(__file__).resolve().parents[2]

DATASETS = SERVER_ROOT / "datasets"

METADATA_DIR = DATASETS / "metadata"
REPORT_DIR = DATASETS / "reports"

INPUT_FILE = (
    METADATA_DIR / "station_registry_recovered.csv"
)

SEGMENT_FILE = (
    METADATA_DIR / "segment_registry.csv"
)

OUTPUT_FILE = (
    METADATA_DIR / "station_registry_final.csv"
)

DATAMEET_URL = (
    "https://github.com/datameet/railways"
)

SUPPLEMENTARY_URL = (
    "https://huggingface.co/datasets/"
    "therajasekhar/india-public-railway-stations"
)


# ==========================================
# 2. STATION METADATA OVERRIDES
# ==========================================

overrides = [

    {
        "station_code": "GKG",
        "station_name": "Gokulgarh",
        "latitude": 28.24702333,
        "longitude": 76.61791667,
        "state": "Haryana",
        "candidate_code": "GKLG",
        "source_url": SUPPLEMENTARY_URL,
        "verification_status": "provisional_alias",
        "reason": "Matching name, state and route context"
    },

    

    {
    "station_code": "KEU",
    "station_name": "Kettur",
    "latitude": 18.29000,
    "longitude": 74.95282,
    "state": "Maharashtra",
    "candidate_code": "KEU",
    "source_url": (
        "https://railtraininfo.com/stations/keu"
    ),
    "verification_status": "externally_corroborated",
    "reason": (
        "KEU identified as Kettur, also known as Parewadi. "
        "Coordinates corroborated by "
        "https://railtribe.in/station/kettur-keu. "
        "Train 11421 route confirms KEU between JNTR "
        "and WSB. KEM is a separate station at stop 13. "
        "Previous Kem and Kiul mappings rejected."
    )
    },

    {
        "station_code": "NBJU",
        "station_name": "New Barauni Junction",
        "latitude": 25.46222,
        "longitude": 85.98806,
        "state": "Bihar",
        "candidate_code": "NBJU",
        "source_url": (
            "https://en.wikipedia.org/wiki/"
            "New_Barauni_Junction"
        ),
        "verification_status": "externally_corroborated",
        "reason": "Station identity confirmed by railway station list"
    },

    {
        "station_code": "NNHT",
        "station_name": "Nonihat",
        "latitude": 24.476245,
        "longitude": 87.14252,
        "state": "Jharkhand",
        "candidate_code": "NNAT",
        "source_url": SUPPLEMENTARY_URL,
        "verification_status": "provisional_alias",
        "reason": "Matching name, state and route context"
    },

    {
        "station_code": "PLHW",
        "station_name": "Palhawas",
        "latitude": 28.35974,
        "longitude": 76.62999833,
        "state": "Haryana",
        "candidate_code": "PLWS",
        "source_url": SUPPLEMENTARY_URL,
        "verification_status": "provisional_alias",
        "reason": "Matching name, state and route context"
    },

    {
        "station_code": "VGLJ",
        "station_name": (
            "Virangana Lakshmibai Jhansi Junction"
        ),
        "latitude": 25.443585,
        "longitude": 78.552985,
        "state": "Uttar Pradesh",
        "candidate_code": "JHS",
        "source_url": DATAMEET_URL,
        "verification_status": "provisional_alias",
        "reason": "Historical Jhansi Junction candidate"
    },

    {
        "station_code": "KAWR",
        "station_name": "Karwar",
        "latitude": 14.821387,
        "longitude": 74.183139,
        "state": "Karnataka",
        "candidate_code": "KAWR",
        "source_url": DATAMEET_URL,
        "verification_status": "externally_corroborated",
        "reason": "DataMeet coordinates supported by OSM-derived location"
    }
]


# ==========================================
# 3. HELPER FUNCTIONS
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

    radius = 6371.0088

    lat1 = math.radians(float(lat1))
    lon1 = math.radians(float(lon1))

    lat2 = math.radians(float(lat2))
    lon2 = math.radians(float(lon2))

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1)
        * math.cos(lat2)
        * math.sin(dlon / 2) ** 2
    )

    a = min(1.0, max(0.0, a))

    return (
        2 * radius
        * math.asin(math.sqrt(a))
    )


# ==========================================
# 4. LOAD STATION REGISTRY
# ==========================================

print("=" * 70)
print("FINAL STATION METADATA GENERATION")
print("=" * 70)

registry = pd.read_csv(
    INPUT_FILE,
    dtype={"station_code": str}
)

segments = pd.read_csv(
    SEGMENT_FILE,
    dtype={
        "from_station": str,
        "to_station": str
    }
)

original_codes = set(
    registry["station_code"]
)

assert registry["station_code"].is_unique

print("Original stations:", len(registry))

print(
    "Complete before finalization:",
    int(registry["metadata_available"].sum())
)

registry["finalization_status"] = "unchanged"

registry["candidate_station_code"] = None

registry["override_source_url"] = None

registry["override_reason"] = None

registry["previous_latitude"] = float("nan")

registry["previous_longitude"] = float("nan")


# ==========================================
# 5. APPLY METADATA OVERRIDES
# ==========================================

applied = []

for item in overrides:

    code = item["station_code"]

    mask = registry["station_code"].eq(code)

    if mask.sum() != 1:

        raise ValueError(
            f"Expected one registry entry for {code}"
        )

    if not valid_coordinates(
        item["latitude"],
        item["longitude"]
    ):

        raise ValueError(
            f"Invalid coordinates for {code}"
        )

    # Preserve old coordinates for auditing.

    registry.loc[
        mask, "previous_latitude"
    ] = registry.loc[
        mask, "latitude"
    ].values

    registry.loc[
        mask, "previous_longitude"
    ] = registry.loc[
        mask, "longitude"
    ].values

    # Apply new metadata.

    for column in [
        "station_name",
        "latitude",
        "longitude",
        "state"
    ]:

        registry.loc[
            mask, column
        ] = item[column]

    registry.loc[
        mask, "metadata_available"
    ] = True

    registry.loc[
        mask, "metadata_source"
    ] = "manual_source_review"

    registry.loc[
        mask, "metadata_review_required"
    ] = (
        item["verification_status"]
        == "provisional_alias"
    )

    registry.loc[
        mask, "candidate_station_code"
    ] = item["candidate_code"]

    registry.loc[
        mask, "override_source_url"
    ] = item["source_url"]

    registry.loc[
        mask, "override_reason"
    ] = item["reason"]

    registry.loc[
        mask, "finalization_status"
    ] = item["verification_status"]

    applied.append(item)

    print(

        "UPDATED:",

        code,

        item["station_name"],

        item["latitude"],

        item["longitude"],

        item["verification_status"]
    )


# ==========================================
# 6. VALIDATE STATION REGISTRY
# ==========================================

assert len(registry) == 269

assert registry["station_code"].is_unique

assert set(
    registry["station_code"]
) == original_codes

registry["coordinates_valid"] = [

    valid_coordinates(lat, lon)

    for lat, lon in zip(

        registry["latitude"],

        registry["longitude"], strict=False
    )
]

registry["metadata_available"] = (

    registry["coordinates_valid"]

    & registry["station_name"].notna()

    & registry["station_name"]
        .astype(str)
        .str.strip()
        .ne("")
)

complete = int(
    registry["metadata_available"].sum()
)

missing = registry[
    ~registry["metadata_available"]
].copy()

print("\nSTATION VALIDATION")

print("Total stations:", len(registry))

print("Complete stations:", complete)

print("Missing stations:", len(missing))

print(
    f"Metadata coverage: "
    f"{complete / len(registry) * 100:.2f}%"
)


# ==========================================
# 7. GEOGRAPHICAL CONSISTENCY CHECK
# ==========================================

lookup = registry.set_index(
    "station_code"
).to_dict("index")

segment_checks = []

for _, row in segments.iterrows():

    start = row["from_station"]

    end = row["to_station"]

    first = lookup.get(start)

    second = lookup.get(end)

    duration = pd.to_numeric(

        row["median_scheduled_duration_min"],

        errors="coerce"
    )

    distance = None

    implied_speed = None

    flags = []

    if first is None or second is None:

        flags.append("unknown_station")

    elif not (

        first["metadata_available"]

        and second["metadata_available"]
    ):

        flags.append("missing_coordinates")

    else:

        distance = haversine_km(

            first["latitude"],

            first["longitude"],

            second["latitude"],

            second["longitude"]
        )

        if distance < 0.1:

            flags.append("nearly_identical_coordinates")

        if pd.notna(duration) and duration > 0:

            implied_speed = (

                distance / (duration / 60)
            )

            if implied_speed > 180:

                flags.append(
                    "high_implied_speed"
                )

        else:

            flags.append(
                "invalid_scheduled_duration"
            )

    segment_checks.append({

        "from_station": start,

        "to_station": end,

        "geodesic_distance_km": (

            round(distance, 3)

            if distance is not None

            else None
        ),

        "median_scheduled_duration_min":
            duration,

        "implied_geodesic_speed_kmph": (

            round(implied_speed, 2)

            if implied_speed is not None

            else None
        ),

        "review_required": bool(flags),

        "review_reason": "; ".join(flags)
    })


# ==========================================
# 8. CREATE VALIDATION REPORTS
# ==========================================

checks = pd.DataFrame(
    segment_checks
)

suspicious = checks[
    checks["review_required"]
].copy()

station_review = registry[

    registry["metadata_review_required"]

    | registry["recovery_status"].eq(
        "provisionally_recovered"
    )

].copy()

assert len(checks) == len(segments)

print("\nGEOGRAPHICAL CONSISTENCY CHECK")

print("Segments checked:", len(checks))

print(
    "Segments with coordinates:",
    checks["geodesic_distance_km"]
    .notna()
    .sum()
)

print(
    "Segments requiring review:",
    len(suspicious)
)

if not suspicious.empty:

    print("\nSUSPICIOUS SEGMENTS")

    print(

        suspicious.to_string(
            index=False
        )
    )


# ==========================================
# 9. SAVE FINAL OUTPUTS
# ==========================================

registry = registry.sort_values(
    "station_code"
).reset_index(drop=True)

registry.to_csv(
    OUTPUT_FILE,
    index=False
)

pd.DataFrame(applied).to_csv(

    METADATA_DIR
    / "station_metadata_overrides.csv",

    index=False
)

checks.to_csv(

    REPORT_DIR
    / "segment_geographical_validation.csv",

    index=False
)

suspicious.to_csv(

    REPORT_DIR
    / "suspicious_segments.csv",

    index=False
)

missing.to_csv(

    REPORT_DIR
    / "final_missing_stations.csv",

    index=False
)

station_review.to_csv(

    REPORT_DIR
    / "final_station_review.csv",

    index=False
)


# ==========================================
# 10. FINAL SUMMARY
# ==========================================

summary = {

    "total_stations": len(registry),

    "overrides_applied": len(applied),

    "complete_stations": complete,

    "missing_stations": len(missing),

    "metadata_coverage_percent":
        round(complete / len(registry) * 100, 2),

    "stations_requiring_review":
        len(station_review),

    "segments_checked": len(checks),

    "segments_with_coordinates": int(

        checks["geodesic_distance_km"]
        .notna()
        .sum()
    ),

    "suspicious_segments": len(suspicious)
}

pd.DataFrame(
    [summary]
).to_csv(

    REPORT_DIR
    / "final_station_summary.csv",

    index=False
)

print("\n" + "=" * 70)

print("FINAL METADATA SUMMARY")

print("=" * 70)

for key, value in summary.items():

    print(f"{key}: {value}")

print("\nFinal registry:", OUTPUT_FILE)

print(
    "\nStation metadata finalization completed."
)

print(
    "Review flagged stations and segments "
    "before production integration."
)
