
from pathlib import Path
from collections import defaultdict
import json
import math
import hashlib

import pandas as pd


# ==========================================
# 1. CONFIGURATION
# ==========================================

SERVER_ROOT = Path(__file__).resolve().parents[2]

METADATA_DIR = SERVER_ROOT / "datasets" / "metadata"

EXTERNAL_DIR = SERVER_ROOT / "datasets" / "external"

REPORT_DIR = SERVER_ROOT / "datasets" / "reports"

REGISTRY_FILE = (
    METADATA_DIR / "station_registry.csv"
)

EXTERNAL_FILE = (
    EXTERNAL_DIR / "datameet_stations.json"
)

SOURCE_URL = (
    "https://github.com/datameet/railways"
)

for path in [REGISTRY_FILE, EXTERNAL_FILE]:

    if not path.exists():
        raise FileNotFoundError(path)

REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("RAILWAY STATION METADATA ENRICHMENT")
print("=" * 70)


# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================

def normalize_code(value):

    if value is None or pd.isna(value):
        return ""

    return str(value).strip().upper()


def normalize_text(value):

    if value is None or pd.isna(value):
        return None

    value = str(value).strip()

    if value.lower() in {
        "", "none", "null", "nan"
    }:
        return None

    return value


def valid_coordinates(latitude, longitude):

    try:

        latitude = float(latitude)
        longitude = float(longitude)

    except (ValueError, TypeError):

        return False

    if not (
        math.isfinite(latitude)
        and math.isfinite(longitude)
    ):
        return False

    # Broad geographical bounds for India.
    # This is a sanity check, not proof
    # that the station location is correct.

    return (
        6 <= latitude <= 38
        and 68 <= longitude <= 98
    )


def haversine_km(lat1, lon1, lat2, lon2):

    radius = 6371.0088

    lat1 = math.radians(float(lat1))
    lon1 = math.radians(float(lon1))

    lat2 = math.radians(float(lat2))
    lon2 = math.radians(float(lon2))

    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1

    a = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(lat1)
        * math.cos(lat2)
        * math.sin(delta_lon / 2) ** 2
    )

    a = min(1.0, max(0.0, a))

    return (
        2 * radius
        * math.asin(math.sqrt(a))
    )


# ==========================================
# 3. LOAD OUR STATION REGISTRY
# ==========================================

registry = pd.read_csv(

    REGISTRY_FILE,

    dtype={
        "station_code": str
    }
)

registry["station_code"] = (
    registry["station_code"]
    .apply(normalize_code)
)

assert registry["station_code"].is_unique

assert registry["station_code"].ne("").all()

print(
    "Stations in our registry:",
    len(registry)
)


# ==========================================
# 4. LOAD EXTERNAL STATION DATASET
# ==========================================

with open(
    EXTERNAL_FILE,
    encoding="utf-8"
) as file:

    external_data = json.load(file)

if external_data.get("type") != "FeatureCollection":

    raise ValueError(
        "Expected a GeoJSON FeatureCollection"
    )

features = external_data.get(
    "features", []
)

print(
    "External station features:",
    len(features)
)

station_candidates = defaultdict(list)

invalid_external_records = 0


# ==========================================
# 5. EXTRACT EXTERNAL STATION METADATA
# ==========================================

for feature in features:

    properties = (
        feature.get("properties") or {}
    )

    geometry = (
        feature.get("geometry") or {}
    )

    code = normalize_code(
        properties.get("code")
    )

    name = normalize_text(
        properties.get("name")
    )

    coordinates = geometry.get(
        "coordinates"
    )

    if (
        not code
        or not name
        or geometry.get("type") != "Point"
        or not isinstance(coordinates, list)
        or len(coordinates) < 2
    ):

        invalid_external_records += 1

        continue

    longitude = coordinates[0]

    latitude = coordinates[1]

    if not valid_coordinates(
        latitude, longitude
    ):

        invalid_external_records += 1

        continue

    station_candidates[code].append({

        "station_code": code,

        "station_name": name,

        "latitude": float(latitude),

        "longitude": float(longitude),

        "state": normalize_text(
            properties.get("state")
        ),

        "zone": normalize_text(
            properties.get("zone")
        ),

        "address": normalize_text(
            properties.get("address")
        )
    })

print(
    "Usable external station codes:",
    len(station_candidates)
)

print(
    "Invalid external records:",
    invalid_external_records
)


# ==========================================
# 6. HANDLE DUPLICATE STATION CODES
# ==========================================

external_lookup = {}

conflicting_codes = set()

external_conflicts = []

for code, candidates in (
    station_candidates.items()
):

    reference = candidates[0]

    conflict = False

    for candidate in candidates[1:]:

        distance = haversine_km(

            reference["latitude"],

            reference["longitude"],

            candidate["latitude"],

            candidate["longitude"]
        )

        # Flag different coordinates
        # more than 2 km apart.

        if distance > 2:

            conflict = True

            external_conflicts.append({

                "station_code": code,

                "reference_name":
                    reference["station_name"],

                "candidate_name":
                    candidate["station_name"],

                "reference_latitude":
                    reference["latitude"],

                "reference_longitude":
                    reference["longitude"],

                "candidate_latitude":
                    candidate["latitude"],

                "candidate_longitude":
                    candidate["longitude"],

                "distance_difference_km":
                    round(distance, 3)
            })

    if conflict:

        conflicting_codes.add(code)

        continue

    # Deterministically prefer the
    # most complete candidate.

    candidates.sort(

        key=lambda item: (

            -sum(
                value is not None
                for value in item.values()
            ),

            item["station_name"],

            item["latitude"],

            item["longitude"]
        )
    )

    external_lookup[code] = candidates[0]

print(
    "Conflicting external station codes:",
    len(conflicting_codes)
)


# ==========================================
# 7. ENRICH OUR STATION REGISTRY
# ==========================================

enriched_records = []

coordinate_disagreements = []

original_complete_count = 0

newly_enriched_count = 0

external_matches = 0

for _, row in registry.iterrows():

    record = row.to_dict()

    code = record["station_code"]

    existing_name = normalize_text(
        record.get("station_name")
    )

    existing_coordinates_valid = (
        valid_coordinates(

            record.get("latitude"),

            record.get("longitude")
        )
    )

    existing_complete = (

        existing_name is not None

        and existing_coordinates_valid
    )

    if existing_complete:

        original_complete_count += 1

    external = external_lookup.get(code)

    record["state"] = None

    record["zone"] = None

    record["address"] = None

    record["metadata_review_required"] = False

    record["external_match"] = (
        external is not None
    )

    record["external_source_url"] = None

    record["coordinate_difference_km"] = None

    if external is not None:

        external_matches += 1

        record["state"] = external["state"]

        record["zone"] = external["zone"]

        record["address"] = external["address"]

        record["external_source_url"] = SOURCE_URL

        if existing_complete:

            difference = haversine_km(

                record["latitude"],

                record["longitude"],

                external["latitude"],

                external["longitude"]
            )

            record[
                "coordinate_difference_km"
            ] = round(difference, 3)

            if difference > 2:

                record[
                    "metadata_review_required"
                ] = True

                coordinate_disagreements.append({

                    "station_code": code,

                    "existing_name":
                        existing_name,

                    "external_name":
                        external["station_name"],

                    "existing_latitude":
                        record["latitude"],

                    "existing_longitude":
                        record["longitude"],

                    "external_latitude":
                        external["latitude"],

                    "external_longitude":
                        external["longitude"],

                    "distance_difference_km":
                        round(difference, 3)
                })

            # Keep existing coordinates.
            # Do not silently overwrite them.

        else:

            record["station_name"] = (
                external["station_name"]
            )

            record["latitude"] = (
                external["latitude"]
            )

            record["longitude"] = (
                external["longitude"]
            )

            record["metadata_source"] = (
                "datameet_railways"
            )

            newly_enriched_count += 1

    elif code in conflicting_codes:

        record[
            "metadata_review_required"
        ] = True

    record["metadata_available"] = (

        normalize_text(
            record.get("station_name")
        ) is not None

        and valid_coordinates(

            record.get("latitude"),

            record.get("longitude")
        )
    )

    enriched_records.append(record)


# ==========================================
# 8. CREATE FINAL DATAFRAMES
# ==========================================

enriched = pd.DataFrame(
    enriched_records
)

enriched = enriched.sort_values(
    "station_code"
).reset_index(drop=True)

missing = enriched[

    ~enriched["metadata_available"]

].copy()

review_required = enriched[

    enriched["metadata_review_required"]

].copy()

assert len(enriched) == len(registry)

assert enriched["station_code"].is_unique

assert set(
    enriched["station_code"]
) == set(
    registry["station_code"]
)


# ==========================================
# 9. SAVE ENRICHED REGISTRY
# ==========================================

output_file = (

    METADATA_DIR

    / "station_registry_enriched.csv"
)

enriched.to_csv(
    output_file,
    index=False
)

missing.to_csv(

    REPORT_DIR

    / "missing_stations_after_enrichment.csv",

    index=False
)

review_required.to_csv(

    REPORT_DIR

    / "station_metadata_review.csv",

    index=False
)

conflict_columns = [

    "station_code",

    "reference_name",

    "candidate_name",

    "reference_latitude",

    "reference_longitude",

    "candidate_latitude",

    "candidate_longitude",

    "distance_difference_km"
]

pd.DataFrame(

    external_conflicts,

    columns=conflict_columns

).to_csv(

    REPORT_DIR

    / "external_station_conflicts.csv",

    index=False
)

disagreement_columns = [

    "station_code",

    "existing_name",

    "external_name",

    "existing_latitude",

    "existing_longitude",

    "external_latitude",

    "external_longitude",

    "distance_difference_km"
]

pd.DataFrame(

    coordinate_disagreements,

    columns=disagreement_columns

).to_csv(

    REPORT_DIR

    / "station_coordinate_disagreements.csv",

    index=False
)


# ==========================================
# 10. SAVE SOURCE PROVENANCE
# ==========================================

source_information = {

    "dataset": "DataMeet Indian Railways",

    "repository": SOURCE_URL,

    "declared_license": "CC0",

    "file": EXTERNAL_FILE.name,

    "sha256": hashlib.sha256(

        EXTERNAL_FILE.read_bytes()

    ).hexdigest(),

    "coordinate_order":

        "longitude, latitude",

    "matching_method":

        "exact normalized station code",

    "coordinate_conflict_threshold_km": 2
}

with open(

    METADATA_DIR

    / "station_metadata_sources.json",

    "w",

    encoding="utf-8"

) as file:

    json.dump(

        source_information,

        file,

        indent=4
    )


# ==========================================
# 11. FINAL SUMMARY
# ==========================================

complete_count = int(

    enriched["metadata_available"].sum()
)

coverage_before = (

    original_complete_count

    / len(registry)

    * 100
)

coverage_after = (

    complete_count

    / len(registry)

    * 100
)

summary = {

    "total_stations": len(registry),

    "original_complete_stations":
        original_complete_count,

    "external_matches":
        external_matches,

    "newly_enriched_stations":
        newly_enriched_count,

    "complete_stations":
        complete_count,

    "remaining_missing_stations":
        len(missing),

    "stations_requiring_review":
        len(review_required),

    "coordinate_disagreements":
        len(coordinate_disagreements),

    "coverage_before_percent":
        round(coverage_before, 2),

    "coverage_after_percent":
        round(coverage_after, 2)
}

pd.DataFrame(
    [summary]
).to_csv(

    REPORT_DIR

    / "station_enrichment_summary.csv",

    index=False
)

print("\n" + "=" * 70)

print("FINAL STATION ENRICHMENT SUMMARY")

print("=" * 70)

for key, value in summary.items():

    print(f"{key}: {value}")

if not missing.empty:

    print("\nREMAINING MISSING STATIONS")

    print(

        missing[

            ["station_code", "train_count"]

        ].to_string(index=False)
    )

if not review_required.empty:

    print("\nSTATIONS REQUIRING REVIEW")

    print(

        review_required[

            [

                "station_code",

                "station_name",

                "coordinate_difference_km"
            ]

        ].to_string(index=False)
    )

print("\nEnriched registry:")

print(output_file)

print("\nStation enrichment completed successfully.")
