
from pathlib import Path
import re
import math

import pandas as pd


# ==========================================
# 1. CONFIGURATION
# ==========================================

SERVER_ROOT = Path(__file__).resolve().parents[2]

DATASETS = SERVER_ROOT / "datasets"

METADATA_DIR = DATASETS / "metadata"
REPORT_DIR = DATASETS / "reports"

REGISTRY_FILE = (
    METADATA_DIR / "station_registry_enriched.csv"
)

CANDIDATE_FILE = (
    REPORT_DIR / "supplementary_station_candidates.csv"
)

OUTPUT_FILE = (
    METADATA_DIR / "station_registry_recovered.csv"
)

SOURCE_URL = (
    "https://huggingface.co/datasets/"
    "therajasekhar/india-public-railway-stations"
)

# Candidates provisionally accepted after
# reviewing station names and route context.

ACCEPTED_CODES = {
    "BRPS",
    "JHJ",
    "MGR",
    "PRGR",
    "SBDP",
    "SKIP"
}

REJECTED_CODES = {
    "KEU": "Kiul Bihar conflicts with Maharashtra route"
}

# Explicit hemisphere assumptions for Munger.
# Other stations must provide their own direction
# when using DMS coordinates.

HEMISPHERE_OVERRIDES = {
    "MGR": {
        "latitude": "N",
        "longitude": "E"
    }
}

for path in [REGISTRY_FILE, CANDIDATE_FILE]:

    if not path.exists():
        raise FileNotFoundError(path)

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. UPDATED COORDINATE CONVERSION
# ==========================================

def parse_coordinate(value, default_direction=None):

    if pd.isna(value):
        return None

    text = str(value).strip()

    if not text:
        return None

    # Handle decimal coordinates.

    try:

        result = float(text)

        if math.isfinite(result):
            return result

        return None

    except ValueError:
        pass

    # Normalize different Unicode symbols.

    text = (
        text.replace("′", "'")
        .replace("″", '"')
        .replace("’", "'")
        .replace("“", '"')
        .replace("”", '"')
        .upper()
    )

    # Extract degrees, minutes and seconds.

    numbers = re.findall(
        r"\d+(?:\.\d+)?",
        text
    )

    if len(numbers) != 3:
        return None

    degrees, minutes, seconds = map(
        float, numbers
    )

    if not (
        0 <= minutes < 60
        and 0 <= seconds < 60
    ):
        return None

    # Extract the hemisphere indicator.

    direction = re.search(
        r"([NSEW])\s*$",
        text
    )

    if direction is not None:

        hemisphere = direction.group(1)

    elif default_direction is not None:

        hemisphere = default_direction.upper()

    else:

        return None

    if hemisphere not in {"N", "S", "E", "W"}:
        return None

    # Convert DMS to decimal degrees.

    decimal = (
        degrees
        + minutes / 60
        + seconds / 3600
    )

    if hemisphere in {"S", "W"}:

        decimal = -decimal

    return round(decimal, 8)


def valid_coordinates(latitude, longitude):

    if latitude is None or longitude is None:
        return False

    return (
        math.isfinite(latitude)
        and math.isfinite(longitude)
        and 6 <= latitude <= 38
        and 68 <= longitude <= 98
    )


# ==========================================
# 3. LOAD DATASETS
# ==========================================

print("=" * 70)
print("SUPPLEMENTARY STATION METADATA RECOVERY")
print("=" * 70)

registry = pd.read_csv(
    REGISTRY_FILE,
    dtype={"station_code": str}
)

candidates = pd.read_csv(
    CANDIDATE_FILE,
    dtype={"searched_code": str}
)

registry["station_code"] = (
    registry["station_code"]
    .str.strip()
    .str.upper()
)

candidates["searched_code"] = (
    candidates["searched_code"]
    .str.strip()
    .str.upper()
)

assert registry["station_code"].is_unique

original_station_codes = set(
    registry["station_code"]
)

print("Registry stations:", len(registry))
print("Candidate records:", len(candidates))

registry["recovery_status"] = "unchanged"

registry["recovery_source"] = None

registry["recovery_entity_uid"] = None

registry["recovery_source_url"] = None

registry["coordinate_assumption"] = None


# ==========================================
# 4. RECOVER ACCEPTED STATIONS
# ==========================================

recovered = []

rejected = []

for code in sorted(ACCEPTED_CODES):

    matches = candidates[
        candidates["searched_code"] == code
    ].copy()

    valid_candidates = []

    for _, row in matches.iterrows():

        entity_uid = str(
            row.get("entity_uid", "")
        )

        # Confirm exact station code inside entity_uid.

        parts = entity_uid.split(":")

        if (
            len(parts) < 3
            or parts[0].lower() != "railway"
            or parts[1].strip().upper() != code
        ):
            continue

        # Apply hemisphere assumptions only
        # to explicitly configured stations.

        overrides = HEMISPHERE_OVERRIDES.get(
            code, {}
        )

        latitude = parse_coordinate(

            row["latitude"],

            default_direction=overrides.get(
                "latitude"
            )
        )

        longitude = parse_coordinate(

            row["longitude"],

            default_direction=overrides.get(
                "longitude"
            )
        )

        if not valid_coordinates(
            latitude, longitude
        ):
            continue

        if pd.isna(row["station_name"]):
            continue

        name = str(
            row["station_name"]
        ).strip()

        if not name:
            continue

        coordinate_assumption = None

        if code == "MGR":

            coordinate_assumption = (
                "Missing DMS hemisphere indicators "
                "interpreted as North and East "
                "based on Bihar, India location"
            )

        valid_candidates.append({

            "station_code": code,

            "station_name": name,

            "latitude": latitude,

            "longitude": longitude,

            "state": row.get("state"),

            "zone": row.get("railway"),

            "source": row.get("source"),

            "entity_uid": entity_uid,

            "coordinate_assumption":
                coordinate_assumption
        })

    if not valid_candidates:

        print(code, "No usable candidate")

        rejected.append({

            "station_code": code,

            "reason": "No usable candidate"
        })

        continue

    # Ensure duplicate candidates agree.

    unique_coordinates = {

        (
            item["latitude"],
            item["longitude"]
        )

        for item in valid_candidates
    }

    if len(unique_coordinates) > 1:

        rejected.append({

            "station_code": code,

            "reason":
                "Conflicting candidate coordinates"
        })

        print(code, "Coordinate conflict")

        continue

    # Deterministically select a candidate.

    valid_candidates.sort(

        key=lambda item: item["entity_uid"]
    )

    candidate = valid_candidates[0]

    mask = (

        registry["station_code"].eq(code)

        & ~registry["metadata_available"]
    )

    if mask.sum() != 1:

        print(code, "No unique missing registry row")

        continue

    # Update station metadata.

    registry.loc[
        mask, "station_name"
    ] = candidate["station_name"]

    registry.loc[
        mask, "latitude"
    ] = candidate["latitude"]

    registry.loc[
        mask, "longitude"
    ] = candidate["longitude"]

    registry.loc[
        mask, "state"
    ] = candidate["state"]

    registry.loc[
        mask, "zone"
    ] = candidate["zone"]

    registry.loc[
        mask, "metadata_available"
    ] = True

    registry.loc[
        mask, "metadata_source"
    ] = "supplementary_railway_dataset"

    registry.loc[
        mask, "recovery_status"
    ] = "provisionally_recovered"

    registry.loc[
        mask, "recovery_source"
    ] = candidate["source"]

    registry.loc[
        mask, "recovery_entity_uid"
    ] = candidate["entity_uid"]

    registry.loc[
        mask, "recovery_source_url"
    ] = SOURCE_URL

    registry.loc[
        mask, "coordinate_assumption"
    ] = candidate["coordinate_assumption"]

    recovered.append(candidate)

    print(

        "RECOVERED:",

        code,

        candidate["station_name"],

        candidate["latitude"],

        candidate["longitude"]
    )

    if candidate["coordinate_assumption"]:

        print(
            "  Note:",
            candidate["coordinate_assumption"]
        )


# ==========================================
# 5. RECORD REJECTED MATCHES
# ==========================================

for code, reason in REJECTED_CODES.items():

    rejected.append({

        "station_code": code,

        "reason": reason
    })

    registry.loc[

        registry["station_code"].eq(code),

        "recovery_status"

    ] = "candidate_rejected"

    print("\nREJECTED:", code, reason)


# ==========================================
# 6. VALIDATE FINAL REGISTRY
# ==========================================

assert len(registry) == 269

assert registry["station_code"].is_unique

assert set(
    registry["station_code"]
) == original_station_codes

registry = registry.sort_values(
    "station_code"
).reset_index(drop=True)

remaining = registry[
    ~registry["metadata_available"]
].copy()

review = registry[
    registry["metadata_review_required"]
].copy()

# Validate recovered coordinates again.

for candidate in recovered:

    assert valid_coordinates(

        candidate["latitude"],

        candidate["longitude"]
    )


# ==========================================
# 7. SAVE OUTPUT FILES
# ==========================================

registry.to_csv(
    OUTPUT_FILE,
    index=False
)

recovered_columns = [

    "station_code",

    "station_name",

    "latitude",

    "longitude",

    "state",

    "zone",

    "source",

    "entity_uid",

    "coordinate_assumption"
]

pd.DataFrame(

    recovered,

    columns=recovered_columns

).to_csv(

    REPORT_DIR
    / "recovered_station_metadata.csv",

    index=False
)

pd.DataFrame(

    rejected,

    columns=["station_code", "reason"]

).to_csv(

    REPORT_DIR
    / "rejected_station_candidates.csv",

    index=False
)

remaining.to_csv(

    REPORT_DIR
    / "remaining_missing_stations.csv",

    index=False
)

review.to_csv(

    REPORT_DIR
    / "remaining_station_review.csv",

    index=False
)


# ==========================================
# 8. FINAL SUMMARY
# ==========================================

complete = int(
    registry["metadata_available"].sum()
)

coverage = complete / len(registry) * 100

summary = {

    "total_stations": len(registry),

    "newly_recovered": len(recovered),

    "complete_stations": complete,

    "remaining_missing": len(remaining),

    "rejected_candidates": len(rejected),

    "existing_review_flags": len(review),

    "metadata_coverage_percent":
        round(coverage, 2)
}

pd.DataFrame(
    [summary]
).to_csv(

    REPORT_DIR
    / "station_recovery_summary.csv",

    index=False
)

print("\n" + "=" * 70)

print("STATION RECOVERY SUMMARY")

print("=" * 70)

print("Total stations:", len(registry))

print("Newly recovered:", len(recovered))

print("Complete stations:", complete)

print("Remaining missing:", len(remaining))

print("Rejected candidates:", len(rejected))

print("Existing review flags:", len(review))

print(f"Metadata coverage: {coverage:.2f}%")

if not remaining.empty:

    print("\nREMAINING MISSING STATIONS")

    print(

        remaining[

            ["station_code", "train_count"]

        ].to_string(index=False)
    )

if not review.empty:

    print("\nEXISTING COORDINATE REVIEW FLAGS")

    print(

        review[

            [

                "station_code",

                "station_name",

                "coordinate_difference_km"
            ]

        ].to_string(index=False)
    )

print("\nOutput:", OUTPUT_FILE)

print("\nStation recovery completed successfully.")
