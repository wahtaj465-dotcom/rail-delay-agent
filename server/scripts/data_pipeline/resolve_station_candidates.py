
import json
import re
from pathlib import Path

import pandas as pd

# ==========================================
# 1. CONFIGURATION
# ==========================================

SERVER_ROOT = Path(__file__).resolve().parents[2]

DATASETS = SERVER_ROOT / "datasets"
EXTERNAL_DIR = DATASETS / "external"
REPORT_DIR = DATASETS / "reports"
METADATA_DIR = DATASETS / "metadata"

DATAMEET_FILE = (
    EXTERNAL_DIR / "datameet_stations.json"
)

SUPPLEMENTARY_FILE = (
    EXTERNAL_DIR / "railway_stations.parquet"
)

REGISTRY_FILE = (
    METADATA_DIR / "station_registry_recovered.csv"
)

# Search terms are hypotheses, not verified aliases.

TARGETS = {
    "GKG": {
        "names": [
            "Gokalgarh",
            "Gokal Garh",
            "Gokulgarh"
        ],
        "codes": ["GKG"],
        "state": "Haryana"
    },
    "KEU": {
        "names": ["Kem"],
        "codes": ["KEU"],
        "state": "Maharashtra"
    },
    "NBJU": {
        "names": [
            "New Barauni",
            "Barauni"
        ],
        "codes": ["NBJU", "NBJ", "BJU"],
        "state": "Bihar"
    },
    "NNHT": {
        "names": [
            "Nonihat",
            "Noni Hat",
            "Nonihat Halt"
        ],
        "codes": ["NNHT"],
        "state": "Jharkhand"
    },
    "PLHW": {
        "names": [
            "Palhawas",
            "Palhavas",
            "Palhawas Halt"
        ],
        "codes": ["PLHW"],
        "state": "Haryana"
    },
    "VGLJ": {
        "names": [
            "Jhansi",
            "Virangana Lakshmibai",
            "Veerangana Lakshmibai"
        ],
        "codes": ["VGLJ", "VGLB", "JHS"],
        "state": "Uttar Pradesh"
    },
    "KAWR": {
        "names": ["Karwar", "Karawar"],
        "codes": ["KAWR"],
        "state": "Karnataka"
    }
}


# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================

def normalize(value):

    if value is None or pd.isna(value):
        return ""

    return re.sub(
        r"[^A-Z0-9]",
        "",
        str(value).upper()
    )


def clean_text(value):

    if value is None or pd.isna(value):
        return ""

    return str(value).strip()


def match_candidate(code, name, target):

    code = clean_text(code).upper()

    name = normalize(name)

    if code in target["codes"]:
        return "code_match"

    for alias in target["names"]:

        if normalize(alias) in name:
            return "name_match"

    return None


# ==========================================
# 3. LOAD EXISTING DATASETS
# ==========================================

print("=" * 70)
print("FINAL STATION CANDIDATE SEARCH")
print("=" * 70)

with open(
    DATAMEET_FILE,
    encoding="utf-8"
) as file:

    datameet = json.load(file)

supplementary = pd.read_parquet(
    SUPPLEMENTARY_FILE
)

registry = pd.read_csv(
    REGISTRY_FILE,
    dtype={"station_code": str}
)

print(
    "DataMeet records:",
    len(datameet["features"])
)

print(
    "Supplementary records:",
    len(supplementary)
)

print(
    "Registry stations:",
    len(registry)
)

results = []


# ==========================================
# 4. SEARCH DATAMEET
# ==========================================

for feature in datameet["features"]:

    properties = (
        feature.get("properties") or {}
    )

    geometry = (
        feature.get("geometry") or {}
    )

    code = clean_text(
        properties.get("code")
    ).upper()

    name = clean_text(
        properties.get("name")
    )

    state = clean_text(
        properties.get("state")
    )

    coordinates = geometry.get(
        "coordinates"
    )

    latitude = None
    longitude = None

    if (
        geometry.get("type") == "Point"
        and isinstance(coordinates, list)
        and len(coordinates) >= 2
    ):

        longitude = coordinates[0]
        latitude = coordinates[1]

    for target_code, target in TARGETS.items():

        match_type = match_candidate(
            code, name, target
        )

        if match_type is None:
            continue

        results.append({

            "target_code": target_code,

            "candidate_code": code,

            "station_name": name,

            "state": state,

            "expected_state":
                target["state"],

            "state_match": (
                normalize(state)
                == normalize(target["state"])
            ),

            "latitude_raw": latitude,

            "longitude_raw": longitude,

            "match_type": match_type,

            "source": "DataMeet",

            "source_id": code
        })


# ==========================================
# 5. SEARCH SUPPLEMENTARY DATASET
# ==========================================

for _, row in supplementary.iterrows():

    entity_uid = clean_text(
        row.get("entity_uid")
    )

    parts = entity_uid.split(":")

    code = (
        parts[1].upper()
        if len(parts) >= 3
        else ""
    )

    name = clean_text(
        row.get("station_name")
    )

    state = clean_text(
        row.get("state")
    )

    for target_code, target in TARGETS.items():

        match_type = match_candidate(
            code, name, target
        )

        if match_type is None:
            continue

        results.append({

            "target_code": target_code,

            "candidate_code": code,

            "station_name": name,

            "state": state,

            "expected_state":
                target["state"],

            "state_match": (
                normalize(state)
                == normalize(target["state"])
            ),

            "latitude_raw":
                row.get("latitude"),

            "longitude_raw":
                row.get("longitude"),

            "match_type": match_type,

            "source": clean_text(
                row.get("source")
            ),

            "source_id": entity_uid
        })


# ==========================================
# 6. BUILD CANDIDATE REPORT
# ==========================================

columns = [

    "target_code",
    "candidate_code",
    "station_name",
    "state",
    "expected_state",
    "state_match",
    "latitude_raw",
    "longitude_raw",
    "match_type",
    "source",
    "source_id"
]

report = pd.DataFrame(
    results,
    columns=columns
)

report = report.drop_duplicates()

report = report.sort_values(

    [
        "target_code",
        "state_match",
        "candidate_code",
        "station_name"
    ],

    ascending=[
        True,
        False,
        True,
        True
    ]
)

output_file = (

    REPORT_DIR
    / "final_station_candidates.csv"
)

report.to_csv(
    output_file,
    index=False
)


# ==========================================
# 7. DISPLAY CANDIDATES
# ==========================================

for code, target in TARGETS.items():

    print("\n" + "-" * 70)

    print("TARGET STATION:", code)

    print(
        "Expected state:",
        target["state"]
    )

    candidates = report[
        report["target_code"] == code
    ]

    print(
        "Total candidates:",
        len(candidates)
    )

    matching_state = candidates[
        candidates["state_match"]
    ]

    print(
        "Candidates in expected state:",
        len(matching_state)
    )

    if candidates.empty:

        print("No candidates found.")

        continue

    display = candidates[

        [
            "candidate_code",
            "station_name",
            "state",
            "latitude_raw",
            "longitude_raw",
            "match_type"
        ]

    ].drop_duplicates()

    print(
        display.head(30)
        .to_string(index=False)
    )


# ==========================================
# 8. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 70)

print("FINAL CANDIDATE SEARCH SUMMARY")

print("=" * 70)

for code in TARGETS:

    candidates = report[
        report["target_code"] == code
    ]

    valid_state = candidates[
        candidates["state_match"]
    ]

    print(

        f"{code}: "

        f"{len(candidates)} total, "

        f"{len(valid_state)} state matches"
    )

print("\nReport saved to:")

print(output_file)

print(
    "\nNo station metadata has been modified."
)

print(
    "\nCandidate search completed successfully."
)
