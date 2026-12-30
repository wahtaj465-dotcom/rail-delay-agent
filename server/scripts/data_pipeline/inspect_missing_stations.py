
from pathlib import Path
import json

import pandas as pd


SERVER_ROOT = Path(__file__).resolve().parents[2]

DATASETS = SERVER_ROOT / "datasets"

EXTERNAL_FILE = (
    DATASETS / "external" / "datameet_stations.json"
)

MISSING_FILE = (
    DATASETS / "reports"
    / "missing_stations_after_enrichment.csv"
)

ROUTES_FILE = (
    DATASETS / "processed" / "canonical_routes.json"
)

HISTORY_FILE = (
    DATASETS / "processed"
    / "canonical_route_history.parquet"
)

REPORT_DIR = DATASETS / "reports"


print("=" * 70)
print("MISSING STATION METADATA DIAGNOSTICS")
print("=" * 70)


# Load missing station codes

missing = pd.read_csv(
    MISSING_FILE,
    dtype={"station_code": str}
)

missing_codes = set(
    missing["station_code"]
    .str.strip()
    .str.upper()
)


# Load original external station dataset

with open(
    EXTERNAL_FILE,
    encoding="utf-8"
) as file:

    external = json.load(file)


# Load canonical routes

with open(
    ROUTES_FILE,
    encoding="utf-8"
) as file:

    routes = json.load(file)


# Load historical records

history = pd.read_parquet(
    HISTORY_FILE,
    columns=[
        "station_code",
        "train_number",
        "start_date"
    ]
)


# Build external station lookup,
# including invalid records

lookup = {}

for feature in external.get("features", []):

    properties = (
        feature.get("properties") or {}
    )

    code = str(
        properties.get("code") or ""
    ).strip().upper()

    if code:

        lookup.setdefault(
            code, []
        ).append(feature)


# Inspect every missing station

report = []

for code in sorted(missing_codes):

    print("\n" + "-" * 60)

    print(f"STATION: {code}")

    candidates = lookup.get(code, [])

    if candidates:

        print(
            "Present in DataMeet:",
            len(candidates)
        )

        for feature in candidates:

            properties = (
                feature.get("properties") or {}
            )

            print(
                "Properties:",
                json.dumps(
                    properties,
                    ensure_ascii=False
                )
            )

            print(
                "Geometry:",
                feature.get("geometry")
            )

        status = "present_but_unusable"

    else:

        print("Not found in DataMeet")

        status = "absent_from_source"


    # Identify affected train routes

    for route in routes:

        stations = route["station_codes"]

        for index, station in enumerate(stations):

            if station != code:
                continue

            previous_station = (
                stations[index - 1]
                if index > 0
                else None
            )

            next_station = (
                stations[index + 1]
                if index + 1 < len(stations)
                else None
            )

            print(
                "Train:",
                route["train_number"],
                route["train_name"]
            )

            print(
                "Route context:",
                previous_station,
                "->",
                code,
                "->",
                next_station
            )

            report.append({

                "station_code": code,

                "source_status": status,

                "train_number":
                    route["train_number"],

                "train_name":
                    route["train_name"],

                "previous_station":
                    previous_station,

                "next_station":
                    next_station
            })


    station_history = history[
        history["station_code"] == code
    ]

    print(
        "Historical stop records:",
        len(station_history)
    )


# Save diagnostic report

report_df = pd.DataFrame(report)

report_df.to_csv(
    REPORT_DIR
    / "missing_station_diagnostics.csv",
    index=False
)


# Identify affected trains

affected_trains = sorted(
    report_df["train_number"].unique()
)

print("\n" + "=" * 70)

print("DIAGNOSTIC SUMMARY")

print("=" * 70)

print(
    "Missing stations:",
    len(missing_codes)
)

print(
    "Present but unusable:",
    sum(
        code in lookup
        for code in missing_codes
    )
)

print(
    "Absent from source:",
    sum(
        code not in lookup
        for code in missing_codes
    )
)

print(
    "Unique affected trains:",
    len(affected_trains)
)

print(
    "Affected train numbers:",
    ", ".join(affected_trains)
)

print(
    "\nDiagnostic report saved successfully."
)
