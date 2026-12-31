import hashlib
import itertools
import json
import math
import sys
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

import pandas as pd

# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

SERVER_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(SERVER_ROOT))

from app.analysis.predict import scheduled_times
from app.core.catalog import Network

METADATA_DIR = SERVER_ROOT / "datasets" / "metadata"
REPORT_DIR = SERVER_ROOT / "datasets" / "reports"
CONFIG_DIR = SERVER_ROOT / "app" / "config"

STATION_FILE = METADATA_DIR / "station_registry_final.csv"
TRAIN_FILE = METADATA_DIR / "train_registry.csv"
TIMETABLE_FILE = METADATA_DIR / "timetable_registry.csv"
SEGMENT_FILE = METADATA_DIR / "segment_registry_enriched.csv"

DEMO_NETWORK_FILE = CONFIG_DIR / "network.json"
OUTPUT_FILE = CONFIG_DIR / "network_real.json"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def clean_text(value, default=""):
    if pd.isna(value):
        return default

    return str(value).strip()


def file_checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def offset_to_time(value):
    """
    Convert minutes since origin-date midnight
    into the application's HH:MM format.
    """

    if pd.isna(value):
        return None

    number = float(value)

    require(
        math.isfinite(number) and number.is_integer(),
        f"Invalid timetable offset: {value}"
    )

    minutes = int(number)

    # This initial network supports same-day snapshots.
    # Fail rather than silently losing overnight information.
    require(
        0 <= minutes < 1440,
        f"Unsupported timetable offset: {minutes}"
    )

    hours, minutes = divmod(minutes, 60)

    return f"{hours:02d}:{minutes:02d}"


def is_true(value):
    return str(value).strip().lower() in {
        "true", "1", "yes"
    }


CATEGORY_MAP = {
    "SUF": "superfast",
    "MEX": "express",
    "SHT": "shatabdi",
    "JSH": "jan_shatabdi",
    "MEMU": "memu",
    "DEMU": "demu",
    "TOD": "special",
    "RAJ": "rajdhani",
    "DUR": "duronto",
    "GBR": "garib_rath",
    "PAS": "passenger",
    "VBE": "vande_bharat",
}


def map_train_category(category):
    category = clean_text(category).upper()

    return CATEGORY_MAP.get(
        category,
        category.lower() if category else "unknown"
    )


# ============================================================
# 3. LOAD INPUT FILES
# ============================================================

print("=" * 70)
print("REAL RAILWAY NETWORK GENERATION")
print("=" * 70)

for path in [
    STATION_FILE,
    TRAIN_FILE,
    TIMETABLE_FILE,
    SEGMENT_FILE,
    DEMO_NETWORK_FILE
]:
    if not path.exists():
        raise FileNotFoundError(path)


demo_checksum_before = file_checksum(DEMO_NETWORK_FILE)

stations_df = pd.read_csv(
    STATION_FILE,
    dtype={"station_code": str}
)

trains_df = pd.read_csv(
    TRAIN_FILE,
    dtype={"train_number": str}
)

timetable_df = pd.read_csv(
    TIMETABLE_FILE,
    dtype={
        "train_number": str,
        "station_code": str
    }
)

segments_df = pd.read_csv(
    SEGMENT_FILE,
    dtype={
        "from_station": str,
        "to_station": str
    }
)

print(f"Station records: {len(stations_df)}")
print(f"Train records: {len(trains_df)}")
print(f"Timetable records: {len(timetable_df)}")
print(f"Directed segment records: {len(segments_df)}")


# ============================================================
# 4. NORMALIZE IDENTIFIERS
# ============================================================

stations_df["station_code"] = (
    stations_df["station_code"]
    .str.strip()
    .str.upper()
)

trains_df["train_number"] = (
    trains_df["train_number"].str.strip()
)

timetable_df["train_number"] = (
    timetable_df["train_number"].str.strip()
)

timetable_df["station_code"] = (
    timetable_df["station_code"]
    .str.strip()
    .str.upper()
)

for column in ["from_station", "to_station"]:
    segments_df[column] = (
        segments_df[column]
        .str.strip()
        .str.upper()
    )

require(
    not stations_df["station_code"].duplicated().any(),
    "Duplicate station codes found"
)

require(
    not trains_df["train_number"].duplicated().any(),
    "Duplicate train numbers found"
)

require(
    not timetable_df.duplicated(
        ["train_number", "seq"]
    ).any(),
    "Duplicate timetable stop keys found"
)

require(
    not segments_df.duplicated(
        ["from_station", "to_station"]
    ).any(),
    "Duplicate directed segments found"
)


# ============================================================
# 5. GENERATE STATION CONFIGURATION
# ============================================================

print("\nGenerating station configuration...")

network_stations = []
station_names = defaultdict(list)
station_lookup = {}
provisional_station_codes = set()

for _, row in stations_df.iterrows():

    code = clean_text(row["station_code"])
    name = clean_text(row["station_name"])

    require(bool(code), "Empty station code")
    require(bool(name), f"Missing station name: {code}")

    latitude = float(row["latitude"])
    longitude = float(row["longitude"])

    require(
        math.isfinite(latitude)
        and math.isfinite(longitude),
        f"Invalid coordinates: {code}"
    )

    require(
        6 <= latitude <= 38
        and 68 <= longitude <= 98,
        f"Coordinates outside expected India bounds: {code}"
    )

    station = {
        "code": code,
        "name": name,
        "lat": latitude,
        "lon": longitude,
        "aliases": []
    }

    network_stations.append(station)
    station_lookup[code] = station

    station_names[name.casefold()].append(code)

    
    if (
        is_true(row.get("metadata_review_required", False))
        or clean_text(row.get("recovery_status")) == "provisionally_recovered"
    ):
        provisional_station_codes.add(code)


network_stations.sort(key=lambda item: item["code"])

ambiguous_names = {}

for name, codes in station_names.items():
    if len(codes) > 1:
        ambiguous_names[name] = sorted(codes)

print(f"Stations generated: {len(network_stations)}")

print(
    "Stations pending metadata verification:",
    len(provisional_station_codes)
)

print(
    "Ambiguous station names:",
    len(ambiguous_names)
)


# ============================================================
# 6. GENERATE TRAIN CONFIGURATION
# ============================================================

print("\nGenerating train configuration...")

network_trains = []
network_corridors = []
train_validation_records = []
required_segments = set()

for _, row in trains_df.sort_values(
    "train_number"
).iterrows():

    train_number = clean_text(row["train_number"])
    train_name = clean_text(row["train_name"])
    category = clean_text(row["category"])

    origin = clean_text(row["origin"]).upper()
    destination = clean_text(row["destination"]).upper()

    require(
        bool(train_number) and bool(train_name),
        "Missing train identifier or name"
    )

    train_timetable = timetable_df[
        timetable_df["train_number"] == train_number
    ].sort_values("seq")

    require(
        len(train_timetable) >= 2,
        f"Insufficient timetable stops: {train_number}"
    )

    require(
        len(train_timetable) == int(row["stop_count"]),
        f"Stop count mismatch: {train_number}"
    )

    sequence = train_timetable["seq"].tolist()

    require(
        sequence == list(
            range(1, len(train_timetable) + 1)
        ),
        f"Invalid stop sequence: {train_number}"
    )

    station_codes = (
        train_timetable["station_code"].tolist()
    )

    expected_codes = [
        code.strip().upper()
        for code in clean_text(
            row["station_sequence"]
        ).split(">")
    ]

    require(
        station_codes == expected_codes,
        f"Canonical route mismatch: {train_number}"
    )

    require(
        station_codes[0] == origin,
        f"Origin mismatch: {train_number}"
    )

    require(
        station_codes[-1] == destination,
        f"Destination mismatch: {train_number}"
    )

    require(
        train_timetable["reference_run_date"].nunique(
            dropna=False
        ) == 1,
        f"Mixed timetable snapshot dates: {train_number}"
    )

    stops = []
    all_offsets = []

    for index, (_, stop_row) in enumerate(
        train_timetable.iterrows()
    ):

        station_code = clean_text(
            stop_row["station_code"]
        )

        require(
            station_code in station_lookup,
            f"Unknown station: {station_code}"
        )

        arrival_offset = stop_row["arrival_offset_min"]
        departure_offset = stop_row["departure_offset_min"]

        arrival = offset_to_time(arrival_offset)
        departure = offset_to_time(departure_offset)

        if index == 0:
            require(
                departure is not None,
                f"Missing origin departure: {train_number}"
            )

        elif index == len(train_timetable) - 1:
            require(
                arrival is not None,
                f"Missing destination arrival: {train_number}"
            )

        else:
            require(
                arrival is not None
                and departure is not None,
                f"Missing intermediate schedule: "
                f"{train_number} {station_code}"
            )

        stop = {
            "station": station_code,
            "arr": arrival,
            "dep": departure
        }

        stops.append(stop)

        for offset in [
            arrival_offset,
            departure_offset
        ]:
            if not pd.isna(offset):
                all_offsets.append(int(offset))

    require(
        all_offsets == sorted(all_offsets),
        f"Non-monotonic timetable: {train_number}"
    )

    train = {
        "number": train_number,
        "name": train_name,
        "kind": map_train_category(category),
        "from": origin,
        "to": destination,
        "aliases": [],
        "stops": stops
    }

    network_trains.append(train)

    # Each canonical train route becomes a map route.
    # These are not official railway corridor definitions.

    network_corridors.append({
        "id": f"route_{train_number}",
        "name": f"{train_number} {train_name}",
        "stations": station_codes
    })

    for a, b in itertools.pairwise(station_codes):
        required_segments.add((a, b))

    train_validation_records.append({
        "train_number": train_number,
        "train_name": train_name,
        "category": category,
        "mapped_category": train["kind"],
        "origin": origin,
        "destination": destination,
        "stop_count": len(stops),
        "reference_run_date": clean_text(
            train_timetable.iloc[0]["reference_run_date"]
        ),
        "first_departure": stops[0]["dep"],
        "last_arrival": stops[-1]["arr"],
        "route_consistency": row["route_consistency"],
        "provisional_station_count": sum(
            code in provisional_station_codes
            for code in station_codes
        ),
        "validation_status": "passed"
    })

    print(
        f"CREATED: {train_number} | "
        f"{train_name} | "
        f"{origin} -> {destination} | "
        f"{len(stops)} stops"
    )


# ============================================================
# 7. VALIDATE DIRECTED SEGMENT COVERAGE
# ============================================================

print("\nValidating segment coverage...")

available_segments = set(
    zip(
        segments_df["from_station"],
        segments_df["to_station"],
        strict=False,
    )
)

missing_segments = (
    required_segments - available_segments
)

extra_segments = (
    available_segments - required_segments
)

require(
    not missing_segments,
    f"Missing route segments: {sorted(missing_segments)}"
)

print(f"Required directed segments: {len(required_segments)}")
print(f"Available directed segments: {len(available_segments)}")
print(f"Missing directed segments: {len(missing_segments)}")
print(f"Extra directed segments: {len(extra_segments)}")


# ============================================================
# 8. BUILD FINAL NETWORK DICTIONARY
# ============================================================

network_data = {
    "_note": (
        "Real railway network generated from selected "
        "historical railway journeys. Timetables are "
        "historical snapshots, not official current "
        "schedules. Station coordinates are approximate "
        "and some remain provisional. Corridors represent "
        "canonical train routes."
    ),
    "stations": network_stations,
    "ambiguous_names": ambiguous_names,
    "corridors": network_corridors,
    "trains": network_trains
}


# ============================================================
# 9. VALIDATE USING ORIGINAL PYDANTIC MODEL
# ============================================================

print("\nValidating with original application Network model...")

validated_network = Network.model_validate(
    network_data
)

require(
    len(validated_network.stations) == len(stations_df),
    "Station count mismatch"
)

require(
    len(validated_network.trains) == len(trains_df),
    "Train count mismatch"
)

total_stops = sum(
    len(train.stops)
    for train in validated_network.trains
)

require(
    total_stops == len(timetable_df),
    "Total timetable stop count mismatch"
)

for train in validated_network.trains:

    require(
        train.number in validated_network.by_number,
        f"Train lookup failed: {train.number}"
    )

    for stop in train.stops:

        require(
            stop.station in validated_network.by_code,
            f"Station lookup failed: {stop.station}"
        )

print("Pydantic schema validation: PASSED")
print("Station lookup validation: PASSED")
print("Train lookup validation: PASSED")


# ============================================================
# 10. VALIDATE ORIGINAL TIMETABLE ENGINE
# ============================================================

print("\nTesting original timetable engine...")

verified_timetables = 0

for train in validated_network.trains:

    reference = timetable_df[
        timetable_df["train_number"] == train.number
    ].sort_values("seq")

    run_date = date.fromisoformat(
        str(reference.iloc[0]["reference_run_date"])[:10]
    )

    midnight = datetime.combine(
        run_date,
        datetime.min.time()
    )

    calculated = scheduled_times(
        train,
        run_date
    )

    require(
        len(calculated) == len(reference),
        f"Timetable engine length mismatch: {train.number}"
    )

    for (_, source_row), times in zip(
        reference.iterrows(),
        calculated,
        strict=False,
    ):

        actual_arrival, actual_departure = times

        for expected_offset, calculated_time in [
            (
                source_row["arrival_offset_min"],
                actual_arrival
            ),
            (
                source_row["departure_offset_min"],
                actual_departure
            )
        ]:

            if pd.isna(expected_offset):

                require(
                    calculated_time is None,
                    f"Unexpected endpoint time: {train.number}"
                )

            else:

                require(
                    calculated_time is not None,
                    f"Missing reconstructed time: {train.number}"
                )

                reconstructed_offset = (
                    calculated_time - midnight
                ).total_seconds() / 60

                require(
                    abs(
                        reconstructed_offset
                        - float(expected_offset)
                    ) < 0.001,
                    f"Timetable reconstruction mismatch: "
                    f"{train.number}"
                )

    verified_timetables += 1

print(
    "Timetables verified using existing engine:",
    verified_timetables
)


# ============================================================
# 11. SAVE GENERATED NETWORK
# ============================================================

temporary_file = OUTPUT_FILE.with_suffix(".tmp")

with temporary_file.open(
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        network_data,
        file,
        indent=2,
        ensure_ascii=False,
        allow_nan=False
    )

# Validate serialized JSON before replacing output.

Network.model_validate_json(
    temporary_file.read_text(encoding="utf-8")
)

temporary_file.replace(OUTPUT_FILE)


# ============================================================
# 12. CONFIRM DEMO NETWORK WAS NOT MODIFIED
# ============================================================

demo_checksum_after = file_checksum(
    DEMO_NETWORK_FILE
)

require(
    demo_checksum_before == demo_checksum_after,
    "Original demo network was modified!"
)

print("\nOriginal demo network: UNCHANGED")


# ============================================================
# 13. SAVE VALIDATION REPORTS
# ============================================================

validation_df = pd.DataFrame(
    train_validation_records
)

validation_df.to_csv(
    REPORT_DIR / "real_network_train_validation.csv",
    index=False
)

summary = {
    "total_stations": len(network_stations),
    "total_trains": len(network_trains),
    "total_timetable_stops": total_stops,
    "total_route_corridors": len(network_corridors),
    "ambiguous_station_names": len(ambiguous_names),
    "provisional_stations": len(provisional_station_codes),
    "required_directed_segments": len(required_segments),
    "available_directed_segments": len(available_segments),
    "missing_directed_segments": len(missing_segments),
    "verified_timetables": verified_timetables,
    "pydantic_validation": "passed",
    "demo_network_unchanged": True,
    "distance_integration": "pending",
    "live_data_integration": "pending"
}

pd.DataFrame([summary]).to_csv(
    REPORT_DIR / "real_network_summary.csv",
    index=False
)

print("\n" + "=" * 70)
print("REAL NETWORK GENERATION SUMMARY")
print("=" * 70)

for key, value in summary.items():
    print(f"{key}: {value}")

print("\nGenerated network:")
print(OUTPUT_FILE)

print("\nValidation reports:")
print(REPORT_DIR / "real_network_train_validation.csv")
print(REPORT_DIR / "real_network_summary.csv")

print("\nReal railway network generation completed successfully.")
