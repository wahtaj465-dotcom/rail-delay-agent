
from pathlib import Path

import pandas as pd

SERVER_ROOT = Path(__file__).resolve().parents[2]
DATASETS = SERVER_ROOT / "datasets"

INPUT_FILE = (
    DATASETS / "external" / "railway_stations.parquet"
)

REPORT_DIR = DATASETS / "reports"

if not INPUT_FILE.exists():
    raise FileNotFoundError(INPUT_FILE)

REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("SUPPLEMENTARY STATION DATASET INSPECTION")
print("=" * 70)

df = pd.read_parquet(INPUT_FILE)

print("\nDATASET DIMENSIONS")
print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\nCOLUMN NAMES")
print(df.columns.tolist())

print("\nDATA TYPES")
print(df.dtypes.to_string())

display_columns = [
    column for column in df.columns
    if column != "geometry"
]

print("\nSAMPLE RECORDS")
print(
    df[display_columns]
    .head(10)
    .to_string(index=False)
)

print("\nMISSING VALUES")
print(df.isna().sum().to_string())

if "source" in df.columns:
    print("\nDATA SOURCES")
    print(df["source"].value_counts(dropna=False))

missing_codes = [
    "BRPS", "GKG", "JHJ", "KEU",
    "MGR", "NBJU", "NNHT", "PLHW",
    "PRGR", "SBDP", "SKIP", "VGLJ",
    "KAWR"
]

search_columns = [
    column for column in [
        "entity_uid",
        "station_code",
        "code",
        "station_name",
        "major_stn",
        "remark"
    ]
    if column in df.columns
]

candidate_frames = []

print("\nSEARCHABLE COLUMNS")
print(search_columns)

print("\nSTATION CODE SEARCH")

for code in missing_codes:

    mask = pd.Series(False, index=df.index)

    for column in search_columns:

        text = (
            df[column]
            .astype("string")
            .str.upper()
        )

        mask |= text.str.contains(
            rf"(?<![A-Z0-9]){code}(?![A-Z0-9])",
            regex=True,
            na=False
        )

    candidates = df.loc[
        mask, display_columns
    ].copy()

    print("\nStation code:", code)
    print("Candidate records:", len(candidates))

    if not candidates.empty:

        candidates.insert(
            0, "searched_code", code
        )

        candidate_frames.append(candidates)

        print(
            candidates.head(10)
            .to_string(index=False)
        )

if "station_name" in df.columns:

    for name in ["Munger", "Karwar"]:

        mask = (
            df["station_name"]
            .astype("string")
            .str.contains(
                name,
                case=False,
                regex=False,
                na=False
            )
        )

        candidates = df.loc[
            mask, display_columns
        ].copy()

        print("\nNAME SEARCH:", name)
        print("Candidates:", len(candidates))

        print(
            candidates.head(20)
            .to_string(index=False)
        )

        if not candidates.empty:

            candidates.insert(
                0, "searched_code", name
            )

            candidate_frames.append(candidates)

if candidate_frames:

    result = pd.concat(
        candidate_frames,
        ignore_index=True
    )

else:

    result = pd.DataFrame(
        columns=[
            "searched_code",
            *display_columns
        ]
    )

output_file = (
    REPORT_DIR
    / "supplementary_station_candidates.csv"
)

result.to_csv(output_file, index=False)

print("\n" + "=" * 70)
print("INSPECTION SUMMARY")
print("=" * 70)

print("Dataset rows:", len(df))
print("Candidate records:", len(result))
print("Report:", output_file)

print("\nInspection completed successfully.")
