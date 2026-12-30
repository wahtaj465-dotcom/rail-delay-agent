
from pathlib import Path
from collections import Counter
import argparse

import duckdb
import pyarrow.parquet as pq


# ==========================================
# 1. DATASET LOCATION
# ==========================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--root",
    default=r"D:\fifa\railway_delay_data\dataset"
)

args = parser.parse_args()

DATASET_ROOT = Path(args.root)

SOURCES = {
    "older_kaggle": (
        DATASET_ROOT / "2025-02-08_2026-02-07"
    ),
    "recent_ntes": (
        DATASET_ROOT / "data"
    ),
}


# ==========================================
# 2. DUCKDB CONNECTION
# ==========================================

con = duckdb.connect()

con.execute("SET memory_limit = '2GB'")
con.execute("SET threads = 2")
con.execute("SET TimeZone = 'Asia/Kolkata'")

grand_total_rows = 0
grand_total_files = 0
grand_total_bytes = 0


# ==========================================
# 3. INSPECT EACH DATA SOURCE
# ==========================================

for source_name, folder in SOURCES.items():

    print("\n" + "=" * 80)
    print("DATA SOURCE:", source_name)
    print("FOLDER:", folder)
    print("=" * 80)

    files = sorted(folder.rglob("*.parquet"))

    if not files:
        print("No Parquet files found!")
        continue

    total_rows = 0
    total_bytes = 0

    schemas = Counter()
    valid_files = []

    # Read metadata without loading full files
    for file in files:

        try:

            parquet = pq.ParquetFile(file)

            total_rows += parquet.metadata.num_rows
            total_bytes += file.stat().st_size

            schema = tuple(
                (field.name, str(field.type))
                for field in parquet.schema_arrow
            )

            schemas[schema] += 1
            valid_files.append(file.as_posix())

        except Exception as error:

            print("Invalid file:", file)
            print("Error:", error)

    grand_total_rows += total_rows
    grand_total_files += len(valid_files)
    grand_total_bytes += total_bytes

    print("\nPARQUET INVENTORY")
    print("Files found:", len(files))
    print("Readable files:", len(valid_files))
    print(f"Total records: {total_rows:,}")
    print(f"Total size: {total_bytes / 1024**3:.3f} GB")
    print("Distinct schemas:", len(schemas))

    # Display column names and data types
    for schema, count in schemas.items():

        print(f"\nSchema used by {count} files:")

        for column, dtype in schema:
            print(f"{column:25} {dtype}")

    if not valid_files:
        continue

    # Create a virtual SQL view over Parquet
    con.from_parquet(
        valid_files,
        union_by_name=True
    ).create_view(
        "railway",
        replace=True
    )


    # ======================================
    # 4. DATA PROFILING QUERIES
    # ======================================

    queries = {

        "DATASET OVERVIEW": """
            SELECT
                COUNT(*) AS total_records,
                COUNT(DISTINCT train_number)
                    AS unique_trains,
                COUNT(DISTINCT station_code)
                    AS unique_stations,
                MIN(start_date) AS first_date,
                MAX(start_date) AS last_date
            FROM railway
        """,

        "JOURNEY STATUS": """
            SELECT
                status,
                COUNT(*) AS stop_records
            FROM railway
            GROUP BY status
            ORDER BY stop_records DESC
        """,

        "MONTHLY DATA COVERAGE": """
            SELECT
                strftime(
                    CAST(start_date AS DATE),
                    '%Y-%m'
                ) AS month,
                COUNT(*) AS records
            FROM railway
            GROUP BY month
            ORDER BY month
        """,

        "MISSING VALUES": """
            SELECT
                COUNT(*) AS total_records,

                COUNT(*) - COUNT(actual_arrival)
                    AS missing_arrival,

                COUNT(*) - COUNT(actual_departure)
                    AS missing_departure,

                COUNT(*) - COUNT(arrival_delay_min)
                    AS missing_arrival_delay,

                COUNT(*) - COUNT(departure_delay_min)
                    AS missing_departure_delay,

                COUNT(*) - COUNT(run_quality)
                    AS missing_quality

            FROM railway
        """,

        "DATA QUALITY": """
            SELECT
                AVG(run_quality)
                    AS average_run_quality,

                COUNT(*) FILTER (
                    WHERE arrival_reported = TRUE
                ) AS reported_arrivals,

                COUNT(*) FILTER (
                    WHERE departure_reported = TRUE
                ) AS reported_departures

            FROM railway
        """,

        "DELAY STATISTICS": """
            SELECT
                MIN(arrival_delay_min)
                    AS minimum_delay,

                AVG(arrival_delay_min)
                    AS average_delay,

                MEDIAN(arrival_delay_min)
                    AS median_delay,

                MAX(arrival_delay_min)
                    AS maximum_delay

            FROM railway
            WHERE status = 'completed'
        """,

        "STATION SEQUENCE": """
            SELECT
                MIN(seq) AS minimum_sequence,
                MAX(seq) AS maximum_sequence
            FROM railway
        """,

        "TOP 20 TRAINS": """
            SELECT
                train_number,
                train_name,
                COUNT(*) AS records,
                COUNT(DISTINCT start_date)
                    AS run_days

            FROM railway
            WHERE status = 'completed'

            GROUP BY
                train_number,
                train_name

            ORDER BY
                run_days DESC,
                records DESC

            LIMIT 20
        """,

        "SAMPLE RECORDS": """
            SELECT *
            FROM railway
            LIMIT 5
        """

    }


    # ======================================
    # 5. EXECUTE QUERIES
    # ======================================

    for title, query in queries.items():

        print("\n" + "-" * 80)
        print(title)
        print("-" * 80)

        try:

            result = con.execute(query).fetchdf()

            print(
                result.to_string(index=False)
            )

        except Exception as error:

            print("Query failed:", error)


# ==========================================
# 6. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 80)
print("FINAL DATASET SUMMARY")
print("=" * 80)

print(f"Total readable files: {grand_total_files:,}")
print(f"Total records: {grand_total_rows:,}")

print(
    f"Total size: "
    f"{grand_total_bytes / 1024**3:.3f} GB"
)

con.close()

print("\nInspection completed.")
