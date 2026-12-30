
from pathlib import Path
import argparse

import duckdb


# ==========================================
# 1. CONFIGURATION
# ==========================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--root",
    default=r"D:\fifa\railway_delay_data\dataset"
)

parser.add_argument(
    "--trains",
    type=int,
    default=30
)

args = parser.parse_args()

if args.trains < 1:
    parser.error("--trains must be positive")

SERVER_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = Path(args.root) / "data"

OUTPUT_DIR = SERVER_ROOT / "datasets" / "processed"

REPORT_DIR = SERVER_ROOT / "datasets" / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

files = sorted(
    file.as_posix()
    for file in RAW_DIR.rglob("*.parquet")
)

if not files:
    raise FileNotFoundError(
        f"No Parquet files found in {RAW_DIR}"
    )


# ==========================================
# 2. DATABASE CONNECTION
# ==========================================

con = duckdb.connect()

con.execute("SET memory_limit = '2GB'")
con.execute("SET threads = 2")
con.execute("SET TimeZone = 'Asia/Kolkata'")

con.from_parquet(
    files,
    union_by_name=True,
    filename=True
).create_view("raw_railway")


print("=" * 70)
print("RAILWAY DATA CLEANING PIPELINE")
print("=" * 70)

print("Source files:", len(files))

raw_count = con.execute("""
    SELECT COUNT(*) FROM raw_railway
""").fetchone()[0]

print(f"Raw records: {raw_count:,}")


# ==========================================
# 3. SELECT COMPLETED JOURNEYS
# ==========================================

con.execute("""
    CREATE VIEW completed_runs AS
    SELECT *
    FROM raw_railway
    WHERE status = 'completed'
      AND train_number IS NOT NULL
      AND station_code IS NOT NULL
      AND start_date IS NOT NULL
      AND seq >= 1
      AND TRIM(train_number) <> ''
      AND TRIM(station_code) <> ''
""")

completed_count = con.execute("""
    SELECT COUNT(*) FROM completed_runs
""").fetchone()[0]

print(f"Completed valid-key records: {completed_count:,}")


# ==========================================
# 4. SELECT RELIABLE TRAINS
# ==========================================

con.execute(f"""
    CREATE TABLE selected_trains AS

    WITH run_stats AS (

        SELECT
            TRIM(train_number) AS train_number,
            start_date,
            MAX(train_name) AS train_name,
            MAX(category) AS category,
            AVG(run_quality) AS quality,
            COUNT(*) AS stop_count

        FROM completed_runs

        GROUP BY
            TRIM(train_number),
            start_date

        HAVING AVG(run_quality) >= 0.70

    )

    SELECT
        train_number,
        MAX(train_name) AS train_name,
        MAX(category) AS category,
        COUNT(*) AS completed_days,
        ROUND(AVG(quality), 4) AS average_quality,
        SUM(stop_count) AS total_records

    FROM run_stats

    GROUP BY train_number

    HAVING COUNT(*) >= 40

    ORDER BY
        completed_days DESC,
        average_quality DESC,
        train_number

    LIMIT {args.trains}
""")

selected = con.execute("""
    SELECT * FROM selected_trains
""").fetchdf()

if selected.empty:
    raise RuntimeError(
        "No trains satisfy the selection criteria."
    )

print("\nSELECTED TRAINS")
print(selected.to_string(index=False))

selected.to_csv(
    REPORT_DIR / "selected_trains.csv",
    index=False
)


# ==========================================
# 5. STANDARDIZE SELECTED RECORDS
# ==========================================

con.execute("""
    CREATE TABLE standardized AS

    SELECT
        TRIM(r.train_number) AS train_number,
        TRIM(r.train_name) AS train_name,
        r.category,
        r.start_date,
        r.status,
        r.seq,
        UPPER(TRIM(r.station_code)) AS station_code,

        r.scheduled_arrival,
        r.scheduled_departure,
        r.actual_arrival,
        r.actual_departure,

        r.arrival_reported,
        r.departure_reported,

        r.arrival_delay_min,
        r.departure_delay_min,
        r.run_quality,

        'recent_ntes' AS source,
        r.filename AS source_file,

        CASE
            WHEN r.arrival_delay_min < -120
              OR r.arrival_delay_min > 720
            THEN TRUE
            ELSE FALSE
        END AS extreme_arrival_delay,

        CASE
            WHEN r.departure_delay_min < -120
              OR r.departure_delay_min > 720
            THEN TRUE
            ELSE FALSE
        END AS extreme_departure_delay,

        CASE
            WHEN r.actual_arrival IS NOT NULL
             AND r.actual_departure IS NOT NULL
             AND r.actual_departure < r.actual_arrival
            THEN TRUE
            ELSE FALSE
        END AS invalid_stop_time_order

    FROM completed_runs r

    INNER JOIN selected_trains s
        ON TRIM(r.train_number) = s.train_number
""")

standardized_count = con.execute("""
    SELECT COUNT(*) FROM standardized
""").fetchone()[0]

print(
    f"\nSelected raw records: "
    f"{standardized_count:,}"
)


# ==========================================
# 6. REMOVE EXACT DUPLICATES
# ==========================================

con.execute("""
    CREATE TABLE unique_records AS
    SELECT DISTINCT * EXCLUDE (source_file)
    FROM standardized
""")

# If different records share the same journey
# and sequence, quarantine the conflicting keys
# rather than arbitrarily selecting one.

con.execute("""
    CREATE TABLE conflicting_keys AS

    SELECT
        train_number,
        start_date,
        seq

    FROM unique_records

    GROUP BY
        train_number,
        start_date,
        seq

    HAVING COUNT(*) > 1
""")

con.execute("""
    CREATE TABLE clean_railway AS

    SELECT u.*

    FROM unique_records u

    ANTI JOIN conflicting_keys c

        ON u.train_number = c.train_number
        AND u.start_date = c.start_date
        AND u.seq = c.seq
""")


# ==========================================
# 7. CREATE DATA QUALITY REPORT
# ==========================================

quality_report = con.execute("""
    SELECT
        COUNT(*) AS total_records,

        COUNT(DISTINCT train_number)
            AS unique_trains,

        COUNT(DISTINCT station_code)
            AS unique_stations,

        MIN(start_date) AS first_date,
        MAX(start_date) AS last_date,

        COUNT(*) FILTER (
            WHERE actual_arrival IS NULL
        ) AS missing_arrivals,

        COUNT(*) FILTER (
            WHERE actual_departure IS NULL
        ) AS missing_departures,

        COUNT(*) FILTER (
            WHERE arrival_reported = TRUE
        ) AS reported_arrivals,

        COUNT(*) FILTER (
            WHERE departure_reported = TRUE
        ) AS reported_departures,

        COUNT(*) FILTER (
            WHERE extreme_arrival_delay
        ) AS extreme_arrival_records,

        COUNT(*) FILTER (
            WHERE extreme_departure_delay
        ) AS extreme_departure_records,

        COUNT(*) FILTER (
            WHERE invalid_stop_time_order
        ) AS invalid_stop_time_records,

        ROUND(AVG(run_quality), 4)
            AS average_quality

    FROM clean_railway
""").fetchdf()

print("\nDATA QUALITY REPORT")
print(quality_report.T.to_string())

quality_report.to_csv(
    REPORT_DIR / "cleaning_report.csv",
    index=False
)


# ==========================================
# 8. SAVE PROCESSED PARQUET
# ==========================================

output_file = (
    OUTPUT_DIR / "recent_ntes_clean.parquet"
)

con.table("clean_railway").write_parquet(
    str(output_file),
    compression="zstd"
)

# Preserve rejected conflicting observations
# for later investigation.

conflict_file = (
    OUTPUT_DIR / "conflicting_records.parquet"
)

con.sql("""
    SELECT s.*

    FROM standardized s

    INNER JOIN conflicting_keys c

        ON s.train_number = c.train_number
        AND s.start_date = c.start_date
        AND s.seq = c.seq
""").write_parquet(
    str(conflict_file),
    compression="zstd"
)


# ==========================================
# 9. FINAL SUMMARY
# ==========================================

clean_count = con.execute("""
    SELECT COUNT(*) FROM clean_railway
""").fetchone()[0]

unique_count = con.execute("""
    SELECT COUNT(*) FROM unique_records
""").fetchone()[0]

conflict_count = con.execute("""
    SELECT COUNT(*) FROM conflicting_keys
""").fetchone()[0]

print("\n" + "=" * 70)
print("FINAL CLEANING SUMMARY")
print("=" * 70)

print(f"Raw records: {raw_count:,}")
print(f"Completed valid-key records: {completed_count:,}")
print(f"Selected records: {standardized_count:,}")
print(f"Exact duplicates removed: {standardized_count - unique_count:,}")
print(f"Conflicting stop keys: {conflict_count:,}")
print(f"Conflicting rows excluded: {unique_count - clean_count:,}")
print(f"Processed records: {clean_count:,}")
print(f"Selected trains: {len(selected)}")

print("\nProcessed dataset:")
print(output_file)

print("\nReports:")
print(REPORT_DIR)

con.close()

print("\nData cleaning completed successfully.")
