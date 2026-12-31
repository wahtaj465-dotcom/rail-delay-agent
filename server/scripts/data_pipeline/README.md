# Real Railway Historical Data Pipeline

## Overview

This pipeline extends the original Rail Delay Agent with real historical railway observations, replacing the dependency on synthetic historical data for the planned real-data mode.

The pipeline preserves compatibility with the existing FastAPI backend, SQLAlchemy database schema, analytics engine and prediction architecture.

## Data Sources

- Historical railway observations: https://huggingface.co/datasets/pjay-in/indian-railways-delays
- Station metadata: https://github.com/datameet/railways
- Supplementary station metadata: https://huggingface.co/datasets/therajasekhar/india-public-railway-stations

Source-specific licensing and attribution requirements must be respected.

## Pipeline Stages

1. Dataset inspection and schema validation.
2. Historical record cleaning and train selection.
3. Journey validation and canonical route identification.
4. Train, station, timetable and segment registry generation.
5. Station metadata enrichment and geographical consistency validation.
6. Geographical segment distance and feature generation.
7. Application-compatible railway network generation.
8. Historical schema transformation and parser validation.

## Current Results

| Metric | Value |
|---|---:|
| Historical source records inspected | 29,825,400 |
| Recent historical source records | 12,303,250 |
| Selected trains | 30 |
| Canonical historical journeys | 2,249 |
| Application-compatible stop records | 30,999 |
| Unique stations | 269 |
| Directed railway segments | 352 |
| Timetable stops | 421 |
| Historical segment observations | 28,750 |
| Reported consecutive segment observations | 28,160 |
| Arrival reporting coverage | 98.95% |
| Departure reporting coverage | 98.91% |
| Segment reporting coverage | 97.95% |
| Records lost during schema transformation | 0 |

Historical coverage: 7 October 2026 to 26 December 2026.

## Validation

- Train and station identifier validation
- Duplicate historical stop detection
- Journey sequence validation
- Canonical route validation
- Geographical consistency checks
- Pydantic network schema validation
- Original timetable engine validation
- Timezone and delay consistency validation
- Compressed CSV round-trip validation

## Design Principles

- Preserve the original demo network and database.
- Preserve original historical observations and reporting flags.
- Avoid artificial zero-delay imputation.
- Preserve leading zeros in train identifiers.
- Maintain timezone consistency using IST.
- Separate generated datasets from source code.
- Distinguish geographical distances from actual railway track distances.
- Retain metadata provenance and verification flags.

## Current Limitations

- The selected trains represent a high-reporting pilot dataset rather than the complete Indian railway network.
- Ten stations retain provisional metadata verification flags.
- Geographical distances are straight-line estimates, not verified railway track distances.
- Historical timetable snapshots are not guaranteed to represent current official schedules.
- Live railway API integration is pending.
- Real database integration and chronological model evaluation are pending.

## Implementation Status

Phase 1A through Phase 1F completed.

Next milestone: isolated SQLite database integration, followed by real historical model training and backend integration.


Phase 1G: Real Historical Database Integration

Successfully integrated the validated real railway historical dataset into an isolated SQLite database using the existing SQLAlchemy models and historical import service.

Database Validation Results

Historical stop records: 30,999

Historical journeys: 2,249

Unique trains: 30

Unique stations: 269

Actual arrival observations: 28,448

Actual departure observations: 28,438

Duplicate records: 0

Unknown records: 0

Foreign key violations: 0

Simulated live events: 0

Repeat import insertions: 0

Database size: 6,361,088 bytes

SQLite integrity check: Passed

Exact record-by-record comparison: Passed

Original demo database checksum verification: Passed

The real historical database is stored separately at server/data_real/rail.db.

The database import process is idempotent for the validated pilot dataset and preserves missing timestamps without artificial imputation.

Generated Validation Reports

database_import_summary.csv

database_train_summary.csv

database_validation.json

Implementation Status

Phase 1A through Phase 1G completed.

Next milestone: Phase 1H — Real historical model training, chronological evaluation and baseline comparison.

Live railway API integration, automated retraining and weather integration remain pending.