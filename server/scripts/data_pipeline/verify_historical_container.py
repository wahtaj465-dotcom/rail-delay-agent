
"""Verify historical container initialization with real artifacts."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

SERVER_ROOT = Path(__file__).resolve().parents[2]

if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from app.core.config import Settings
from app.historical_container import (
    build_historical_container,
)


def checksum(path: Path) -> str:

    digest = hashlib.sha256()

    with path.open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def require(
    condition: bool,
    message: str,
) -> None:

    if not condition:
        raise RuntimeError(message)

    print(f"[PASS] {message}")


def main() -> None:

    print("=" * 72)
    print("HISTORICAL CONTAINER VERIFICATION")
    print("=" * 72)

    settings = Settings(
        _env_file=SERVER_ROOT / ".env.historical.example"
    )

    require(
        settings.is_historical,
        "Historical application mode selected",
    )

    protected_files = [
        settings.data_dir / "rail.db",
        settings.network_path,
        settings.analysis_path,
        settings.historical_model_dir / "quantile_p50.joblib",
        settings.historical_model_dir / "quantile_p90.joblib",
        settings.historical_model_dir / "model_metadata.json",
        settings.historical_model_dir / "frozen_profiles.json",
    ]

    demo_database = SERVER_ROOT / "data" / "rail.db"

    if demo_database.is_file():
        protected_files.append(demo_database)

    before = {
        str(path): checksum(path)
        for path in protected_files
    }

    started = time.perf_counter()

    container = build_historical_container(settings)

    initialization_seconds = (
        time.perf_counter() - started
    )

    try:

        require(
            container.ready,
            "Historical forecast service initialized",
        )

        require(
            len(container.catalog.network.trains) == 30,
            "Historical network contains 30 trains",
        )

        require(
            len(container.catalog.network.stations) == 269,
            "Historical network contains 269 stations",
        )

        with container.engine.connect() as connection:

            query_only = connection.exec_driver_sql(
                "PRAGMA query_only"
            ).scalar_one()

            history_count = connection.exec_driver_sql(
                "SELECT COUNT(*) FROM run_stops"
            ).scalar_one()

            live_count = connection.exec_driver_sql(
                "SELECT COUNT(*) FROM live_events"
            ).scalar_one()

        require(
            query_only == 1,
            "Historical database is read-only",
        )

        require(
            history_count == 30999,
            "All 30,999 historical records are available",
        )

        require(
            live_count == 0,
            "No simulated or live events in historical database",
        )

        health = container.forecast_service.health()

        print("\nFORECAST SERVICE HEALTH")
        print(
            json.dumps(
                health,
                indent=2,
                default=str,
            )
        )

        require(
            health["ready"] is True,
            "Forecast service reports ready",
        )

        require(
            health["model_version"] == "real_pilot_v1",
            "Correct saved model version loaded",
        )

        print("\nRUNNING SAMPLE FORECAST")

        result = container.forecast_service.forecast(
            train_no="12635",
            run_date="2026-12-31",
            from_seq=2,
            current_delay=25,
        )

        require(
            result["success"] is True,
            "Sample historical forecast succeeded",
        )

        require(
            result["forecast_count"] == 9,
            "Nine downstream station forecasts generated",
        )

        require(
            result["live_verified"] is False,
            "Forecast is not represented as live verified",
        )

        require(
            result["eta_consistency_passed"] is True,
            "ETA consistency verification passed",
        )

        print(
            json.dumps(
                result,
                indent=2,
                default=str,
            )
        )

    finally:
        container.close()

    after = {
        str(path): checksum(path)
        for path in protected_files
    }

    require(
        before == after,
        "All protected files remain unchanged",
    )

    summary = {
        "status": "passed",
        "application_mode": "historical",
        "model_version": health["model_version"],
        "initialization_seconds": initialization_seconds,
        "historical_records": history_count,
        "supported_trains": 30,
        "supported_stations": 269,
        "live_events": live_count,
        "database_readonly": True,
        "sample_forecasts": result["forecast_count"],
        "eta_consistency_passed": True,
        "protected_files_unchanged": True,
        "protected_file_count": len(protected_files),
        "retraining_performed": False,
        "fastapi_integration_completed": False,
        "live_verified": False,
    }

    report_path = (
        SERVER_ROOT
        / "datasets"
        / "reports"
        / "historical_container_verification.json"
    )

    report_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 72)
    print("VERIFICATION SUMMARY")
    print("=" * 72)

    print(json.dumps(summary, indent=2))

    print(f"\nReport saved: {report_path}")


if __name__ == "__main__":
    main()
