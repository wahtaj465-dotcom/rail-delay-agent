
"""End-to-end verification of the actual historical FastAPI application.

This script uses real saved models and the read-only historical
database. It does not train models, seed data or poll live sources.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SERVER_ROOT = Path(__file__).resolve().parents[2]

if str(SERVER_ROOT) not in sys.path:
    sys.path.insert(0, str(SERVER_ROOT))

from fastapi.testclient import TestClient

from app.historical_container import HistoricalContainer
from app.historical_main import create_historical_app

MODEL_DIR = (
    SERVER_ROOT
    / "datasets"
    / "models"
    / "real_pilot_v1"
)

REPORT_DIR = (
    SERVER_ROOT
    / "datasets"
    / "reports"
    / "historical_api"
)

REPORT_PATH = (
    REPORT_DIR / "historical_api_verification.json"
)

PAYLOAD = {
    "train_no": "12635",
    "run_date": "2026-12-31",
    "from_seq": 2,
    "current_delay": 25,
}

PROTECTED_FILES = [
    SERVER_ROOT / "data_real" / "rail.db",
    SERVER_ROOT / "app" / "config" / "network_real.json",
    SERVER_ROOT / "app" / "config" / "analysis_real.json",
    MODEL_DIR / "quantile_p50.joblib",
    MODEL_DIR / "quantile_p90.joblib",
    MODEL_DIR / "model_metadata.json",
    MODEL_DIR / "frozen_profiles.json",
]

DEMO_DATABASE = SERVER_ROOT / "data" / "rail.db"

if DEMO_DATABASE.is_file():
    PROTECTED_FILES.append(DEMO_DATABASE)


def sha256_file(path: Path) -> str:
    """Calculate a file checksum without modifying the file."""

    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def snapshot_files() -> dict[str, str]:
    """Record checksums of all protected artifacts."""

    return {
        str(path.relative_to(SERVER_ROOT)): sha256_file(path)
        for path in PROTECTED_FILES
    }


def stable_response(body: dict) -> dict:
    """Remove execution timing from deterministic comparisons."""

    return {
        key: value
        for key, value in body.items()
        if key != "execution_ms"
    }


def main() -> None:

    started = time.perf_counter()

    checks: list[dict] = []

    def check(
        name: str,
        condition: bool,
        details: object = None,
    ) -> None:

        passed = bool(condition)

        checks.append(
            {
                "name": name,
                "passed": passed,
                "details": details,
            }
        )

        label = "PASS" if passed else "FAIL"

        print(f"[{label}] {name}")

        if not passed:
            print(f"       Details: {details}")

    print("=" * 72)
    print("HISTORICAL API END-TO-END VERIFICATION")
    print("=" * 72)

    before = snapshot_files()

    app = create_historical_app()

    forecast_count = 0
    model_version = None
    forecast_latency_ms = None
    concurrent_latencies: list[float] = []

    try:
        with TestClient(app) as client:

            # -----------------------------------------------------
            # 1. APPLICATION STARTUP
            # -----------------------------------------------------

            container = app.state.container

            check(
                "Historical application mode selected",
                app.state.application_mode == "historical",
            )

            check(
                "Correct historical container initialized",
                isinstance(container, HistoricalContainer),
            )

            check(
                "Saved forecast service ready",
                container.ready,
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

            check(
                "Historical database query-only protection",
                query_only == 1,
                query_only,
            )

            check(
                "Historical database contains 30,999 records",
                history_count == 30999,
                history_count,
            )

            check(
                "No simulated or live events",
                live_count == 0,
                live_count,
            )

            # -----------------------------------------------------
            # 2. MODEL READINESS
            # -----------------------------------------------------

            health_response = client.get(
                "/api/forecast/health"
            )

            health = health_response.json()

            model_version = health.get("model_version")

            check(
                "Forecast health returns HTTP 200",
                health_response.status_code == 200,
            )

            check(
                "Correct saved model version",
                model_version == "real_pilot_v1",
                model_version,
            )

            check(
                "Model is inference-only",
                health.get("inference_only") is True,
            )

            check(
                "All 30 trains and 269 stations supported",
                health.get("supported_trains") == 30
                and health.get("supported_stations") == 269,
            )

            # -----------------------------------------------------
            # 3. ACTUAL HTTP FORECAST
            # -----------------------------------------------------

            request_started = time.perf_counter()

            response = client.post(
                "/api/forecast",
                json=PAYLOAD,
            )

            forecast_latency_ms = (
                time.perf_counter() - request_started
            ) * 1000

            body = response.json()

            forecast_count = body.get(
                "forecast_count", 0
            )

            check(
                "Actual forecast returns HTTP 200",
                response.status_code == 200,
                response.status_code,
            )

            check(
                "Forecast response successful",
                body.get("success") is True,
            )

            check(
                "Nine downstream forecasts generated",
                forecast_count == 9
                and len(body.get("forecasts", [])) == 9,
                forecast_count,
            )

            check(
                "ETA consistency passed",
                body.get("eta_consistency_passed") is True,
            )

            check(
                "Forecast not represented as live verified",
                body.get("live_verified") is False
                and body.get("observation_source")
                == "caller_supplied",
            )

            check(
                "No fallback predictions used",
                body.get("fallback_used") is False,
            )

            check(
                "Historical timetable provenance preserved",
                body.get("schedule_source")
                == "historical_network_snapshot",
            )

            # -----------------------------------------------------
            # 4. DIRECT SERVICE PARITY
            # -----------------------------------------------------

            direct = container.forecast_service.forecast(
                **PAYLOAD
            )

            check(
                "HTTP forecast matches direct service output",
                stable_response(body)
                == stable_response(direct),
            )

            repeated = client.post(
                "/api/forecast",
                json=PAYLOAD,
            )

            check(
                "Repeated forecast is deterministic",
                repeated.status_code == 200
                and stable_response(repeated.json())
                == stable_response(body),
            )

            # -----------------------------------------------------
            # 5. INVALID REQUESTS
            # -----------------------------------------------------

            invalid_cases = [
                (
                    "Unsupported train",
                    {"train_no": "99999"},
                    "INVALID_OBSERVATION",
                ),
                (
                    "Invalid station sequence",
                    {"from_seq": 100},
                    "INVALID_OBSERVATION",
                ),
                (
                    "Date before profile cutoff",
                    {"run_date": "2026-10-01"},
                    "INVALID_OBSERVATION",
                ),
                (
                    "Invalid delay type",
                    {"current_delay": "25"},
                    "INVALID_REQUEST",
                ),
                (
                    "Negative station sequence",
                    {"from_seq": -1},
                    "INVALID_REQUEST",
                ),
                (
                    "Invalid calendar date",
                    {"run_date": "2026-02-30"},
                    "INVALID_REQUEST",
                ),
                (
                    "Unknown request field",
                    {"live_verified": True},
                    "INVALID_REQUEST",
                ),
            ]

            for name, overrides, expected_code in invalid_cases:

                invalid_response = client.post(
                    "/api/forecast",
                    json={
                        **PAYLOAD,
                        **overrides,
                    },
                )

                invalid_body = invalid_response.json()

                check(
                    name,
                    invalid_response.status_code == 422
                    and invalid_body.get("success") is False
                    and invalid_body.get("error", {}).get(
                        "code"
                    ) == expected_code
                    and invalid_body.get("forecasts") == [],
                    {
                        "status": invalid_response.status_code,
                        "error": invalid_body.get("error"),
                    },
                )

            # -----------------------------------------------------
            # 6. NON-FINITE AND MALFORMED JSON
            # -----------------------------------------------------

            for value in [
                "NaN",
                "Infinity",
                "-Infinity",
                "1e999",
            ]:

                raw = (
                    '{"train_no":"12635",'
                    '"run_date":"2026-12-31",'
                    '"from_seq":2,'
                    f'"current_delay":{value}'
                    '}'
                )

                invalid_response = client.post(
                    "/api/forecast",
                    content=raw,
                    headers={
                        "Content-Type": "application/json",
                    },
                )

                check(
                    f"Non-finite JSON rejected safely: {value}",
                    invalid_response.status_code == 422
                    and invalid_response.json()
                    .get("error", {})
                    .get("code") == "INVALID_REQUEST",
                )

            malformed = client.post(
                "/api/forecast",
                content='{"train_no":',
                headers={
                    "Content-Type": "application/json",
                },
            )

            check(
                "Malformed JSON rejected safely",
                malformed.status_code == 422
                and malformed.json().get("error", {}).get(
                    "code"
                ) == "INVALID_REQUEST",
            )

            # -----------------------------------------------------
            # 7. TERMINAL STATION
            # -----------------------------------------------------

            terminal = client.post(
                "/api/forecast",
                json={
                    **PAYLOAD,
                    "from_seq": 11,
                },
            )

            terminal_body = terminal.json()

            check(
                "Terminal station returns successful empty forecast",
                terminal.status_code == 200
                and terminal_body.get("success") is True
                and terminal_body.get("status")
                == "terminal_station"
                and terminal_body.get("forecast_count") == 0
                and terminal_body.get("forecasts") == [],
            )

            # -----------------------------------------------------
            # 8. LIVE DATA PROTECTION
            # -----------------------------------------------------

            live = client.get("/api/live/status")

            live_body = live.json()

            check(
                "Verified live data remains disabled",
                live.status_code == 200
                and live_body.get("available") is False
                and live_body.get("polling_enabled") is False
                and live_body.get("ingestion_enabled") is False,
            )

            train_live = client.get(
                "/api/trains/12635/status"
            )

            train_live_body = train_live.json()

            check(
                "Live train status returns HTTP 503",
                train_live.status_code == 503
                and train_live_body.get("error", {}).get(
                    "code"
                ) == "LIVE_DATA_UNAVAILABLE",
            )

            check(
                "No fabricated train observations",
                train_live_body.get("current_station") is None
                and train_live_body.get(
                    "current_delay_minutes"
                ) is None
                and train_live_body.get("forecasts") == [],
            )

            unknown_train = client.get(
                "/api/trains/99999/status"
            )

            check(
                "Unsupported train status returns HTTP 404",
                unknown_train.status_code == 404
                and unknown_train.json().get("error", {}).get(
                    "code"
                ) == "TRAIN_NOT_SUPPORTED",
            )

            # -----------------------------------------------------
            # 9. LEGACY ROUTE ISOLATION
            # -----------------------------------------------------

            excluded_routes = [
                ("POST", "/api/live/poll"),
                ("POST", "/api/patterns/rebuild"),
                ("GET", "/api/live/board"),
                ("GET", "/api/live/unusual"),
                ("POST", "/api/chat"),
            ]

            for method, path in excluded_routes:

                excluded = client.request(
                    method,
                    path,
                )

                check(
                    f"Legacy endpoint excluded: {method} {path}",
                    excluded.status_code == 404,
                    excluded.status_code,
                )

            # -----------------------------------------------------
            # 10. OPENAPI CONTRACT
            # -----------------------------------------------------

            openapi = client.get("/openapi.json")

            paths = openapi.json().get("paths", {})

            expected_paths = {
                "/api/forecast",
                "/api/forecast/health",
                "/api/live/status",
                "/api/trains/{number}/status",
            }

            check(
                "Only expected historical API paths registered",
                openapi.status_code == 200
                and set(paths) == expected_paths,
                sorted(paths),
            )

            # -----------------------------------------------------
            # 11. CONCURRENT INFERENCE SMOKE TEST
            # -----------------------------------------------------

            def concurrent_request() -> dict:

                request_start = time.perf_counter()

                result = client.post(
                    "/api/forecast",
                    json=PAYLOAD,
                )

                return {
                    "status_code": result.status_code,
                    "body": result.json(),
                    "latency_ms": (
                        time.perf_counter() - request_start
                    ) * 1000,
                }

            with ThreadPoolExecutor(
                max_workers=4
            ) as executor:

                futures = [
                    executor.submit(concurrent_request)
                    for _ in range(8)
                ]

                concurrent_results = [
                    future.result()
                    for future in futures
                ]

            concurrent_latencies = [
                result["latency_ms"]
                for result in concurrent_results
            ]

            check(
                "All eight concurrent forecasts successful",
                all(
                    result["status_code"] == 200
                    and result["body"].get("success") is True
                    for result in concurrent_results
                ),
            )

            check(
                "Concurrent forecasts remain deterministic",
                all(
                    stable_response(result["body"])
                    == stable_response(body)
                    for result in concurrent_results
                ),
            )

            # -----------------------------------------------------
            # 12. RECOVERY AFTER INVALID REQUESTS
            # -----------------------------------------------------

            recovered = client.post(
                "/api/forecast",
                json=PAYLOAD,
            )

            check(
                "Service remains healthy after invalid requests",
                recovered.status_code == 200
                and stable_response(recovered.json())
                == stable_response(body),
            )

        # TestClient has now exited its application lifespan.

        check(
            "Historical container cleared after shutdown",
            app.state.container is None,
        )

    except Exception as exc:

        check(
            "Unexpected verification exception",
            False,
            f"{type(exc).__name__}: {exc}",
        )

    finally:

        after = snapshot_files()

        changed_files = [
            name
            for name in before
            if before[name] != after.get(name)
        ]

        check(
            "All protected artifacts remain unchanged",
            not changed_files,
            changed_files,
        )

        passed_count = sum(
            item["passed"]
            for item in checks
        )

        failed_count = len(checks) - passed_count

        summary = {
            "status": (
                "passed"
                if failed_count == 0
                else "failed"
            ),
            "application_mode": "historical",
            "model_version": model_version,
            "total_checks": len(checks),
            "passed_checks": passed_count,
            "failed_checks": failed_count,
            "sample_forecast_count": forecast_count,
            "forecast_http_latency_ms": (
                round(forecast_latency_ms, 3)
                if forecast_latency_ms is not None
                else None
            ),
            "concurrent_requests": len(
                concurrent_latencies
            ),
            "concurrent_workers": 4,
            "concurrent_mean_latency_ms": (
                round(
                    sum(concurrent_latencies)
                    / len(concurrent_latencies),
                    3,
                )
                if concurrent_latencies
                else None
            ),
            "concurrent_max_latency_ms": (
                round(max(concurrent_latencies), 3)
                if concurrent_latencies
                else None
            ),
            "protected_file_count": len(before),
            "protected_files_unchanged": not changed_files,
            "changed_files": changed_files,
            "retraining_performed": False,
            "live_verified": False,
            "fastapi_integration_completed": (
                failed_count == 0
            ),
            "verification_transport": (
                "FastAPI TestClient"
            ),
            "execution_seconds": round(
                time.perf_counter() - started,
                3,
            ),
        }

        report = {
            "summary": summary,
            "checks": checks,
            "checksums_before": before,
            "checksums_after": after,
        }

        REPORT_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        REPORT_PATH.write_text(
            json.dumps(
                report,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        print()
        print("=" * 72)
        print("VERIFICATION SUMMARY")
        print("=" * 72)

        print(
            json.dumps(
                summary,
                indent=2,
            )
        )

        print()
        print(f"Report saved: {REPORT_PATH}")

    if failed_count:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
