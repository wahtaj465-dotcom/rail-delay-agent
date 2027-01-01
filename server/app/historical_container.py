
"""Composition root for the historical forecasting application.

This container deliberately excludes demo seeding, automatic
model training, simulated ingestion and unverified live sources.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.catalog import Catalog
from app.core.config import Settings
from app.db.session import (
    build_readonly_engine,
    build_session_factory,
)
from app.services.forecast_service import ForecastService
from app.services.live_availability import HistoricalLiveAvailability

logger = logging.getLogger(__name__)


@dataclass
class HistoricalContainer:
    """Long-lived dependencies for historical forecasting."""

    settings: Settings
    catalog: Catalog
    engine: Engine
    session_factory: sessionmaker[Session]
    forecast_service: ForecastService
    live_availability: HistoricalLiveAvailability = field(
        default_factory=HistoricalLiveAvailability
    )

    @property
    def ready(self) -> bool:
        """Whether the saved forecasting service is ready."""

        return self.forecast_service.ready

    def live_status(self,train_no: str | None = None,) -> dict:

        """Report live availability without inventing observations."""
        result = self.live_availability.unavailable_response(
            train_no
        )

        result["historical_forecasting_available"] = self.ready

        return result

    def close(self) -> None:
        """Release database resources."""

        self.engine.dispose()


def build_historical_container(
    settings: Settings,
) -> HistoricalContainer:
    """Initialize the isolated historical application."""

    if not settings.is_historical:
        raise ValueError(
            "HistoricalContainer requires APP_MODE=historical."
        )

    # Revalidate settings in case they were changed after creation.
    settings = Settings.model_validate(
        settings.model_dump()
    )

    logger.info(
        "Initializing historical forecasting container"
    )

    # Load the real network and historical analysis configuration.
    catalog = Catalog(
        settings.config_dir,
        network_filename=settings.network_filename,
        analysis_filename=settings.analysis_filename,
    )

    database_path = settings.data_dir / "rail.db"

    # Open the existing database without write permissions.
    engine = build_readonly_engine(database_path)

    try:
        # Verify that the expected database tables exist.
        with engine.connect() as connection:

            tables = set(
                connection.exec_driver_sql(
                    "SELECT name FROM sqlite_master "
                    "WHERE type='table'"
                ).scalars().all()
            )

            required_tables = {
                "run_stops",
                "live_events",
            }

            missing = required_tables - tables

            if missing:
                raise RuntimeError(
                    "Historical database is missing tables: "
                    f"{sorted(missing)}"
                )

            history_count = connection.exec_driver_sql(
                "SELECT COUNT(*) FROM run_stops"
            ).scalar_one()

            if history_count == 0:
                raise RuntimeError(
                    "Historical database contains no records."
                )

            live_count = connection.exec_driver_sql(
                "SELECT COUNT(*) FROM live_events"
            ).scalar_one()

            if live_count != 0:
                raise RuntimeError(
                    "Historical pilot database contains "
                    "unexpected live events."
                )

        session_factory = build_session_factory(engine)

        # Initialize saved-model inference.
        # No model.fit() call is performed.
        forecast_service = ForecastService(
            model_dir=settings.historical_model_dir,
            network_path=settings.network_path,
        )

        initialized = forecast_service.initialize()

        if not initialized or not forecast_service.ready:
            raise RuntimeError(
                "Historical forecast initialization failed."
            )

        container = HistoricalContainer(
            settings=settings,
            catalog=catalog,
            engine=engine,
            session_factory=session_factory,
            forecast_service=forecast_service,
        )

        logger.info(
            "Historical container ready: "
            "%d trains, %d stations, %d historical records",
            len(catalog.network.trains),
            len(catalog.network.stations),
            history_count,
        )

        return container

    except Exception:
        engine.dispose()
        logger.exception(
            "Historical container initialization failed"
        )
        raise
