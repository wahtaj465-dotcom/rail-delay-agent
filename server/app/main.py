
"""FastAPI entry point supporting demo and historical application modes."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.historical_errors import register_historical_error_handlers
from app.api.routes import api_router
from app.api.routes.historical import router as historical_router
from app.container import build_container
from app.core.config import Settings, get_settings
from app.core.errors import register_error_handlers
from app.core.logging import configure_logging
from app.historical_container import build_historical_container
from app.ingest.live import LiveSource
from app.llm.base import LLMClient
from app.services.demo import prepare, seed_demo

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    llm: LLMClient | None = None,
    source: LiveSource | None = None,
) -> FastAPI:
    """Build the FastAPI application for the selected mode."""

    settings = settings or get_settings()

    # Revalidate settings in case an existing instance was modified.
    settings = Settings.model_validate(
        settings.model_dump()
    )

    # Prevent legacy dependencies from entering historical mode.
    if settings.is_historical and (llm is not None or source is not None):
        raise ValueError(
            "Historical mode does not accept injected "
            "LLM clients or live sources."
        )

    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(
        app: FastAPI,
    ) -> AsyncIterator[None]:

        # ---------------------------------------------------------
        # HISTORICAL APPLICATION MODE
        # ---------------------------------------------------------

        if settings.is_historical:

            container = await asyncio.to_thread(
                build_historical_container,
                settings,
            )

            app.state.container = container

            try:
                logger.info(
                    "%s ready in historical mode "
                    "(saved-model inference, live source disabled)",
                    settings.app_name,
                )

                yield

            finally:
                try:
                    container.close()

                finally:
                    app.state.container = None

            return

        # ---------------------------------------------------------
        # ORIGINAL DEMO APPLICATION MODE
        # ---------------------------------------------------------

        demo_container = build_container(
            settings,
            llm,
            source,
        )

        app.state.container = demo_container

        try:
            demo_container.runner.bind(
                asyncio.get_running_loop()
            )

            startup = (
                seed_demo(demo_container)
                if settings.seed_demo
                else prepare(demo_container)
            )

            demo_container.runner.submit(
                startup,
                name="startup",
            )

            demo_container.live.start()

            logger.info(
                "%s ready (LLM: %s, model: %s, "
                "live source: %s, poll every %ss)",
                settings.app_name,
                settings.llm_provider,
                settings.model_label,
                demo_container.live.source.name,
                settings.live_poll_seconds or "off",
            )

            yield

        finally:
            try:
                await demo_container.live.stop()

            finally:
                try:
                    await demo_container.runner.shutdown()

                finally:
                    demo_container.engine.dispose()
                    app.state.container = None

    # -------------------------------------------------------------
    # MODE-SPECIFIC APPLICATION DESCRIPTION
    # -------------------------------------------------------------

    if settings.is_historical:
        description = (
            "Historical Indian Railways delay forecasting "
            "using validated saved quantile models. "
            "Forecasts require caller-supplied departure observations. "
            "Live railway observations are unavailable. "
            "Model retraining and live ingestion are disabled."
        )

    else:
        description = (
            "Live train running status with a history badge "
            "and a p50-p90 arrival forecast, "
            "a chatbot that answers in English or Hinglish "
            "from computed facts only, and delay patterns: "
            "where trains add delay, in which months "
            "and at which hours."
        )

    # -------------------------------------------------------------
    # FASTAPI APPLICATION INITIALIZATION
    # -------------------------------------------------------------

    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description=description,
        lifespan=lifespan,
    )

    app.state.application_mode = settings.app_mode

    # -------------------------------------------------------------
    # CORS MIDDLEWARE
    # -------------------------------------------------------------

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # -------------------------------------------------------------
    # ERROR HANDLERS AND MODE-SPECIFIC ROUTERS
    # -------------------------------------------------------------

    register_error_handlers(app)

    if settings.is_historical:
        register_historical_error_handlers(app)
        app.include_router(historical_router)

    else:
        app.include_router(api_router)

    return app


app = create_app()
