"""FastAPI application entry point."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.config import BASE_DIR, Settings, ensure_directories
from app.database.database import init_database
from app.services import RuntimeState

logger = logging.getLogger(__name__)


def create_app(settings: Settings, demo_mode: bool = False) -> FastAPI:
    runtime = RuntimeState(settings=settings, demo_mode=demo_mode)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        ensure_directories()
        init_database()
        try:
            runtime.initialize()
            runtime.start_processing()
            logger.info("Detection pipeline started")
        except Exception as exc:
            runtime.last_error = str(exc)
            logger.error("Startup error: %s", exc)
        app.state.runtime = runtime
        yield
        runtime.stop_processing()
        logger.info("Detection pipeline stopped")

    app = FastAPI(
        title="Prithvi — AI Litter Detection System",
        description="Smart Clean Campus prototype",
        lifespan=lifespan,
    )
    app.state.runtime = runtime

    frontend_dir = BASE_DIR / "frontend"
    app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")
    app.include_router(router)

    @app.get("/")
    def index():
        return FileResponse(str(frontend_dir / "index.html"))

    return app
