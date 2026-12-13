"""FastAPI application entry point."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from . import admin, auth, lists, pages
from .config import get_settings
from .db import check_db, init_db

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("grocery")


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()  # fail fast if configuration or secrets are missing
    init_db()  # create tables on first start; existing tables are left alone
    log.info("starting; model=%s vllm=%s", settings.vllm_model, settings.vllm_base_url)
    yield


app = FastAPI(title="Grocery List Builder", lifespan=lifespan)
app.include_router(auth.router)
app.include_router(admin.router)
app.include_router(lists.router)
app.include_router(pages.router)
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")


@app.get("/healthz")
def healthz() -> JSONResponse:
    if not check_db():
        return JSONResponse({"status": "error", "database": "unreachable"}, status_code=503)
    return JSONResponse({"status": "ok", "database": "ok"})
