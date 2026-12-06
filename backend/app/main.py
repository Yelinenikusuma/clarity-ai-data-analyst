import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from . import models  # Register ORM models with Base.metadata.
from .datasets import router as datasets_router
from .database import (
    DATABASE_NAME,
    Base,
    create_database_if_not_exists,
    engine,
)

logger = logging.getLogger(__name__)
DEFAULT_CORS_ORIGINS = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
)


def _parse_cors_origins(value: str | None) -> list[str]:
    if value is None:
        return list(DEFAULT_CORS_ORIGINS)
    return [
        origin.strip().rstrip("/")
        for origin in value.split(",")
        if origin.strip()
    ]


CORS_ORIGINS = _parse_cors_origins(os.getenv("CORS_ORIGINS"))


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    try:
        create_database_if_not_exists()
        Base.metadata.create_all(bind=engine)
    except (RuntimeError, SQLAlchemyError):
        logger.exception("MySQL database initialization failed")
        raise
    yield


app = FastAPI(
    title="AI Data Analyst API",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

app.include_router(datasets_router)


@app.get("/health", tags=["health"])
async def health_check() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/db/health", tags=["database"])
def database_health_check() -> dict[str, str]:
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        logger.exception("MySQL connection check failed")
        raise HTTPException(
            status_code=503,
            detail="MySQL database connection failed.",
        ) from exc

    return {"status": "ok", "database": DATABASE_NAME}
