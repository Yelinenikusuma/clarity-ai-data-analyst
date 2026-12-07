import os
import ssl
from collections.abc import Generator
from pathlib import Path

from dotenv import load_dotenv
from sqlalchemy import URL, create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

BACKEND_DIR = Path(__file__).resolve().parents[1]
load_dotenv(BACKEND_DIR / ".env")

MYSQL_HOST = os.getenv("MYSQL_HOST", "127.0.0.1")
MYSQL_PORT = int(os.getenv("MYSQL_PORT", "3306"))
MYSQL_USER = os.getenv("MYSQL_USER", "")
MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "")
DATABASE_NAME = (
    os.getenv("MYSQL_DATABASE", "ai_data_analyst").strip()
    or "ai_data_analyst"
)


def _parse_boolean_setting(value: str, setting_name: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"true", "1", "yes", "on"}:
        return True
    if normalized in {"false", "0", "no", "off"}:
        return False
    raise RuntimeError(f"{setting_name} must be set to true or false.")


MYSQL_CREATE_DATABASE = _parse_boolean_setting(
    os.getenv("MYSQL_CREATE_DATABASE", "true"),
    "MYSQL_CREATE_DATABASE",
)


def _mysql_connect_args() -> dict[str, ssl.SSLContext]:
    if MYSQL_HOST.casefold() in {"127.0.0.1", "localhost", "::1"}:
        return {}

    return {"ssl": ssl.create_default_context()}


def _mysql_url(database: str | None) -> URL:
    return URL.create(
        "mysql+pymysql",
        username=MYSQL_USER,
        password=MYSQL_PASSWORD,
        host=MYSQL_HOST,
        port=MYSQL_PORT,
        database=database,
    )


engine = create_engine(
    _mysql_url(DATABASE_NAME),
    connect_args=_mysql_connect_args(),
    pool_pre_ping=True,
    pool_recycle=300,
)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Base(DeclarativeBase):
    pass


def create_database_if_not_exists() -> None:
    if not MYSQL_USER or not MYSQL_PASSWORD:
        raise RuntimeError(
            "Set MYSQL_USER and MYSQL_PASSWORD in backend/.env before starting the API."
        )
    if not MYSQL_CREATE_DATABASE:
        return

    server_engine = create_engine(
        _mysql_url(None),
        connect_args=_mysql_connect_args(),
        pool_pre_ping=True,
        pool_recycle=300,
    )
    try:
        quoted_database_name = server_engine.dialect.identifier_preparer.quote(
            DATABASE_NAME
        )
        with server_engine.begin() as connection:
            connection.execute(
                text(
                    f"CREATE DATABASE IF NOT EXISTS {quoted_database_name} "
                    "CHARACTER SET utf8mb4 "
                    "COLLATE utf8mb4_unicode_ci"
                )
            )
    finally:
        server_engine.dispose()


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
