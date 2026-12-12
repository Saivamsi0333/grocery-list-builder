"""Database engine, sessions and schema initialisation."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from functools import lru_cache

from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.engine import URL
from sqlalchemy.orm import Session, sessionmaker

from .config import Settings, db_credentials, get_settings
from .models import Base

log = logging.getLogger("grocery.db")


def _postgres_engine(settings: Settings) -> Engine:
    """Engine for RDS. The password comes from the RDS-managed secret.

    RDS rotates that secret automatically, so credentials are injected on each
    new connection, and a failed login re-reads the secret once and retries.
    """
    url = URL.create(
        "postgresql+psycopg",
        host=settings.db_host,
        port=settings.db_port,
        database=settings.db_name,
        query={"sslmode": settings.db_sslmode, "connect_timeout": "10"},
    )
    engine = create_engine(url, pool_pre_ping=True, pool_size=5, max_overflow=5, pool_recycle=1800)

    @event.listens_for(engine, "do_connect")
    def _connect_with_secret(dialect, _conn_rec, cargs, cparams):  # type: ignore[no-untyped-def]
        import psycopg

        cparams["user"], cparams["password"] = db_credentials(settings)
        try:
            return dialect.connect(*cargs, **cparams)
        except psycopg.OperationalError:
            log.warning("database connect failed; re-reading the DB secret and retrying")
            cparams["user"], cparams["password"] = db_credentials(settings, refresh=True)
            return dialect.connect(*cargs, **cparams)

    return engine


def _url_engine(database_url: str) -> Engine:
    """Engine from a plain URL (local development and tests)."""
    if database_url.startswith("sqlite"):
        engine = create_engine(database_url, connect_args={"check_same_thread": False})

        @event.listens_for(engine, "connect")
        def _sqlite_fk(dbapi_conn, _rec):  # type: ignore[no-untyped-def]
            dbapi_conn.execute("PRAGMA foreign_keys=ON")  # needed for ON DELETE CASCADE

        return engine
    return create_engine(database_url, pool_pre_ping=True)


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    settings = get_settings()
    if settings.database_url:
        return _url_engine(settings.database_url)
    return _postgres_engine(settings)


@lru_cache(maxsize=1)
def _session_factory() -> sessionmaker[Session]:
    return sessionmaker(bind=get_engine(), expire_on_commit=False)


def SessionLocal() -> Session:  # noqa: N802 - reads like the usual sessionmaker name
    return _session_factory()()


def init_db() -> None:
    """Create any missing tables. Safe to run on every start."""
    Base.metadata.create_all(get_engine())


def check_db() -> bool:
    try:
        with get_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001 - health check reports any failure
        log.exception("database health check failed")
        return False


def get_db() -> Iterator[Session]:
    """FastAPI dependency: one database session per request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
