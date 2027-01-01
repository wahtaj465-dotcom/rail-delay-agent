
"""Database engines and session factories.

The original application uses a writable database.

Historical forecasting supports a separate read-only SQLite
connection to protect validated historical records.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from app.db.base import Base


def build_engine(url: str) -> Engine:
    """Create the original writable database engine."""

    is_sqlite = url.startswith("sqlite")

    engine = create_engine(
        url,
        connect_args=(
            {"check_same_thread": False}
            if is_sqlite
            else {}
        ),
    )

    if is_sqlite:

        @event.listens_for(engine, "connect")
        def _on_connect(
            dbapi_connection,
            _record,
        ) -> None:  # type: ignore[no-untyped-def]

            cursor = dbapi_connection.cursor()

            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA journal_mode=WAL")

            cursor.close()

    return engine


def build_readonly_engine(database_path: Path) -> Engine:
    """Open an existing SQLite database in read-only mode.

    This function never creates a missing database and does not
    change its journal mode.
    """

    database_path = database_path.resolve()

    if not database_path.is_file():
        raise FileNotFoundError(
            f"Historical database not found: {database_path}"
        )

    database_uri = database_path.as_uri() + "?mode=ro"

    def connect() -> sqlite3.Connection:
        connection = sqlite3.connect(
            database_uri,
            uri=True,
            check_same_thread=False,
            timeout=10.0,
        )

        try:
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA query_only=ON")
        except Exception:
            connection.close()
            raise

        return connection

    engine = create_engine(
        "sqlite://",
        creator=connect,
    )

    # Verify that the existing database can be opened immediately.
    try:
        with engine.connect() as connection:
            connection.exec_driver_sql(
                "SELECT name FROM sqlite_master LIMIT 1"
            )
    except Exception:
        engine.dispose()
        raise

    return engine


def build_session_factory(
    engine: Engine,
) -> sessionmaker[Session]:
    """Return a session factory bound to the supplied engine."""

    return sessionmaker(
        bind=engine,
        expire_on_commit=False,
    )


def create_schema(engine: Engine) -> None:
    """Create all tables for writable application databases."""

    from app.db import models  # noqa: F401

    Base.metadata.create_all(engine)


@contextmanager
def session_scope(
    factory: sessionmaker[Session],
) -> Iterator[Session]:
    """Commit on success, roll back on failure, and close."""

    session = factory()

    try:
        yield session
        session.commit()

    except Exception:
        session.rollback()
        raise

    finally:
        session.close()
