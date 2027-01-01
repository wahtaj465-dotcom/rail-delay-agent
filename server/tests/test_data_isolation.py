
"""Tests for network configuration and historical database isolation."""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import pytest
from sqlalchemy.exc import OperationalError

from app.core.catalog import Catalog
from app.core.config import SERVER_DIR
from app.db.session import build_engine, build_readonly_engine

CONFIG_DIR = SERVER_DIR / "app" / "config"


def checksum(path: Path) -> str:
    """Calculate a SHA-256 file checksum."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def sample_database(tmp_path: Path) -> Path:
    """Create a temporary database for destructive-write tests."""

    database = tmp_path / "sample.db"

    connection = sqlite3.connect(database)

    try:
        connection.execute(
            "CREATE TABLE records "
            "(id INTEGER PRIMARY KEY, value TEXT)"
        )

        connection.execute(
            "INSERT INTO records VALUES (1, 'original')"
        )

        connection.commit()

    finally:
        connection.close()

    return database


def test_original_catalog() -> None:
    catalog = Catalog(CONFIG_DIR)

    assert catalog.network_filename == "network.json"
    assert catalog.analysis_filename == "analysis.json"

    assert len(catalog.network.trains) == 17


def test_historical_catalog() -> None:
    catalog = Catalog(
        CONFIG_DIR,
        network_filename="network_real.json",
        analysis_filename="analysis_real.json",
    )

    assert len(catalog.network.trains) == 30
    assert len(catalog.network.stations) == 269

    assert catalog.network.train("03407") is not None
    assert catalog.network.train("12075") is not None


def test_historical_analysis_reload() -> None:
    catalog = Catalog(
        CONFIG_DIR,
        network_filename="network_real.json",
        analysis_filename="analysis_real.json",
    )

    assert catalog.analysis.model.test_days == 14
    assert catalog.analysis.model.max_train_rows == 250000

    reloaded = catalog.reload_analysis()

    assert reloaded.model.test_days == 14
    assert reloaded.model.max_train_rows == 250000


def test_catalogs_remain_independent() -> None:
    demo = Catalog(CONFIG_DIR)

    historical = Catalog(
        CONFIG_DIR,
        network_filename="network_real.json",
        analysis_filename="analysis_real.json",
    )

    assert demo.network is not historical.network

    assert len(demo.network.trains) == 17
    assert len(historical.network.trains) == 30

    assert demo.analysis.model.test_days == 90
    assert historical.analysis.model.test_days == 14


def test_missing_network_rejected() -> None:
    with pytest.raises(FileNotFoundError):
        Catalog(
            CONFIG_DIR,
            network_filename="missing_network.json",
        )


def test_missing_analysis_rejected() -> None:
    with pytest.raises(FileNotFoundError):
        Catalog(
            CONFIG_DIR,
            analysis_filename="missing_analysis.json",
        )


def test_readonly_database_can_read(
    sample_database: Path,
) -> None:

    engine = build_readonly_engine(sample_database)

    try:
        with engine.connect() as connection:

            value = connection.exec_driver_sql(
                "SELECT value FROM records WHERE id=1"
            ).scalar_one()

            query_only = connection.exec_driver_sql(
                "PRAGMA query_only"
            ).scalar_one()

            assert value == "original"
            assert query_only == 1

    finally:
        engine.dispose()


@pytest.mark.parametrize(
    "statement",
    [
        "INSERT INTO records VALUES (2, 'new')",
        "UPDATE records SET value='modified' WHERE id=1",
        "DELETE FROM records WHERE id=1",
        "DROP TABLE records",
        "CREATE TABLE another_table (id INTEGER)",
    ],
)
def test_readonly_database_rejects_writes(
    sample_database: Path,
    statement: str,
) -> None:

    before = checksum(sample_database)

    engine = build_readonly_engine(sample_database)

    try:
        with engine.connect() as connection:

            with pytest.raises(OperationalError):
                connection.exec_driver_sql(statement)

            connection.rollback()

    finally:
        engine.dispose()

    assert checksum(sample_database) == before


def test_sqlite_uri_remains_readonly(
    sample_database: Path,
) -> None:
    """Read-only URI must still protect the DB without query_only."""

    before = checksum(sample_database)

    engine = build_readonly_engine(sample_database)

    try:
        with engine.connect() as connection:

            connection.exec_driver_sql(
                "PRAGMA query_only=OFF"
            )

            with pytest.raises(OperationalError):
                connection.exec_driver_sql(
                    "UPDATE records SET value='modified'"
                )

            connection.rollback()

    finally:
        engine.dispose()

    assert checksum(sample_database) == before


def test_missing_database_is_not_created(
    tmp_path: Path,
) -> None:

    missing = tmp_path / "missing.db"

    with pytest.raises(FileNotFoundError):
        build_readonly_engine(missing)

    assert not missing.exists()


def test_original_engine_remains_writable(
    sample_database: Path,
) -> None:

    engine = build_engine(
        f"sqlite:///{sample_database.as_posix()}"
    )

    try:
        with engine.begin() as connection:

            connection.exec_driver_sql(
                "INSERT INTO records VALUES (2, 'demo')"
            )

        with engine.connect() as connection:

            count = connection.exec_driver_sql(
                "SELECT COUNT(*) FROM records"
            ).scalar_one()

            assert count == 2

    finally:
        engine.dispose()


def test_catalog_loading_preserves_files() -> None:

    filenames = [
        "network.json",
        "analysis.json",
        "network_real.json",
        "analysis_real.json",
        "chat.json",
    ]

    before = {
        name: checksum(CONFIG_DIR / name)
        for name in filenames
    }

    Catalog(CONFIG_DIR)

    historical = Catalog(
        CONFIG_DIR,
        network_filename="network_real.json",
        analysis_filename="analysis_real.json",
    )

    historical.reload_analysis()

    after = {
        name: checksum(CONFIG_DIR / name)
        for name in filenames
    }

    assert before == after
