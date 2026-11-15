"""For tests marked `db`: the local Postgres, as the three roles the project uses.

The URLs are read from .env here and only here; tests/conftest.py clears them from the
environment so that nothing else reaches the database by accident. Every `db` test starts from
empty tables: they are emptied as the master user, and only on a database on this machine.
"""

import pathlib
import urllib.parse

import psycopg
import pytest
from dotenv import dotenv_values
from psycopg_pool import ConnectionPool

import db
from records import PostgresTripRecords

REPO = pathlib.Path(__file__).resolve().parent.parent
TABLES = ("trip", "approval", "approval_transition", "audit_event", "verification_report")


def urls() -> dict[str, str]:
    values = dotenv_values(REPO / ".env")
    found = {name: values.get(name) or "" for name in ("DATABASE_URL", "DATABASE_OWNER_URL", "DATABASE_MASTER_URL")}
    missing = [name for name, url in found.items() if not url]
    if missing:
        pytest.fail(f"{', '.join(missing)} not in .env: run `uv run python db.py local-setup`")
    for name, url in found.items():
        # The same reading of the URL as the driver's (db.url_host): a `host=` in the query
        # string would send a URL that looks local somewhere else.
        try:
            local = db.is_this_machine(url)
        except db.DatabaseNotConfigured:
            local = False
        if not local or urllib.parse.urlsplit(url).path != "/travelagent":
            pytest.fail(f"{name} is not the travelagent database on this machine; the db tests empty tables and will not run against it")
    return found


def empty_everything() -> None:
    with psycopg.connect(urls()["DATABASE_MASTER_URL"], autocommit=True) as conn:
        conn.execute("TRUNCATE " + ", ".join(f"records.{t}" for t in TABLES))
        conn.execute("TRUNCATE langgraph.checkpoints, langgraph.checkpoint_blobs, langgraph.checkpoint_writes")


@pytest.fixture
def database():
    """The three URLs, with every table emptied first."""
    try:
        empty_everything()
    except psycopg.OperationalError as e:
        pytest.fail(f"the local Postgres is not reachable ({type(e).__name__}): docker compose up -d")
    return urls()


@pytest.fixture
def app_pool(database):
    """Connections as travelagent_app, as the store wants them (not autocommit)."""
    with ConnectionPool(database["DATABASE_URL"], min_size=1, max_size=4, open=True, kwargs={"prepare_threshold": None}) as pool:
        yield pool


@pytest.fixture
def lock_pool(database):
    """Autocommit connections as travelagent_app, for holding a trip during a run."""
    with ConnectionPool(database["DATABASE_URL"], min_size=1, max_size=6, open=True, kwargs={"autocommit": True, "prepare_threshold": None}) as pool:
        yield pool


class ClockedPostgresTripRecords(PostgresTripRecords):
    """The Postgres store with a clock a test can move. In service the store has no such thing:
    the database's own clock decides whether an answer is in time."""

    def __init__(self, pool, lock_pool, now):
        super().__init__(pool, lock_pool)
        self._test_now = now

    def _clock(self, conn):
        return self._test_now()
