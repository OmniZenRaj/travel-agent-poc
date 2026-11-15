"""db.py's own rules about where the database is. No database needed."""

import pytest

import db


@pytest.mark.parametrize(
    "url",
    [
        "postgresql://u:p@127.0.0.1:5433/travelagent",
        "postgresql://u:p@localhost/travelagent",
        "postgresql://u:p@[::1]:5432/travelagent",
        "postgresql://u:p@travelagent-db.abc123.us-west-2.rds.amazonaws.com:5432/travelagent?sslmode=verify-full",
        "postgresql://u:p@db.internal/travelagent?sslmode=verify-full&sslrootcert=/etc/ssl/rds.pem",
    ],
)
def test_a_url_on_this_machine_or_fully_verified_is_accepted(url):
    assert db.checked_url("DATABASE_URL", {"DATABASE_URL": url}) == url


@pytest.mark.parametrize(
    ("url", "why"),
    [
        ("", "is not set"),
        ("   ", "is not set"),
        ("mysql://u:p@localhost/x", "postgresql://"),
        ("postgresql://u:p@localhost", "names a database"),
        ("postgresql://u:p@travelagent-db.abc123.us-west-2.rds.amazonaws.com/travelagent", "verify-full"),
        ("postgresql://u:p@travelagent-db.abc123.us-west-2.rds.amazonaws.com/travelagent?sslmode=require", "verify-full"),
        ("postgresql://u:p@10.0.3.7/travelagent?sslmode=prefer", "verify-full"),
        ("postgresql://u:p@db.internal/travelagent", "verify-full"),  # a private name or a proxy is still another host
        ("postgresql://u:p@postgres/travelagent", "verify-full"),
    ],
)
def test_a_url_that_is_missing_or_unprotected_is_refused(url, why):
    with pytest.raises(db.DatabaseNotConfigured, match=why):
        db.checked_url("DATABASE_URL", {"DATABASE_URL": url})


@pytest.mark.parametrize(
    "url",
    [
        "postgresql://u:p@localhost/travelagent?host=prod.example.com",  # the query string wins, in the driver
        "postgresql:///travelagent?host=prod.example.com",
        "postgresql://u:p@127.0.0.1/travelagent?hostaddr=10.1.2.3",
        "postgresql://u:p@localhost/travelagent?host=/tmp",
        "postgresql://u:p@localhost/travelagent?service=prod",
        "postgresql://u:p@localhost/travelagent?HOST=prod.example.com",
        "postgresql://u:p@localhost,prod.example.com/travelagent",
        "postgresql://u:p@localhost/travelagent?port=6543",
        "postgresql://u:p@localhost/travelagent?dbname=other",
        "postgresql:///travelagent",
    ],
)
def test_a_url_that_says_where_it_connects_anywhere_but_its_address_is_refused(url):
    with pytest.raises(db.DatabaseNotConfigured):
        db.checked_url("DATABASE_URL", {"DATABASE_URL": url})
    with pytest.raises(db.DatabaseNotConfigured):
        db.is_this_machine(url)  # what guards the tests that empty tables


def test_what_counts_as_this_machine():
    assert db.is_this_machine("postgresql://u:p@127.0.0.1:5433/travelagent") and db.is_this_machine("postgresql://u:p@LOCALHOST/travelagent".replace("LOCALHOST", "localhost"))
    assert not db.is_this_machine("postgresql://u:p@db.internal/travelagent?sslmode=verify-full")
    assert not db.is_this_machine("postgresql://u:p@10.0.0.5/travelagent")


def test_local_env_adds_what_is_missing_on_lines_of_its_own_and_leaves_the_rest(tmp_path):
    env = tmp_path / ".env"
    env.write_text('LAST=no newline at the end')
    added = db.local_env(env)
    assert added == ["DATABASE_APP_PASSWORD", "DATABASE_MASTER_URL", "DATABASE_OWNER_PASSWORD", "DATABASE_OWNER_URL", "DATABASE_URL", "POSTGRES_ADMIN_PASSWORD"]
    from dotenv import dotenv_values

    values = dotenv_values(env)
    assert values["LAST"] == "no newline at the end" and len(values) == 7
    assert values["DATABASE_APP_PASSWORD"] in values["DATABASE_URL"] and values["DATABASE_URL"].startswith("postgresql://travelagent_app:")
    assert db.local_env(env) == [] and dotenv_values(env) == values  # nothing is generated twice

    quoted = tmp_path / "quoted.env"
    quoted.write_text('POSTGRES_ADMIN_PASSWORD="a pw=with signs"\n')
    db.local_env(quoted)
    assert "a%20pw%3Dwith%20signs@" in dotenv_values(quoted)["DATABASE_MASTER_URL"]  # the value, not its quotes

    fresh = tmp_path / "fresh.env"
    db.local_env(fresh)
    assert oct(fresh.stat().st_mode & 0o777) == "0o600"


def test_a_refusal_never_repeats_the_url():
    with pytest.raises(db.DatabaseNotConfigured) as refused:
        db.checked_url("DATABASE_URL", {"DATABASE_URL": "postgresql://user:s3cret-pw@db.internal/travelagent"})
    assert "s3cret" not in str(refused.value) and "db.internal" not in str(refused.value)


def test_a_host_on_a_local_container_network_can_be_exempted_by_name():
    env = {"DATABASE_URL": "postgresql://u:p@postgres/travelagent", "DATABASE_PLAINTEXT_HOSTS": "postgres, other"}
    assert db.checked_url("DATABASE_URL", env) == env["DATABASE_URL"]
    with pytest.raises(db.DatabaseNotConfigured):
        db.checked_url("DATABASE_URL", env | {"DATABASE_URL": "postgresql://u:p@elsewhere/travelagent"})


@pytest.mark.parametrize(("value", "size"), [(None, 5), ("1", 1), ("20", 20)])
def test_the_pool_size_is_configurable(value, size):
    assert db.pool_size({} if value is None else {"DATABASE_POOL_MAX": value}) == size


@pytest.mark.parametrize("value", ["0", "51", "many", "-1"])
def test_a_pool_size_that_makes_no_sense_is_refused(value):
    with pytest.raises(db.DatabaseNotConfigured):
        db.pool_size({"DATABASE_POOL_MAX": value})


def test_migrations_are_numbered_with_none_missing():
    numbers = [number for number, _, _ in db._migration_files()]
    assert numbers == list(range(1, len(numbers) + 1)) and numbers


def test_the_default_test_run_has_no_database(monkeypatch):
    """tests/conftest.py clears the URLs before anything loads .env, so nothing here can reach the
    real database by accident."""
    import os

    assert os.environ.get("DATABASE_URL") == "" and os.environ.get("DATABASE_OWNER_URL") == ""
    with pytest.raises(db.DatabaseNotConfigured):
        db.records_pool()
    assert db.records_pool.cache_info().currsize == 0 and db.checkpointer_pool.cache_info().currsize == 0
