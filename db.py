"""The database: where it is, who connects to it, and how its tables get there.

    uv run python db.py local-setup   # a local database from nothing: .env, roles, schemas, tables
    uv run python db.py migrate       # apply new migrations (and the checkpointer's own tables)
    uv run python db.py status        # which migrations are applied

Three roles, three URLs:
  DATABASE_MASTER_URL  the database's master user. Used once, by `bootstrap`: the two roles below,
                       the two schemas, and what each role may do in them.
  DATABASE_OWNER_URL   travelagent_owner: owns the tables and runs migrations. Not set where the
                       service runs.
  DATABASE_URL         travelagent_app: what the service connects as. It owns nothing, cannot
                       bypass row-level security, and has only the grants in the migrations.

Two schemas: `langgraph` (thread state: LangGraph's checkpointer tables) and `records` (the store
of record, records.py).

On RDS the same three steps apply with the instance's master user; nothing here needs a
superuser. Passwords come from the environment (Secrets Manager there, .env here) and are never
written to a file by this module except by `local-env`, into .env.
"""

import argparse
import functools
import hashlib
import ipaddress
import os
import pathlib
import secrets
import sys
import urllib.parse

import psycopg
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

OWNER_ROLE = "travelagent_owner"
APP_ROLE = "travelagent_app"
SCHEMAS = ("langgraph", "records")
MIGRATIONS = pathlib.Path(__file__).parent / "db" / "migrations"
MIGRATION_LOCK = 0x7472_6176_656C  # "travel": one migration runner at a time, in this database


class DatabaseNotConfigured(Exception):
    """A database URL is missing or unsafe. Raised at start-up, never papered over."""


# ------------------------------------------------------------ where the database is
def _is_this_machine(host: str) -> bool:
    if host in ("localhost", ""):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def url_host(url: str) -> str:
    """The one host a database URL connects to, as the driver itself reads it. Refuses a URL
    that says where to connect anywhere but in its address: libpq lets a `host`, `hostaddr` or
    `service` in the query string override the address, so a URL that looks local can be remote."""
    parts = urllib.parse.urlsplit(url)
    if parts.scheme not in ("postgresql", "postgres") or not parts.path.strip("/"):
        raise DatabaseNotConfigured("must be a postgresql:// URL that names a database")
    asked = {name.lower() for name in urllib.parse.parse_qs(parts.query, keep_blank_values=True)}
    if asked & {"host", "hostaddr", "service", "port", "dbname", "user", "password", "passfile"}:
        raise DatabaseNotConfigured("must say where it connects in its address, not in its query string")
    try:
        connects_to = conninfo_to_dict(url)
    except psycopg.Error as e:
        raise DatabaseNotConfigured("is not a URL the driver can read") from e
    host = str(connects_to.get("host") or "")
    if not host or "," in host or host.startswith("/"):
        raise DatabaseNotConfigured("must name exactly one host")
    return host


def is_this_machine(url: str) -> bool:
    """True when a database URL connects to this machine and nowhere else."""
    return _is_this_machine(url_host(url))


def checked_url(name: str, env: dict[str, str] | None = None) -> str:
    """The URL in environment variable `name`, refused unless the connection it describes is
    protected in transit: a host that is not this machine must be reached with
    sslmode=verify-full (the server's certificate is checked, and that it is for that host).
    DATABASE_PLAINTEXT_HOSTS names hosts to exempt, for a container network on one machine.
    On RDS the URL also names the certificate bundle the image ships: &sslrootcert=/app/rds-ca.pem
    (Dockerfile; deploy/terraform builds the URLs).
    """
    env = os.environ if env is None else env
    url = env.get(name, "").strip()
    if not url:
        raise DatabaseNotConfigured(f"{name} is not set")
    try:
        host = url_host(url)
        sslmode = conninfo_to_dict(url).get("sslmode", "")
    except DatabaseNotConfigured as e:
        raise DatabaseNotConfigured(f"{name} {e}") from None
    exempt = {h.strip() for h in env.get("DATABASE_PLAINTEXT_HOSTS", "").split(",") if h.strip()}
    if not _is_this_machine(host) and host not in exempt and sslmode != "verify-full":
        raise DatabaseNotConfigured(f"{name} names another host, so it must say sslmode=verify-full")
    return url


def pool_size(env: dict[str, str] | None = None) -> int:
    """Connections per pool, per process. There are three pools (thread state, records, run
    locks), so a service process holds up to three times this. Budget: pools x processes, plus room for a migration
    and an operator, must stay under the instance's connection limit."""
    env = os.environ if env is None else env
    try:
        size = int(env.get("DATABASE_POOL_MAX", "5"))
    except ValueError as e:
        raise DatabaseNotConfigured("DATABASE_POOL_MAX must be a whole number") from e
    if not 1 <= size <= 50:
        raise DatabaseNotConfigured("DATABASE_POOL_MAX must be between 1 and 50")
    return size


def _pool(url: str, size: int, **connection: object) -> ConnectionPool:
    return ConnectionPool(
        url,
        min_size=1,
        max_size=size,
        kwargs=connection,
        open=True,
        timeout=10,  # how long a request waits for a connection before it fails
        max_lifetime=30 * 60,  # connections are replaced, so a failover does not leave dead ones for ever
        check=ConnectionPool.check_connection,  # and one that died is noticed when it is handed out
    )


@functools.cache
def records_pool() -> ConnectionPool:
    """Connections for the store of record. Not autocommit: the store opens a transaction for
    every operation and sets the tenant inside it."""
    # prepare_threshold=None: no server-side prepared statements, which a connection proxy cannot share.
    return _pool(checked_url("DATABASE_URL"), pool_size(), prepare_threshold=None)


@functools.cache
def checkpointer_pool() -> ConnectionPool:
    """Connections for LangGraph's checkpointer, set up as it requires: autocommit, rows as dicts.
    A pool of its own, because the store needs the opposite of autocommit."""
    return _pool(checked_url("DATABASE_URL"), pool_size(), autocommit=True, row_factory=dict_row, prepare_threshold=None)


@functools.cache
def lock_pool() -> ConnectionPool:
    """Connections that hold a trip for the length of a run (records.run_lock): autocommit, so
    holding one does not hold a transaction open. One per run in flight, so its size is also the
    number of runs a process can have going at once."""
    return _pool(checked_url("DATABASE_URL"), pool_size(), autocommit=True, prepare_threshold=None)


def checkpointer(allowed_types: list[tuple[str, str]]):
    """Thread state in Postgres (schema `langgraph`, by the role's search_path)."""
    from langgraph.checkpoint.postgres import PostgresSaver
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    return PostgresSaver(checkpointer_pool(), serde=JsonPlusSerializer(allowed_msgpack_modules=allowed_types))


def close_pools() -> None:
    for cached in (records_pool, checkpointer_pool, lock_pool):
        if cached.cache_info().currsize:
            cached().close()
        cached.cache_clear()


# ------------------------------------------------------------ bootstrap: once, as the master user
def bootstrap(master_url: str, owner_password: str, app_password: str, owner_role: str = OWNER_ROLE, app_role: str = APP_ROLE) -> None:
    """Roles, schemas and who may do what in them. Safe to run again. Needs a user that can
    create roles and create schemas in this database; it does not need a superuser (on RDS the
    master user is not one). The role names are parameters only so a test can run this as such a
    user beside the real roles; the migrations name the real ones.

    SHORTCUT: a role's password is part of the statement that sets it (it cannot be a bound
    parameter), so a server that logs DDL would log it. Real fix: on RDS, IAM database
    authentication for the service role, so there is no password to set.
    """
    if min(len(owner_password), len(app_password)) < 16:
        raise DatabaseNotConfigured("role passwords must be at least 16 characters")
    with psycopg.connect(master_url, autocommit=True) as conn:
        for role, password in ((owner_role, owner_password), (app_role, app_password)):
            exists = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (role,)).fetchone()
            # A new role has none of the attributes that matter here unless they are asked for.
            # They are not named in the statement: a user who is not a superuser may not mention
            # SUPERUSER or BYPASSRLS at all, even to say "no" (seen with a stand-in for RDS's
            # master user). They are checked below instead.
            statement = sql.SQL("ALTER ROLE {} LOGIN PASSWORD {}") if exists else sql.SQL("CREATE ROLE {} LOGIN PASSWORD {}")
            conn.execute(statement.format(sql.Identifier(role), sql.Literal(password)))
            elevated = conn.execute(
                "SELECT rolsuper OR rolbypassrls OR rolcreaterole OR rolcreatedb OR rolreplication FROM pg_roles WHERE rolname = %s", (role,)
            ).fetchone()[0]
            if elevated:
                raise DatabaseNotConfigured(f"role {role} exists with more than a plain login; it must not be a superuser, bypass row-level security, or create roles or databases")
        database = conn.execute("SELECT current_database()").fetchone()[0]
        # A master user that is not a superuser (RDS) must hold the owner role to create a schema for it.
        conn.execute(sql.SQL("GRANT {} TO CURRENT_USER").format(sql.Identifier(owner_role)))
        conn.execute(sql.SQL("REVOKE ALL ON DATABASE {} FROM PUBLIC").format(sql.Identifier(database)))
        for role in (owner_role, app_role):
            conn.execute(sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(sql.Identifier(database), sql.Identifier(role)))
        conn.execute("REVOKE CREATE ON SCHEMA public FROM PUBLIC")
        for schema in SCHEMAS:
            conn.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {} AUTHORIZATION {}").format(sql.Identifier(schema), sql.Identifier(owner_role)))
            conn.execute(sql.SQL("GRANT USAGE ON SCHEMA {} TO {}").format(sql.Identifier(schema), sql.Identifier(app_role)))
        # Thread state: the service reads and writes the checkpointer's tables, including ones a
        # later version of the checkpointer adds. Records: nothing by default; each grant is in a migration.
        conn.execute(
            sql.SQL("ALTER DEFAULT PRIVILEGES FOR ROLE {} IN SCHEMA langgraph GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO {}").format(
                sql.Identifier(owner_role), sql.Identifier(app_role)
            )
        )
        # The checkpointer names its tables without a schema, so both roles look in `langgraph` first.
        # Nothing the service does should wait long: a statement that hangs or a row someone else
        # holds would otherwise keep a request, and its connection, for as long as it liked.
        for setting, value in (("statement_timeout", "30s"), ("lock_timeout", "5s"), ("idle_in_transaction_session_timeout", "60s")):
            conn.execute(sql.SQL("ALTER ROLE {} IN DATABASE {} SET {} = {}").format(sql.Identifier(app_role), sql.Identifier(database), sql.Identifier(setting), sql.Literal(value)))
        for role in (owner_role, app_role):
            conn.execute(sql.SQL("ALTER ROLE {} IN DATABASE {} SET search_path = langgraph").format(sql.Identifier(role), sql.Identifier(database)))


# ------------------------------------------------------------ migrations: as the owner
def _checksum(text: str) -> str:
    """Of the file's content with line endings made the same, so a checkout on another system
    does not look like an edit."""
    return hashlib.sha256(text.replace("\r\n", "\n").encode()).hexdigest()


def _migration_files() -> list[tuple[int, str, str]]:
    found = []
    for path in sorted(MIGRATIONS.glob("*.sql")):
        number, _, name = path.stem.partition("_")
        found.append((int(number), name, path.read_text()))
    if [number for number, _, _ in found] != list(range(1, len(found) + 1)):
        raise DatabaseNotConfigured("migrations must be numbered 0001, 0002, ... with none missing")
    return found


def migrate(owner_url: str, allowed_types: list[tuple[str, str]] | None = None) -> list[str]:
    """Apply every migration not yet applied, in order, each in its own transaction with its
    ledger row. Returns the names applied. One runner at a time: a second waits for the first.
    A migration that was applied and has since been edited stops the run: an applied migration
    is never changed, a new one is added.
    """
    applied_now: list[str] = []
    with psycopg.connect(owner_url, autocommit=True) as conn:
        conn.execute("SELECT pg_advisory_lock(%s)", (MIGRATION_LOCK,))  # held until this connection closes
        conn.execute(
            "CREATE TABLE IF NOT EXISTS records.schema_migration ("
            " version integer PRIMARY KEY, name text NOT NULL, checksum text NOT NULL, applied_at timestamptz NOT NULL DEFAULT now())"
        )
        applied = {v: (n, c) for v, n, c in conn.execute("SELECT version, name, checksum FROM records.schema_migration")}
        for version, name, text in _migration_files():
            if version in applied:
                if applied[version][1] != _checksum(text):
                    raise DatabaseNotConfigured(f"migration {version:04d}_{applied[version][0]} was changed after it was applied")
                continue
            with conn.transaction():
                conn.execute(text)
                conn.execute("INSERT INTO records.schema_migration (version, name, checksum) VALUES (%s, %s, %s)", (version, name, _checksum(text)))
            applied_now.append(f"{version:04d}_{name}")
        # The checkpointer's own tables, in schema langgraph. Outside any transaction: it creates
        # indexes concurrently. It keeps its own ledger and does nothing when up to date.
        from langgraph.checkpoint.postgres import PostgresSaver

        with psycopg.connect(owner_url, autocommit=True, row_factory=dict_row, prepare_threshold=None) as for_saver:
            PostgresSaver(for_saver).setup()
    return applied_now


def service_problems(app_url: str) -> list[str]:
    """Why the service must not start against this database; empty when it may. Checked with the
    connection the service will use: that it is the restricted role and not something stronger,
    that the tables are there, and that they are the ones this code was written for."""
    problems: list[str] = []
    with psycopg.connect(app_url) as conn:
        name, superuser, bypass, create_role = conn.execute(
            "SELECT rolname, rolsuper, rolbypassrls, rolcreaterole FROM pg_roles WHERE rolname = current_user"
        ).fetchone()
        if superuser or bypass or create_role:
            problems.append(f"the service is connected as {name}, which can get round row-level security or create roles")
        owns = conn.execute(
            "SELECT count(*) FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace WHERE n.nspname IN ('records', 'langgraph') AND pg_get_userbyid(c.relowner) = current_user"
        ).fetchone()[0]
        member = conn.execute("SELECT count(*) FROM pg_auth_members WHERE member = (SELECT oid FROM pg_roles WHERE rolname = current_user)").fetchone()[0]
        if owns or member:
            problems.append(f"the service is connected as {name}, which owns tables or holds another role's privileges")
        found = {
            row[0]
            for row in conn.execute(
                "SELECT n.nspname || '.' || c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace WHERE n.nspname IN ('records', 'langgraph') AND c.relkind = 'r'"
            )
        }
        wanted = {"records.trip", "records.approval", "records.approval_transition", "records.audit_event", "records.verification_report", "langgraph.checkpoints", "langgraph.checkpoint_writes", "langgraph.checkpoint_blobs"}
        if wanted - found:
            problems.append("tables are missing (run `db.py migrate`): " + ", ".join(sorted(wanted - found)))
            return problems
        # The service cannot read the migration ledger (it is the owner's), so it asks the one
        # thing that tells it the schema is the expected one: can it do what it will need to.
        can = conn.execute(
            "SELECT has_table_privilege('records.approval', 'INSERT'), has_column_privilege('records.approval', 'status', 'UPDATE'),"
            " has_table_privilege('records.audit_event', 'INSERT'), has_table_privilege('records.audit_event', 'UPDATE'),"
            " has_table_privilege('langgraph.checkpoints', 'INSERT'), current_setting('search_path')"
        ).fetchone()
        if not (can[0] and can[1] and can[2] and can[4]):
            problems.append("the service's role lacks a grant it needs (run `db.py bootstrap` and `db.py migrate`)")
        if can[3]:
            problems.append("the service's role can change audit events, which must be append-only")
        # What the role must NOT be able to do, table by table, and that each table still has its
        # tenant policy enabled and forced.
        must_not = {
            "trip": ("UPDATE", "DELETE", "TRUNCATE"),
            "approval": ("DELETE", "TRUNCATE"),
            "approval_transition": ("INSERT", "UPDATE", "DELETE", "TRUNCATE"),
            "audit_event": ("UPDATE", "DELETE", "TRUNCATE"),
            "verification_report": ("UPDATE", "DELETE", "TRUNCATE"),
        }
        for table, privileges in must_not.items():
            for privilege in privileges:
                if conn.execute("SELECT has_table_privilege(%s, %s)", (f"records.{table}", privilege)).fetchone()[0]:
                    problems.append(f"the service's role may {privilege} records.{table}")
            enabled, forced = conn.execute(
                "SELECT relrowsecurity, relforcerowsecurity FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace WHERE n.nspname = 'records' AND c.relname = %s", (table,)
            ).fetchone()
            if not (enabled and forced):
                problems.append(f"records.{table} does not have row-level security enabled and forced")
        if conn.execute("SELECT has_column_privilege('records.approval', 'snapshot', 'UPDATE')").fetchone()[0]:
            problems.append("the service's role may change what was approved")
        triggers = {row[0] for row in conn.execute("SELECT tgname FROM pg_trigger WHERE tgrelid = 'records.approval'::regclass AND NOT tgisinternal AND tgenabled <> 'D'")}
        if not {"approval_guard", "approval_log"} <= triggers:
            problems.append("the approval table's triggers are missing or switched off")
        if "langgraph" not in can[5]:
            problems.append("the service's role does not look in schema langgraph for thread state (run `db.py bootstrap`)")
    return problems


def status(owner_url: str) -> list[tuple[int, str, str]]:
    with psycopg.connect(owner_url) as conn:
        return [(v, n, str(at)) for v, n, at in conn.execute("SELECT version, name, applied_at FROM records.schema_migration ORDER BY version")]


# ------------------------------------------------------------ a local database from nothing
LOCAL_HOST = "127.0.0.1:5433"
LOCAL_DATABASE = "travelagent"


def local_env(path: pathlib.Path = pathlib.Path(".env")) -> list[str]:
    """Add what a local database needs to .env, generating passwords, and say which names were
    added. A name already there is left alone. Nothing is printed but names."""
    from dotenv import dotenv_values

    values = {name: value or "" for name, value in dotenv_values(path).items()} if path.exists() else {}
    present = set(values)
    wanted: dict[str, str] = {}
    for name in ("POSTGRES_ADMIN_PASSWORD", "DATABASE_OWNER_PASSWORD", "DATABASE_APP_PASSWORD"):
        if name not in present:
            wanted[name] = secrets.token_urlsafe(24)
    known = values | wanted

    def url(user: str, password_name: str) -> str:
        return f"postgresql://{user}:{urllib.parse.quote(known[password_name].strip(), safe='')}@{LOCAL_HOST}/{LOCAL_DATABASE}"

    for name, user, password_name in (
        ("DATABASE_MASTER_URL", "postgres", "POSTGRES_ADMIN_PASSWORD"),
        ("DATABASE_OWNER_URL", OWNER_ROLE, "DATABASE_OWNER_PASSWORD"),
        ("DATABASE_URL", APP_ROLE, "DATABASE_APP_PASSWORD"),
    ):
        if name not in present:
            wanted[name] = url(user, password_name)
    if wanted:
        existing = path.read_text() if path.exists() else ""
        if not path.exists():
            path.touch(mode=0o600)  # passwords: for this user only
        with path.open("a") as out:
            # On a line of its own, whether or not the file ended with one.
            out.write(("" if not existing or existing.endswith("\n") else "\n") + "".join(f"{name}={value}\n" for name, value in wanted.items()))
    return sorted(wanted)


def main(argv: list[str] | None = None) -> int:
    from dotenv import load_dotenv

    parser = argparse.ArgumentParser(description="Set up and migrate the project's Postgres database.")
    parser.add_argument("command", choices=["local-env", "bootstrap", "migrate", "status", "local-setup"])
    args = parser.parse_args(argv)
    try:
        if args.command in ("local-env", "local-setup"):
            added = local_env()
            print("added to .env:", ", ".join(added) if added else "nothing (already there)")
        load_dotenv(".env")
        if args.command in ("bootstrap", "local-setup"):
            for name in ("DATABASE_OWNER_PASSWORD", "DATABASE_APP_PASSWORD"):
                if not os.environ.get(name):
                    raise DatabaseNotConfigured(f"{name} is not set")
            bootstrap(checked_url("DATABASE_MASTER_URL"), os.environ["DATABASE_OWNER_PASSWORD"], os.environ["DATABASE_APP_PASSWORD"])
            print("bootstrap: roles, schemas and grants are in place")
        if args.command in ("migrate", "local-setup"):
            applied = migrate(checked_url("DATABASE_OWNER_URL"))
            print("migrate:", ", ".join(applied) if applied else "nothing to apply")
        if args.command == "status":
            for version, name, at in status(checked_url("DATABASE_OWNER_URL")):
                print(f"{version:04d}_{name}  applied {at}")
    except DatabaseNotConfigured as e:
        print(f"db: {e}", file=sys.stderr)
        return 2
    except psycopg.OperationalError as e:
        # The class only: a connection error's text can carry the URL it was given.
        print(f"db: could not reach the database ({type(e).__name__})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
