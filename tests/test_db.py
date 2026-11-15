"""What the database itself enforces, tried with plain SQL as the role the service connects as.
`uv run pytest -m db tests/test_db.py`.

records.py sends well-behaved statements; these tests send the other kind. If a rule only held
because our own SQL was polite, it fails here."""

import datetime as dt
import threading

import psycopg
import pytest
from psycopg import errors
from psycopg.types.json import Jsonb

import db
from domain_models import APPROVAL_TRANSITIONS
from records import PostgresTripRecords
from seed import EXAMPLE, GLOBEX
from tests.conftest import NOW
from tests.db_fixtures import ClockedPostgresTripRecords, app_pool, database, lock_pool  # noqa: F401  (fixtures)
from tests.test_records import a_decision, a_report, an_approval, events, open_in, the_answer

pytestmark = pytest.mark.db
STATUSES = sorted(APPROVAL_TRANSITIONS)
RECORD_TABLES = ("trip", "approval", "approval_transition", "audit_event", "verification_report")


@pytest.fixture
def store(app_pool, lock_pool):
    return ClockedPostgresTripRecords(app_pool, lock_pool, lambda: NOW + dt.timedelta(minutes=1))


@pytest.fixture
def app(database):
    """A plain connection as travelagent_app."""
    with psycopg.connect(database["DATABASE_URL"]) as conn:
        yield conn


def as_tenant(conn: psycopg.Connection, tenant: str | None, statement: str, params: tuple = ()):
    """One statement in its own transaction, with the tenant set (or not set at all)."""
    with conn.transaction():
        if tenant is not None:
            conn.execute("SELECT set_config('app.tenant_id', %s, true), set_config('app.actor_id', 'W-test', true)", (tenant,))
        cursor = conn.execute(statement, params)
        return cursor.fetchall() if cursor.description else cursor.rowcount


def seeded(store):
    record = open_in(store, an_approval())
    store.append_events(EXAMPLE, "trip_1", 0, events(2))
    store.put_report(a_report())
    return record


# ------------------------------------------------------------ who the service is
def test_the_service_connects_as_a_role_with_no_way_round_the_rules(app):
    name, superuser, bypass, create_role, create_db = app.execute(
        "SELECT rolname, rolsuper, rolbypassrls, rolcreaterole, rolcreatedb FROM pg_roles WHERE rolname = current_user"
    ).fetchone()
    assert (name, superuser, bypass, create_role, create_db) == (db.APP_ROLE, False, False, False, False)
    owned = app.execute("SELECT count(*) FROM pg_class c JOIN pg_roles r ON r.oid = c.relowner WHERE r.rolname = current_user").fetchone()[0]
    assert owned == 0
    member_of = app.execute("SELECT count(*) FROM pg_auth_members m JOIN pg_roles r ON r.oid = m.member WHERE r.rolname = current_user").fetchone()[0]
    assert member_of == 0  # no privileges borrowed from another role


def test_every_records_table_has_row_level_security_enabled_and_forced(database):
    with psycopg.connect(database["DATABASE_OWNER_URL"]) as owner:
        rows = dict(
            (name, (enabled, forced))
            for name, enabled, forced in owner.execute(
                "SELECT relname, relrowsecurity, relforcerowsecurity FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace"
                " WHERE n.nspname = 'records' AND c.relkind = 'r' AND relname <> 'schema_migration'"
            )
        )
    assert rows == {table: (True, True) for table in RECORD_TABLES}


# ------------------------------------------------------------ tenancy
@pytest.mark.parametrize("table", RECORD_TABLES)
def test_a_bare_select_sees_only_the_tenant_that_is_set(store, app, table):
    seeded(store)
    assert len(as_tenant(app, EXAMPLE, f"SELECT * FROM records.{table}")) >= 1
    assert as_tenant(app, GLOBEX, f"SELECT * FROM records.{table}") == []
    assert as_tenant(app, None, f"SELECT * FROM records.{table}") == []  # no tenant set: nothing, not everything
    assert as_tenant(app, "", f"SELECT * FROM records.{table}") == []


def test_a_row_cannot_be_written_for_another_tenant_or_for_none(store, app):
    seeded(store)
    insert = "INSERT INTO records.trip (tenant_id, trip_id, owner_id, participants, created_at, schema_version) VALUES (%s, %s, 'W-1', ARRAY['W-1'], now(), 1)"
    with pytest.raises(errors.InsufficientPrivilege):  # the row-level security policy
        as_tenant(app, GLOBEX, insert, (EXAMPLE, "trip_x"))
    with pytest.raises(errors.InsufficientPrivilege):
        as_tenant(app, None, insert, (EXAMPLE, "trip_y"))
    with pytest.raises(errors.CheckViolation):  # an empty tenant would match an empty setting
        as_tenant(app, "", insert, ("", "trip_z"))
    # Another tenant's update and delete touch nothing, and say so.
    assert as_tenant(app, GLOBEX, "UPDATE records.approval SET status = 'cancelled'") == 0


def test_the_tenant_does_not_carry_to_the_next_transaction_on_a_pooled_connection(store, app_pool):
    seeded(store)
    with app_pool.connection() as conn:
        assert len(as_tenant(conn, EXAMPLE, "SELECT 1 FROM records.trip")) == 1
        assert as_tenant(conn, None, "SELECT 1 FROM records.trip") == []
        assert conn.execute("SELECT coalesce(current_setting('app.tenant_id', true), '')").fetchone()[0] == ""
        conn.rollback()
    with app_pool.connection() as conn:  # after a transaction that failed, too
        with pytest.raises(errors.UndefinedTable):
            as_tenant(conn, EXAMPLE, "SELECT 1 FROM records.no_such_table")
        assert as_tenant(conn, None, "SELECT 1 FROM records.trip") == []


# ------------------------------------------------------------ approvals
@pytest.mark.parametrize(("start", "to"), [(a, b) for a in STATUSES for b in STATUSES])
def test_the_databases_own_table_of_moves_is_the_models(database, start, to):
    with psycopg.connect(database["DATABASE_OWNER_URL"]) as owner:
        allowed = owner.execute("SELECT records.approval_move_allowed(%s, %s)", (start, to)).fetchone()[0]
    assert allowed is (to in APPROVAL_TRANSITIONS[start])


def test_plain_sql_cannot_move_an_approval_a_way_it_may_not_go(store, app):
    record = seeded(store)
    store.move_approval(EXAMPLE, record.snapshot_id, "approved", actor_id="W-1000", decision=a_decision(record))
    for back in ("pending", "rejected", "approved"):
        with pytest.raises(errors.CheckViolation, match="cannot go from approved"):
            as_tenant(app, EXAMPLE, "UPDATE records.approval SET status = %s", (back,))
    assert store.approval(EXAMPLE, record.snapshot_id).request.status == "approved"


def test_plain_sql_cannot_decide_without_a_decision_or_rewrite_one(store, app):
    record = seeded(store)
    with pytest.raises(errors.CheckViolation):
        as_tenant(app, EXAMPLE, "UPDATE records.approval SET status = 'approved'")  # no decision
    with pytest.raises(errors.CheckViolation):  # approved by a decision that says no
        as_tenant(app, EXAMPLE, "UPDATE records.approval SET status = 'approved', decision = %s", (Jsonb(a_decision(record, approved=False).model_dump(mode="json")),))
    with pytest.raises(errors.CheckViolation, match="written once"):  # a decision slipped in without deciding
        as_tenant(app, EXAMPLE, "UPDATE records.approval SET status = 'cancelled', decision = %s", (Jsonb(a_decision(record).model_dump(mode="json")),))

    first = a_decision(record, comment="fine")
    store.move_approval(EXAMPLE, record.snapshot_id, "approved", actor_id="W-1000", decision=first)
    with pytest.raises(errors.CheckViolation, match="written once"):
        as_tenant(app, EXAMPLE, "UPDATE records.approval SET status = 'cancelled', decision = %s", (Jsonb(a_decision(record, comment="changed").model_dump(mode="json")),))
    with pytest.raises(errors.CheckViolation, match="written once"):
        as_tenant(app, EXAMPLE, "UPDATE records.approval SET status = 'cancelled', decision = NULL")
    assert store.approval(EXAMPLE, record.snapshot_id).decision == first


@pytest.mark.parametrize(
    "change",
    [
        "snapshot = '{}'::jsonb",
        "request = jsonb_set(request, '{approver_ids}', '[\"W-1001\"]')",
        "offer = '{}'::jsonb",
        "offer_fingerprint = 'another'",
        "approver_ids = ARRAY['W-2001']",
        "respond_by = now() + interval '1 year'",
        "window_closes_at = now() + interval '1 year'",
        "traveler_id = 'W-2001'",
        "trip_id = 'trip_other'",
    ],
)
def test_what_was_asked_and_what_was_approved_cannot_be_changed(store, app, change):
    record = seeded(store)
    with pytest.raises(errors.InsufficientPrivilege):  # the service may update two columns, and these are not them
        as_tenant(app, EXAMPLE, f"UPDATE records.approval SET {change}")
    assert store.approval(EXAMPLE, record.snapshot_id) == record


def test_the_owner_role_cannot_change_them_either_short_of_dropping_the_trigger(store, database):
    """The trigger refuses, whoever asks. (An owner can drop a trigger: append-only holds against
    the service's role, and the owner is trusted.)"""
    record = seeded(store)
    with psycopg.connect(database["DATABASE_OWNER_URL"]) as owner:
        with pytest.raises(errors.CheckViolation, match="only the status and the decision"):
            as_tenant(owner, EXAMPLE, "UPDATE records.approval SET status = 'cancelled', approver_ids = ARRAY['W-2001']")
    assert store.approval(EXAMPLE, record.snapshot_id) == record


def test_an_approval_cannot_be_inserted_already_decided(store, app):
    record = seeded(store)
    columns = "tenant_id, snapshot_id, trip_id, request_id, status, offer_fingerprint, traveler_id, approver_ids, respond_by, window_closes_at, snapshot, request, offer, decision, schema_version"
    copy = f"INSERT INTO records.approval ({columns}) SELECT tenant_id, 'snap_forged', trip_id, 'apr_forged', %s, offer_fingerprint, traveler_id, approver_ids, respond_by, window_closes_at, snapshot, request, offer, %s, schema_version FROM records.approval"
    decision = Jsonb(a_decision(record).model_dump(mode="json"))
    with pytest.raises(errors.CheckViolation, match="opened pending"):
        as_tenant(app, EXAMPLE, copy, ("approved", decision))
    with pytest.raises(errors.CheckViolation, match="opened pending"):
        as_tenant(app, EXAMPLE, copy, ("pending", decision))
    # Nor overwritten through an insert that turns into an update.
    with pytest.raises(errors.CheckViolation):
        as_tenant(app, EXAMPLE, f"INSERT INTO records.approval ({columns}) SELECT {columns} FROM records.approval ON CONFLICT (tenant_id, snapshot_id) DO UPDATE SET status = 'approved'")


def test_every_status_change_leaves_a_row_by_the_databases_clock(store, app):
    record = seeded(store)
    decision = a_decision(record)
    store.move_approval(EXAMPLE, record.snapshot_id, "approved", actor_id="W-1000", decision=decision)
    store.move_approval(EXAMPLE, record.snapshot_id, "cancelled", actor_id="W-1001")
    store.move_approval(EXAMPLE, record.snapshot_id, "cancelled", actor_id="W-1001")  # not applied: no row

    rows = as_tenant(app, EXAMPLE, "SELECT ordinal, from_status, to_status, actor_id, at, decision FROM records.approval_transition ORDER BY ordinal")
    assert [(o, f, t, who) for o, f, t, who, _, _ in rows] == [(1, None, "pending", "W-1001"), (2, "pending", "approved", "W-1000"), (3, "approved", "cancelled", "W-1001")]
    assert rows[1][5]["approver_id"] == "W-1000" and rows[0][5] is None and rows[2][5] is None  # the answer, on the move that recorded it
    now = app.execute("SELECT now()").fetchone()[0]
    assert all(abs(now - at) < dt.timedelta(minutes=1) for _, _, _, _, at, _ in rows)  # not the decision's own, caller-supplied time


def test_a_status_change_must_say_who(store, app):
    seeded(store)
    with app.transaction(), pytest.raises(errors.CheckViolation, match="app.actor_id"):
        app.execute("SELECT set_config('app.tenant_id', %s, true)", (EXAMPLE,))
        app.execute("UPDATE records.approval SET status = 'cancelled'")


def test_two_connections_deciding_at_once_one_wins_and_both_see_the_same(store, database):
    """The race the store's conditional update is for: the second waits, looks again, changes nothing."""
    record = seeded(store)
    results, ready = {}, threading.Barrier(2)

    def decide(name: str, approved: bool):
        with psycopg.connect(database["DATABASE_URL"]) as conn, conn.transaction():
            conn.execute("SELECT set_config('app.tenant_id', %s, true), set_config('app.actor_id', 'W-1000', true)", (EXAMPLE,))
            ready.wait(timeout=10)
            moved = conn.execute(
                "UPDATE records.approval SET status = %s, decision = %s WHERE snapshot_id = %s AND status = 'pending' RETURNING 1",
                ("approved" if approved else "rejected", Jsonb(a_decision(record, approved=approved).model_dump(mode="json")), record.snapshot_id),
            ).fetchone()
            results[name] = moved is not None

    threads = [threading.Thread(target=decide, args=("yes", True)), threading.Thread(target=decide, args=("no", False))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=20)
    assert sorted(results.values()) == [False, True]
    final = store.approval(EXAMPLE, record.snapshot_id)
    assert final.request.status == ("approved" if results["yes"] else "rejected")
    assert final.decision.approved is results["yes"]


@pytest.mark.parametrize(
    ("decision", "constraint"),
    [
        ("'{}'::jsonb", "decision_is_about_this_approval"),
        ("'null'::jsonb", "decision_is_about_this_approval"),
        ("'[]'::jsonb", "decision_is_about_this_approval"),
        ("jsonb_build_object('approved', 'yes')", "decision_is_about_this_approval"),  # a word, not a yes or no
        ("{good} || jsonb_build_object('approver_id', 'W-9999')", "decision_is_about_this_approval"),  # not one of its approvers
        ("{good} || jsonb_build_object('approver_id', 'W-1001')", "decision_is_about_this_approval"),  # the traveler
        ("{good} || jsonb_build_object('snapshot_id', 'snap_other')", "decision_is_about_this_approval"),
        ("{good} || jsonb_build_object('offer_fingerprint', 'another')", "decision_is_about_this_approval"),
        ("{good} || jsonb_build_object('tenant_id', 'globex_sbx')", "decision_is_about_this_approval"),
        ("{good} - 'approver_id'", "decision_is_about_this_approval"),
        ("{good} || jsonb_build_object('approved', false)", "approved_was_approved"),  # approved, by a decision that says no
    ],
)
def test_a_decision_written_with_plain_sql_must_be_a_yes_or_no_about_this_approval_by_an_approver(store, app, decision, constraint):
    record = seeded(store)
    good = Jsonb(a_decision(record).model_dump(mode="json"))
    with pytest.raises(errors.CheckViolation) as refused:
        as_tenant(app, EXAMPLE, "UPDATE records.approval SET status = 'approved', decision = " + decision.replace("{good}", "%s"), (good,) if "{good}" in decision else ())
    # A row that breaks two rules is refused by whichever the database checks first.
    assert refused.value.diag.constraint_name in {constraint, "approved_was_approved", "decision_is_about_this_approval"}
    assert store.approval(EXAMPLE, record.snapshot_id) == record


@pytest.mark.parametrize("decision", ["'{}'::jsonb", "'null'::jsonb", "jsonb_build_object('approved', 'yes')"])
def test_the_decisions_own_rule_refuses_these_by_itself(store, database, decision):
    """With the status rules out of the way (a cancel carries no status rule about the decision),
    the rule that a decision is a yes or no about this approval still refuses each."""
    record = seeded(store)
    with psycopg.connect(database["DATABASE_OWNER_URL"], autocommit=True) as owner:
        owner.execute("ALTER TABLE records.approval DISABLE TRIGGER approval_guard")
        try:
            with pytest.raises(errors.CheckViolation) as refused:
                as_tenant(owner, EXAMPLE, f"UPDATE records.approval SET status = 'cancelled', decision = {decision}")
            assert refused.value.diag.constraint_name == "decision_is_about_this_approval"
        finally:
            owner.execute("ALTER TABLE records.approval ENABLE TRIGGER approval_guard")
    assert store.approval(EXAMPLE, record.snapshot_id) == record


def test_a_rejection_written_with_plain_sql_must_be_a_no(store, app):
    record = seeded(store)
    with pytest.raises(errors.CheckViolation) as refused:
        as_tenant(app, EXAMPLE, "UPDATE records.approval SET status = 'rejected', decision = %s", (Jsonb(a_decision(record, approved=True).model_dump(mode="json")),))
    assert refused.value.diag.constraint_name == "rejected_was_rejected"


def test_an_approver_cannot_be_the_traveler_even_with_plain_sql(store, app):
    seeded(store)
    columns = "tenant_id, trip_id, status, offer_fingerprint, respond_by, window_closes_at, snapshot, request, offer, schema_version"
    with pytest.raises(errors.CheckViolation) as refused:
        as_tenant(app, EXAMPLE, f"INSERT INTO records.approval ({columns}, snapshot_id, request_id, traveler_id, approver_ids) SELECT {columns}, 'snap_x', 'apr_x', 'W-1001', ARRAY['W-1001'] FROM records.approval")
    assert refused.value.diag.constraint_name == "traveler_is_not_an_approver"


@pytest.mark.parametrize(
    "insert",
    [
        "INSERT INTO records.audit_event (tenant_id, trip_id, position, event_id, event_type, occurred_at, payload, schema_version) VALUES ('examplecorp_sbx', 'trip_nowhere', 0, 'e', 't', now(), '{}', 1)",
        "INSERT INTO records.verification_report (tenant_id, report_id, trip_id, verified_at, clean, payload, schema_version) VALUES ('examplecorp_sbx', 'r', 'trip_nowhere', now(), true, '{}', 1)",
        "INSERT INTO records.approval (tenant_id, snapshot_id, trip_id, request_id, status, offer_fingerprint, traveler_id, approver_ids, respond_by, window_closes_at, snapshot, request, offer, schema_version)"
        " SELECT tenant_id, 'snap_y', 'trip_nowhere', 'apr_y', 'pending', offer_fingerprint, traveler_id, approver_ids, respond_by, window_closes_at, snapshot, request, offer, schema_version FROM records.approval",
    ],
)
def test_nothing_is_recorded_for_a_trip_that_is_not_on_record(store, app, insert):
    seeded(store)
    with pytest.raises(errors.ForeignKeyViolation):
        as_tenant(app, EXAMPLE, insert)


def test_an_answer_does_not_wait_for_ever_on_an_approval_someone_else_is_holding(store, database):
    """A transaction elsewhere holds the approval's row and does not let go. The answer gives up
    after the role's lock timeout and says the store could not be reached; it does not hang."""
    import time

    from records import RecordsUnavailable

    record = seeded(store)
    with psycopg.connect(database["DATABASE_URL"]) as holder, holder.transaction():
        holder.execute("SELECT set_config('app.tenant_id', %s, true)", (EXAMPLE,))
        holder.execute("SELECT 1 FROM records.approval FOR UPDATE")
        started = time.monotonic()
        with pytest.raises(RecordsUnavailable):
            store.answer_approval(EXAMPLE, record.snapshot_id, the_answer(record), approver_id="W-1000", approver_tenant=EXAMPLE)
        assert 3 < time.monotonic() - started < 15
    assert store.answer_approval(EXAMPLE, record.snapshot_id, the_answer(record), approver_id="W-1000", approver_tenant=EXAMPLE).outcome == "decided"


def test_the_service_may_start_as_its_own_role_and_as_no_other(database):
    assert db.service_problems(database["DATABASE_URL"]) == []
    for stronger in ("DATABASE_OWNER_URL", "DATABASE_MASTER_URL"):
        assert db.service_problems(database[stronger]), stronger


def test_the_service_will_not_start_when_a_rule_has_been_loosened(database):
    with psycopg.connect(database["DATABASE_OWNER_URL"], autocommit=True) as owner:
        try:
            owner.execute("GRANT DELETE ON records.audit_event TO travelagent_app")
            owner.execute("ALTER TABLE records.approval DISABLE TRIGGER approval_guard")
            owner.execute("ALTER TABLE records.trip NO FORCE ROW LEVEL SECURITY")
            problems = " | ".join(db.service_problems(database["DATABASE_URL"]))
            assert "DELETE records.audit_event" in problems and "triggers are missing or switched off" in problems and "records.trip does not have row-level security" in problems
        finally:
            owner.execute("REVOKE DELETE ON records.audit_event FROM travelagent_app")
            owner.execute("ALTER TABLE records.approval ENABLE TRIGGER approval_guard")
            owner.execute("ALTER TABLE records.trip FORCE ROW LEVEL SECURITY")
    assert db.service_problems(database["DATABASE_URL"]) == []


# ------------------------------------------------------------ append-only
@pytest.mark.parametrize("table", ["audit_event", "verification_report", "approval_transition"])
def test_the_trail_can_be_added_to_and_never_changed_or_removed(store, app, table):
    seeded(store)
    for statement in (f"UPDATE records.{table} SET tenant_id = tenant_id", f"DELETE FROM records.{table}", f"TRUNCATE records.{table}"):
        with pytest.raises(errors.InsufficientPrivilege):
            as_tenant(app, EXAMPLE, statement)
    assert len(as_tenant(app, EXAMPLE, f"SELECT 1 FROM records.{table}")) >= 1


def test_the_service_cannot_write_a_transition_itself(store, app):
    record = seeded(store)
    with pytest.raises(errors.InsufficientPrivilege):
        as_tenant(app, EXAMPLE, "INSERT INTO records.approval_transition (tenant_id, snapshot_id, ordinal, to_status, actor_id) VALUES (%s, %s, 99, 'approved', 'W-1000')", (EXAMPLE, record.snapshot_id))


def test_an_event_cannot_be_overwritten_through_an_insert(store, app):
    seeded(store)
    with pytest.raises(errors.InsufficientPrivilege):
        as_tenant(
            app,
            EXAMPLE,
            "INSERT INTO records.audit_event (tenant_id, trip_id, position, event_id, event_type, occurred_at, payload, schema_version)"
            " SELECT tenant_id, trip_id, position, event_id, event_type, occurred_at, payload, schema_version FROM records.audit_event"
            " ON CONFLICT (tenant_id, trip_id, position) DO UPDATE SET payload = '{}'::jsonb",
        )


@pytest.mark.parametrize("table", ["trip", "approval"])
def test_trips_and_approvals_cannot_be_deleted(store, app, table):
    seeded(store)
    for statement in (f"DELETE FROM records.{table}", f"TRUNCATE records.{table}"):
        with pytest.raises(errors.InsufficientPrivilege):
            as_tenant(app, EXAMPLE, statement)


def test_a_trip_cannot_be_changed_at_all(store, app):
    seeded(store)
    for change in ("owner_id = 'W-2001'", "participants = ARRAY['W-1001', 'W-2001']", "tenant_id = 'globex_sbx'", "trip_id = 'trip_x'", "created_at = now()"):
        with pytest.raises(errors.InsufficientPrivilege):
            as_tenant(app, EXAMPLE, f"UPDATE records.trip SET {change}")


@pytest.mark.parametrize(
    "statement",
    [
        "ALTER TABLE records.approval DISABLE ROW LEVEL SECURITY",
        "ALTER TABLE records.approval NO FORCE ROW LEVEL SECURITY",
        "DROP POLICY tenant ON records.approval",
        "ALTER TABLE records.approval DISABLE TRIGGER approval_guard",
        "DROP TRIGGER approval_log ON records.approval",
        "ALTER TABLE records.audit_event ADD COLUMN x text",
        "DROP TABLE records.audit_event",
        "CREATE TABLE records.mine (x int)",
        "CREATE TABLE langgraph.mine (x int)",
        "CREATE TABLE public.mine (x int)",
        "SET ROLE travelagent_owner",
        "CREATE OR REPLACE FUNCTION records.approval_move_allowed(a text, b text) RETURNS boolean LANGUAGE sql AS 'SELECT true'",
        "SELECT * FROM records.schema_migration",
    ],
)
def test_the_service_cannot_change_the_rules(app, statement):
    with pytest.raises((errors.InsufficientPrivilege, errors.InsufficientPrivilege.__base__)) as refused:
        as_tenant(app, EXAMPLE, statement)
    assert isinstance(refused.value, errors.InsufficientPrivilege), type(refused.value)


def test_the_service_cannot_grant_itself_more(store, app):
    """Postgres answers a grant you may not make with a warning, not an error: so check what it did."""
    seeded(store)
    as_tenant(app, EXAMPLE, "GRANT UPDATE, DELETE ON records.audit_event TO travelagent_app")
    with pytest.raises(errors.InsufficientPrivilege):
        as_tenant(app, EXAMPLE, "DELETE FROM records.audit_event")


# ------------------------------------------------------------ thread state
def test_the_service_can_use_the_checkpointers_tables_and_not_reshape_them(app):
    assert as_tenant(app, None, "SELECT count(*) FROM checkpoints") == [(0,)]  # found through the role's search_path
    assert app.execute("SHOW search_path").fetchone()[0] == "langgraph"
    with pytest.raises(errors.InsufficientPrivilege):
        as_tenant(app, None, "DROP TABLE langgraph.checkpoints")


# ------------------------------------------------------------ migrations
def test_migrating_again_applies_nothing(database):
    assert db.migrate(database["DATABASE_OWNER_URL"]) == []
    assert [name for _, name, _ in db.status(database["DATABASE_OWNER_URL"])] == ["records"]


def test_an_applied_migration_that_was_edited_stops_the_run(database, monkeypatch, tmp_path):
    for path in db.MIGRATIONS.glob("*.sql"):
        (tmp_path / path.name).write_text(path.read_text() + "\n-- edited after it was applied\n")
    monkeypatch.setattr(db, "MIGRATIONS", tmp_path)
    with pytest.raises(db.DatabaseNotConfigured, match="was changed after it was applied"):
        db.migrate(database["DATABASE_OWNER_URL"])


def test_line_endings_alone_are_not_an_edit(database, monkeypatch, tmp_path):
    for path in db.MIGRATIONS.glob("*.sql"):
        (tmp_path / path.name).write_bytes(path.read_text().replace("\n", "\r\n").encode())
    monkeypatch.setattr(db, "MIGRATIONS", tmp_path)
    assert db.migrate(database["DATABASE_OWNER_URL"]) == []


def test_two_migration_runs_at_once_do_not_overlap(database):
    outcomes = []

    def run():
        try:
            outcomes.append(db.migrate(database["DATABASE_OWNER_URL"]))
        except Exception as e:  # noqa: BLE001
            outcomes.append(e)

    threads = [threading.Thread(target=run) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert outcomes == [[], [], []]


def test_bootstrap_can_be_run_again(database):
    from dotenv import dotenv_values

    from tests.db_fixtures import REPO

    values = dotenv_values(REPO / ".env")
    db.bootstrap(database["DATABASE_MASTER_URL"], values["DATABASE_OWNER_PASSWORD"], values["DATABASE_APP_PASSWORD"])
    with psycopg.connect(database["DATABASE_URL"]) as conn:  # the service's password still works
        assert conn.execute("SELECT current_user").fetchone()[0] == db.APP_ROLE


# ------------------------------------------------------------ an answer, and a run, under contention
def test_two_answers_at_once_through_the_store_one_is_decided_and_the_other_is_told(store):
    record = seeded(store)
    outcomes, ready = {}, threading.Barrier(2)

    def answer(name: str, approved: bool):
        ready.wait(timeout=10)
        outcomes[name] = store.answer_approval(EXAMPLE, record.snapshot_id, the_answer(record, approved=approved), approver_id="W-1000", approver_tenant=EXAMPLE)

    threads = [threading.Thread(target=answer, args=("yes", True)), threading.Thread(target=answer, args=("no", False))]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=20)
    assert sorted(a.outcome for a in outcomes.values()) == ["closed", "decided"]
    assert outcomes["yes"].record == outcomes["no"].record == store.approval(EXAMPLE, record.snapshot_id)  # both are told the same thing


def test_with_the_databases_own_clock_an_answer_after_the_deadline_is_late(app_pool, lock_pool):
    """No clock is passed in: the database's decides. The test offers expired long ago by it."""
    store = PostgresTripRecords(app_pool, lock_pool)
    record = open_in(store, an_approval())
    answered = store.answer_approval(EXAMPLE, record.snapshot_id, the_answer(record), approver_id="W-1000", approver_tenant=EXAMPLE)
    assert answered.outcome == "expired" and store.approval(EXAMPLE, record.snapshot_id).request.status == "expired"


def test_a_trips_run_lock_is_held_in_the_database_and_let_go_when_its_connection_dies(store, database):
    """Two service processes share the lock because it lives in the database, and a process that
    dies holding it does not keep it."""
    key = f"{EXAMPLE}|trip_1"
    holder = psycopg.connect(database["DATABASE_URL"], autocommit=True)  # another process's run
    assert holder.execute("SELECT pg_try_advisory_lock(hashtextextended(%s, 0))", (key,)).fetchone()[0]
    with store.run_lock(EXAMPLE, "trip_1") as mine:
        assert not mine
    holder.close()  # that process died
    with store.run_lock(EXAMPLE, "trip_1") as mine:
        assert mine


# ------------------------------------------------------------ bootstrap without a superuser
def test_bootstrap_works_for_an_administrator_who_is_not_a_superuser(database):
    """RDS's master user can create roles and databases and is not a superuser. A stand-in for it
    sets up a scratch database from nothing, with role names of its own so the real roles are
    left alone. This shows the statements need no superuser; it is not a test on RDS itself."""
    import urllib.parse

    master = psycopg.connect(database["DATABASE_MASTER_URL"], autocommit=True)
    names = dict(admin="qa_rds_master", owner="qa_rds_owner", app="qa_rds_app", db="qa_rds_scratch")

    def clean():
        master.execute(f"DROP DATABASE IF EXISTS {names['db']} WITH (FORCE)")
        for role in (names["app"], names["owner"], names["admin"]):
            master.execute(f"DROP ROLE IF EXISTS {role}")

    clean()
    try:
        master.execute(f"CREATE ROLE {names['admin']} LOGIN NOSUPERUSER CREATEROLE CREATEDB PASSWORD 'qa_rds_master_local_only'")
        parts = urllib.parse.urlsplit(database["DATABASE_MASTER_URL"])
        admin_base = f"postgresql://{names['admin']}:qa_rds_master_local_only@{parts.hostname}:{parts.port}"
        with psycopg.connect(f"{admin_base}/postgres", autocommit=True) as admin:
            assert admin.execute("SELECT rolsuper FROM pg_roles WHERE rolname = current_user").fetchone()[0] is False
            admin.execute(f"CREATE DATABASE {names['db']}")

        scratch = f"{admin_base}/{names['db']}"
        for _ in range(2):  # and again: it is safe to repeat
            db.bootstrap(scratch, "owner-password-local-only-01", "app-password-local-only-0001", owner_role=names["owner"], app_role=names["app"])

        owner_url = f"postgresql://{names['owner']}:owner-password-local-only-01@{parts.hostname}:{parts.port}/{names['db']}"
        app_url = f"postgresql://{names['app']}:app-password-local-only-0001@{parts.hostname}:{parts.port}/{names['db']}"
        with psycopg.connect(owner_url, autocommit=True) as owner:
            owner.execute("CREATE TABLE records.t (tenant_id text)")  # the owner can build in its schemas
            owner.execute("CREATE TABLE t_in_langgraph (x int)")  # and its search path puts this in langgraph
            assert owner.execute("SELECT schemaname FROM pg_tables WHERE tablename = 't_in_langgraph'").fetchone()[0] == "langgraph"
        with psycopg.connect(app_url, autocommit=True) as app:
            name, superuser, bypass = app.execute("SELECT rolname, rolsuper, rolbypassrls FROM pg_roles WHERE rolname = current_user").fetchone()
            assert (name, superuser, bypass) == (names["app"], False, False)
            app.execute("INSERT INTO t_in_langgraph VALUES (1)")  # thread-state tables: granted by default
            with pytest.raises(errors.InsufficientPrivilege):
                app.execute("SELECT * FROM records.t")  # records: nothing until a migration grants it
            with pytest.raises(errors.InsufficientPrivilege):
                app.execute("CREATE TABLE records.mine (x int)")
    finally:
        clean()
        master.close()


# ------------------------------------------------------------ the verifier's reports
def test_a_verifier_report_goes_to_the_database_when_there_is_one_and_to_the_file_when_not(store, monkeypatch, tmp_path):
    import trip_workflow
    from records import MemoryTripRecords

    seeded(store)  # the trip is on record
    report = a_report("rep_from_the_graph")
    monkeypatch.setattr(trip_workflow, "VERIFIER_REPORTS", tmp_path / "reports.jsonl")
    monkeypatch.setattr(trip_workflow, "get_records", lambda: store)
    trip_workflow._store(report)
    assert report in store.verification_reports(EXAMPLE, "trip_1") and not (tmp_path / "reports.jsonl").exists()

    monkeypatch.setattr(trip_workflow, "get_records", lambda: MemoryTripRecords())
    trip_workflow._store(report)
    assert (tmp_path / "reports.jsonl").read_text().count("\n") == 1

    # Text the database cannot hold is reported as "not stored", which the verify step records.
    monkeypatch.setattr(trip_workflow, "get_records", lambda: store)
    with pytest.raises(OSError):
        trip_workflow._store(a_report("rep_nul", text="Vancouver\x00"))
