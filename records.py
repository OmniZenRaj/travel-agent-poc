"""The store of record: who owns a trip, what was approved and by whom, and the audit trail.

The store is the authority. The graph asks it at three points (open an approval, decide it, close
it) and reports what the store returned; the service reads it to decide who may reach a trip, and
relays each thread's audit events into it. A thread's state is working memory; this is the record.

One interface, `TripRecords`, and two stores behind it:
  PostgresTripRecords   the real one. The database itself enforces tenancy, the allowed moves of
                        an approval, write-once decisions and the append-only trail
                        (db/migrations/0001_records.sql); this class sends plain statements.
  MemoryTripRecords     for tests and for running with no database. A second implementation of
                        the same rules, not a mock: tests/test_records.py runs one set of tests
                        against both.

Every method takes the tenant, and the Postgres store sets it on its transaction before touching
a table. Choosing the right tenant (from a verified token) is the caller's job; what the store
guarantees is that a statement cannot reach another tenant's rows by forgetting to ask.
"""

import datetime as dt
import json
import logging
import os
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, contextmanager
from typing import Any, Literal, NamedTuple, Protocol

import psycopg
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool, PoolTimeout
from pydantic import BaseModel, ValidationError

from approval import decide
from domain_models import (
    APPROVAL_TRANSITIONS,
    ApprovalAnswer,
    ApprovalDecision,
    ApprovalRecord,
    ApprovalRequest,
    ApprovalRequestStatus,
    ApprovalSnapshot,
    AuditEvent,
    FlightOffer,
    TripRecord,
    VerificationReport,
)

# The format of what is stored. A reader refuses a version it does not know.
# SHORTCUT: one version and no upcasters. Real fix: when a stored model changes shape, bump this
# and teach the reader the old shape, so rows written before a deploy still load after it.
SCHEMA_VERSION = 1


class RecordConflict(Exception):
    """What is being stored contradicts what is already there under the same identity: a second
    approval under one snapshot id, another event at a recorded position. Never a lost race for a
    status change: that is an ordinary answer from move_approval."""


class RecordsUnavailable(Exception):
    """The store could not be reached, or did not answer. Nothing is known about the operation:
    it may or may not have happened. Callers ask again; every operation is safe to repeat."""


class Answered(NamedTuple):
    """What became of an approver's answer, as the store of record settled it.
      decided   recorded by this call: the approval is now approved or rejected
      replayed  this approver's own answer, recorded earlier (a retry whose first reply was lost)
      expired   it came at or after the deadline: the approval is now expired, nothing was approved
      refused   it does not count (see `problems`); the approval is still pending
      closed    the approval was no longer pending: decided by someone else, cancelled or lapsed
      missing   there is no such approval
    `record` is the approval as it stands after the call (None when missing)."""

    record: ApprovalRecord | None
    outcome: Literal["decided", "replayed", "expired", "refused", "closed", "missing"]
    problems: tuple[str, ...] = ()


class TripRecords(Protocol):
    def open_trip(self, trip: TripRecord) -> TripRecord:
        """Store a new trip. RecordConflict if its id is taken."""
        ...

    def trip(self, tenant_id: str, trip_id: str) -> TripRecord | None: ...

    def trips_for(self, tenant_id: str, worker_id: str) -> tuple[TripRecord, ...]:
        """The trips a worker takes part in, newest first."""
        ...

    def run_lock(self, tenant_id: str, trip_id: str) -> AbstractContextManager[bool]:
        """One run at a time on a trip. `with records.run_lock(...) as mine:` gives True when this
        caller now holds the trip, False when another run does (it does not wait). Held until the
        block ends. It cannot run out under a slow run, and a process that dies lets go of it."""
        ...

    def open_approval(self, record: ApprovalRecord) -> ApprovalRecord:
        """Store a new, pending approval, or return the one already stored under its snapshot id
        (a retry). RecordConflict if that one is a different approval, or if the trip it names is
        not on record with the request's traveler as its owner."""
        ...

    def approval(self, tenant_id: str, snapshot_id: str) -> ApprovalRecord | None: ...

    def approvals_for_trip(self, tenant_id: str, trip_id: str) -> tuple[ApprovalRecord, ...]:
        """Every approval ever opened for a trip, oldest first."""
        ...

    def answer_approval(self, tenant_id: str, snapshot_id: str, answer: object, *, approver_id: str, approver_tenant: str) -> Answered:
        """An approver's answer, settled in one step: the approval is read and held, the answer is
        checked against it by the approval rules (approval.decide) at the store's own clock, and
        the approval is moved, all in one transaction. So an answer cannot be checked before a
        deadline and applied after it, and two answers cannot both be taken. `answer` is what the
        approver's client sent, unparsed; `approver_id` and `approver_tenant` are who a verified
        token says is answering."""
        ...

    def move_approval(
        self,
        tenant_id: str,
        snapshot_id: str,
        to: ApprovalRequestStatus,
        *,
        actor_id: str,
        decision: ApprovalDecision | None = None,
    ) -> tuple[ApprovalRecord, bool]:
        """Change an approval's status if that move is allowed from where it stands. Returns the
        approval as it now stands, and whether this call changed it. It does not raise for a move
        that is no longer possible (someone else got there first, or this is a retry): the caller
        reads the returned record. LookupError if there is no such approval."""
        ...

    def pending_approvals(self, tenant_id: str, approver_id: str) -> tuple[ApprovalRecord, ...]:
        """What is waiting for this approver's answer, most urgent first."""
        ...

    def append_events(self, tenant_id: str, trip_id: str, first_position: int, events: Sequence[AuditEvent]) -> None:
        """Add a trip's audit events at positions first_position, first_position + 1, ... An event
        already at its position, identical, is left as it is; anything else there is
        RecordConflict (the trip has two histories). All of them are added, or none."""
        ...

    def recorded_events(self, tenant_id: str, trip_id: str) -> int:
        """How many of the trip's events are stored: the position the next one takes."""
        ...

    def audit_trail(self, tenant_id: str, trip_id: str) -> tuple[AuditEvent, ...]: ...

    def put_report(self, report: VerificationReport) -> None:
        """Store a verifier report. Storing the same report again changes nothing."""
        ...

    def verification_reports(self, tenant_id: str, trip_id: str) -> tuple[VerificationReport, ...]: ...


# ------------------------------------------------------------ shared rules
def _stored(model: BaseModel, what: str) -> dict:
    """A model as it is stored: its JSON form. A NUL character cannot be stored (Postgres's JSON
    type has no way to hold one) and is refused here, with where it is, by both stores."""
    data = model.model_dump(mode="json")
    where = _find_nul(data)
    if where is not None:
        raise ValueError(f"{what}: text at {where} holds a NUL character, which cannot be stored")
    return data


def _find_nul(value: Any, path: str = "") -> str | None:
    if isinstance(value, str):
        return (path or "the value") if "\x00" in value else None
    if isinstance(value, dict):
        for key, item in value.items():
            found = _find_nul(key, f"{path}.{key} (a key)") or _find_nul(item, f"{path}.{key}" if path else str(key))
            if found:
                return found
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            found = _find_nul(item, f"{path}[{index}]")
            if found:
                return found
    return None


def _moves_into(to: str) -> list[str]:
    return [status for status, targets in APPROVAL_TRANSITIONS.items() if to in targets]


def _check_move(to: str, decision: ApprovalDecision | None) -> None:
    if to == "consumed":
        raise ValueError("an approval is consumed by the booking that uses it, in the booking's own transaction")
    if to not in APPROVAL_TRANSITIONS:
        raise ValueError(f"{to!r} is not an approval status")
    if (to in ("approved", "rejected")) != (decision is not None):
        raise ValueError("a decision is given with a move to approved or rejected, and only then")
    if decision is not None and decision.approved != (to == "approved"):
        raise ValueError("the decision and the status it leads to disagree")


def _same_approval(a: ApprovalRecord, b: ApprovalRecord) -> bool:
    """Two records for one snapshot id are the same approval when what is being approved, for
    whom and by whom agree. When it was asked is left out: a retry asks a moment later."""
    return (
        a.snapshot.offer_fingerprint == b.snapshot.offer_fingerprint
        and a.snapshot.trip_id == b.snapshot.trip_id
        and a.snapshot.total == b.snapshot.total
        and a.request.request_id == b.request.request_id
        and a.request.traveler_id == b.request.traveler_id
        and a.request.approver_ids == b.request.approver_ids
    )


def _same_answer(answer: object, record: ApprovalRecord, approver_id: str, approver_tenant: str) -> bool:
    """True when `answer` is the one this approver already gave and the record already holds: the
    same person saying the same thing about the same snapshot. When it was said is not compared;
    a retry comes later."""
    stored = record.decision
    if stored is None or record.request.status not in ("approved", "rejected"):
        return False
    try:
        parsed = ApprovalAnswer.model_validate(answer)
    except ValidationError:
        return False
    return (stored.approver_id, stored.tenant_id, stored.approved, stored.snapshot_id, stored.offer_fingerprint) == (
        approver_id,
        approver_tenant,
        parsed.approved,
        parsed.snapshot_id,
        parsed.offer_fingerprint,
    )


def _settle(record: ApprovalRecord, answer: object, approver_id: str, approver_tenant: str, now: dt.datetime) -> tuple[str, ApprovalDecision | None, tuple[str, ...]]:
    """What an answer does to an approval as it stands, by the approval rules: (outcome, the
    decision to record if any, why not). Pure; both stores call it while holding the approval."""
    if record.request.status != "pending":
        return ("replayed" if _same_answer(answer, record, approver_id, approver_tenant) else "closed"), None, ()
    after, decision, problems = decide(record.request, record.snapshot, answer, approver_id, approver_tenant, now)
    if after.status == "expired":
        return "expired", None, problems
    if decision is None:
        return "refused", None, problems
    return "decided", decision, ()


# ------------------------------------------------------------ Postgres
_APPROVAL_COLUMNS = "tenant_id, status, snapshot, request, offer, decision, schema_version"


class PostgresTripRecords:
    """TripRecords in Postgres. `pool` hands out connections that are NOT autocommit: every
    operation is one explicit transaction, and the tenant is set inside it."""

    def __init__(self, pool: ConnectionPool, lock_pool: ConnectionPool):
        """`lock_pool` hands out autocommit connections, one of which a run holds for as long as
        it has a trip (see run_lock)."""
        self._pool, self._lock_pool = pool, lock_pool

    def _clock(self, conn: psycopg.Connection) -> dt.datetime:
        """The instant an answer is judged at: the database's clock, not a caller's. (A test
        subclass overrides this to move time; nothing in service can.)"""
        return conn.execute("SELECT clock_timestamp()").fetchone()[0]

    @contextmanager
    def _as(self, tenant_id: str, actor_id: str | None = None) -> Iterator[psycopg.Connection]:
        """One transaction for one tenant. The tenant setting is local to the transaction, so a
        connection that goes back to the pool carries nothing to the next caller."""
        if not tenant_id:
            raise ValueError("a tenant is required")
        try:
            with self._pool.connection() as conn, conn.transaction():
                conn.execute("SELECT set_config('app.tenant_id', %s, true), set_config('app.actor_id', %s, true)", (tenant_id, actor_id or ""))
                yield conn
        except (psycopg.OperationalError, psycopg.InterfaceError, PoolTimeout) as e:
            # The class only: a connection error's text can carry the address it was given.
            # (A statement or lock that timed out lands here too: ask again.)
            raise RecordsUnavailable(type(e).__name__) from e
        except psycopg.DataError as e:
            raise ValueError("the database cannot hold that value") from e  # text it has no way to store
        except psycopg.errors.ForeignKeyViolation as e:
            raise RecordConflict("the trip is not on record") from e
        except psycopg.errors.CheckViolation as e:
            # One of the database's own rules refused it: something this class should have
            # refused first. Named by its constraint, never by the data.
            raise RecordConflict(f"the database refused it ({e.diag.constraint_name or 'a rule of the approval table'})") from e

    @staticmethod
    def _check_version(version: int, what: str) -> None:
        if version != SCHEMA_VERSION:
            raise RecordsUnavailable(f"{what} is stored in format {version}; this code reads format {SCHEMA_VERSION}")

    # --- trips
    def open_trip(self, trip: TripRecord) -> TripRecord:
        _stored(trip, f"trip {trip.trip_id}")
        try:
            with self._as(trip.tenant_id) as conn:
                conn.execute(
                    "INSERT INTO records.trip (tenant_id, trip_id, owner_id, participants, created_at, schema_version) VALUES (%s, %s, %s, %s, %s, %s)",
                    (trip.tenant_id, trip.trip_id, trip.owner_id, list(trip.participants), trip.created_at, SCHEMA_VERSION),
                )
        except psycopg.errors.UniqueViolation as e:
            raise RecordConflict(f"trip id {trip.trip_id} is taken") from e
        return trip

    @staticmethod
    def _trip(row: tuple) -> TripRecord:
        tenant_id, trip_id, owner_id, participants, created_at = row
        return TripRecord(tenant_id=tenant_id, trip_id=trip_id, owner_id=owner_id, participants=tuple(participants), created_at=created_at)

    def trip(self, tenant_id: str, trip_id: str) -> TripRecord | None:
        with self._as(tenant_id) as conn:
            row = conn.execute("SELECT tenant_id, trip_id, owner_id, participants, created_at FROM records.trip WHERE trip_id = %s", (trip_id,)).fetchone()
        return self._trip(row) if row else None

    def trips_for(self, tenant_id: str, worker_id: str) -> tuple[TripRecord, ...]:
        with self._as(tenant_id) as conn:
            rows = conn.execute(
                "SELECT tenant_id, trip_id, owner_id, participants, created_at FROM records.trip WHERE participants @> ARRAY[%s] ORDER BY created_at DESC, trip_id",
                (worker_id,),
            ).fetchall()
        return tuple(self._trip(row) for row in rows)

    @contextmanager
    def run_lock(self, tenant_id: str, trip_id: str) -> Iterator[bool]:
        # A session advisory lock on a connection of its own, held for the whole run. Unlike a
        # lease it has no expiry to run out under a slow model call, and unlike a row lock it
        # holds no transaction open. If the process dies the connection closes and the database
        # lets go of the lock.
        # SHORTCUT: if that one connection drops mid-run (a failover), the lock is lost while the
        # run goes on. Real fix: a fencing token checked by every write of the run.
        if not tenant_id or not trip_id:
            raise ValueError("a tenant and a trip are required")
        key = f"{tenant_id}|{trip_id}"
        held = self._lock_pool.connection()
        try:
            conn = held.__enter__()
        except (psycopg.OperationalError, PoolTimeout) as e:
            raise RecordsUnavailable(type(e).__name__) from e
        try:
            try:
                mine = bool(conn.execute("SELECT pg_try_advisory_lock(hashtextextended(%s, 0))", (key,)).fetchone()[0])
            except psycopg.Error as e:
                raise RecordsUnavailable(type(e).__name__) from e
            try:
                yield mine  # whatever the run raises is the run's own error, and passes through
            finally:
                if mine:
                    try:
                        conn.execute("SELECT pg_advisory_unlock(hashtextextended(%s, 0))", (key,))
                    except psycopg.Error:
                        # The connection is gone or broken, and with it the lock: closing it is
                        # all that is left to do, and it must not hide how the run ended.
                        logger.warning("the run lock of trip %s was let go by closing its connection", trip_id)
                        conn.close()
        finally:
            held.__exit__(None, None, None)

    # --- approvals
    def _approval(self, row: tuple) -> ApprovalRecord:
        tenant_id, status, snapshot, request, offer, decision, version = row
        self._check_version(version, f"approval {snapshot.get('snapshot_id')}")
        return ApprovalRecord(
            tenant_id=tenant_id,
            snapshot=ApprovalSnapshot.model_validate(snapshot),
            # The request is stored as it was opened; where it stands is the row's own status.
            request=ApprovalRequest.model_validate(request | {"status": status}),
            offer=FlightOffer.model_validate(offer),
            decision=ApprovalDecision.model_validate(decision) if decision is not None else None,
        )

    def _read_approval(self, conn: psycopg.Connection, snapshot_id: str) -> ApprovalRecord | None:
        row = conn.execute(f"SELECT {_APPROVAL_COLUMNS} FROM records.approval WHERE snapshot_id = %s", (snapshot_id,)).fetchone()
        return self._approval(row) if row else None

    def open_approval(self, record: ApprovalRecord) -> ApprovalRecord:
        if record.request.status != "pending" or record.decision is not None:
            raise ValueError("an approval is opened pending, with no decision")
        try:
            return self._open_approval(record)
        except psycopg.errors.UniqueViolation as e:  # its request id belongs to another approval
            raise RecordConflict(f"another approval is stored with request {record.request.request_id}") from e

    def _open_approval(self, record: ApprovalRecord) -> ApprovalRecord:
        snapshot, request = record.snapshot, record.request
        what = f"approval {snapshot.snapshot_id}"
        with self._as(record.tenant_id, actor_id=request.traveler_id) as conn:
            owner = conn.execute("SELECT owner_id FROM records.trip WHERE trip_id = %s", (snapshot.trip_id,)).fetchone()
            if owner is None or owner[0] != request.traveler_id:
                raise RecordConflict(f"trip {snapshot.trip_id} is not on record as {request.traveler_id}'s")
            inserted = conn.execute(
                "INSERT INTO records.approval (tenant_id, snapshot_id, trip_id, request_id, status, offer_fingerprint, traveler_id, approver_ids,"
                " respond_by, window_closes_at, snapshot, request, offer, schema_version)"
                " VALUES (%s, %s, %s, %s, 'pending', %s, %s, %s, %s, %s, %s, %s, %s, %s)"
                " ON CONFLICT (tenant_id, snapshot_id) DO NOTHING RETURNING 1",
                (
                    record.tenant_id,
                    snapshot.snapshot_id,
                    snapshot.trip_id,
                    request.request_id,
                    snapshot.offer_fingerprint,
                    request.traveler_id,
                    list(request.approver_ids),
                    request.respond_by,
                    snapshot.window_closes_at,
                    Jsonb(_stored(snapshot, what)),
                    Jsonb(_stored(request, what)),
                    Jsonb(_stored(record.offer, what)),
                    SCHEMA_VERSION,
                ),
            ).fetchone()
            if inserted:
                return record
            existing = self._read_approval(conn, snapshot.snapshot_id)
        if existing is None or not _same_approval(existing, record):
            raise RecordConflict(f"another approval is stored as {snapshot.snapshot_id}")
        return existing

    def approval(self, tenant_id: str, snapshot_id: str) -> ApprovalRecord | None:
        with self._as(tenant_id) as conn:
            return self._read_approval(conn, snapshot_id)

    def approvals_for_trip(self, tenant_id: str, trip_id: str) -> tuple[ApprovalRecord, ...]:
        with self._as(tenant_id) as conn:
            rows = conn.execute(f"SELECT {_APPROVAL_COLUMNS} FROM records.approval WHERE trip_id = %s ORDER BY created_at, snapshot_id", (trip_id,)).fetchall()
        return tuple(self._approval(row) for row in rows)

    def answer_approval(self, tenant_id: str, snapshot_id: str, answer: object, *, approver_id: str, approver_tenant: str) -> Answered:
        if not approver_id:
            raise ValueError("who is answering is required")
        with self._as(tenant_id, actor_id=approver_id) as conn:
            # The row is held from here to the end of the transaction: nobody else can decide,
            # cancel or expire it between the check and the move.
            row = conn.execute(f"SELECT {_APPROVAL_COLUMNS} FROM records.approval WHERE snapshot_id = %s FOR UPDATE", (snapshot_id,)).fetchone()
            if row is None:
                return Answered(None, "missing", ("there is no record of this approval",))
            record = self._approval(row)
            # The instant the answer is judged at: the database's clock, read after the row is
            # held, so waiting for the row cannot carry an answer past its deadline unnoticed.
            now = self._clock(conn)
            outcome, decision, problems = _settle(record, answer, approver_id, approver_tenant, now)
            if outcome == "expired":
                conn.execute("UPDATE records.approval SET status = 'expired' WHERE snapshot_id = %s", (snapshot_id,))
            elif outcome == "decided":
                conn.execute(
                    "UPDATE records.approval SET status = %s, decision = %s WHERE snapshot_id = %s",
                    ("approved" if decision.approved else "rejected", Jsonb(_stored(decision, f"decision on {snapshot_id}")), snapshot_id),
                )
            if outcome in ("expired", "decided"):
                record = self._read_approval(conn, snapshot_id)
        return Answered(record, outcome, problems)

    def move_approval(
        self,
        tenant_id: str,
        snapshot_id: str,
        to: ApprovalRequestStatus,
        *,
        actor_id: str,
        decision: ApprovalDecision | None = None,
    ) -> tuple[ApprovalRecord, bool]:
        _check_move(to, decision)
        stored_decision = Jsonb(_stored(decision, f"decision on {snapshot_id}")) if decision is not None else None
        with self._as(tenant_id, actor_id=actor_id) as conn:
            # One statement decides: it changes the row only from a status this move is allowed
            # from. Two callers at once: the second waits for the first, looks again, and changes
            # nothing. The database's own trigger refuses any move this WHERE would let through
            # by mistake, and writes the transition row.
            moved = conn.execute(
                "UPDATE records.approval SET status = %s, decision = coalesce(%s, decision) WHERE snapshot_id = %s AND status = ANY(%s) RETURNING 1",
                (to, stored_decision, snapshot_id, _moves_into(to)),
            ).fetchone()
            record = self._read_approval(conn, snapshot_id)
        if record is None:
            raise LookupError(f"no approval {snapshot_id}")
        return record, moved is not None

    def pending_approvals(self, tenant_id: str, approver_id: str) -> tuple[ApprovalRecord, ...]:
        with self._as(tenant_id) as conn:
            rows = conn.execute(
                f"SELECT {_APPROVAL_COLUMNS} FROM records.approval WHERE status = 'pending' AND approver_ids @> ARRAY[%s] ORDER BY respond_by, snapshot_id",
                (approver_id,),
            ).fetchall()
        return tuple(self._approval(row) for row in rows)

    # --- the audit trail
    def append_events(self, tenant_id: str, trip_id: str, first_position: int, events: Sequence[AuditEvent]) -> None:
        if any(event.tenant_id != tenant_id or event.trip_id != trip_id for event in events):
            raise ValueError("every event must belong to this tenant and this trip")
        if first_position < 0:
            raise ValueError("a position cannot be negative")
        try:
            with self._as(tenant_id) as conn:
                recorded = conn.execute("SELECT coalesce(max(position) + 1, 0) FROM records.audit_event WHERE trip_id = %s", (trip_id,)).fetchone()[0]
                if first_position > recorded:
                    raise RecordConflict(f"trip {trip_id} has no event at position {recorded} yet")
                for position, event in enumerate(events, start=first_position):
                    inserted = conn.execute(
                        "INSERT INTO records.audit_event (tenant_id, trip_id, position, event_id, event_type, occurred_at, payload, schema_version)"
                        " VALUES (%s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT (tenant_id, trip_id, position) DO NOTHING RETURNING 1",
                        (tenant_id, trip_id, position, event.event_id, event.event_type, event.occurred_at, Jsonb(_stored(event, f"event {event.event_id}")), SCHEMA_VERSION),
                    ).fetchone()
                    if inserted:
                        continue
                    there = conn.execute("SELECT payload FROM records.audit_event WHERE trip_id = %s AND position = %s", (trip_id, position)).fetchone()
                    if there is None or AuditEvent.model_validate(there[0]) != event:
                        raise RecordConflict(f"trip {trip_id} already has another event at position {position}")
        except psycopg.errors.UniqueViolation as e:  # the same event id at another position
            raise RecordConflict(f"an event of trip {trip_id} is already recorded at another position") from e

    def recorded_events(self, tenant_id: str, trip_id: str) -> int:
        with self._as(tenant_id) as conn:
            return conn.execute("SELECT coalesce(max(position) + 1, 0) FROM records.audit_event WHERE trip_id = %s", (trip_id,)).fetchone()[0]

    def audit_trail(self, tenant_id: str, trip_id: str) -> tuple[AuditEvent, ...]:
        with self._as(tenant_id) as conn:
            rows = conn.execute("SELECT payload, schema_version, position FROM records.audit_event WHERE trip_id = %s ORDER BY position", (trip_id,)).fetchall()
        for _, version, position in rows:
            self._check_version(version, f"event {position} of trip {trip_id}")
        return tuple(AuditEvent.model_validate(payload) for payload, _, _ in rows)

    # --- verifier reports
    def put_report(self, report: VerificationReport) -> None:
        with self._as(report.tenant_id) as conn:
            inserted = conn.execute(
                "INSERT INTO records.verification_report (tenant_id, report_id, trip_id, verified_at, clean, payload, schema_version)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT (tenant_id, report_id) DO NOTHING RETURNING 1",
                (report.tenant_id, report.report_id, report.trip_id, report.verified_at, report.clean, Jsonb(_stored(report, f"report {report.report_id}")), SCHEMA_VERSION),
            ).fetchone()
            if not inserted:
                there = conn.execute("SELECT payload FROM records.verification_report WHERE report_id = %s", (report.report_id,)).fetchone()
                if there is None or VerificationReport.model_validate(there[0]) != report:
                    raise RecordConflict(f"another report is stored as {report.report_id}")

    def verification_reports(self, tenant_id: str, trip_id: str) -> tuple[VerificationReport, ...]:
        with self._as(tenant_id) as conn:
            rows = conn.execute("SELECT payload, schema_version, report_id FROM records.verification_report WHERE trip_id = %s ORDER BY verified_at, report_id", (trip_id,)).fetchall()
        for _, version, report_id in rows:
            self._check_version(version, f"report {report_id}")
        return tuple(VerificationReport.model_validate(payload) for payload, _, _ in rows)


# ------------------------------------------------------------ in memory
class MemoryTripRecords:
    """TripRecords in memory, with the same rules. What it stores is the JSON form of each model,
    read back through the model, so a value that would not survive Postgres does not survive
    here either. `now` is the store's clock (the database's own, in the real one)."""

    def __init__(self, now: Callable[[], dt.datetime] | None = None):
        self._now = now or (lambda: dt.datetime.now(dt.UTC))
        self._lock = threading.RLock()
        self._trips: dict[tuple[str, str], str] = {}
        self._trip_ids: set[str] = set()
        self._runs: dict[tuple[str, str], threading.Lock] = {}
        self._approvals: dict[tuple[str, str], dict[str, Any]] = {}
        self._events: dict[tuple[str, str], list[str]] = {}
        self._reports: dict[tuple[str, str], str] = {}

    # --- trips
    def open_trip(self, trip: TripRecord) -> TripRecord:
        text = json.dumps(_stored(trip, f"trip {trip.trip_id}"))
        with self._lock:
            if trip.trip_id in self._trip_ids:
                raise RecordConflict(f"trip id {trip.trip_id} is taken")
            self._trip_ids.add(trip.trip_id)
            self._trips[(trip.tenant_id, trip.trip_id)] = text
        return trip

    def trip(self, tenant_id: str, trip_id: str) -> TripRecord | None:
        with self._lock:
            text = self._trips.get((tenant_id, trip_id))
        return TripRecord.model_validate_json(text) if text else None

    def trips_for(self, tenant_id: str, worker_id: str) -> tuple[TripRecord, ...]:
        with self._lock:
            trips = [TripRecord.model_validate_json(text) for (tenant, _), text in self._trips.items() if tenant == tenant_id]
        mine = [trip for trip in trips if worker_id in trip.participants]
        return tuple(sorted(mine, key=lambda trip: (-trip.created_at.timestamp(), trip.trip_id)))

    @contextmanager
    def run_lock(self, tenant_id: str, trip_id: str) -> Iterator[bool]:
        if not tenant_id or not trip_id:
            raise ValueError("a tenant and a trip are required")
        with self._lock:
            lock = self._runs.setdefault((tenant_id, trip_id), threading.Lock())
        mine = lock.acquire(blocking=False)
        try:
            yield mine
        finally:
            if mine:
                lock.release()

    # --- approvals
    @staticmethod
    def _record(row: dict[str, Any]) -> ApprovalRecord:
        return ApprovalRecord(
            tenant_id=row["tenant_id"],
            snapshot=ApprovalSnapshot.model_validate_json(row["snapshot"]),
            request=ApprovalRequest.model_validate(json.loads(row["request"]) | {"status": row["status"]}),
            offer=FlightOffer.model_validate_json(row["offer"]),
            decision=ApprovalDecision.model_validate_json(row["decision"]) if row["decision"] else None,
        )

    def open_approval(self, record: ApprovalRecord) -> ApprovalRecord:
        if record.request.status != "pending" or record.decision is not None:
            raise ValueError("an approval is opened pending, with no decision")
        what = f"approval {record.snapshot_id}"
        row = {
            "tenant_id": record.tenant_id,
            "status": "pending",
            "snapshot": json.dumps(_stored(record.snapshot, what)),
            "request": json.dumps(_stored(record.request, what)),
            "offer": json.dumps(_stored(record.offer, what)),
            "decision": None,
            "transitions": [(None, "pending", record.request.traveler_id, self._now())],
        }
        key = (record.tenant_id, record.snapshot_id)
        with self._lock:
            trip = self.trip(record.tenant_id, record.snapshot.trip_id)
            if trip is None or trip.owner_id != record.request.traveler_id:
                raise RecordConflict(f"trip {record.snapshot.trip_id} is not on record as {record.request.traveler_id}'s")
            existing = self._approvals.get(key)
            if existing is None:
                if any(tenant == record.tenant_id and json.loads(r["request"])["request_id"] == record.request.request_id for (tenant, _), r in self._approvals.items()):
                    raise RecordConflict(f"another approval is stored with request {record.request.request_id}")
                self._approvals[key] = row
                return record
            stored = self._record(existing)
        if not _same_approval(stored, record):
            raise RecordConflict(f"another approval is stored as {record.snapshot_id}")
        return stored

    def approval(self, tenant_id: str, snapshot_id: str) -> ApprovalRecord | None:
        with self._lock:
            row = self._approvals.get((tenant_id, snapshot_id))
            return self._record(row) if row else None

    def approvals_for_trip(self, tenant_id: str, trip_id: str) -> tuple[ApprovalRecord, ...]:
        with self._lock:  # a dict keeps the order things were opened in
            records = [self._record(row) for (tenant, _), row in self._approvals.items() if tenant == tenant_id]
        return tuple(record for record in records if record.snapshot.trip_id == trip_id)

    def answer_approval(self, tenant_id: str, snapshot_id: str, answer: object, *, approver_id: str, approver_tenant: str) -> Answered:
        if not approver_id:
            raise ValueError("who is answering is required")
        with self._lock:  # held from the read to the move, as the row is in Postgres
            row = self._approvals.get((tenant_id, snapshot_id))
            if row is None:
                return Answered(None, "missing", ("there is no record of this approval",))
            record = self._record(row)
            outcome, decision, problems = _settle(record, answer, approver_id, approver_tenant, self._now())
            if outcome == "expired":
                record, _ = self.move_approval(tenant_id, snapshot_id, "expired", actor_id=approver_id)
            elif outcome == "decided":
                record, _ = self.move_approval(tenant_id, snapshot_id, "approved" if decision.approved else "rejected", actor_id=approver_id, decision=decision)
        return Answered(record, outcome, problems)

    def move_approval(
        self,
        tenant_id: str,
        snapshot_id: str,
        to: ApprovalRequestStatus,
        *,
        actor_id: str,
        decision: ApprovalDecision | None = None,
    ) -> tuple[ApprovalRecord, bool]:
        _check_move(to, decision)
        if not actor_id:
            raise ValueError("who is changing the approval is required")
        stored_decision = json.dumps(_stored(decision, f"decision on {snapshot_id}")) if decision is not None else None
        with self._lock:
            row = self._approvals.get((tenant_id, snapshot_id))
            if row is None:
                raise LookupError(f"no approval {snapshot_id}")
            applied = to in APPROVAL_TRANSITIONS[row["status"]]
            if applied:
                changed = dict(row, status=to, decision=stored_decision or row["decision"])
                self._record(changed)  # the same checks the database's constraints make: refuse before storing
                changed["transitions"] = [*row["transitions"], (row["status"], to, actor_id, self._now())]
                self._approvals[(tenant_id, snapshot_id)] = row = changed
            return self._record(row), applied

    def transitions(self, tenant_id: str, snapshot_id: str) -> list[tuple[str | None, str, str, dt.datetime]]:
        """(from, to, who, when) for each status change, in order. In Postgres this is the
        approval_transition table, written by the database itself."""
        with self._lock:
            return list(self._approvals[(tenant_id, snapshot_id)]["transitions"])

    def pending_approvals(self, tenant_id: str, approver_id: str) -> tuple[ApprovalRecord, ...]:
        with self._lock:
            records = [self._record(row) for (tenant, _), row in self._approvals.items() if tenant == tenant_id and row["status"] == "pending"]
        mine = [record for record in records if approver_id in record.request.approver_ids]
        return tuple(sorted(mine, key=lambda record: (record.request.respond_by, record.snapshot_id)))

    # --- the audit trail
    def append_events(self, tenant_id: str, trip_id: str, first_position: int, events: Sequence[AuditEvent]) -> None:
        if any(event.tenant_id != tenant_id or event.trip_id != trip_id for event in events):
            raise ValueError("every event must belong to this tenant and this trip")
        if first_position < 0:
            raise ValueError("a position cannot be negative")
        texts = [json.dumps(_stored(event, f"event {event.event_id}")) for event in events]
        with self._lock:
            if events and (tenant_id, trip_id) not in self._trips:
                raise RecordConflict("the trip is not on record")
            stored = list(self._events.get((tenant_id, trip_id), []))  # a copy: all of them are added, or none
            if first_position > len(stored):
                raise RecordConflict(f"trip {trip_id} has no event at position {len(stored)} yet")
            ids = [json.loads(text)["event_id"] for text in stored]
            for position, (event, text) in enumerate(zip(events, texts), start=first_position):
                if position < len(stored):
                    if AuditEvent.model_validate_json(stored[position]) != event:
                        raise RecordConflict(f"trip {trip_id} already has another event at position {position}")
                    continue
                if position > len(stored):
                    raise RecordConflict(f"trip {trip_id} has no event at position {len(stored)} yet")
                if event.event_id in ids or any(event.event_id == json.loads(t)["event_id"] for (tenant, _), ts in self._events.items() if tenant == tenant_id for t in ts):
                    raise RecordConflict(f"an event of trip {trip_id} is already recorded at another position")
                stored.append(text)
                ids.append(event.event_id)
            self._events[(tenant_id, trip_id)] = stored

    def recorded_events(self, tenant_id: str, trip_id: str) -> int:
        with self._lock:
            return len(self._events.get((tenant_id, trip_id), []))

    def audit_trail(self, tenant_id: str, trip_id: str) -> tuple[AuditEvent, ...]:
        with self._lock:
            texts = list(self._events.get((tenant_id, trip_id), []))
        return tuple(AuditEvent.model_validate_json(text) for text in texts)

    # --- verifier reports
    def put_report(self, report: VerificationReport) -> None:
        text = json.dumps(_stored(report, f"report {report.report_id}"))
        with self._lock:
            if (report.tenant_id, report.trip_id) not in self._trips:
                raise RecordConflict("the trip is not on record")
            there = self._reports.setdefault((report.tenant_id, report.report_id), text)
            if VerificationReport.model_validate_json(there) != report:
                raise RecordConflict(f"another report is stored as {report.report_id}")

    def verification_reports(self, tenant_id: str, trip_id: str) -> tuple[VerificationReport, ...]:
        with self._lock:
            reports = [VerificationReport.model_validate_json(text) for (tenant, _), text in self._reports.items() if tenant == tenant_id]
        return tuple(sorted((r for r in reports if r.trip_id == trip_id), key=lambda r: (r.verified_at, r.report_id)))


# ------------------------------------------------------------ which store
logger = logging.getLogger(__name__)


def records_from_env() -> TripRecords:
    """The store for this process: Postgres when DATABASE_URL is set, else in memory.
    In memory is for tests, the demo script and Studio on a developer's machine, where losing
    the records with the process is acceptable. The service (api.py) does not call this without a
    database: it refuses to start."""
    if os.environ.get("DATABASE_URL", "").strip():
        import db

        return PostgresTripRecords(db.records_pool(), db.lock_pool())
    logger.warning("DATABASE_URL is not set: trip records are kept in memory and are lost when this process ends")
    return MemoryTripRecords()
