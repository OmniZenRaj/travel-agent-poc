"""The store of record's contract. Every test here runs against both stores: the one in memory
(always) and Postgres (`uv run pytest -m db`). If the two ever disagree, one of them is wrong."""

import datetime as dt
import itertools

import pytest

from approval import open_approval
from audit import audit_event
from domain_models import (
    APPROVAL_TRANSITIONS,
    Actor,
    ApprovalDecision,
    ApprovalRecord,
    CheckResult,
    FlightSearchRun,
    TripDraft,
    TripRecord,
    VerificationReport,
)
from policy import evaluate, policy_for
from domain_models import ApprovalAnswer
from records import MemoryTripRecords, RecordConflict
from seed import EXAMPLE, GLOBEX, POLICY_GROUPS, WORKERS
from tests.conftest import NOW, make_offer
from tests.db_fixtures import ClockedPostgresTripRecords, app_pool, database, lock_pool  # noqa: F401  (fixtures)

SAM = WORKERS["W-1001"]
DEFAULT = policy_for(SAM, NOW.date(), POLICY_GROUPS)
STATUSES = sorted(APPROVAL_TRANSITIONS)


class Clock:
    """The store's clock, which a test can move. (In service, Postgres uses its own.)"""

    def __init__(self):
        self.now = NOW + dt.timedelta(minutes=1)

    def __call__(self) -> dt.datetime:
        return self.now


@pytest.fixture(params=["memory", pytest.param("postgres", marks=pytest.mark.db)])
def store(request):
    clock = Clock()
    if request.param == "memory":
        made = MemoryTripRecords(now=clock)
    else:
        made = ClockedPostgresTripRecords(request.getfixturevalue("app_pool"), request.getfixturevalue("lock_pool"), clock)
    made.clock = clock
    return made


def open_in(store, record: ApprovalRecord) -> ApprovalRecord:
    """Open an approval, putting its trip on record first if it is not there."""
    if store.trip(record.tenant_id, record.snapshot.trip_id) is None:
        store.open_trip(a_trip(record.snapshot.trip_id))
    return store.open_approval(record)


def the_answer(record: ApprovalRecord, **changes) -> dict:
    return ApprovalAnswer(snapshot_id=record.snapshot_id, offer_fingerprint=record.snapshot.offer_fingerprint, approved=True).model_dump() | changes


def a_trip(trip_id="trip_1", tenant=EXAMPLE, owner="W-1001", participants=("W-1001", "W-1000"), created_at=NOW) -> TripRecord:
    return TripRecord(tenant_id=tenant, trip_id=trip_id, owner_id=owner, participants=participants, created_at=created_at)


def an_approval(trip_id="trip_1", price="600.00", offer_id="off_1") -> ApprovalRecord:
    offer = make_offer(offer_id=offer_id, price=price)
    snapshot, request = open_approval(trip_id, SAM, offer, evaluate(offer, DEFAULT, booked_on=NOW.date()), ("W-1000",), NOW, pick_id=f"pick_{offer_id}")
    return ApprovalRecord(tenant_id=EXAMPLE, snapshot=snapshot, request=request, offer=offer)


def a_decision(record: ApprovalRecord, approved=True, comment=None, minutes=5) -> ApprovalDecision:
    return ApprovalDecision(
        tenant_id=record.tenant_id,
        snapshot_id=record.snapshot_id,
        offer_fingerprint=record.snapshot.offer_fingerprint,
        approver_id="W-1000",
        approved=approved,
        comment=comment,
        decided_at=NOW + dt.timedelta(minutes=minutes),
    )


def events(n: int, trip_id="trip_1", tenant=EXAMPLE, start=0):
    actor = Actor(kind="worker", actor_id="W-1001")
    return [audit_event(tenant, actor, trip_id, "offer_selected", f"off_{i}", now=NOW, note=f"event {i}") for i in range(start, start + n)]


def a_report(report_id="rep_1", trip_id="trip_1", text="Vancouver to Toronto") -> VerificationReport:
    draft = TripDraft(origin="YVR", destination="YYZ", date=dt.date(2026, 11, 17), one_way=True)
    run = FlightSearchRun(draft=draft, status="needs_input", problems=("return date",), policy_id="DEFAULT", policy_effective_from=dt.date(2026, 1, 1), rules_fingerprint="f", evaluated_on=NOW.date())
    return VerificationReport(
        tenant_id=EXAMPLE,
        report_id=report_id,
        trip_id=trip_id,
        verified_at=NOW,
        run=run,
        conversation=({"speaker": "traveler", "text": text},),
        today=NOW.date(),
        expected=(("intake.complete", "request"),),
        results=(CheckResult(check="intake.complete", subject="request", outcome="passed"),),
        catalogue_version="test",
        bands=(0.3, 0.7),
    )


# ------------------------------------------------------------ what is stored is read back
def test_a_trip_is_read_back_and_found_by_who_takes_part(store):
    older = store.open_trip(a_trip("trip_old", created_at=NOW - dt.timedelta(days=1)))
    newer = store.open_trip(a_trip("trip_new"))
    store.open_trip(a_trip("trip_priya", owner="W-1000", participants=("W-1000",)))

    assert store.trip(EXAMPLE, "trip_old") == older and store.trip(EXAMPLE, "trip_missing") is None
    assert store.trips_for(EXAMPLE, "W-1001") == (newer, older)  # newest first
    assert [t.trip_id for t in store.trips_for(EXAMPLE, "W-1000")] == ["trip_new", "trip_priya", "trip_old"]
    assert store.trips_for(EXAMPLE, "W-2001") == ()


def test_a_trip_id_is_used_once_across_all_tenants(store):
    """A trip's id is its thread's id, and thread state has no tenant."""
    store.open_trip(a_trip("trip_1"))
    for tenant, owner in ((EXAMPLE, "W-1001"), (GLOBEX, "G-7001")):
        with pytest.raises(RecordConflict):
            store.open_trip(a_trip("trip_1", tenant=tenant, owner=owner, participants=(owner,)))


def test_an_approval_is_read_back_whole_with_its_offer(store):
    record = open_in(store, an_approval())
    found = store.approval(EXAMPLE, record.snapshot_id)
    assert found == record
    assert found.offer.price == record.offer.price and str(found.snapshot.total.amount) == "600.00"  # money as it was, not a float
    assert found.request.respond_by == record.request.respond_by and found.request.respond_by.tzinfo is not None
    assert store.approval(EXAMPLE, "snap_missing") is None


def test_opening_the_same_approval_again_returns_the_first(store):
    """A node that is retried opens it again, a moment later."""
    first = open_in(store, an_approval())
    later = first.model_copy(update={"request": first.request.model_copy(update={"requested_at": NOW + dt.timedelta(seconds=30)})})
    assert store.open_approval(later) == first


def test_a_different_approval_under_the_same_id_is_a_conflict(store):
    first = open_in(store, an_approval())
    other = an_approval(price="999.00")
    forged = ApprovalRecord(
        tenant_id=EXAMPLE,
        snapshot=other.snapshot.model_copy(update={"snapshot_id": first.snapshot_id}),
        request=other.request.model_copy(update={"snapshot_id": first.snapshot_id}),
        offer=other.offer,
    )
    with pytest.raises(RecordConflict):
        store.open_approval(forged)
    assert store.approval(EXAMPLE, first.snapshot_id) == first


def test_an_approval_is_opened_pending_only(store):
    record = an_approval()
    store.open_trip(a_trip())
    decided = record.model_copy(update={"request": record.request.model_copy(update={"status": "approved"}), "decision": a_decision(record)})
    with pytest.raises(ValueError, match="opened pending"):
        store.open_approval(decided)


# ------------------------------------------------------------ an approval's status
def _at(store, status: str) -> ApprovalRecord:
    """An approval brought to `status` by allowed moves."""
    record = open_in(store, an_approval(offer_id=f"off_{status}", trip_id=f"trip_{status}"))
    path = {"pending": [], "approved": ["approved"], "rejected": ["rejected"], "expired": ["expired"], "cancelled": ["cancelled"]}[status]
    for to in path:
        decision = a_decision(record, approved=to == "approved") if to in ("approved", "rejected") else None
        record, applied = store.move_approval(EXAMPLE, record.snapshot_id, to, actor_id="W-1000", decision=decision)
        assert applied
    return record


@pytest.mark.parametrize(("start", "to"), [(a, b) for a, b in itertools.product(STATUSES, STATUSES) if a != "consumed" and b != "consumed"])
def test_an_approval_moves_only_the_ways_it_may(store, start, to):
    before = _at(store, start)
    decision = a_decision(before, approved=to == "approved", minutes=9) if to in ("approved", "rejected") else None
    after, applied = store.move_approval(EXAMPLE, before.snapshot_id, to, actor_id="W-1001", decision=decision)
    assert applied is (to in APPROVAL_TRANSITIONS[start])
    if applied:
        assert after.request.status == to
    else:
        assert after == before  # told how it stands, not an error, and nothing changed
    assert store.approval(EXAMPLE, before.snapshot_id) == after


def test_a_decision_is_written_once_and_the_first_stands(store):
    record = open_in(store, an_approval())
    first = a_decision(record, approved=True, comment="fine")
    approved, applied = store.move_approval(EXAMPLE, record.snapshot_id, "approved", actor_id="W-1000", decision=first)
    assert applied and approved.decision == first

    again, applied = store.move_approval(EXAMPLE, record.snapshot_id, "rejected", actor_id="W-1000", decision=a_decision(record, approved=False, minutes=6))
    assert not applied and again == approved
    # The same answer sent again (a retry, later by the clock): not applied, and the original stands.
    retried, applied = store.move_approval(EXAMPLE, record.snapshot_id, "approved", actor_id="W-1000", decision=a_decision(record, approved=True, minutes=7))
    assert not applied and retried.decision == first and retried.decision.decided_at == first.decided_at


@pytest.mark.parametrize("closed_by", ["cancelled", "expired"])
def test_closing_an_approved_approval_keeps_the_decision(store, closed_by):
    record = _at(store, "approved")
    closed, applied = store.move_approval(EXAMPLE, record.snapshot_id, closed_by, actor_id="W-1001")
    assert applied and closed.request.status == closed_by
    assert closed.decision == record.decision and closed.decision.approved  # it was approved, then closed


def test_a_move_needs_its_decision_and_nothing_else_does(store):
    record = open_in(store, an_approval())
    with pytest.raises(ValueError):
        store.move_approval(EXAMPLE, record.snapshot_id, "approved", actor_id="W-1000")
    with pytest.raises(ValueError):
        store.move_approval(EXAMPLE, record.snapshot_id, "cancelled", actor_id="W-1001", decision=a_decision(record))
    with pytest.raises(ValueError):
        store.move_approval(EXAMPLE, record.snapshot_id, "rejected", actor_id="W-1000", decision=a_decision(record, approved=True))
    with pytest.raises(ValueError, match="booking"):
        store.move_approval(EXAMPLE, record.snapshot_id, "consumed", actor_id="W-1001")
    with pytest.raises(LookupError):
        store.move_approval(EXAMPLE, "snap_missing", "cancelled", actor_id="W-1001")
    assert store.approval(EXAMPLE, record.snapshot_id) == record


def test_what_waits_for_an_approver_is_the_pending_ones_soonest_first(store):
    soon = open_in(store, an_approval(offer_id="soon", trip_id="t_soon"))
    done = _at(store, "approved")
    assert store.pending_approvals(EXAMPLE, "W-1000") == (soon,)
    assert done.snapshot_id not in [r.snapshot_id for r in store.pending_approvals(EXAMPLE, "W-1000")]
    assert store.pending_approvals(EXAMPLE, "W-1001") == () and store.pending_approvals(EXAMPLE, "W-2001") == ()


# ------------------------------------------------------------ the audit trail
def test_events_are_kept_in_the_trips_own_order_even_when_the_clock_ties(store):
    store.open_trip(a_trip())
    made = events(5)  # all at the same instant
    store.append_events(EXAMPLE, "trip_1", 0, made[:3])
    store.append_events(EXAMPLE, "trip_1", 3, made[3:])
    assert store.audit_trail(EXAMPLE, "trip_1") == tuple(made) and store.recorded_events(EXAMPLE, "trip_1") == 5
    assert store.audit_trail(EXAMPLE, "trip_other") == () and store.recorded_events(EXAMPLE, "trip_other") == 0


def test_appending_events_again_stores_them_once(store):
    store.open_trip(a_trip())
    made = events(4)
    store.append_events(EXAMPLE, "trip_1", 0, made[:3])
    store.append_events(EXAMPLE, "trip_1", 0, made)  # a relay that was interrupted and starts over
    store.append_events(EXAMPLE, "trip_1", 2, made[2:])
    assert store.audit_trail(EXAMPLE, "trip_1") == tuple(made)


def test_another_event_at_a_recorded_position_is_a_conflict_and_stores_nothing(store):
    store.open_trip(a_trip())
    made = events(3)
    store.append_events(EXAMPLE, "trip_1", 0, made)
    other = events(2, start=10)
    with pytest.raises(RecordConflict):
        store.append_events(EXAMPLE, "trip_1", 2, other)  # position 2 holds another event
    with pytest.raises(RecordConflict):
        store.append_events(EXAMPLE, "trip_1", 3, [other[0], made[0]])  # the second is already at position 0
    assert store.audit_trail(EXAMPLE, "trip_1") == tuple(made)  # all of a batch is stored, or none


def test_an_event_with_a_recorded_id_and_other_content_is_a_conflict(store):
    store.open_trip(a_trip())
    made = events(2)
    store.append_events(EXAMPLE, "trip_1", 0, made)
    changed = made[1].model_copy(update={"detail": (("note", "rewritten"),)})
    with pytest.raises(RecordConflict):
        store.append_events(EXAMPLE, "trip_1", 0, [made[0], changed])
    assert store.audit_trail(EXAMPLE, "trip_1") == tuple(made)


def test_events_cannot_be_appended_past_the_end(store):
    store.open_trip(a_trip())
    with pytest.raises(RecordConflict, match="no event at position 0"):
        store.append_events(EXAMPLE, "trip_1", 3, events(1))
    with pytest.raises(RecordConflict, match="no event at position 0"):
        store.append_events(EXAMPLE, "trip_1", 3, [])  # nothing to add, and still not a place that exists
    with pytest.raises(ValueError):
        store.append_events(EXAMPLE, "trip_1", -1, events(1))
    assert store.recorded_events(EXAMPLE, "trip_1") == 0


def test_events_and_reports_belong_to_a_trip_that_is_on_record(store):
    with pytest.raises(RecordConflict, match="not on record"):
        store.append_events(EXAMPLE, "trip_nowhere", 0, events(1, trip_id="trip_nowhere"))
    with pytest.raises(RecordConflict, match="not on record"):
        store.put_report(a_report(trip_id="trip_nowhere"))


def test_an_event_belongs_to_the_trip_and_tenant_it_is_appended_to(store):
    with pytest.raises(ValueError):
        store.append_events(EXAMPLE, "trip_1", 0, events(1, trip_id="trip_2"))
    with pytest.raises(ValueError):
        store.append_events(EXAMPLE, "trip_1", 0, events(1, tenant=GLOBEX))


# ------------------------------------------------------------ verifier reports
def test_a_report_is_read_back_and_stored_once(store):
    store.open_trip(a_trip())
    store.open_trip(a_trip("trip_2"))
    report = a_report()
    store.put_report(report)
    store.put_report(report)
    store.put_report(a_report("rep_2", trip_id="trip_2"))
    with pytest.raises(RecordConflict, match="another report"):
        store.put_report(a_report(text="something else was said"))  # the same id, another report
    assert store.verification_reports(EXAMPLE, "trip_1") == (report,)
    assert store.verification_reports(EXAMPLE, "trip_1")[0].today == NOW.date()  # a date comes back a date


# ------------------------------------------------------------ tenancy
def test_another_tenant_reads_nothing_and_changes_nothing(store):
    record = open_in(store, an_approval())
    store.append_events(EXAMPLE, "trip_1", 0, events(2))
    store.put_report(a_report())

    assert store.trip(GLOBEX, "trip_1") is None and store.trips_for(GLOBEX, "W-1001") == ()
    assert store.approval(GLOBEX, record.snapshot_id) is None and store.pending_approvals(GLOBEX, "W-1000") == ()
    assert store.audit_trail(GLOBEX, "trip_1") == () and store.recorded_events(GLOBEX, "trip_1") == 0
    assert store.verification_reports(GLOBEX, "trip_1") == ()
    with pytest.raises(LookupError):
        store.move_approval(GLOBEX, record.snapshot_id, "cancelled", actor_id="G-7001")
    assert store.approvals_for_trip(GLOBEX, "trip_1") == ()
    assert store.answer_approval(GLOBEX, record.snapshot_id, the_answer(record), approver_id="W-1000", approver_tenant=GLOBEX).outcome == "missing"
    with pytest.raises(ValueError):
        store.append_events(GLOBEX, "trip_1", 2, events(1, start=5))  # this tenant's events, sent as another's
    assert store.approval(EXAMPLE, record.snapshot_id) == record and len(store.audit_trail(EXAMPLE, "trip_1")) == 2


# ------------------------------------------------------------ one run at a time
def test_a_trip_has_one_run_at_a_time(store):
    with store.run_lock(EXAMPLE, "trip_1") as mine:
        assert mine
        with store.run_lock(EXAMPLE, "trip_1") as second:
            assert not second  # told so at once; it does not wait
        with store.run_lock(EXAMPLE, "trip_2") as another_trip, store.run_lock(GLOBEX, "trip_1") as another_tenant:
            assert another_trip and another_tenant
    with store.run_lock(EXAMPLE, "trip_1") as after:
        assert after  # let go when the run ended


def test_a_run_that_fails_lets_go_of_its_trip(store):
    with pytest.raises(RuntimeError):
        with store.run_lock(EXAMPLE, "trip_1") as mine:
            assert mine
            raise RuntimeError("the run failed")
    with store.run_lock(EXAMPLE, "trip_1") as after:
        assert after


# ------------------------------------------------------------ an approver's answer
def test_an_answer_is_settled_by_the_store_in_one_step(store):
    record = open_in(store, an_approval())
    answered = store.answer_approval(EXAMPLE, record.snapshot_id, the_answer(record, comment="fine"), approver_id="W-1000", approver_tenant=EXAMPLE)
    assert answered.outcome == "decided" and answered.problems == ()
    assert answered.record.request.status == "approved" and answered.record == store.approval(EXAMPLE, record.snapshot_id)
    decision = answered.record.decision
    assert (decision.approver_id, decision.approved, decision.comment, decision.decided_at) == ("W-1000", True, "fine", store.clock.now)  # the store's clock


def test_a_rejection_is_recorded_too(store):
    record = open_in(store, an_approval())
    answered = store.answer_approval(EXAMPLE, record.snapshot_id, the_answer(record, approved=False, comment="too dear"), approver_id="W-1000", approver_tenant=EXAMPLE)
    assert (answered.outcome, answered.record.request.status, answered.record.decision.approved) == ("decided", "rejected", False)


@pytest.mark.parametrize(
    ("who", "tenant", "changes", "problem"),
    [
        ("W-1001", EXAMPLE, {}, "approver is not on this request"),  # the traveler
        ("W-2001", EXAMPLE, {}, "approver is not on this request"),
        ("W-1000", EXAMPLE, {"offer_fingerprint": "another"}, "different content"),
        ("W-1000", EXAMPLE, {"snapshot_id": "snap_other"}, "different snapshot"),
    ],
)
def test_an_answer_that_does_not_count_is_refused_and_the_approval_stays_pending(store, who, tenant, changes, problem):
    record = open_in(store, an_approval())
    answered = store.answer_approval(EXAMPLE, record.snapshot_id, the_answer(record, **changes), approver_id=who, approver_tenant=tenant)
    assert answered.outcome == "refused" and any(problem in p for p in answered.problems)
    assert answered.record == record == store.approval(EXAMPLE, record.snapshot_id)


@pytest.mark.parametrize("sent", ["yes", None, {"approved": True}, ["x"]])
def test_an_answer_that_cannot_be_read_is_refused(store, sent):
    record = open_in(store, an_approval())
    answered = store.answer_approval(EXAMPLE, record.snapshot_id, sent, approver_id="W-1000", approver_tenant=EXAMPLE)
    assert (answered.outcome, answered.problems) == ("refused", ("the answer could not be read",))


def test_an_answer_at_or_after_the_deadline_expires_the_approval_by_the_stores_clock(store):
    record = open_in(store, an_approval())
    store.clock.now = record.request.respond_by  # on the deadline is late
    answered = store.answer_approval(EXAMPLE, record.snapshot_id, the_answer(record), approver_id="W-1000", approver_tenant=EXAMPLE)
    assert answered.outcome == "expired" and answered.record.request.status == "expired" and answered.record.decision is None
    assert store.approval(EXAMPLE, record.snapshot_id).request.status == "expired"


def test_the_same_answer_sent_again_is_a_replay_and_another_is_told_it_is_closed(store):
    record = open_in(store, an_approval())
    first = store.answer_approval(EXAMPLE, record.snapshot_id, the_answer(record, comment="fine"), approver_id="W-1000", approver_tenant=EXAMPLE)
    store.clock.now += dt.timedelta(minutes=7)

    again = store.answer_approval(EXAMPLE, record.snapshot_id, the_answer(record, comment="fine"), approver_id="W-1000", approver_tenant=EXAMPLE)
    assert again.outcome == "replayed" and again.record == first.record  # the first time's decision, at the first time
    other = store.answer_approval(EXAMPLE, record.snapshot_id, the_answer(record, approved=False), approver_id="W-1000", approver_tenant=EXAMPLE)
    assert other.outcome == "closed" and other.record == first.record
    stranger = store.answer_approval(EXAMPLE, record.snapshot_id, the_answer(record), approver_id="W-2001", approver_tenant=EXAMPLE)
    assert stranger.outcome == "closed"  # not a replay: it was not their answer
    assert store.answer_approval(EXAMPLE, "snap_missing", the_answer(record), approver_id="W-1000", approver_tenant=EXAMPLE).outcome == "missing"


def test_an_answer_to_a_cancelled_approval_changes_nothing(store):
    record = open_in(store, an_approval())
    store.move_approval(EXAMPLE, record.snapshot_id, "cancelled", actor_id="W-1001")
    answered = store.answer_approval(EXAMPLE, record.snapshot_id, the_answer(record), approver_id="W-1000", approver_tenant=EXAMPLE)
    assert answered.outcome == "closed" and answered.record.request.status == "cancelled" and answered.record.decision is None


# ------------------------------------------------------------ an approval belongs to a trip on record
def test_a_request_id_belongs_to_one_approval(store):
    first = open_in(store, an_approval(offer_id="a"))
    other = an_approval(offer_id="b")
    reused = ApprovalRecord(tenant_id=EXAMPLE, snapshot=other.snapshot, request=other.request.model_copy(update={"request_id": first.request.request_id}), offer=other.offer)
    with pytest.raises(RecordConflict, match="request"):
        store.open_approval(reused)


def test_an_approver_signed_in_to_another_tenant_is_not_this_approvals_approver(store):
    """The same worker id under another tenant's token. The tenant comes from the token."""
    record = open_in(store, an_approval())
    answered = store.answer_approval(EXAMPLE, record.snapshot_id, the_answer(record), approver_id="W-1000", approver_tenant=GLOBEX)
    assert answered.outcome == "refused" and "request, snapshot and decision are not in the same tenant" in answered.problems
    assert store.approval(EXAMPLE, record.snapshot_id) == record


def test_an_approval_needs_its_trip_on_record_as_the_travelers(store):
    with pytest.raises(RecordConflict, match="not on record"):
        store.open_approval(an_approval())  # no such trip
    store.open_trip(a_trip("trip_1", owner="W-1000", participants=("W-1000",)))
    with pytest.raises(RecordConflict, match="not on record"):
        store.open_approval(an_approval())  # someone else's trip


def test_a_trips_approvals_are_listed_oldest_first(store):
    first = open_in(store, an_approval(offer_id="a"))
    second = open_in(store, an_approval(offer_id="b"))
    open_in(store, an_approval(offer_id="c", trip_id="trip_other"))
    assert store.approvals_for_trip(EXAMPLE, "trip_1") == (first, second) and store.approvals_for_trip(EXAMPLE, "trip_none") == ()


# ------------------------------------------------------------ what cannot be stored
def test_text_with_a_nul_character_is_refused_and_says_where(store):
    store.open_trip(a_trip())
    with pytest.raises(ValueError, match=r"conversation\[0\]\.text.*NUL"):
        store.put_report(a_report(text="Vancouver\x00 to Toronto"))
    record = an_approval()
    with pytest.raises(ValueError, match="NUL"):
        store.move_approval(EXAMPLE, open_in(store, record).snapshot_id, "rejected", actor_id="W-1000", decision=a_decision(record, approved=False, comment="no\x00"))
    assert store.verification_reports(EXAMPLE, "trip_1") == () and store.approval(EXAMPLE, record.snapshot_id).request.status == "pending"
