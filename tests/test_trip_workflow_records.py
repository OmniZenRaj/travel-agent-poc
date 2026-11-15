"""The graph and the store of record: the store decides, and the graph reports what it said.
In memory here (the same store rules run against Postgres in tests/test_records.py, and the whole
flow on Postgres in tests/test_trip_service.py)."""

import datetime as dt

import pytest
from langgraph.runtime import Runtime

import trip_workflow
from domain_models import ApprovalDecision
from records import RecordsUnavailable
from seed import EXAMPLE
from tests.conftest import NOW
from tests.test_trip_workflow_approval import DANA, PRIYA, SAM, flow  # noqa: F401  (fixture)


def stored(flow):
    return flow.records.approval(EXAMPLE, flow.values["approval"].snapshot_id)


def decision_by(flow, approver="W-1000", approved=True, comment=None) -> ApprovalDecision:
    snapshot = flow.values["approval"]
    return ApprovalDecision(
        tenant_id=EXAMPLE,
        snapshot_id=snapshot.snapshot_id,
        offer_fingerprint=snapshot.offer_fingerprint,
        approver_id=approver,
        approved=approved,
        comment=comment,
        decided_at=flow.now,
    )


class Unreachable:
    """A store that cannot be reached, until it can."""

    def __init__(self, real):
        self.real, self.down = real, True

    def __getattr__(self, name):
        if self.down:
            def unavailable(*args, **kwargs):
                raise RecordsUnavailable("OperationalError")

            return unavailable
        return getattr(self.real, name)


# ------------------------------------------------------------ the store holds the approval
def test_the_store_holds_the_approval_with_its_offer_and_then_the_decision(flow):
    flow.to_approval()
    record = stored(flow)
    assert record.request.status == "pending" and record.decision is None
    assert record.offer == flow.offers[1] and record.snapshot == flow.values["approval"]
    assert flow.records.pending_approvals(EXAMPLE, "W-1000") == (record,)

    flow.now = NOW + dt.timedelta(minutes=5)
    flow.answer(flow.approval(comment="fine"), PRIYA)
    record = stored(flow)
    assert record.request.status == "approved" and record.decision == flow.values["approval_decision"]
    assert (record.decision.approver_id, record.decision.comment) == ("W-1000", "fine")
    assert flow.records.pending_approvals(EXAMPLE, "W-1000") == ()
    assert [(a, b, who) for a, b, who, _ in flow.records.transitions(EXAMPLE, record.snapshot_id)] == [(None, "pending", "W-1001"), ("pending", "approved", "W-1000")]


def test_the_step_that_opens_an_approval_can_run_twice_and_opens_one(flow):
    """What a retry after a crash does: the same state in, the same approval out."""
    flow.say("Vancouver to Toronto on November 17, one way")
    flow.answer({"offer_id": "over"}, SAM)
    first = flow.values["approval"]
    state = trip_workflow.TripState.model_validate(flow.values | {"approval": None, "approval_request": None})  # as it was before the step

    flow.now = NOW + dt.timedelta(seconds=40)
    again = trip_workflow.request_approval(state, Runtime(context=SAM)).update
    assert again["approval"] == first and again["approval_request"].requested_at == NOW  # the one opened the first time
    assert len(flow.records.pending_approvals(EXAMPLE, "W-1000")) == 1


def test_a_refused_answer_changes_nothing_in_the_store(flow):
    flow.to_approval()
    for who in (SAM, DANA):
        flow.answer(flow.approval(), who)
    assert stored(flow).request.status == "pending" and len(flow.records.transitions(EXAMPLE, stored(flow).snapshot_id)) == 1


# ------------------------------------------------------------ when the store and the thread differ
def test_an_answer_to_an_approval_someone_else_already_decided_is_told_so(flow):
    """Two answers at once: the store took the other one. This thread's reply and state say what
    the store says, not what this answer wanted."""
    flow.to_approval()
    flow.records.move_approval(EXAMPLE, stored(flow).snapshot_id, "approved", actor_id="W-1000", decision=decision_by(flow, comment="first"))

    out = flow.answer(flow.approval(approved=False, comment="second"), PRIYA)
    assert "__interrupt__" not in out and flow.waiting_at == ()
    assert flow.values["approval_request"].status == "approved" and flow.values["approval_decision"].comment == "first"
    assert flow.values["messages"][-1].text == "This approval was already approved by Priya Nair, so the answer changed nothing."
    assert not flow.events("approval_decided")
    assert dict(flow.events("approval_decision_refused")[-1].detail)["reason"] == "the approval was already approved by Priya Nair"
    assert stored(flow).decision.comment == "first"


def test_an_answer_that_was_recorded_and_then_lost_is_sent_again_and_counted_once(flow):
    """The store took the answer and the run died before the thread was saved. The approver's
    client sends it again, later: one decision, with the time it was first recorded."""
    flow.to_approval()
    flow.now = NOW + dt.timedelta(minutes=2)
    first = decision_by(flow, comment="fine")
    flow.records.move_approval(EXAMPLE, stored(flow).snapshot_id, "approved", actor_id="W-1000", decision=first)
    assert flow.values["approval_request"].status == "pending" and flow.waiting_at == ("decide_approval",)  # the thread never heard

    flow.now = NOW + dt.timedelta(minutes=9)
    flow.answer(flow.approval(comment="fine"), PRIYA)
    assert flow.values["approval_request"].status == "approved" and flow.values["approval_decision"] == first
    (decided,) = flow.events("approval_decided")
    assert decided.occurred_at == first.decided_at
    assert flow.values["messages"][-1].text.startswith("Priya Nair approved")
    assert len(flow.records.transitions(EXAMPLE, stored(flow).snapshot_id)) == 2  # opened, approved: once


def test_an_answer_to_an_approval_the_traveler_cancelled_elsewhere_is_told_so(flow):
    flow.to_approval()
    flow.records.move_approval(EXAMPLE, stored(flow).snapshot_id, "cancelled", actor_id="W-1001")
    flow.answer(flow.approval(), PRIYA)
    assert flow.values["approval_request"].status == "cancelled" and flow.values["approval_decision"] is None and flow.waiting_at == ()
    assert "already cancelled by the traveler" in flow.values["messages"][-1].text


def test_an_approval_the_store_has_no_record_of_is_not_decided(flow):
    flow.to_approval()
    flow.records._approvals.clear()  # the store lost it (a memory store restarted)
    flow.answer(flow.approval(), PRIYA)
    assert flow.values["approval_request"].status == "pending" and flow.waiting_at == ("decide_approval",)
    assert dict(flow.events("approval_decision_refused")[-1].detail)["reason"] == "there is no record of this approval"


# ------------------------------------------------------------ when the store cannot be reached
def test_with_the_store_down_an_answer_is_refused_and_the_trip_still_waits(flow, monkeypatch):
    flow.to_approval()
    down = Unreachable(flow.records)
    monkeypatch.setattr(trip_workflow, "get_records", lambda: down)

    out = flow.answer(flow.approval(), PRIYA)  # refused, not raised: a paused step may not raise
    assert "__interrupt__" in out and flow.waiting_at == ("decide_approval",)
    assert flow.values["approval_request"].status == "pending"
    assert "could not be reached" in dict(flow.events("approval_decision_refused")[-1].detail)["reason"]

    down.down = False
    flow.answer(flow.approval(), PRIYA)
    assert flow.values["approval_request"].status == "approved" and stored(flow).request.status == "approved"


def test_with_the_store_down_a_travelers_new_message_fails_before_anything_changes(flow, monkeypatch):
    flow.to_approval()
    before = flow.values
    down = Unreachable(flow.records)
    monkeypatch.setattr(trip_workflow, "get_records", lambda: down)

    with pytest.raises(RecordsUnavailable):
        flow.say("Make it the 18th")
    assert flow.drafts_read == 1  # the model was not called
    assert flow.values["approval_request"] == before["approval_request"] and stored(flow).request.status == "pending"

    down.down = False
    flow.say("Make it the 18th")
    assert flow.values["approval_request"].status == "cancelled" and stored(flow).request.status == "cancelled"


def test_with_the_store_down_a_pick_is_not_sent_for_approval(flow, monkeypatch):
    flow.say("Vancouver to Toronto on November 17, one way")
    down = Unreachable(flow.records)
    monkeypatch.setattr(trip_workflow, "get_records", lambda: down)
    flow.answer({"offer_id": "over"}, SAM)
    assert flow.values["approval_request"] is None and flow.waiting_at == ()
    assert dict(flow.events("approval_not_requested")[0].detail)["reason"] == "the approval could not be recorded"
    assert "could not record" in flow.values["messages"][-1].text


def test_an_answer_the_store_cannot_hold_is_refused_not_raised(flow):
    flow.to_approval()
    flow.answer(flow.approval(comment="fine\x00"), PRIYA)
    assert flow.values["approval_request"].status == "pending" and flow.waiting_at == ("decide_approval",)
    assert dict(flow.events("approval_decision_refused")[-1].detail)["reason"] == "the answer could not be recorded"
    flow.answer(flow.approval(comment="fine"), PRIYA)
    assert stored(flow).request.status == "approved"


# ------------------------------------------------------------ closing an approval
@pytest.mark.parametrize("answered", [False, True])
def test_the_travelers_new_message_closes_the_stored_approval_even_when_the_model_then_fails(flow, monkeypatch, answered):
    flow.to_approval()
    if answered:
        flow.answer(flow.approval(comment="fine"), PRIYA)
    snapshot_id = stored(flow).snapshot_id

    class Down:
        def invoke(self, messages):
            raise RuntimeError("model unavailable")

    monkeypatch.setattr(trip_workflow, "extractor", Down())
    with pytest.raises(RuntimeError):
        flow.say("Make it the 18th")

    record = flow.records.approval(EXAMPLE, snapshot_id)
    assert record.request.status == "cancelled"  # in the store of record, before the model was called
    if answered:  # it was approved, then cancelled: the answer stays on the record
        assert record.decision.approved and record.decision.comment == "fine"
        assert [to for _, to, _, _ in flow.records.transitions(EXAMPLE, snapshot_id)] == ["pending", "approved", "cancelled"]


def test_a_late_answer_expires_the_stored_approval(flow):
    flow.to_approval()
    flow.now = flow.offers[1].expires_at
    flow.answer(flow.approval(), PRIYA)
    assert stored(flow).request.status == "expired" and stored(flow).decision is None


def test_an_approval_closed_in_the_store_is_not_closed_again_by_the_travelers_message(flow):
    """The thread still thinks it is pending; the store says it lapsed. The state takes the store's
    word, and the trail records what the store says once: it was not cancelled now."""
    flow.to_approval()
    snapshot_id = stored(flow).snapshot_id
    flow.records.move_approval(EXAMPLE, snapshot_id, "expired", actor_id="W-1000")
    flow.say("Make it the 18th")
    assert flow.values["approval_request"].status == "expired" and stored_as(flow, snapshot_id) == "expired"
    assert not flow.events("approval_cancelled") and [e.subject_id for e in flow.events("approval_expired")] == [snapshot_id]
    flow.say("Or the 19th")
    assert len(flow.events("approval_expired")) == 1  # said once


def stored_as(flow, snapshot_id):
    return flow.records.approval(EXAMPLE, snapshot_id).request.status


def test_a_cancel_that_reached_the_store_before_the_step_failed_is_still_put_in_the_trail(flow, monkeypatch):
    """The store took the cancel, then could not be reached, so the step failed. On the next try
    the approval is already cancelled: the trail must record it all the same, once."""
    flow.to_approval()
    snapshot_id = stored(flow).snapshot_id
    real = flow.records.approvals_for_trip
    calls = {"n": 0}

    def fails_after_the_move(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:  # the read after the move
            raise RecordsUnavailable("OperationalError")
        return real(*args, **kwargs)

    monkeypatch.setattr(flow.records, "approvals_for_trip", fails_after_the_move)
    with pytest.raises(RecordsUnavailable):
        flow.say("Make it the 18th")
    assert stored_as(flow, snapshot_id) == "cancelled" and not flow.events("approval_cancelled")

    flow.say("Make it the 18th")
    (cancelled,) = flow.events("approval_cancelled")
    assert (cancelled.subject_id, dict(cancelled.detail)["was"]) == (snapshot_id, "pending")
    flow.say("Or the 19th")
    assert len(flow.events("approval_cancelled")) == 1


def test_whatever_goes_wrong_while_answering_is_a_refusal_not_an_error(flow, monkeypatch):
    """A paused step may not raise. An error nobody planned for is logged and the trip still waits."""
    flow.to_approval()

    def breaks(*args, **kwargs):
        raise KeyError("something nobody planned for")

    real = flow.records.answer_approval
    monkeypatch.setattr(flow.records, "answer_approval", breaks)
    out = flow.answer(flow.approval(), PRIYA)
    assert "__interrupt__" in out and flow.waiting_at == ("decide_approval",)
    assert dict(flow.events("approval_decision_refused")[-1].detail)["reason"] == "the answer could not be recorded"
    monkeypatch.setattr(flow.records, "answer_approval", real)
    flow.answer(flow.approval(), PRIYA)
    assert stored(flow).request.status == "approved"


# ------------------------------------------------------------ a step that died after the store took its write
def test_an_approval_the_thread_never_heard_of_is_still_closed_by_the_travelers_next_message(flow):
    """The step that opens an approval stored it and the process died before the thread was
    saved: the store has an approval the thread's state does not. The traveler writes again; the
    store is asked what is open for the trip, so it is closed all the same."""
    flow.say("Vancouver to Toronto on November 17, one way")
    flow.answer({"offer_id": "over"}, SAM)
    snapshot_id = flow.values["approval"].snapshot_id
    flow.graph.update_state(trip_workflow_thread(), {"approval": None, "approval_request": None, "waiting_at": None}, as_node="select_offer")
    assert flow.values["approval_request"] is None and flow.records.approval(EXAMPLE, snapshot_id).request.status == "pending"

    flow.say("Make it the 18th")
    assert flow.records.approval(EXAMPLE, snapshot_id).request.status == "cancelled"
    assert [e.subject_id for e in flow.events("approval_cancelled")] == [snapshot_id]


def trip_workflow_thread():
    from tests.test_trip_workflow_approval import THREAD

    return THREAD


def test_the_step_that_opens_an_approval_finds_the_one_it_opened_even_after_the_offer_expired(flow):
    """Run again after a crash, much later: the clock would now say "expired, not requested",
    but the approval was opened the first time and the store has it. The store's stands."""
    flow.say("Vancouver to Toronto on November 17, one way")
    flow.answer({"offer_id": "over"}, SAM)
    first = flow.values["approval"]
    state = trip_workflow.TripState.model_validate(flow.values | {"approval": None, "approval_request": None})

    flow.now = flow.offers[1].expires_at + dt.timedelta(hours=1)
    again = trip_workflow.request_approval(state, Runtime(context=SAM))
    assert again.goto == "decide_approval" and again.update["approval"] == first
    assert not [e for e in again.update["audit"] if e.event_type == "approval_not_requested"]


def test_the_trip_goes_on_record_with_its_first_message(flow):
    flow.say("Vancouver to Toronto on November 17, one way")
    trip = flow.records.trip(EXAMPLE, "trip_1")
    assert (trip.owner_id, trip.participants) == ("W-1001", ("W-1001", "W-1000"))
    flow.say("Make it the 18th")  # and is not opened twice
    assert flow.records.trips_for(EXAMPLE, "W-1001") == (trip,)
