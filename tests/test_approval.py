"""approval.py: who approves, what they are asked to approve, and whether an answer counts.
Pure: no graph, no network."""

import datetime as dt

import pytest
from pydantic import ValidationError

from approval import approvers_for, decide, open_approval
from domain_models import ApprovalAnswer, ApprovalRule, OfferSelection
from policy import evaluate, policy_for, policy_that_ruled
from seed import EXAMPLE, GLOBEX, POLICY_GROUPS, WORKERS
from tests.conftest import NOW, make_offer

SAM = WORKERS["W-1001"]  # reports to Priya, W-1000
PRIYA = WORKERS["W-1000"]  # has no manager on file
DEFAULT = policy_for(SAM, NOW.date(), POLICY_GROUPS)
SOON = NOW + dt.timedelta(minutes=5)


def opened(offer=None, approver_ids=("W-1000",), pick="pick_1"):
    offer = offer or make_offer(price="600")  # over the 500 USD cap: out of policy, bookable with approval
    verdict = evaluate(offer, DEFAULT, booked_on=NOW.date())
    return offer, *open_approval("trip_1", SAM, offer, verdict, approver_ids, NOW, pick_id=pick)


def answer(snapshot, **changes):
    base = dict(snapshot_id=snapshot.snapshot_id, offer_fingerprint=snapshot.offer_fingerprint, approved=True)
    return ApprovalAnswer(**(base | changes))


# ------------------------------------------------------------ who approves
def test_the_manager_approves_by_default():
    assert approvers_for(SAM, DEFAULT) == ("W-1000",)


def test_a_policy_group_can_name_its_approvers_instead():
    designated = DEFAULT.model_copy(update={"approver_type": "designated", "designated_approver_ids": ("W-2001", "W-1001")})
    assert approvers_for(SAM, designated) == ("W-2001",)  # and never the traveler, even when listed


def test_nobody_approves_for_a_traveler_with_no_manager():
    assert approvers_for(PRIYA, DEFAULT) == ()


def test_a_traveler_who_is_their_own_manager_has_no_approver():
    assert approvers_for(SAM.model_copy(update={"manager_id": "W-1001"}), DEFAULT) == ()


# ------------------------------------------------------------ the policy version that ruled
def test_the_policy_that_ruled_is_found_by_its_version_not_by_today():
    verdict = evaluate(make_offer(), DEFAULT, booked_on=NOW.date())
    newer = DEFAULT.model_copy(update={"effective_from": NOW.date() + dt.timedelta(days=1), "approver_type": "designated", "designated_approver_ids": ("W-2001",)})
    assert policy_that_ruled(verdict, EXAMPLE, [newer, *POLICY_GROUPS]) == DEFAULT
    assert policy_that_ruled(verdict, GLOBEX, POLICY_GROUPS) is None  # another tenant's DEFAULT is not it
    assert policy_that_ruled(verdict, EXAMPLE, [newer]) is None  # the version that ruled is gone


# ------------------------------------------------------------ the snapshot and the request
def test_the_snapshot_pins_what_is_being_approved():
    offer, snapshot, request = opened()
    assert (snapshot.offer_id, snapshot.offer_fingerprint, snapshot.total) == (offer.offer_id, offer.fingerprint, offer.total)
    assert snapshot.verdict.reasons == ("600 over the 500 USD cap",) and snapshot.hold is None
    assert (snapshot.tenant_id, snapshot.trip_id) == (EXAMPLE, "trip_1")
    assert (request.snapshot_id, request.traveler_id, request.approver_ids) == (snapshot.snapshot_id, "W-1001", ("W-1000",))
    assert (request.status, request.requested_at, request.respond_by) == ("pending", NOW, offer.expires_at)  # no hold: the offer's own expiry


@pytest.mark.parametrize(("workday_action", "needed"), [("none", "hard"), ("passive", "hard"), ("soft", "hard"), ("hard", "hard"), ("pre_booking", "pre_booking")])
def test_every_request_needs_a_persons_approval_whatever_workday_says(workday_action, needed):
    group = DEFAULT.model_copy(update={"approvals": (ApprovalRule(booking_type="air", in_policy=workday_action),)})
    offer = make_offer(price="300")
    _, request = open_approval("trip_1", SAM, offer, evaluate(offer, group, booked_on=NOW.date()), ("W-1000",), NOW, pick_id="pick_1")
    assert request.action == needed


def test_each_pick_gets_its_own_ids_and_the_same_pick_gets_the_same():
    (_, first, first_request), (_, second, second_request) = opened(pick="pick_1"), opened(pick="pick_2")
    assert first.snapshot_id != second.snapshot_id and first_request.request_id != second_request.request_id
    assert first.offer_fingerprint == second.offer_fingerprint  # the same content, asked about twice

    # The same pick on the same trip, built again (a step retried after a crash): the same approval.
    _, again, again_request = opened(pick="pick_1")
    assert (again.snapshot_id, again_request.request_id) == (first.snapshot_id, first_request.request_id)
    # The same pick id on another trip is another approval.
    from approval import approval_ids

    assert approval_ids("trip_2", "pick_1") != approval_ids("trip_1", "pick_1")


def test_a_blocked_offer_or_a_request_with_no_approver_cannot_be_opened():
    blocking = DEFAULT.model_copy(update={"approvals": (ApprovalRule(booking_type="air", out_of_policy="block"),)})
    offer = make_offer(price="600")
    with pytest.raises(ValueError, match="blocked by policy"):
        open_approval("trip_1", SAM, offer, evaluate(offer, blocking, booked_on=NOW.date()), ("W-1000",), NOW, pick_id="pick_1")
    with pytest.raises(ValidationError):
        opened(approver_ids=())
    with pytest.raises(ValidationError, match="cannot approve their own trip"):
        opened(approver_ids=("W-1001",))
    with pytest.raises(ValidationError, match="respond_by"):  # already expired when asked
        opened(make_offer(expires_at=NOW))


# ------------------------------------------------------------ an answer
@pytest.mark.parametrize("approved", [True, False])
def test_the_approvers_answer_is_recorded(approved):
    _, snapshot, request = opened()
    after, decision, problems = decide(request, snapshot, answer(snapshot, approved=approved, comment="ok by me"), "W-1000", EXAMPLE, SOON)
    assert (after.status, problems) == ("approved" if approved else "rejected", ())
    assert (decision.approver_id, decision.decided_at, decision.comment, decision.tenant_id) == ("W-1000", SOON, "ok by me", EXAMPLE)
    assert decision.offer_fingerprint == snapshot.offer_fingerprint


@pytest.mark.parametrize(
    ("who", "tenant", "changes", "problem"),
    [
        ("W-1001", EXAMPLE, {}, "approver is not on this request"),  # the traveler
        ("W-2001", EXAMPLE, {}, "approver is not on this request"),  # someone else in the tenant
        ("W-1000", GLOBEX, {}, "request, snapshot and decision are not in the same tenant"),
        ("W-1000", EXAMPLE, {"offer_fingerprint": "something else"}, "decision approves different content than the snapshot holds"),
        ("W-1000", EXAMPLE, {"snapshot_id": "snap_old"}, "decision is for a different snapshot"),
    ],
)
def test_an_answer_that_does_not_count_leaves_the_request_pending(who, tenant, changes, problem):
    _, snapshot, request = opened()
    after, decision, problems = decide(request, snapshot, answer(snapshot, **changes), who, tenant, SOON)
    assert after == request and decision is None and problem in problems


def test_an_answer_to_a_cancelled_request_does_not_fit_the_one_that_replaced_it():
    """The same flights at the same price, searched again, have the same fingerprint. Only the
    snapshot id tells the old request's answer from the new one's."""
    (_, old, _), (_, new, new_request) = opened(pick="pick_1"), opened(pick="pick_2")
    assert old.offer_fingerprint == new.offer_fingerprint
    after, decision, problems = decide(new_request, new, answer(old), "W-1000", EXAMPLE, SOON)
    assert after.status == "pending" and decision is None and problems == ("decision is for a different snapshot",)


@pytest.mark.parametrize("who", ["W-1000", "W-1001"])
def test_a_late_answer_expires_the_request_whoever_sent_it(who):
    offer, snapshot, request = opened()
    for at in (offer.expires_at, offer.expires_at + dt.timedelta(seconds=1)):  # on the deadline is late
        after, decision, problems = decide(request, snapshot, answer(snapshot), who, EXAMPLE, at)
        assert after.status == "expired" and decision is None
        assert problems == ("decision arrived after respond_by", "decision arrived after the offer window closed")
    just_in_time = offer.expires_at - dt.timedelta(microseconds=1)
    assert decide(request, snapshot, answer(snapshot), "W-1000", EXAMPLE, just_in_time)[0].status == "approved"


def test_only_a_pending_request_can_be_answered():
    _, snapshot, request = opened()
    approved = decide(request, snapshot, answer(snapshot), "W-1000", EXAMPLE, SOON)[0]
    with pytest.raises(ValueError, match="approved, not pending"):
        decide(approved, snapshot, answer(snapshot, approved=False), "W-1000", EXAMPLE, SOON)


# ------------------------------------------------------------ the request's status
def test_a_request_changes_status_only_the_ways_it_may():
    _, snapshot, pending = opened()
    approved = decide(pending, snapshot, answer(snapshot), "W-1000", EXAMPLE, SOON)[0]
    rejected = decide(pending, snapshot, answer(snapshot, approved=False), "W-1000", EXAMPLE, SOON)[0]
    assert (pending.open, approved.open, rejected.open) == (True, True, False)
    assert (pending.cancelled().status, approved.cancelled().status) == ("cancelled", "cancelled")
    assert (pending.expired().status, approved.expired().status) == ("expired", "expired")
    for closed in (rejected, pending.cancelled(), pending.expired()):
        assert not closed.open
        for change in (closed.cancelled, closed.expired):
            with pytest.raises(ValueError, match="cannot become"):
                change()


# ------------------------------------------------------------ what a client may send
@pytest.mark.parametrize("payload", [{"offer_id": "off_1", "price": "1.00"}, {"offer_id": 5}, {}, {"offer_id": "x" * 201}])
def test_a_selection_carries_an_offer_id_and_nothing_else(payload):
    with pytest.raises(ValidationError):
        OfferSelection.model_validate(payload)


@pytest.mark.parametrize(
    "extra",
    [{"approver_id": "W-1000"}, {"tenant_id": EXAMPLE}, {"decided_at": "2026-11-11T18:00:00Z"}, {"comment": "x" * 501}, {"approved": "maybe"}],
)
def test_an_answer_cannot_say_who_is_answering_or_when(extra):
    with pytest.raises(ValidationError):
        ApprovalAnswer.model_validate({"snapshot_id": "s", "offer_fingerprint": "f", "approved": True} | extra)


@pytest.mark.parametrize("sent", ["yes", ["approved"], None, {"approved": True}, {"snapshot_id": "s", "offer_fingerprint": "f", "approved": True, "approver_id": "W-1000"}])
def test_an_answer_that_cannot_be_read_leaves_the_request_pending_unless_it_is_late(sent):
    offer, snapshot, request = opened()
    assert decide(request, snapshot, sent, "W-1000", EXAMPLE, SOON) == (request, None, ("the answer could not be read",))
    assert decide(request, snapshot, sent, "W-1000", EXAMPLE, offer.expires_at)[0].status == "expired"  # the clock does not depend on what was sent


def test_an_answer_can_arrive_as_the_plain_data_a_client_sends():
    _, snapshot, request = opened()
    sent = {"snapshot_id": snapshot.snapshot_id, "offer_fingerprint": snapshot.offer_fingerprint, "approved": True}
    assert decide(request, snapshot, sent, "W-1000", EXAMPLE, SOON)[0].status == "approved"
