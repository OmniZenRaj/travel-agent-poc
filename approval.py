"""Approval: who approves a trip, what exactly they are asked to approve, and whether an answer
counts. Plain typed functions over the WOC models; no LangGraph and no model. The graph's nodes
(trip_workflow.py) call these and keep the pauses and the audit events.

A person approves before any booking. This module covers quote -> approve snapshot; hold,
revalidate and commit come with the booking.
"""

import datetime as dt
import hashlib

from pydantic import ValidationError

from domain_models import (
    ApprovalAnswer,
    ApprovalDecision,
    ApprovalRequest,
    ApprovalSnapshot,
    FlightOffer,
    PolicyVerdict,
    TravelPolicyGroup,
    Worker,
)


def approvers_for(traveler: Worker, group: TravelPolicyGroup) -> tuple[str, ...]:
    """Who may approve this traveler's trip under this policy group: its designated approvers when
    it names them, else the traveler's manager. Never the traveler. Empty when there is no one.
    SHORTCUT: no delegate, no escalation, no second approver. Real fix: Workday's business process
    routes the step."""
    if group.approver_type == "designated":
        candidates = group.designated_approver_ids
    else:
        candidates = (traveler.manager_id,) if traveler.manager_id else ()
    return tuple(a for a in candidates if a != traveler.worker_id)


def participants_for(traveler: Worker, now: dt.datetime) -> tuple[str, ...]:
    """Who takes part in a traveler's trip: the traveler, and the workers who could approve it
    under the policy that applies to them today. Fixed on the trip when it is opened; whether an
    answer counts is still decided when it is given, by the policy version that ruled."""
    from policy import policy_for
    from seed import POLICY_GROUPS, worker_in

    try:
        group = policy_for(traveler, traveler.local_date(now), POLICY_GROUPS)
    except LookupError:  # a tenant with no policy on file
        return (traveler.worker_id,)
    approvers = []
    for approver_id in approvers_for(traveler, group):
        try:
            worker_in(traveler.tenant_id, approver_id)
        except LookupError:
            continue  # an approver id that is not a worker in this tenant opens nothing
        approvers.append(approver_id)
    return (traveler.worker_id, *approvers)


def approval_ids(trip_id: str, pick_id: str) -> tuple[str, str]:
    """The snapshot id and the request id for one pick on one trip. Derived, not random: a step
    that is run again for the same pick (after a crash, say) builds the same approval, and the
    store takes it as the one it already has. `pick_id` is the id of the traveler's
    `offer_selected` audit event."""
    digest = hashlib.sha256(f"{trip_id}|{pick_id}".encode()).hexdigest()[:32]
    return f"snap_{digest}", f"apr_{digest}"


def open_approval(
    trip_id: str,
    traveler: Worker,
    offer: FlightOffer,
    verdict: PolicyVerdict,
    approver_ids: tuple[str, ...],
    now: dt.datetime,
    pick_id: str,
) -> tuple[ApprovalSnapshot, ApprovalRequest]:
    """The snapshot an approver is asked about, and the request that routes it to them.

    The snapshot pins the offer's fingerprint, its total and the verdict it was shown with. With no
    hold, the window is the offer's own expiry.
    Raises ValueError for an offer policy blocks, one already expired, or no approver: the caller
    checks these first and says why to the traveler; reaching here with one is a bug.
    """
    if not verdict.bookable:
        raise ValueError(f"offer {offer.offer_id} is blocked by policy and cannot be sent for approval")
    snapshot_id, request_id = approval_ids(trip_id, pick_id)
    snapshot = ApprovalSnapshot(
        tenant_id=traveler.tenant_id,
        snapshot_id=snapshot_id,
        trip_id=trip_id,
        offer_id=offer.offer_id,
        offer_fingerprint=offer.fingerprint,
        total=offer.total,
        verdict=verdict,
        expires_at=offer.expires_at,
    )
    request = ApprovalRequest(
        tenant_id=traveler.tenant_id,
        request_id=request_id,
        snapshot_id=snapshot.snapshot_id,
        traveler_id=traveler.worker_id,
        action=verdict.required_approval,
        approver_ids=approver_ids,
        requested_at=now,
        respond_by=snapshot.window_closes_at,
    )
    return snapshot, request


def decide(
    request: ApprovalRequest,
    snapshot: ApprovalSnapshot,
    answer: object,
    approver_id: str,
    tenant_id: str,
    now: dt.datetime,
) -> tuple[ApprovalRequest, ApprovalDecision | None, tuple[str, ...]]:
    """An answer from the signed-in `approver_id`, read against a pending request. `answer` is
    what the approver's client sent, unparsed: an ApprovalAnswer or anything else. It is read
    here, so every rule about an answer is in this one function.

    Returns the request as it now stands, the decision when one was recorded, and why not when
    none was. Three outcomes, told apart by the request's status:
      expired               the answer came at or after the deadline. Checked first: a late
                            answer is late whoever sent it.
      pending (unchanged)   the answer cannot be recorded (it cannot be read, or it is not from
                            an approver, is from another tenant, or names another snapshot or
                            other content than this request holds). The request stays open for a
                            rightful answer.
      approved / rejected   recorded.
    Raises ValueError when the request is not pending: the caller only asks about a pending one.
    """
    if request.status != "pending":
        raise ValueError(f"request is {request.status}, not pending")
    late = request.lateness(now, snapshot)
    if late:
        return request.expired(), None, tuple(late)
    try:
        answer = ApprovalAnswer.model_validate(answer)
    except ValidationError:
        return request, None, ("the answer could not be read",)
    decision = ApprovalDecision(
        tenant_id=tenant_id,
        snapshot_id=answer.snapshot_id,
        offer_fingerprint=answer.offer_fingerprint,
        approver_id=approver_id,
        approved=answer.approved,
        comment=answer.comment,
        decided_at=now,
    )
    problems = request.problems_with(decision, snapshot)
    if problems:
        return request, None, problems
    return request.decided_by(decision, snapshot), decision, ()
