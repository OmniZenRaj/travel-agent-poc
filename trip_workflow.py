"""The trip workflow: a LangGraph StateGraph.
Intake -> (Clarify | Planner -> Policy check) -> Verify -> Select offer -> Request approval -> Decide approval.

Ideas to step through in the debugger:
  1. State: one typed object every node reads; a node returns only the keys it changes.
  2. Nodes: plain functions (state) -> partial update. Only intake calls the LLM.
  3. Conditional edge: a function that reads state and returns the name of the next node.
  4. Pause and resume: interrupt() stops the run and shows a client something; the client's answer
     resumes it, possibly days later and under another person's session. Needs a checkpointer.
  5. Command: a node returns its update and where to go next in one value.
"""

import datetime as dt
import functools
import inspect
import logging
import operator
import os
import pathlib
import traceback
import uuid
from collections import Counter
from typing import Annotated, Literal

from dotenv import load_dotenv
from langchain.messages import AIMessage, AnyMessage, HumanMessage, RemoveMessage, SystemMessage
from langchain_core.exceptions import OutputParserException
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import REMOVE_ALL_MESSAGES, add_messages
from langgraph.runtime import Runtime
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field, ValidationError

import domain_models
from approval import approval_ids, approvers_for, open_approval, participants_for
from audit import audit_event, delegate_actor
from domain_models import (
    Actor,
    ApprovalDecision,
    ApprovalPrompt,
    ApprovalRecord,
    ApprovalRequest,
    ApprovalSnapshot,
    OfferSelection,
    OfferSelectionPrompt,
    AuditEvent,
    AuditEventType,
    FlightOffer,
    FlightSearchStatus,
    PolicyVerdict,
    CallerContext,
    ConversationTurn,
    FlightSearchRun,
    TripDraft,
    TripRecord,
    TripRequest,
    VerificationReport,
)
from flight_search import (
    empty_pool_status,
    nothing_left_note,
    nothing_shown_status,
    rule_offers,
    search_offers,
    skipped_note,
)
from judge import get_judge
from llm import get_model
from policy import policy_for, policy_that_ruled
from records import MemoryTripRecords, RecordConflict, RecordsUnavailable, TripRecords, records_from_env
from seed import POLICY_GROUPS, WORKERS, worker_in
from trip import INTAKE_SYSTEM_PROMPT, UNREAD, clarification, complete, finalize, place
from vendors import VendorError, get_vendor
from verifier import verify_run

load_dotenv()
logger = logging.getLogger(__name__)


# ------------------------------------------------------------------- state
# Graph state lives with the graph (it depends on LangGraph); domain models are in domain_models.py.
class TripState(BaseModel):
    # add_messages is a reducer: a node returns new messages and they are APPENDED, not overwritten.
    messages: Annotated[list[AnyMessage], add_messages] = Field(default_factory=list)
    # Who is calling (tenant, signed-in user, trip id) is NOT state: it arrives as the run's context
    # (CallerContext), which a node can read and cannot change. It must be built from the signed-in
    # session and never from anything the LLM wrote.
    # What the traveler said and what this graph answered, in order. Written by nodes only: a
    # caller's input can add to `messages` (and replace or delete what is there), never to this.
    # admit rebuilds `messages` from it at the start of every run, so the model only ever reads
    # the traveler's own words.
    admitted: Annotated[list[AnyMessage], add_messages] = Field(default_factory=list)
    # The session that opened this trip. Its user is the traveler, and its tenant and trip id are
    # the trip's. Set by the first run and never changed; every later caller is checked against it,
    # because a later run can arrive under another person's session (an approver's).
    # Graph state is not a security boundary: whoever the server lets write it (Command(update=...),
    # update_state) can rewrite it, and a run's context is whatever the server passes in. The
    # boundary is server_auth.py, on a server run with langgraph.auth.json: it builds the context
    # from a signed token, refuses every write to state, and decides who may read, message or
    # answer a thread. The checks in this file are a second line behind it.
    # SHORTCUT: on the unsecured dev server (langgraph.json) there is no such boundary, and the
    # trip's owner and its approval live only in this state. Real fix for the latter: the booking
    # step reads approvals from a store of record.
    opened_by: CallerContext | None = None
    # The pause this thread is waiting at, if any. Set by the nodes that lead to one and cleared
    # by the ones that end it, so admit can put a pause back without guessing from other fields.
    waiting_at: Literal["select_offer", "decide_approval"] | None = None
    draft: TripDraft | None = None  # what the model wrote, before code checked it; kept for the verifier
    # True when this run's origin is the traveler's home airport, filled by code (trip.complete)
    # because the model wrote none. Set by intake on every run, so it never outlives the run that
    # set it; clarify and planner read it and nothing recomputes it.
    origin_from_profile: bool = False
    request: TripRequest | None = None
    problems: list[str] = Field(default_factory=list)  # missing fields / validation errors from intake
    offers: list[FlightOffer] = Field(default_factory=list)
    search_note: str | None = None  # why there are few or no offers (skipped currencies, vendor down)
    # Why there is nothing to show, in the agent tool's terms (flight_search decides it for both).
    # None while there are offers.
    search_status: FlightSearchStatus | None = None
    verdicts: list[PolicyVerdict] = Field(default_factory=list)
    # Approval (WOC: quote -> approve snapshot). The three records stay in state after the request
    # is closed, as what happened; a new approval replaces them.
    selected_offer_id: str | None = None  # the traveler's pick, one of `offers`
    approval: ApprovalSnapshot | None = None  # exactly what the approver is asked to approve
    approval_request: ApprovalRequest | None = None  # who is asked, by when, and where it stands
    approval_decision: ApprovalDecision | None = None  # the answer that was recorded
    booking_ref: str | None = None  # filled by the booking build
    # operator.add is a reducer, like add_messages: each node returns its new events and they are appended.
    # SHORTCUT: the trail lives in graph state. Real fix: an append-only audit store, written in the
    # same transaction as the decision it records.
    audit: Annotated[list[AuditEvent], operator.add] = Field(default_factory=list)


class TripInput(BaseModel):
    """What a run's input may hold: messages, and nothing else. Without this the graph would accept
    its whole state as input, so a caller could supply its own offers, verdicts or approval.
    It covers a run's input only: Command(update=...) and update_state write any key (see the
    SHORTCUT on TripState.opened_by)."""

    messages: Annotated[list[AnyMessage], add_messages]  # required; an empty list is handled by intake


def _record(ctx: CallerContext, event_type: AuditEventType, subject_id: str | None = None, **detail: object) -> list[AuditEvent]:
    """One audit event: By = the agent's delegate identity, On behalf of = the traveler. For a run
    in the traveler's own session."""
    actor = delegate_actor(ctx.tenant_id, ctx.user_id)
    return [audit_event(ctx.tenant_id, actor, ctx.trip_id, event_type, subject_id, **detail)]


def _record_by_caller(
    trip: CallerContext,
    caller: CallerContext,
    event_type: AuditEventType,
    subject_id: str | None = None,
    *,
    now: dt.datetime | None = None,
    **detail: object,
) -> list[AuditEvent]:
    """One audit event for something a signed-in person did themselves (a message, an answer to a
    pause): By = that person, not the agent. It goes in the trip's own trail. Looks nothing up, so
    it cannot fail. A caller from another tenant is never recorded here: their id is not this
    tenant's to hold (see _outsider)."""
    actor = Actor(kind="worker", actor_id=caller.user_id)
    return [audit_event(trip.tenant_id, actor, trip.trip_id, event_type, subject_id, now=now, **detail)]


def _outsider(trip: CallerContext, caller: CallerContext) -> bool:
    """True for a caller signed in to another tenant, or to another trip than this thread's. They
    are refused like anyone else, and it is logged, not written to this trip's audit trail."""
    outside = (caller.tenant_id, caller.trip_id) != (trip.tenant_id, trip.trip_id)
    if outside:
        logger.warning("a caller outside trip %s tried to act on it; refused", trip.trip_id)
    return outside


@functools.cache
def get_records() -> TripRecords:
    """The store of record for this process, built on first use (like vendors.get_vendor).
    The store is the authority on an approval: the nodes below ask it and report what it says."""
    return records_from_env()


def _reply(text: str) -> dict:
    """What the graph says to the traveler: shown in `messages`, and kept in `admitted` so it
    survives the next rebuild and the model reads its own earlier answers."""
    said = AIMessage(text, id=f"ai_{uuid.uuid4().hex}")
    return {"messages": [said], "admitted": [said]}


def _traveler(state: TripState, runtime: Runtime[CallerContext]) -> CallerContext:
    """The trip's traveler, for a node that acts for them. The caller of the run must be that
    traveler. A node can be reached by a run that never passed admit: LangGraph retries a node
    that failed when the thread is resumed, under whatever context the resume arrives with. So
    each such node asks again here, and takes who the traveler is from the trip, not the caller.
    Raising is right here: these nodes do not pause (see the rules above select_offer)."""
    trip = state.opened_by
    if trip is None or runtime.context != trip:
        raise PermissionError("this step runs for the traveler who opened the trip, in their own session")
    return trip


def admit(state: TripState, runtime: Runtime[CallerContext]) -> Command[Literal["intake", "select_offer", "decide_approval", "__end__"]]:
    """Every run that brings input enters here, before any model sees it. Three jobs:

    1. The first message opens the trip: its sender is the traveler from then on.
    2. A later message from the traveler means they have moved on, so an approval still waiting for
       an answer, or given and not used, is closed first. This is done here and not in intake so
       that it happens even if the model call then fails.
    3. Input from anyone else is not theirs to send. LangGraph has already applied it to
       `messages` and ended whatever pause the thread was waiting at, before any node ran. So
       `messages` is put back to what was admitted, the attempt is recorded, and the run goes back
       to wait where the thread was waiting.
    This protects what the model reads from a run's input. It does not protect against a caller
    who can write state directly (see the SHORTCUT on TripState.opened_by).
    """
    ctx, trip = runtime.context, state.opened_by
    known = {m.id for m in state.admitted}
    arrived = [m for m in state.messages if m.id not in known]  # what this run's input added
    # `messages` is rebuilt from what was admitted, whoever is calling. That undoes anything an
    # input did to it: a message of any kind added, one replaced by reusing its id, one deleted.
    restored = [RemoveMessage(id=REMOVE_ALL_MESSAGES), *state.admitted]
    if trip is None or ctx == trip:
        said = [m for m in arrived if isinstance(m, HumanMessage)]  # a traveler speaks as themselves only
        update: dict = {
            "opened_by": trip or ctx,
            "messages": [*restored, *said],
            "admitted": said,
            "selected_offer_id": None,
            "waiting_at": None,
        }
        records, now = get_records(), _now()
        if trip is None and records.trip(ctx.tenant_id, ctx.trip_id) is None:
            # The trip goes on record with its first message, unless the service already put it
            # there. From then on the store, not this state, says whose trip it is.
            worker = worker_in(ctx.tenant_id, ctx.user_id)
            records.open_trip(TripRecord(tenant_id=ctx.tenant_id, trip_id=ctx.trip_id, owner_id=ctx.user_id, participants=participants_for(worker, now), created_at=now))
        # Every approval of this trip that is still open is closed in the store of record, here
        # and now, before any model is called: the traveler has moved on. The store is asked which
        # are open, not this thread's state: a step that opened one and then died left it in the
        # store and not in the state. If the store cannot be reached this message fails here and
        # nothing has changed.
        for open_one in (r for r in records.approvals_for_trip(ctx.tenant_id, ctx.trip_id) if r.request.open):
            # Closed as what it is: one whose window has already passed lapsed; otherwise the
            # traveler cancelled it by moving on.
            lapsed = bool(open_one.request.lateness(now, open_one.snapshot))
            records.move_approval(ctx.tenant_id, open_one.snapshot_id, "expired" if lapsed else "cancelled", actor_id=ctx.user_id)
        # What goes in this thread's trail is worked out from the difference between the store
        # and the trail, not from what was moved just now: if this step moved an approval and then
        # failed, the next try finds it already closed, and must still record that it was.
        told = {(e.event_type, e.subject_id) for e in state.audit}
        closed_events: list[AuditEvent] = []
        for record in records.approvals_for_trip(ctx.tenant_id, ctx.trip_id):
            event_type = {"cancelled": "approval_cancelled", "expired": "approval_expired"}.get(record.request.status)
            if event_type and (event_type, record.snapshot_id) not in told:
                was = "approved" if record.decision is not None else "pending"
                closed_events += _record(ctx, event_type, subject_id=record.snapshot_id, was=was, reason="the traveler sent a new message")
        if state.approval is not None:
            # This thread's state takes what the store now says about its approval. The decision
            # goes from the state: an approval that was given and not used must not sit beside a
            # closed request looking usable. The store keeps it.
            current = records.approval(ctx.tenant_id, state.approval.snapshot_id)
            if current is not None:
                update["approval_request"] = current.request
                update["approval_decision"] = current.decision if current.request.status in ("approved", "rejected") else None
        if closed_events:
            update["audit"] = closed_events
        return Command(update=update, goto="intake")

    update = {"messages": restored}
    if not _outsider(trip, ctx):
        update["audit"] = _record_by_caller(trip, ctx, "message_refused", reason="only the traveler who opened this trip can send it a message")
    return Command(update=update, goto=state.waiting_at or END)


# ------------------------------------------------------------------- nodes
# Default method = tool calling: the one structured-output path every Bedrock model supports.
extractor = get_model().with_structured_output(TripDraft)


def _now() -> dt.datetime:
    """The one clock the nodes read: an instant in UTC. "Today" is derived from it per traveler."""
    return dt.datetime.now(dt.UTC)


def intake(state: TripState, runtime: Runtime[CallerContext]) -> dict:
    """LLM: traveler text -> TripDraft. Code: draft -> validated TripRequest, or a list of problems."""
    # runtime.context: read-only facts about this run; a node asks for it by adding the parameter.
    ctx = _traveler(state, runtime)
    worker = worker_in(ctx.tenant_id, ctx.user_id)
    today = worker.local_date(_now())  # the traveler's date, not the server's
    system = SystemMessage(INTAKE_SYSTEM_PROMPT.format(today=today))
    # Models require the conversation to start with the traveler. Drop anything before the first
    # human message; with no human message at all there is nothing to extract, so skip the model.
    first_human = next((i for i, m in enumerate(state.messages) if isinstance(m, HumanMessage)), None)
    unread = False
    if first_human is None:
        draft = TripDraft()
    else:
        # The model can fail to produce a draft: it may answer in text where a tool call was asked
        # for (seen with Llama 4 Maverick when two traveler messages follow each other; the call
        # then returns None), or send a field TripDraft refuses. Neither is the traveler's fault
        # and neither may crash the run.
        # SHORTCUT: no retry and no second model. Real fix: a model that reliably returns the
        # structured draft, and one retry before giving up.
        try:
            draft = extractor.invoke([system, *state.messages[first_human:]])
        except (ValidationError, OutputParserException):
            # ValidationError is what LangChain's tool parser raises for a field TripDraft refuses
            # (checked against langchain-core 1.8.0); OutputParserException covers unparseable output.
            draft = None
        unread = draft is None
        draft = draft or TripDraft()
    # A cap stated without a currency is read in the traveler's policy currency.
    policy_currency = policy_for(worker, today, POLICY_GROUPS).currency
    from_profile = False  # written on every path: a value from an earlier run must not survive
    if unread:
        # Say what happened. Asking for "origin; destination; date" would be untrue: the traveler
        # may have given all of them.
        request, problems = None, [UNREAD]
    elif first_human is None:
        request, problems = finalize(draft, today=today, default_currency=policy_currency)
    else:
        # The origin defaults to the home airport in code; `draft` stays what the model wrote.
        completed, from_profile = complete(draft, worker.home_airport)
        request, problems = finalize(completed, today=today, default_currency=policy_currency)
    # A new request invalidates everything derived from the previous one. (An approval that was
    # still open has already been closed, in admit.)
    if request:
        source = {"origin_source": "home_airport"} if from_profile else {}
        event = _record(ctx, "request_captured", request=request.model_dump_json(), **source)
    else:
        event = _record(ctx, "clarification_requested", problems="; ".join(problems))
    return {
        "draft": draft,
        "origin_from_profile": from_profile,
        "request": request,
        "problems": problems,
        "offers": [],
        "verdicts": [],
        "search_note": None,
        "search_status": None,
        "audit": event,
    }


def clarify(state: TripState, runtime: Runtime[CallerContext]) -> dict:
    """Deterministic: say what was understood, then ask for what is missing. The run ends here; the
    traveler's reply starts the next one."""
    ctx = _traveler(state, runtime)
    worker = worker_in(ctx.tenant_id, ctx.user_id)
    draft = state.draft or TripDraft()
    if state.origin_from_profile:  # the draft finalize read: the model's, with the home airport intake filled in
        draft = draft.model_copy(update={"origin": worker.home_airport})
    currency = policy_for(worker, worker.local_date(_now()), POLICY_GROUPS).currency  # as intake read a cap with none
    return _reply(clarification(draft, state.origin_from_profile, state.problems, default_currency=currency))


def planner(state: TripState, runtime: Runtime[CallerContext]) -> dict:
    """Deterministic: search the vendor with the validated request and rank. The search itself is
    flight_search.search_offers, shared with the agent tool."""
    ctx = _traveler(state, runtime)
    req = state.request
    # The traveler named no origin and intake used their home airport: say so, once, so a wrong
    # guess is caught before they pick a flight.
    told = _reply(f"Searching from your home airport, {place(req.origin)}. If you're leaving from somewhere else, say so.") if state.origin_from_profile else {}
    try:
        result = search_offers(req, get_vendor())
    except VendorError:
        event = _record(ctx, "offers_searched", vendor="duffel", outcome="vendor unavailable")
        return {**told, "offers": [], "search_note": None, "search_status": "unavailable", "audit": event}

    # The whole ranked pool goes to the policy check; the cut to show happens after it,
    # so blocked offers cannot crowd out a bookable one further down the list.
    event = _record(
        ctx,
        "offers_searched",
        vendor="duffel",
        returned=len(result.offers),
        skipped_other_currency=result.skipped_other_currency or None,
        skipped_over_cap=result.skipped_over_cap or None,
        skipped_malformed=result.skipped_malformed or None,
    )
    return {
        **told,
        "offers": list(result.offers),
        "search_note": skipped_note(result, req),
        "search_status": None if result.offers else empty_pool_status(result),
        "audit": event,
    }


def no_results(state: TripState) -> dict:
    """Deterministic: never end silently. Say why there is nothing and what to do next. What to do
    depends on why: a failed search is not the traveler's to fix, and a policy block is not fixed
    by changing dates."""
    reason = f" {state.search_note.rstrip('.')}." if state.search_note else ""
    if state.search_status == "unavailable":
        text = f"The flight search failed, so I cannot show flights right now.{reason} Please try again in a few minutes."
    elif state.search_status == "blocked_by_policy":
        text = (
            f"There are flights, but your travel policy does not allow booking any of them.{reason} "
            "Ask a travel admin, or request a policy exception."
        )
    else:
        reason = reason or " No flights matched that request."
        text = f"I found no bookable flights.{reason} You can change the request, or ask a travel admin to book it."
    return _reply(text)


def policy_check(state: TripState, runtime: Runtime[CallerContext]) -> dict:
    """Deterministic: code, not the model, says what is in policy and what approval it needs.

    The ruling is flight_search.rule_offers, shared with the agent tool: drop the expired, rule on
    the whole pool, drop what policy blocks outright, keep the first few.
    """
    ctx = _traveler(state, runtime)
    now = _now()
    worker = worker_in(ctx.tenant_id, ctx.user_id)
    today = worker.local_date(now)  # the traveler's date, not the server's
    group = policy_for(worker, today, POLICY_GROUPS)
    ruled = rule_offers(tuple(state.offers), group, now, today)
    note = "; ".join(filter(None, [state.search_note, nothing_left_note(ruled)])) or None
    event = _record(
        ctx,
        "policy_evaluated",
        subject_id=group.policy_id,
        policy_effective_from=group.effective_from,
        rules_fingerprint=group.rules_fingerprint,
        evaluated_on=today,
        ruled=len(state.offers) - ruled.expired,
        expired=ruled.expired or None,
        bookable=len(state.offers) - ruled.expired - ruled.blocked,
        shown=",".join(o.offer_id for o, _ in ruled.shown) or None,
    )
    return {
        "offers": [o for o, _ in ruled.shown],
        "verdicts": [v for _, v in ruled.shown],
        "search_note": note,
        "search_status": None if ruled.shown else nothing_shown_status(ruled),
        "waiting_at": "select_offer" if ruled.shown else None,  # with offers on show, the run pauses for a pick
        "audit": event,
    }


# ------------------------------------------------------------------ verify
# Where the verifier's reports go. Each holds its own evidence, so the file can be labelled later.
# SHORTCUT: a local file. Real fix: a tenant-scoped store, written with the audit event.
VERIFIER_REPORTS = pathlib.Path("temp/verifier/reports.jsonl")


def _conversation(messages: list[AnyMessage]) -> tuple[ConversationTurn, ...]:
    """The conversation the request was drawn from: everything up to the traveler's last message.
    What the assistant said after it (this run's own reply) is not evidence of what they asked."""
    last_human = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=-1)
    turns = []
    for m in messages[: last_human + 1]:
        if isinstance(m, (HumanMessage, AIMessage)) and m.text:
            turns.append(ConversationTurn(speaker="traveler" if isinstance(m, HumanMessage) else "assistant", text=m.text))
    return tuple(turns)


def _run_from_state(state: TripState, ctx: CallerContext) -> FlightSearchRun:
    """What this graph run did, in the shape the verifier checks. The agent tool builds the same
    thing directly (travel_tools.run_flight_search)."""
    worker = worker_in(ctx.tenant_id, ctx.user_id)
    # Which policy ruled, and on what date, is taken from the ruling itself: the policy check's
    # audit event of this run. It is there even when the check left nothing to show, and it does
    # not move if midnight or a policy change falls between the ruling and this node.
    # The trail holds earlier runs on this thread too. This run's ruling is the last such event
    # only if nothing from a later intake follows it.
    ruling = next((e for e in reversed(state.audit) if e.event_type in ("policy_evaluated", "request_captured", "clarification_requested")), None)
    if ruling is not None and ruling.event_type == "policy_evaluated":
        detail = dict(ruling.detail)
        policy = dict(
            policy_id=ruling.subject_id,
            policy_effective_from=dt.date.fromisoformat(detail["policy_effective_from"]),
            rules_fingerprint=detail["rules_fingerprint"],
            evaluated_on=dt.date.fromisoformat(detail["evaluated_on"]),
        )
    else:  # the run ended before any ruling: the policy that applies to the traveler today
        today = worker.local_date(_now())
        group = policy_for(worker, today, POLICY_GROUPS)
        policy = dict(
            policy_id=group.policy_id,
            policy_effective_from=group.effective_from,
            rules_fingerprint=group.rules_fingerprint,
            evaluated_on=today,
        )
    draft = state.draft or TripDraft()
    if state.request is None:
        return FlightSearchRun(draft=draft, status="needs_input", problems=tuple(state.problems), **policy)
    if state.offers:
        return FlightSearchRun(draft=draft, request=state.request, status="ok", shown=tuple(zip(state.offers, state.verdicts)), note=state.search_note, **policy)
    note = state.search_note or ("The flight search failed." if state.search_status == "unavailable" else "No flights matched that request.")
    return FlightSearchRun(draft=draft, request=state.request, status=state.search_status or "no_results", note=note, **policy)


def _store(report: VerificationReport) -> None:
    """Into the store of record when it is a real one; with no database, into the local file as
    before (the in-memory store would lose it with the process). The report never enters the
    thread's state. Raises OSError when it could not be stored, either way."""
    records = get_records()
    if not isinstance(records, MemoryTripRecords):
        try:
            records.put_report(report)
        except (RecordsUnavailable, ValueError) as e:  # ValueError: text the database cannot hold
            raise OSError(type(e).__name__) from e
        return
    VERIFIER_REPORTS.parent.mkdir(parents=True, exist_ok=True)
    with VERIFIER_REPORTS.open("a") as out:
        out.write(report.model_dump_json() + "\n")


def verify(state: TripState, runtime: Runtime[CallerContext]) -> dict:
    """Shadow mode: look at the finished run, store a report and record one audit event. It changes
    nothing the traveler sees and never fails the run. VERIFIER=off in the environment skips it.

    The traveler's words go to the judge model's service (see judge.py), and each shown offer is
    fetched again from the vendor.
    SHORTCUT: it runs in line, so the run ends later by one vendor call per shown offer and one
    judge call per within-policy offer plus two. A judge that fails is not asked again in the same
    run, which bounds the wait to one timeout. Real fix: run it after the reply has gone out,
    under a deadline.
    """
    mode = os.environ.get("VERIFIER", "").strip().lower() or "shadow"
    if mode != "shadow":
        # Only "shadow" runs it. A value that is not understood must not send a traveler's words
        # out: it is treated as off, and said so.
        if mode != "off":
            logger.warning("VERIFIER is %r; expected shadow or off. The verifier is off.", mode)
        return {}
    ctx = _traveler(state, runtime)
    try:
        run = _run_from_state(state, ctx)
        report = verify_run(ctx, run, _conversation(state.messages), get_vendor(), get_judge(), now=_now())
        try:
            _store(report)
            stored = None
        except OSError as e:
            logger.error("verifier report %s was not stored: %s", report.report_id, type(e).__name__)
            stored = False  # verified, and the summary below stands; only the full report is missing
        tally = Counter(r.outcome for r in report.results)
        event = _record(
            ctx,
            "run_verified",
            subject_id=report.report_id,
            clean=report.clean,
            checks=len(report.expected),
            passed=tally["passed"],
            failed="; ".join(f"{r.check} [{r.subject}]" for r in report.results if r.outcome == "failed") or None,
            uncertain=tally["uncertain"] or None,
            not_run=tally["not_run"] or None,
            skipped=tally["skipped"] or None,
            judge=report.judge_model or "none",
            stored=stored,
        )
    except Exception as e:  # noqa: BLE001
        # The verifier only observes: a fault in it must not turn a good run into a failed one.
        # It is not swallowed either: the audit trail says the run was not verified, and why, and
        # the log says where. The exception's message is left out of both: it can quote the
        # traveler's words (a validation error prints the value it refused).
        frames = traceback.extract_tb(e.__traceback__)[-3:]
        where = " < ".join(f"{pathlib.Path(f.filename).name}:{f.lineno} {f.name}" for f in reversed(frames))
        logger.error("verifier failed: %s at %s", type(e).__name__, where)
        event = _record(ctx, "run_verified", outcome=f"not verified: {type(e).__name__}")
    return {"audit": event}


# ---------------------------------------------------------------- approval
# Two of these three nodes pause. What the installed LangGraph does with a pause (probed on
# langgraph 1.2.19, and each rule below is tested in tests/test_trip_workflow_approval.py):
#   - A paused node runs again from its first line when it is resumed. So above interrupt() a node
#     only reads state: anything it made there (an id, an audit event) would be made twice.
#   - An exception raised after interrupt() returns is kept with the answer that caused it and
#     raised again on the next resume, even with a good answer. So after interrupt() a node never
#     raises: an answer that cannot be accepted is recorded as refused, and the run waits again.
#   - The answer can arrive under another session's context. Who answered is runtime.context of
#     the resuming run, never anything in the answer.

def select_offer(state: TripState, runtime: Runtime[CallerContext]) -> Command[Literal["select_offer", "request_approval", "__end__"]]:
    """Pause 1: the traveler picks one of the offers on show, or none. No model: the client sends
    an offer id and code checks it is one that was shown."""
    shown = tuple(o.offer_id for o in state.offers)
    answer = interrupt(OfferSelectionPrompt(offer_ids=shown).model_dump(mode="json"))
    # From here on: no exceptions (see above).
    trip, caller = state.opened_by, runtime.context
    if _outsider(trip, caller):
        return Command(goto="select_offer")  # refused; wait again
    refusal, selection = None, None
    if caller.user_id != trip.user_id:
        refusal = "only the traveler can pick an offer"
    else:
        try:
            selection = OfferSelection.model_validate(answer)
        except ValidationError:
            refusal = "the selection could not be read"
        else:
            if selection.offer_id is not None and selection.offer_id not in shown:
                refusal = "that offer is not one of those on show"
    if refusal is not None:
        return Command(update={"audit": _record_by_caller(trip, caller, "offer_selection_refused", reason=refusal)}, goto="select_offer")
    if selection.offer_id is None:
        text = "Nothing selected. Send a new request to search again."
        return Command(update={**_reply(text), "waiting_at": None, "audit": _record_by_caller(trip, caller, "offer_selected", selected="none")}, goto=END)
    return Command(
        update={"selected_offer_id": selection.offer_id, "audit": _record_by_caller(trip, caller, "offer_selected", subject_id=selection.offer_id)},
        goto="request_approval",
    )


def request_approval(state: TripState, runtime: Runtime[CallerContext]) -> Command[Literal["decide_approval", "__end__"]]:
    """Build exactly what the approver is asked to approve and the request that routes it to them,
    and open it in the store of record. Its ids are derived from the trip and the traveler's pick,
    so if this step is run again for the same pick the store returns the approval it already has:
    one approval per pick, however many times the step runs."""
    trip = _traveler(state, runtime)
    now = _now()
    traveler = worker_in(trip.tenant_id, trip.user_id)
    offer, verdict = next((o, v) for o, v in zip(state.offers, state.verdicts) if o.offer_id == state.selected_offer_id)
    picked = next((e for e in reversed(state.audit) if e.event_type == "offer_selected" and e.subject_id == offer.offer_id), None)

    # First: did this pick already open an approval? If this step ran before and the process died
    # after the store took it, the answer is yes, and that approval stands whatever the clock or
    # the policy say now.
    why_not, text, approvers, existing = None, None, (), None
    if picked is not None:
        try:
            existing = get_records().approval(trip.tenant_id, approval_ids(trip.trip_id, picked.event_id)[0])
        except RecordsUnavailable:
            why_not = "the approval could not be recorded"
            text = "I could not record the approval request just now. Send your request again in a moment."
    if existing is not None or why_not is not None:
        pass
    elif not verdict.bookable:  # cannot happen: a blocked offer is never shown. Refused, not crashed.
        why_not = "policy blocks this offer"
        text = "Your travel policy does not allow booking that flight."
    elif now >= offer.expires_at:
        why_not = "the offer expired before it was sent for approval"
        text = "That offer has expired. Send your request again to see current flights."
    else:
        # Who approves goes by the version of the policy that ruled on this offer, not by whichever
        # version is in effect now: the pick can come after midnight or after a policy change.
        group = policy_that_ruled(verdict, trip.tenant_id, POLICY_GROUPS)
        approvers = tuple(a for a in approvers_for(traveler, group) if _is_worker(trip.tenant_id, a)) if group is not None else ()
        if group is None:
            why_not = "the policy version that ruled on this offer is no longer on file"
            text = "Your travel policy changed since these flights were shown. Send your request again."
        elif not approvers:
            why_not = "no approver on file for this traveler"
            text = "There is no approver on file for you, so I cannot send this for approval. Ask a travel admin."
    if existing is not None:
        snapshot, request = existing.snapshot, existing.request
    elif why_not is None:
        try:
            if picked is None:
                raise ValueError("no record of the traveler's pick")
            snapshot, request = open_approval(trip.trip_id, traveler, offer, verdict, approvers, now, pick_id=picked.event_id)
            # The store's copy is the approval from here on: on a retry it is the one opened the
            # first time (asked at the first time), not the one just built.
            stored = get_records().open_approval(ApprovalRecord(tenant_id=trip.tenant_id, snapshot=snapshot, request=request, offer=offer))
            snapshot, request = stored.snapshot, stored.request
        except RecordsUnavailable:
            why_not = "the approval could not be recorded"
            text = "I could not record the approval request just now. Send your request again in a moment."
        except (ValueError, RecordConflict):  # a request the models or the store refuse; the checks above should have caught it
            logger.error("approval for offer %s could not be opened", offer.offer_id)
            why_not = "the approval request could not be built"
            text = "I could not send that flight for approval. Send your request again."
    if why_not is not None:
        event = _record(trip, "approval_not_requested", subject_id=offer.offer_id, reason=why_not)
        return Command(update={**_reply(text), "selected_offer_id": None, "waiting_at": None, "audit": event}, goto=END)

    event = _record(
        trip,
        "approval_requested",
        subject_id=snapshot.snapshot_id,
        request_id=request.request_id,
        offer_id=offer.offer_id,
        offer_fingerprint=snapshot.offer_fingerprint,
        total=snapshot.total,
        in_policy=verdict.in_policy,
        action=request.action,
        approvers=",".join(request.approver_ids),
        respond_by=request.respond_by.isoformat(),
    )
    # SHORTCUT: with no hold the window is the offer's own expiry, minutes away, and the approver
    # is not notified. Real fix: place a hold first (the booking build), and route the request
    # through a Workday business process step.
    text = (
        f"I sent {offer.airline} at {snapshot.total} for approval. It needs an answer by "
        f"{request.respond_by.astimezone(dt.UTC):%H:%M} UTC, when the offer expires."
    )
    return Command(
        update={"approval": snapshot, "approval_request": request, "approval_decision": None, "waiting_at": "decide_approval", **_reply(text), "audit": event},
        goto="decide_approval",
    )


def _is_worker(tenant_id: str, worker_id: str) -> bool:
    """An approver must be a worker in the trip's own tenant: a manager id that points nowhere, or
    into another tenant, approves nothing."""
    try:
        worker_in(tenant_id, worker_id)
    except LookupError:
        return False
    return True


def _name_of(tenant_id: str, worker_id: str) -> str:
    try:
        return worker_in(tenant_id, worker_id).name
    except LookupError:
        return worker_id


def decide_approval(state: TripState, runtime: Runtime[CallerContext]) -> Command[Literal["decide_approval", "__end__"]]:
    """Pause 2: an approver answers, in their own session. Whether the answer counts is
    approval.decide; this node shows the request, reads the answer and records what happened."""
    request, snapshot = state.approval_request, state.approval
    offer = next(o for o in state.offers if o.offer_id == snapshot.offer_id)
    raw = interrupt(ApprovalPrompt(request=request, snapshot=snapshot, offer=offer).model_dump(mode="json"))
    # From here on: no exceptions (see above). The approver is whoever is signed in to the session
    # the answer arrived in.
    trip, caller, now = state.opened_by, runtime.context, _now()
    if _outsider(trip, caller):
        return Command(goto="decide_approval")  # refused; wait again
    # The store of record settles the answer, not this thread's state: in one transaction it
    # reads the approval, checks the answer against it by the approval rules at its own clock,
    # and moves it. What the traveler and the approver are told is what the store returned. A
    # lost race, a retry of an answer already recorded, and an approval closed elsewhere all
    # come back as an ordinary result.
    try:
        answered = get_records().answer_approval(trip.tenant_id, snapshot.snapshot_id, raw, approver_id=caller.user_id, approver_tenant=caller.tenant_id)
        record, outcome, problems = answered
    except RecordsUnavailable:
        record, outcome, problems = None, "refused", ("the record of this approval could not be reached; send the answer again",)
    except (ValueError, RecordConflict):  # an answer the store cannot hold (a NUL character in a comment, say)
        record, outcome, problems = None, "refused", ("the answer could not be recorded",)
    except Exception as e:  # noqa: BLE001
        # Nothing may be raised after a pause. Whatever this was, the approval was not recorded
        # as decided by this call: refuse, say where to look, and wait.
        logger.error("answering approval %s failed: %s", snapshot.snapshot_id, type(e).__name__, exc_info=e)
        record, outcome, problems = None, "refused", ("the answer could not be recorded",)

    if outcome in ("refused", "missing"):  # not recorded: wait for a rightful answer
        # SHORTCUT: every refused answer adds an event; nothing limits how many. Real fix: the
        # service rate-limits a caller, and repeated refusals collapse into one record.
        event = _record_by_caller(trip, caller, "approval_decision_refused", subject_id=snapshot.snapshot_id, now=now, reason="; ".join(problems))
        return Command(update={"audit": event}, goto="decide_approval")
    if outcome == "expired":
        event = _record_by_caller(trip, caller, "approval_expired", subject_id=snapshot.snapshot_id, now=now, reason="; ".join(problems))
        text = "The offer expired before an approver answered, so nothing was approved. Send your request again to see current flights."
        return Command(update={"approval_request": record.request, "waiting_at": None, **_reply(text), "audit": event}, goto=END)
    if outcome == "closed":
        return _report_closed(trip, caller, record, now)  # someone else got there first

    # Recorded: by this call, or by an earlier try of the same answer whose reply was lost. Either
    # way what is reported is the stored decision, with the time it was first recorded.
    stored = record.decision
    event = _record_by_caller(
        trip,
        caller,
        "approval_decided",
        subject_id=snapshot.snapshot_id,
        now=stored.decided_at,  # the event and the decision carry the same instant
        request_id=record.request.request_id,
        approved=stored.approved,
        offer_fingerprint=stored.offer_fingerprint,
    )
    who = _name_of(trip.tenant_id, stored.approver_id)
    if stored.approved:
        # SHORTCUT: nothing is booked. Real fix: the booking build (hold, revalidate, commit), which
        # reads this approval from the store of record and marks it consumed in its own transaction.
        text = f"{who} approved {offer.airline} at {snapshot.total}. It is ready to book; booking is not built yet."
    else:
        text = f"{who} did not approve {offer.airline} at {snapshot.total}." + (f" Their comment: {stored.comment}" if stored.comment else "")
    return Command(update={"approval_request": record.request, "approval_decision": stored, "waiting_at": None, **_reply(text), "audit": event}, goto=END)


def _report_closed(trip: CallerContext, caller: CallerContext, record: ApprovalRecord, now: dt.datetime) -> Command:
    """The approval is no longer waiting for an answer: decided by someone else, cancelled, or
    lapsed. Say how it stands, bring this thread's state into line with the store, and end."""
    status, decision = record.request.status, record.decision
    if status in ("approved", "rejected") and decision is not None:
        how = f"{'approved' if decision.approved else 'not approved'} by {_name_of(trip.tenant_id, decision.approver_id)}"
    else:
        how = {"cancelled": "cancelled by the traveler", "expired": "past its time", "consumed": "used for a booking"}.get(status, status)
    event = _record_by_caller(trip, caller, "approval_decision_refused", subject_id=record.snapshot_id, now=now, reason=f"the approval was already {how}")
    update = {
        "approval_request": record.request,
        "approval_decision": decision if status in ("approved", "rejected", "consumed") else None,
        "waiting_at": None,
        **_reply(f"This approval was already {how}, so the answer changed nothing."),
        "audit": event,
    }
    return Command(update=update, goto=END)


# ----------------------------------------------------------------- routing
def after_intake(state: TripState) -> Literal["clarify", "planner"]:
    return "planner" if state.request else "clarify"


def after_planner(state: TripState) -> Literal["policy_check", "no_results"]:
    return "policy_check" if state.offers else "no_results"


def after_policy(state: TripState) -> Literal["no_results", "verify"]:
    return "verify" if state.offers else "no_results"


def after_verify(state: TripState) -> Literal["select_offer", "__end__"]:
    """Every run is verified on its way out or before its first pause. With offers on show, the
    traveler is asked to pick one; with none, the run is over."""
    return "select_offer" if state.offers else END


# ------------------------------------------------------------------- graph
builder = StateGraph(TripState, context_schema=CallerContext, input_schema=TripInput)
builder.add_node("admit", admit)
builder.add_node("intake", intake)
builder.add_node("clarify", clarify)
builder.add_node("planner", planner)
builder.add_node("no_results", no_results)
builder.add_node("policy_check", policy_check)
builder.add_node("verify", verify)
# These three say where they go next themselves (they return a Command), so they need no edges.
builder.add_node("select_offer", select_offer)
builder.add_node("request_approval", request_approval)
builder.add_node("decide_approval", decide_approval)

builder.add_edge(START, "admit")  # admit sends the traveler's message on to intake
builder.add_conditional_edges("intake", after_intake)  # targets come from the Literal return type
builder.add_edge("clarify", "verify")
builder.add_conditional_edges("planner", after_planner)
builder.add_edge("no_results", "verify")
builder.add_conditional_edges("policy_check", after_policy)
builder.add_conditional_edges("verify", after_verify)

# The served graph has no checkpointer of its own: `langgraph dev` and LangGraph Platform supply
# theirs (configured in langgraph.json). Anything else that runs it must give it one: without, a
# pause is shown but nothing can answer it. Use build_graph().
graph = builder.compile()


def checkpoint_types() -> list[tuple[str, str]]:
    """Every model that can sit in a checkpoint, as the serializer's allowlist wants them. LangGraph
    restores unlisted types today with a warning and says it will refuse them in a later version.
    Used by build_graph() and by the Postgres checkpointer (db.py). The LangGraph dev server
    builds its own serializer and does not read this list."""
    return sorted(
        (domain_models.__name__, name)
        for name, cls in inspect.getmembers(domain_models, inspect.isclass)
        if issubclass(cls, BaseModel) and cls.__module__ == domain_models.__name__
    )


def build_graph(checkpointer=None):
    """The workflow with somewhere to keep its state between a pause and its answer: the
    checkpointer given, else Postgres when DATABASE_URL is set (db.py), else memory, for tests
    and the demo below. The service (trip_service.py) always passes one."""
    if checkpointer is None and os.environ.get("DATABASE_URL", "").strip():
        import db

        checkpointer = db.checkpointer(checkpoint_types())
    saver = checkpointer or InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=checkpoint_types()))
    return builder.compile(checkpointer=saver)


if __name__ == "__main__":
    print(graph.get_graph().draw_mermaid())
    demo = build_graph()  # with a checkpointer, so a pause can be answered

    runs = (
        ("W-1001", "Vancouver to Toronto on 2026-11-17, back on the 20th, under $400 USD."),
        ("W-1001", "Book me business class Vancouver to Toronto Nov 17, returning Nov 19."),
        ("W-2001", "Book me business class Toronto to Vancouver Nov 17, returning Nov 19."),
        ("W-1001", "Vancouver to Seattle Nov 17, back Nov 18."),
        ("W-1001", "Find flights Vancouver to Toronto on 2026-11-17."),
        ("W-1001", "Vancouver to Toronto Nov 17, back Nov 20, ideally direct, budget 600 CAD."),
    )
    for traveler_id, text in runs:
        w = WORKERS[traveler_id]
        print(f"\n=== {w.name} ({w.job_title}): {text}")
        # stream_mode="updates": one item per node, showing only what that node changed.
        state_in = {"messages": [HumanMessage(text)]}
        # Context: who is signed in and which trip this is. Nodes can read it; nothing can change it.
        context = CallerContext(tenant_id=w.tenant_id, user_id=traveler_id, trip_id=f"trip_{uuid.uuid4().hex[:8]}")
        # metadata lands on the LangSmith trace, so runs can be filtered (and later access-controlled) by tenant.
        # thread_id names the conversation the checkpointer keeps: a pause is answered on the same thread.
        config = {"metadata": {"tenant_id": w.tenant_id}, "configurable": {"thread_id": context.trip_id}}
        for update in demo.stream(state_in, config, context=context, stream_mode="updates"):
            for node, change in update.items():
                print(f"[{node}]")
                if node == "__interrupt__":  # the run paused; this is what the client is shown
                    print("   paused:", change[0].value.get("kind"), change[0].value.get("offer_ids", ""))
                    continue
                change = change or {}
                if "request" in change:
                    print("   request:", change["request"].model_dump(mode="json") if change["request"] else None)
                    print("   problems:", change["problems"])
                for m in change.get("messages", []):
                    if isinstance(m, AIMessage):  # admit also rewrites the thread's earlier messages
                        print("   AI:", m.content)
                for e in change.get("audit", []):
                    detail = " ".join(f"{k}={v[:60]}" for k, v in e.detail if k != "shown")
                    print(f"   audit: {e.event_type} by={e.actor.actor_id} on_behalf_of={e.actor.on_behalf_of} {detail}")
                if node == "planner":
                    print(f"   pool: {len(change['offers'])} offers ranked, sent to the policy check")
                else:
                    for o in change.get("offers", []):
                        print("  ", o.describe())
                if change.get("search_note") and node != "policy_check":
                    print("   note:", change["search_note"])
                for v in change.get("verdicts", []):
                    status = "IN POLICY" if v.in_policy else "OUT: " + "; ".join(v.reasons)
                    block = "" if v.bookable else "  NOT BOOKABLE"
                    print(
                        f"   {v.offer_id[-6:]} [{v.policy_id}] workday={v.action} needs={v.required_approval}  {status}{block}"
                    )

        # If the run paused for a pick: the traveler takes the first offer, then their manager
        # approves it, each answer arriving under that person's own context.
        paused = demo.get_state(config)
        if paused.next == ("select_offer",):
            first = paused.interrupts[0].value["offer_ids"][0]
            demo.invoke(Command(resume={"offer_id": first}), config, context=context)
            waiting = demo.get_state(config)
            if waiting.next == ("decide_approval",):
                snapshot = waiting.values["approval"]
                manager = CallerContext(tenant_id=w.tenant_id, user_id=w.manager_id, trip_id=context.trip_id)
                answer = {"snapshot_id": snapshot.snapshot_id, "offer_fingerprint": snapshot.offer_fingerprint, "approved": True}
                demo.invoke(Command(resume=answer), config, context=manager)
            done = demo.get_state(config).values
            print("   AI:", done["messages"][-1].content)
            for e in done["audit"][-3:]:
                print(f"   audit: {e.event_type} by={e.actor.kind}:{e.actor.actor_id} on_behalf_of={e.actor.on_behalf_of}")
