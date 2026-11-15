"""The trip workflow: a LangGraph StateGraph. Intake -> (Clarify | Planner -> Policy check) -> Verify.

Three ideas to step through in the debugger:
  1. State: one typed object every node reads; a node returns only the keys it changes.
  2. Nodes: plain functions (state) -> partial update. Only intake calls the LLM.
  3. Conditional edge: a function that reads state and returns the name of the next node.
"""

import datetime as dt
import logging
import operator
import os
import pathlib
import traceback
import uuid
from collections import Counter
from typing import Annotated, Literal

from dotenv import load_dotenv
from langchain.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.exceptions import OutputParserException
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.runtime import Runtime
from pydantic import BaseModel, Field, ValidationError

from audit import audit_event, delegate_actor
from domain_models import (
    ApprovalSnapshot,
    AuditEvent,
    AuditEventType,
    FlightOffer,
    FlightSearchStatus,
    PolicyVerdict,
    CallerContext,
    ConversationTurn,
    FlightSearchRun,
    TripDraft,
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
from policy import policy_for
from seed import POLICY_GROUPS, WORKERS, worker_in
from trip import INTAKE_SYSTEM_PROMPT, finalize
from vendors import VendorError, get_vendor
from verifier import verify_run

load_dotenv()
logger = logging.getLogger(__name__)


# ------------------------------------------------------------------- state
# Graph state lives with the graph (it depends on LangGraph); domain models are in domain_models.py.
class TripState(BaseModel):
    # add_messages is a reducer: a node returns new messages and they are APPENDED, not overwritten.
    messages: Annotated[list[AnyMessage], add_messages] = Field(default_factory=list)
    # Tenant, traveler and trip id are NOT state: no node may change them. They arrive as the run's
    # context (CallerContext), built from the signed-in session, never from the request body or the LLM.
    draft: TripDraft | None = None  # what the model wrote, before code checked it; kept for the verifier
    request: TripRequest | None = None
    problems: list[str] = Field(default_factory=list)  # missing fields / validation errors from intake
    offers: list[FlightOffer] = Field(default_factory=list)
    search_note: str | None = None  # why there are few or no offers (skipped currencies, vendor down)
    # Why there is nothing to show, in the agent tool's terms (flight_search decides it for both).
    # None while there are offers.
    search_status: FlightSearchStatus | None = None
    verdicts: list[PolicyVerdict] = Field(default_factory=list)
    # WOC fields, filled on the persistence + approval day.
    approval: ApprovalSnapshot | None = None
    booking_ref: str | None = None
    # operator.add is a reducer, like add_messages: each node returns its new events and they are appended.
    # SHORTCUT: the trail lives in graph state. Real fix: an append-only audit store, written in the
    # same transaction as the decision it records.
    audit: Annotated[list[AuditEvent], operator.add] = Field(default_factory=list)


class TripInput(BaseModel):
    """What a caller may send: messages, and nothing else. Without this the graph would accept its
    whole state as input, so a caller could supply its own offers, verdicts or approval."""

    messages: Annotated[list[AnyMessage], add_messages]  # required; an empty list is handled by intake


def _record(ctx: CallerContext, event_type: AuditEventType, subject_id: str | None = None, **detail: object) -> list[AuditEvent]:
    """One audit event: By = the agent's delegate identity, On behalf of = the traveler."""
    actor = delegate_actor(ctx.tenant_id, ctx.traveler_id)
    return [audit_event(ctx.tenant_id, actor, ctx.trip_id, event_type, subject_id, **detail)]


# ------------------------------------------------------------------- nodes
# Default method = tool calling: the one structured-output path every Bedrock model supports.
extractor = get_model().with_structured_output(TripDraft)


def _now() -> dt.datetime:
    """The one clock the nodes read: an instant in UTC. "Today" is derived from it per traveler."""
    return dt.datetime.now(dt.UTC)


# What the traveler is asked for when the model returned no draft at all. It reads after
# "Before I search, I need:" (see clarify).
UNREAD = "your request again in one message (where from, where to, and the dates), because I could not read the last one"


def intake(state: TripState, runtime: Runtime[CallerContext]) -> dict:
    """LLM: traveler text -> TripDraft. Code: draft -> validated TripRequest, or a list of problems."""
    ctx = runtime.context  # read-only facts about this run; a node asks for it by adding the parameter
    worker = worker_in(ctx.tenant_id, ctx.traveler_id)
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
    if unread:
        # Say what happened. Asking for "origin; destination; date" would be untrue: the traveler
        # may have given all of them.
        request, problems = None, [UNREAD]
    else:
        request, problems = finalize(draft, today=today, default_currency=policy_currency)
    # A new request invalidates everything derived from the previous one.
    # SHORTCUT: approval and booking_ref are not reset here; that belongs to the approval build,
    # where a changed request must also void a pending approval.
    if request:
        event = _record(ctx, "request_captured", request=request.model_dump_json())
    else:
        event = _record(ctx, "clarification_requested", problems="; ".join(problems))
    return {
        "draft": draft,
        "request": request,
        "problems": problems,
        "offers": [],
        "verdicts": [],
        "search_note": None,
        "search_status": None,
        "audit": event,
    }


def clarify(state: TripState) -> dict:
    """Deterministic: ask for what is missing. The run ends here; the traveler's reply starts the next one."""
    return {"messages": [AIMessage("Before I search, I need: " + "; ".join(state.problems) + ".")]}


def planner(state: TripState, runtime: Runtime[CallerContext]) -> dict:
    """Deterministic: search the vendor with the validated request and rank. The search itself is
    flight_search.search_offers, shared with the agent tool."""
    ctx = runtime.context
    req = state.request
    try:
        result = search_offers(req, get_vendor())
    except VendorError:
        event = _record(ctx, "offers_searched", vendor="duffel", outcome="vendor unavailable")
        return {"offers": [], "search_note": None, "search_status": "unavailable", "audit": event}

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
    return {"messages": [AIMessage(text)]}


def policy_check(state: TripState, runtime: Runtime[CallerContext]) -> dict:
    """Deterministic: code, not the model, says what is in policy and what approval it needs.

    The ruling is flight_search.rule_offers, shared with the agent tool: drop the expired, rule on
    the whole pool, drop what policy blocks outright, keep the first few.
    """
    ctx = runtime.context
    now = _now()
    worker = worker_in(ctx.tenant_id, ctx.traveler_id)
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
    worker = worker_in(ctx.tenant_id, ctx.traveler_id)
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
    ctx = runtime.context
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


# ----------------------------------------------------------------- routing
def after_intake(state: TripState) -> Literal["clarify", "planner"]:
    return "planner" if state.request else "clarify"


def after_planner(state: TripState) -> Literal["policy_check", "no_results"]:
    return "policy_check" if state.offers else "no_results"


def after_policy(state: TripState) -> Literal["no_results", "verify"]:
    return "verify" if state.offers else "no_results"


# ------------------------------------------------------------------- graph
builder = StateGraph(TripState, context_schema=CallerContext, input_schema=TripInput)
builder.add_node("intake", intake)
builder.add_node("clarify", clarify)
builder.add_node("planner", planner)
builder.add_node("no_results", no_results)
builder.add_node("policy_check", policy_check)
builder.add_node("verify", verify)

builder.add_edge(START, "intake")
builder.add_conditional_edges("intake", after_intake)  # targets come from the Literal return type
builder.add_edge("clarify", "verify")
builder.add_conditional_edges("planner", after_planner)
builder.add_edge("no_results", "verify")
builder.add_conditional_edges("policy_check", after_policy)
builder.add_edge("verify", END)  # every run is verified on its way out, whichever way it ended

graph = builder.compile()


if __name__ == "__main__":
    print(graph.get_graph().draw_mermaid())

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
        context = CallerContext(tenant_id=w.tenant_id, traveler_id=traveler_id, trip_id=f"trip_{uuid.uuid4().hex[:8]}")
        # metadata lands on the LangSmith trace, so runs can be filtered (and later access-controlled) by tenant.
        config = {"metadata": {"tenant_id": w.tenant_id}}
        for update in graph.stream(state_in, config, context=context, stream_mode="updates"):
            for node, change in update.items():
                print(f"[{node}]")
                if "request" in change:
                    print("   request:", change["request"].model_dump(mode="json") if change["request"] else None)
                    print("   problems:", change["problems"])
                for m in change.get("messages", []):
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
