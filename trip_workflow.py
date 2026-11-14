"""The trip workflow: a LangGraph StateGraph. Intake -> (Clarify | Planner -> Policy check).

Three ideas to step through in the debugger:
  1. State: one typed object every node reads; a node returns only the keys it changes.
  2. Nodes: plain functions (state) -> partial update. Only intake calls the LLM.
  3. Conditional edge: a function that reads state and returns the name of the next node.
"""

import datetime as dt
import operator
import uuid
from typing import Annotated, Literal

from dotenv import load_dotenv
from langchain.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.runtime import Runtime
from pydantic import BaseModel, Field

from audit import audit_event, delegate_actor
from domain_models import (
    ApprovalSnapshot,
    AuditEvent,
    AuditEventType,
    FlightOffer,
    PolicyVerdict,
    CallerContext,
    TripDraft,
    TripRequest,
)
from llm import get_model
from policy import evaluate, policy_for
from seed import POLICY_GROUPS, WORKERS, worker_in
from trip import INTAKE_SYSTEM_PROMPT, finalize
from vendors import DuffelVendor, FlightVendor, VendorError

load_dotenv()


# ------------------------------------------------------------------- state
# Graph state lives with the graph (it depends on LangGraph); domain models are in domain_models.py.
class TripState(BaseModel):
    # add_messages is a reducer: a node returns new messages and they are APPENDED, not overwritten.
    messages: Annotated[list[AnyMessage], add_messages] = Field(default_factory=list)
    # Tenant, traveler and trip id are NOT state: no node may change them. They arrive as the run's
    # context (CallerContext), built from the signed-in session, never from the request body or the LLM.
    request: TripRequest | None = None
    problems: list[str] = Field(default_factory=list)  # missing fields / validation errors from intake
    offers: list[FlightOffer] = Field(default_factory=list)
    search_note: str | None = None  # why there are few or no offers (skipped currencies, vendor down)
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
vendor: FlightVendor = DuffelVendor()
# Default method = tool calling: the one structured-output path every Bedrock model supports.
extractor = get_model().with_structured_output(TripDraft)

SEARCH_POOL = 20  # how many offers to fetch and rank
SHOW = 5  # how many to keep after ranking


def intake(state: TripState, runtime: Runtime[CallerContext]) -> dict:
    """LLM: traveler text -> TripDraft. Code: draft -> validated TripRequest, or a list of problems."""
    ctx = runtime.context  # read-only facts about this run; a node asks for it by adding the parameter
    today = dt.date.today()
    system = SystemMessage(INTAKE_SYSTEM_PROMPT.format(today=today))
    # Models require the conversation to start with the traveler. Drop anything before the first
    # human message; with no human message at all there is nothing to extract, so skip the model.
    first_human = next((i for i, m in enumerate(state.messages) if isinstance(m, HumanMessage)), None)
    if first_human is None:
        draft = TripDraft()
    else:
        draft = extractor.invoke([system, *state.messages[first_human:]])
    # A cap stated without a currency is read in the traveler's policy currency.
    policy_currency = policy_for(worker_in(ctx.tenant_id, ctx.traveler_id), today, POLICY_GROUPS).currency
    request, problems = finalize(draft, today=today, default_currency=policy_currency)
    # A new request invalidates everything derived from the previous one.
    # SHORTCUT: approval and booking_ref are not reset here; that belongs to the approval build,
    # where a changed request must also void a pending approval.
    if request:
        event = _record(ctx, "request_captured", request=request.model_dump_json())
    else:
        event = _record(ctx, "clarification_requested", problems="; ".join(problems))
    return {"request": request, "problems": problems, "offers": [], "verdicts": [], "search_note": None, "audit": event}


def clarify(state: TripState) -> dict:
    """Deterministic: ask for what is missing. The run ends here; the traveler's reply starts the next one."""
    return {"messages": [AIMessage("Before I search, I need: " + "; ".join(state.problems) + ".")]}


def planner(state: TripState, runtime: Runtime[CallerContext]) -> dict:
    """Deterministic: search the vendor with the validated request, rank, then cut."""
    ctx = runtime.context
    req = state.request
    try:
        result = vendor.search(
            req.origin,
            req.destination,
            req.date.isoformat(),
            return_date=req.return_date.isoformat() if req.return_date else None,
            max_price=req.max_price,
            max_stops=0 if req.nonstop == "require" else None,  # hard constraint = filter
            currency=req.currency,
            limit=SEARCH_POOL,
            cabin=req.cabin,
        )
    except VendorError:
        event = _record(ctx, "offers_searched", vendor="duffel", outcome="vendor unavailable")
        return {"offers": [], "search_note": "The flight search is unavailable right now.", "audit": event}

    offers = list(result.offers)  # cheapest first
    if req.nonstop == "prefer":  # soft constraint = ranking
        offers.sort(key=lambda o: (o.max_stops > 0, o.price))
    notes = []
    if result.skipped_other_currency:
        notes.append(f"{result.skipped_other_currency} offers priced in another currency were left out")
    if result.skipped_over_cap:
        notes.append(f"{result.skipped_over_cap} offers were over your {req.max_price} {req.currency} cap")
    # The whole ranked pool goes to the policy check; the cut to SHOW happens after it,
    # so blocked offers cannot crowd out a bookable one further down the list.
    event = _record(
        ctx,
        "offers_searched",
        vendor="duffel",
        returned=len(offers),
        skipped_other_currency=result.skipped_other_currency or None,
        skipped_over_cap=result.skipped_over_cap or None,
    )
    return {"offers": offers, "search_note": "; ".join(notes) or None, "audit": event}


def no_results(state: TripState) -> dict:
    """Deterministic: never end silently. Say why there is nothing and what to do next."""
    reason = state.search_note or "No flights matched that request"
    text = f"I found no bookable flights. {reason.rstrip('.')}. You can change the request, or ask a travel admin to book it."
    return {"messages": [AIMessage(text)]}


def policy_check(state: TripState, runtime: Runtime[CallerContext]) -> dict:
    """Deterministic: code, not the model, says what is in policy and what approval it needs.

    Rules on the whole pool, drops what policy blocks outright, then keeps the first SHOW.
    """
    ctx = runtime.context
    today = dt.date.today()
    group = policy_for(worker_in(ctx.tenant_id, ctx.traveler_id), today, POLICY_GROUPS)
    ruled = [(o, evaluate(o, group, booked_on=today)) for o in state.offers]
    bookable = [(o, v) for o, v in ruled if v.bookable][:SHOW]
    note = state.search_note
    if not bookable and ruled:
        note = "; ".join(filter(None, [note, f"all {len(ruled)} options are blocked by travel policy"]))
    event = _record(
        ctx,
        "policy_evaluated",
        subject_id=group.policy_id,
        policy_effective_from=group.effective_from,
        rules_fingerprint=group.rules_fingerprint,
        evaluated_on=today,
        ruled=len(ruled),
        bookable=sum(v.bookable for _, v in ruled),
        shown=",".join(o.offer_id for o, _ in bookable) or None,
    )
    return {"offers": [o for o, _ in bookable], "verdicts": [v for _, v in bookable], "search_note": note, "audit": event}


# ----------------------------------------------------------------- routing
def after_intake(state: TripState) -> Literal["clarify", "planner"]:
    return "planner" if state.request else "clarify"


def after_planner(state: TripState) -> Literal["policy_check", "no_results"]:
    return "policy_check" if state.offers else "no_results"


def after_policy(state: TripState) -> Literal["no_results", "__end__"]:
    return END if state.offers else "no_results"


# ------------------------------------------------------------------- graph
builder = StateGraph(TripState, context_schema=CallerContext, input_schema=TripInput)
builder.add_node("intake", intake)
builder.add_node("clarify", clarify)
builder.add_node("planner", planner)
builder.add_node("no_results", no_results)
builder.add_node("policy_check", policy_check)

builder.add_edge(START, "intake")
builder.add_conditional_edges("intake", after_intake)  # targets come from the Literal return type
builder.add_edge("clarify", END)
builder.add_conditional_edges("planner", after_planner)
builder.add_edge("no_results", END)
builder.add_conditional_edges("policy_check", after_policy)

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
