"""Day 2: a LangGraph StateGraph. Intake -> (Clarify | Planner -> Policy check).

Three ideas to step through in the debugger:
  1. State: one typed object every node reads; a node returns only the keys it changes.
  2. Nodes: plain functions (state) -> partial update. Only intake calls the LLM.
  3. Conditional edge: a function that reads state and returns the name of the next node.
"""

import datetime as dt
from decimal import Decimal
from typing import Annotated, Literal

from dotenv import load_dotenv
from langchain.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

from domain_models import (
    ApprovalSnapshot,
    FlightOffer,
    Policy,
    PolicyVerdict,
    TripDraft,
    TripRequest,
)
from llm import get_model
from trip import INTAKE_SYSTEM_PROMPT, finalize
from vendors import DuffelVendor, FlightVendor

load_dotenv()


# ------------------------------------------------------------------- state
# Graph state lives with the graph (it depends on LangGraph); domain models are in domain_models.py.
class TripState(BaseModel):
    # add_messages is a reducer: a node returns new messages and they are APPENDED, not overwritten.
    messages: Annotated[list[AnyMessage], add_messages] = Field(default_factory=list)
    request: TripRequest | None = None
    problems: list[str] = Field(default_factory=list)  # missing fields / validation errors from intake
    offers: list[FlightOffer] = Field(default_factory=list)
    verdicts: list[PolicyVerdict] = Field(default_factory=list)
    # WOC fields, filled on the persistence + approval day.
    approval: ApprovalSnapshot | None = None
    booking_ref: str | None = None


# SHORTCUT: one policy for everyone, seeded inline. Real fix: Workday-owned policy by traveler level
# and flight duration, loaded from config, on the policy/budget day.
POLICIES = [
    Policy(effective_from=dt.date(2026, 1, 1), max_fare=Decimal("400"), currency="USD", allowed_cabins=("economy",)),  # max_fare = whole trip
    Policy(
        effective_from=dt.date(2026, 7, 1),
        max_fare=Decimal("500"),
        currency="USD",
        allowed_cabins=("economy", "premium_economy"),
    ),
]


def policy_on(day: dt.date) -> Policy:
    """Latest policy already in effect on `day`."""
    return max((p for p in POLICIES if p.effective_from <= day), key=lambda p: p.effective_from)


# ------------------------------------------------------------------- nodes
vendor: FlightVendor = DuffelVendor()
extractor = get_model().with_structured_output(TripDraft, method="json_schema")


def intake(state: TripState) -> dict:
    """LLM: traveler text -> TripDraft. Code: draft -> validated TripRequest, or a list of problems."""
    system = SystemMessage(INTAKE_SYSTEM_PROMPT.format(today=dt.date.today()))
    draft = extractor.invoke([system, *state.messages])
    request, problems = finalize(draft)
    return {"request": request, "problems": problems}


def clarify(state: TripState) -> dict:
    """Deterministic: ask for what is missing. The run ends here; the traveler's reply starts the next one."""
    return {"messages": [AIMessage("Before I search, I need: " + "; ".join(state.problems) + ".")]}


def planner(state: TripState) -> dict:
    """Deterministic: search the vendor with the validated request."""
    req = state.request
    offers = vendor.search(
        req.origin,
        req.destination,
        req.date.isoformat(),
        return_date=req.return_date.isoformat() if req.return_date else None,
        max_price=req.max_price,
        max_stops=0 if req.nonstop == "require" else None,  # hard constraint = filter
        currency=req.currency,
        cabin=req.cabin,
    )
    if req.nonstop == "prefer":  # soft constraint = ranking
        offers = sorted(offers, key=lambda o: (o.max_stops > 0, o.price))
    return {"offers": offers}


def policy_check(state: TripState) -> dict:
    """Deterministic: code, not the model, says what is in policy."""
    policy = policy_on(dt.date.today())
    verdicts = []
    for o in state.offers:
        reasons = []
        for cabin in sorted({leg.cabin for leg in o.legs} - set(policy.allowed_cabins)):
            reasons.append(f"{cabin} cabin not allowed")
        # SHORTCUT: no FX; a fare in another currency is flagged, not converted.
        if o.currency != policy.currency:
            reasons.append(f"fare in {o.currency}, policy in {policy.currency}")
        elif o.price > policy.max_fare:
            reasons.append(f"{o.price} over the {policy.max_fare} {policy.currency} cap")
        verdicts.append(PolicyVerdict(offer_id=o.offer_id, in_policy=not reasons, reasons=tuple(reasons)))
    return {"verdicts": verdicts}


# ----------------------------------------------------------------- routing
def after_intake(state: TripState) -> Literal["clarify", "planner"]:
    return "planner" if state.request else "clarify"


# ------------------------------------------------------------------- graph
builder = StateGraph(TripState)
builder.add_node("intake", intake)
builder.add_node("clarify", clarify)
builder.add_node("planner", planner)
builder.add_node("policy_check", policy_check)

builder.add_edge(START, "intake")
builder.add_conditional_edges("intake", after_intake)  # targets come from the Literal return type
builder.add_edge("clarify", END)
builder.add_edge("planner", "policy_check")
builder.add_edge("policy_check", END)

graph = builder.compile()


if __name__ == "__main__":
    print(graph.get_graph().draw_mermaid())

    for text in (
        "Vancouver to Toronto on 2026-11-17, back on the 20th, under $400 USD.",
        "Book me business class Vancouver to Toronto Nov 17, returning Nov 19.",
        "Find flights Vancouver to Toronto on 2026-11-17.",
        "One-way Vancouver to Toronto on Nov 17, nonstop only.",
        "I need to get to Toronto next week.",
    ):
        print(f"\n=== {text}")
        # stream_mode="updates": one item per node, showing only what that node changed.
        for update in graph.stream({"messages": [HumanMessage(text)]}, stream_mode="updates"):
            for node, change in update.items():
                print(f"[{node}]")
                if "request" in change:
                    print("   request:", change["request"].model_dump(mode="json") if change["request"] else None)
                    print("   problems:", change["problems"])
                for m in change.get("messages", []):
                    print("   AI:", m.content)
                for o in change.get("offers", []):
                    print("  ", o.describe())
                for v in change.get("verdicts", []):
                    print("  ", v.offer_id[-6:], "IN POLICY" if v.in_policy else "OUT: " + "; ".join(v.reasons))
