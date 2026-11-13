"""Travel tools: the functions an AI agent can call. The tool is the product; the agent is its client.

Each tool has two layers here (the third layer, the agent, belongs to whoever uses the tool):
  1. Core function: plain typed Python over our own modules; Pydantic in, Pydantic out. Unit-tested.
  2. Tool contract: name, docstring (the model reads it as the description) and typed arguments.
     Tenant and traveler come from `runtime.context`, never from the model. Returns small JSON.

Checklist for every tool (docs: see memory "agent-tool-design-guides"):
  - Would a new team member use it correctly from the description alone? Say when NOT to use it.
  - Can the arguments express an invalid call? Use Literal / enums and unambiguous names.
  - Is the result small and only what the agent needs for its next step?
  - Does a failure say what was wrong and what a valid call looks like?
"""

import datetime as dt

from langchain.tools import ToolRuntime, tool

from domain_models import SessionContext, TravelerContext
from policy import policy_for
from seed import POLICY_GROUPS, worker_in


# ------------------------------------------------------------ worked example
# Layer 1, the core function: plain typed Python, no AI and no LangChain. Unit-test this.
def traveler_context(ctx: SessionContext, today: dt.date | None = None) -> TravelerContext:
    worker = worker_in(ctx.tenant_id, ctx.traveler_id)
    group = policy_for(worker, today or dt.date.today(), POLICY_GROUPS)
    return TravelerContext(
        name=worker.name,
        job_title=worker.job_title,
        office=worker.office,
        country=worker.country,
        home_airport=worker.home_airport,
        cost_center_id=worker.cost_center_id,
        policy_id=group.policy_id,
        policy_name=group.name,
        policy_currency=group.currency,
    )


# Layer 2, the tool contract: the name, the docstring (the model reads it as the description),
# the arguments the model may supply, and how the result and errors are presented to it.
@tool
def travel_get_traveler_context(runtime: ToolRuntime[SessionContext]) -> str:
    """Returns who the current traveler is: name, job title, office, country, home airport,
    cost center and the travel policy group that applies to them today.

    Use this once at the start of a conversation, or when you need the traveler's home airport or
    policy group to plan a trip. It takes no arguments: the traveler is always the signed-in user.
    Do not use it to look up another person, to read policy rules (it returns only the policy's
    name and currency) or to see the traveler's trips.
    """
    # runtime.context is injected by the runtime; the model never sees or supplies it.
    # SHORTCUT: no audit event and no skill / permission check per call. Real fix: one wrapper that
    # every tool goes through (check access, record the call, map errors).
    return traveler_context(runtime.context).model_dump_json()


# ------------------------------------------------------------- yours to type
# TODO(Ranjit): travel_search_flights
#   Arguments: origin, destination, date, return_date | one_way, cabin, nonstop, max_price, currency.
#              (TripDraft in domain_models.py already has this shape; `args_schema=TripDraft` reuses it.)
#   Body:      trip.finalize -> vendor.search -> policy.evaluate, as in trip_workflow's intake / planner / policy_check.
#   Result:    at most 5 offers, each with offer_id, price, expiry and the policy verdict + reasons.
#   Errors:    when finalize returns problems, return them as text the agent can act on; do not raise.
#
# TODO(Ranjit): travel_get_policy
#   Arguments: booking_type.  Body: policy_for(...).  Result: the rules in plain terms + policy version.


# The tools an agent is offered. Keep it short: every entry costs prompt tokens and a chance to mis-pick.
TOOLS = [travel_get_traveler_context]
