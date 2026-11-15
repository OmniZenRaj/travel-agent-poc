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

from domain_models import CallerContext, FlightOption, FlightSearchResult, TravelerContext, TripDraft
from flight_search import nothing_left_note, rule_offers, search_offers, skipped_note
from policy import policy_for
from seed import POLICY_GROUPS, worker_in
from trip import finalize
from vendors import FlightVendor, VendorError, get_vendor


# ------------------------------------------------------------ worked example
# Layer 1, the core function: plain typed Python, no AI and no LangChain. Unit-test this.
def traveler_context(ctx: CallerContext, now: dt.datetime | None = None) -> TravelerContext:
    worker = worker_in(ctx.tenant_id, ctx.traveler_id)
    today = worker.local_date(now if now is not None else dt.datetime.now(dt.UTC))  # the traveler's date
    group = policy_for(worker, today, POLICY_GROUPS)
    return TravelerContext.from_worker(worker, group, today)


# Layer 2, the tool contract: the name, the docstring (the model reads it as the description),
# the arguments the model may supply, and how the result and errors are presented to it.
@tool
def travel_get_traveler_context(runtime: ToolRuntime[CallerContext]) -> str:
    """Returns who the current traveler is: name, job title, office, country, home airport,
    cost center and the travel policy group that applies to them today. Also returns today's date
    in the traveler's own time zone: you have no clock, so take the current date from here.

    Use this once at the start of a conversation, or when you need the traveler's home airport,
    policy group or today's date to plan a trip. It takes no arguments: the traveler is always the signed-in user.
    Do not use it to look up another person, to read policy rules (it returns only the policy's
    name and currency) or to see the traveler's trips.
    """
    # runtime.context is injected by the runtime; the model never sees or supplies it.
    # SHORTCUT: no audit event and no skill / permission check per call. Real fix: one wrapper that
    # every tool goes through (check access, record the call, map errors).
    return traveler_context(runtime.context).model_dump_json()


# ------------------------------------------------------------ flight search
UNAVAILABLE = (
    "The flight search failed. The vendor may be down, or it may have rejected the request: check that "
    "the airport codes are real IATA codes. Try once more; if it fails again, tell the traveler the "
    "search is unavailable and stop."
)


def search_flights(
    ctx: CallerContext, draft: TripDraft, vendor: FlightVendor, now: dt.datetime | None = None
) -> FlightSearchResult:
    """Validate what the traveler asked for, search, rule on every offer with their travel policy,
    and return the bookable options with the ruling on each. Every way this can end has its own status.

    Raises LookupError for an unknown traveler or a tenant with no travel policy: a system fault
    the model cannot fix, so it is not turned into a result.
    """
    # The clock is resolved once, here, so one call never sees two different times. "Today" is the
    # traveler's date, not the server's: a traveler in Sydney and a server in Oregon disagree for
    # most of the day.
    now = now if now is not None else dt.datetime.now(dt.UTC)
    worker = worker_in(ctx.tenant_id, ctx.traveler_id)
    today = worker.local_date(now)
    group = policy_for(worker, today, POLICY_GROUPS)

    request, problems = finalize(draft, today=today, default_currency=group.currency)
    if request is None:
        # SHORTCUT: a missing field comes back as its bare name ("origin"). Real fix: finalize
        # returns a sentence for each.
        return FlightSearchResult(status="needs_input", problems=tuple(problems))

    try:
        found = search_offers(request, vendor)
    except VendorError:
        # SHORTCUT: the adapter turns every HTTP error into VendorError, so a request the vendor
        # rejected (an airport code that does not exist) looks like an outage. Real fix: VendorError
        # says whether a retry can help, and a rejected request becomes needs_input.
        return FlightSearchResult(status="unavailable", note=UNAVAILABLE)

    skipped = skipped_note(found, request)
    if not found.offers:
        only_malformed = found.skipped_malformed and not (found.skipped_over_cap or found.skipped_other_currency)
        if only_malformed:  # the vendor answered, but with nothing we could read: not "no flights"
            return FlightSearchResult(status="unavailable", note=f"{skipped}. {UNAVAILABLE}")
        return FlightSearchResult(status="no_results", note=skipped or "No flights matched that request.")

    ruled = rule_offers(found.offers, group, now, today)
    if not ruled.shown:
        note = "; ".join(filter(None, [nothing_left_note(ruled), skipped]))
        return FlightSearchResult(status="blocked_by_policy" if ruled.blocked else "no_results", note=note)

    # SHORTCUT: the offers are discarded; only the options go back. offer_id is the vendor's global
    # id, not bound to this tenant, traveler or ruling. Real fix (the hold / booking tool): re-fetch
    # the offer by id, re-run policy.evaluate for the signed-in traveler, compare fingerprints, and
    # never accept a price or a ruling from the model.
    options = tuple(FlightOption.from_offer(offer, verdict) for offer, verdict in ruled.shown)
    return FlightSearchResult(status="ok", options=options, note=skipped)


@tool(args_schema=TripDraft)
def travel_search_flights(runtime: ToolRuntime[CallerContext], **kwargs) -> str:
    """Searches for flights for the current traveler and returns up to 5 options they are allowed to
    book, each with its price, times, stops, cabin, airlines, refund and change terms, and whether it
    is within their travel policy (and why not, if it is not).

    Required: origin, destination and date. A trip is a round trip unless the traveler said one-way:
    give return_date, or set one_way to true. Use travel_get_traveler_context first if you need the
    traveler's home airport. Pass only what the traveler stated; do not invent a price cap or a cabin.

    Read `status` in the result first:
    - ok: present the options. Refer to an option by its offer_id.
    - needs_input: ask the traveler for what `problems` lists, then call again. Do not guess.
    - no_results: nothing matched; say why (`note`) and suggest changing the request.
    - blocked_by_policy: flights exist but policy forbids all of them; suggest a travel admin.
    - unavailable: the search failed; follow `note`.

    Prices are live quotes and are checked again at booking. This tool does not book anything, and
    every booking needs a person's approval. Do not use it for hotels, rental cars, booking, or
    changing or cancelling an existing trip.
    """
    # runtime.context is injected; the model never sees or supplies it. Arguments that do not fit
    # TripDraft (an impossible date, an unknown cabin) never reach this function: LangChain returns
    # them to the model as a tool error naming the field.
    # SHORTCUT: no audit event and no skill / permission check per call (as in the worked example).
    # Real fix: one wrapper that every tool goes through.
    draft = TripDraft(**kwargs)
    return search_flights(runtime.context, draft, get_vendor()).model_dump_json()


# TODO(Ranjit): travel_get_policy
#   Arguments: booking_type.  Body: policy_for(...).  Result: the rules in plain terms + policy version.


# The tools an agent is offered. Keep it short: every entry costs prompt tokens and a chance to mis-pick.
TOOLS = [travel_get_traveler_context, travel_search_flights]
