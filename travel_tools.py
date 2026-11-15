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
from typing import Annotated, Any

from langchain.tools import InjectedToolArg, ToolRuntime, tool
from pydantic import ConfigDict, Field

from domain_models import (
    AgentSchema,
    CallerContext,
    FlightSearchResult,
    FlightSearchRun,
    TravelerContext,
    TravelPolicySummary,
    TripDraft,
)
from flight_search import (
    empty_pool_status,
    nothing_left_note,
    nothing_shown_status,
    rule_offers,
    search_offers,
    skipped_note,
)
from policy import policy_for
from seed import POLICY_GROUPS, worker_in
from trip import complete, finalize
from vendors import FlightVendor, VendorError, get_vendor


# ------------------------------------------------------------ worked example
# Layer 1, the core function: plain typed Python, no AI and no LangChain. Unit-test this.
def traveler_context(ctx: CallerContext, now: dt.datetime | None = None) -> TravelerContext:
    worker = worker_in(ctx.tenant_id, ctx.user_id)
    today = worker.local_date(now if now is not None else dt.datetime.now(dt.UTC))  # the traveler's date
    group = policy_for(worker, today, POLICY_GROUPS)
    return TravelerContext.from_worker(worker, group, today)


class NoArguments(AgentSchema):
    """What LangChain validates a call to a tool with no arguments against: only the runtime it
    injects. Without this LangChain builds a lax schema and drops whatever the model sends, so a
    call with booking_type="hotel" would return flight rules with no sign that they are flight
    rules. With it the model sees no arguments, and one it invents comes back as a tool error
    naming it.

    Here and not in domain_models.py for the same reason as SearchFlightsArguments: LangChain."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    runtime: Annotated[Any, InjectedToolArg] = Field(description="Injected by LangChain; never supplied by the model.")


# Layer 2, the tool contract: the name, the docstring (the model reads it as the description),
# the arguments the model may supply, and how the result and errors are presented to it.
@tool(args_schema=NoArguments)
def travel_get_traveler_context(runtime: ToolRuntime[CallerContext]) -> str:
    """Returns who the current traveler is: name, job title, office, country, home airport,
    cost center and the travel policy group that applies to them today. Also returns today's date
    in the traveler's own time zone: you have no clock, so take the current date from here.

    Use this once at the start of a conversation, or when you need the traveler's home airport,
    policy group or today's date to plan a trip. It takes no arguments: the traveler is always the signed-in user.
    Do not use it to look up another person, to read policy rules (use travel_get_policy) or to
    see the traveler's trips.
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


def run_flight_search(
    ctx: CallerContext,
    draft: TripDraft,
    vendor: FlightVendor,
    now: dt.datetime | None = None,
    home_airport: str | None = None,
) -> FlightSearchRun:
    """Validate what the traveler asked for, search, rule on every offer with their travel policy,
    and return the whole run: the request, the policy that ruled, and the offers shown with the
    verdict on each. Every way this can end has its own status.

    home_airport: when given, an origin the draft lacks defaults to it, by the graph's own rule
    (trip.complete); the run's `draft` stays what was passed in. The agent tool passes none.

    Raises LookupError for an unknown traveler or a tenant with no travel policy: a system fault
    the model cannot fix, so it is not turned into a result.
    """
    # The clock is resolved once, here, so one call never sees two different times. "Today" is the
    # traveler's date, not the server's: a traveler in Sydney and a server in Oregon disagree for
    # most of the day.
    now = now if now is not None else dt.datetime.now(dt.UTC)
    worker = worker_in(ctx.tenant_id, ctx.user_id)
    today = worker.local_date(now)
    group = policy_for(worker, today, POLICY_GROUPS)

    def run(status: str, **parts: object) -> FlightSearchRun:
        return FlightSearchRun(
            draft=draft,
            status=status,
            policy_id=group.policy_id,
            policy_effective_from=group.effective_from,
            rules_fingerprint=group.rules_fingerprint,
            evaluated_on=today,
            **parts,
        )

    # SHORTCUT: the agent tool still requires an origin (it passes no home airport). Real fix:
    # decide the default with the tool's consumers.
    completed, _ = complete(draft, home_airport)
    request, problems = finalize(completed, today=today, default_currency=group.currency)
    if request is None:
        # SHORTCUT: a missing field comes back as its bare name ("origin"). Real fix: finalize
        # returns a sentence for each.
        return run("needs_input", problems=tuple(problems))

    try:
        found = search_offers(request, vendor)
    except VendorError:
        # SHORTCUT: the adapter turns every HTTP error into VendorError, so a request the vendor
        # rejected (an airport code that does not exist) looks like an outage. Real fix: VendorError
        # says whether a retry can help, and a rejected request becomes needs_input.
        return run("unavailable", request=request, note=UNAVAILABLE)

    skipped = skipped_note(found, request)
    if not found.offers:
        if empty_pool_status(found) == "unavailable":  # nothing we could read: not "no flights"
            return run("unavailable", request=request, note=f"{skipped}. {UNAVAILABLE}")
        return run("no_results", request=request, note=skipped or "No flights matched that request.")

    ruled = rule_offers(found.offers, group, now, today)
    if not ruled.shown:
        note = "; ".join(filter(None, [nothing_left_note(ruled), skipped]))
        return run(nothing_shown_status(ruled), request=request, note=note)

    # SHORTCUT: the run is returned to the caller and not stored. offer_id is the vendor's global
    # id, not bound to this tenant, traveler or ruling. Real fix (the hold / booking tool): store
    # the run, re-fetch the offer by id, re-run policy.evaluate for the signed-in traveler, compare
    # fingerprints, and never accept a price or a ruling from the model.
    return run("ok", request=request, shown=ruled.shown, note=skipped)


def search_flights(
    ctx: CallerContext, draft: TripDraft, vendor: FlightVendor, now: dt.datetime | None = None
) -> FlightSearchResult:
    """What the agent tool returns: the model-facing view of run_flight_search. Only the options
    go to the model; the offers and verdicts stay in code."""
    return FlightSearchResult.from_run(run_flight_search(ctx, draft, vendor, now))


class SearchFlightsArguments(TripDraft):
    """What LangChain validates a call against: the TripDraft the model writes, plus the runtime
    LangChain adds before it validates. TripDraft refuses unknown fields, so the injected argument
    has to be declared or every call would be refused. An injected field is left out of the schema
    the model sees (a test checks the model sees exactly TripDraft).

    The one model outside domain_models.py: that file must not import LangChain."""

    runtime: Annotated[Any, InjectedToolArg] = Field(description="Injected by LangChain; never supplied by the model.")


@tool(args_schema=SearchFlightsArguments)
def travel_search_flights(runtime: ToolRuntime[CallerContext], **kwargs) -> str:
    """Searches for flights for the current traveler and returns up to 5 options they are allowed to
    book, each with its price, times, stops, cabin, airlines, refund and change terms, and whether it
    is within their travel policy (and why not, if it is not). Options within policy come first.

    It searches for one adult, the traveler, and prices are for that one person. It cannot search
    for a group, a time of day or an airline: it accepts only the arguments listed, and rejects any other.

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
    # TripDraft (an impossible date, an unknown cabin, a field it does not have such as passengers)
    # never reach this function: LangChain returns them to the model as a tool error naming the field.
    # SHORTCUT: no audit event and no skill / permission check per call (as in the worked example).
    # Real fix: one wrapper that every tool goes through.
    draft = TripDraft(**kwargs)
    return search_flights(runtime.context, draft, get_vendor()).model_dump_json()


# ------------------------------------------------------------ travel policy
def travel_policy(ctx: CallerContext, now: dt.datetime | None = None) -> TravelPolicySummary:
    """The flight rules of the signed-in traveler's travel policy, as they apply on the traveler's
    date today. It states the rules; it rules on nothing.

    Raises LookupError for an unknown traveler or a tenant with no travel policy, as run_flight_search does.
    """
    worker = worker_in(ctx.tenant_id, ctx.user_id)
    today = worker.local_date(now if now is not None else dt.datetime.now(dt.UTC))
    return TravelPolicySummary.from_group(policy_for(worker, today, POLICY_GROUPS), today)


@tool(args_schema=NoArguments)
def travel_get_policy(runtime: ToolRuntime[CallerContext]) -> str:
    """Returns the flight rules of the current traveler's travel policy as they apply today, for
    domestic and for international flights separately: the highest cabin allowed, the price limit,
    how many days ahead a flight must be booked, whether basic economy fares are allowed, whether a
    ticket must be refundable or changeable, the airlines that are restricted, and what happens to
    a flight within the rules and outside them.

    Use it when the traveler asks what they are allowed to book, or to explain why an option from
    travel_search_flights is outside policy. It takes no arguments and rejects any: the policy is
    always the signed-in traveler's.

    How to read the result:
    - domestic applies to a flight that stays inside one country, international to a flight
      between two countries.
    - Cabins from lowest to highest: economy, premium_economy, business, first.
    - highest_cabin_by_leg_hours: each direction of a trip is judged on its own travel time,
      connections included. Find the row whose from_hours (inclusive) and up_to_hours (exclusive;
      null means no upper end) contain that time; highest_cabin is the highest cabin allowed.
    - max_price_by_longest_leg_hours: the limit is on the total price of the whole trip, all
      directions and taxes, and the row is chosen by the longer direction. A price equal to
      max_price is allowed. A null max_price means no limit for trips that long.
    - required_days_ahead: fewest calendar days between the day of booking and the departure date;
      null means no rule.
    - basic_economy_allowed, must_be_refundable, must_be_changeable: true or false.
    - restricted_airlines: airline codes; a flight sold or operated by one is outside policy.
    - A flight is also outside policy when a fact a rule needs is unknown or cannot be compared:
      the cabin is not confirmed, the fare name is unknown while basic economy is not allowed, the
      refund or change terms are unknown while they are required, the price is not in the policy's
      currency, or the countries of the route are unknown (it is then judged by the domestic rules).
    - Every booking needs a person's approval. when_within_rules and when_outside_rules say
      needs_approval (it can be booked once approved) or blocked (it cannot be booked).
    - effective_from is the date this version of the policy began. The rules are those in force
      on as_of, the traveler's date today; a booking made on a later date may come under a newer version.

    Do not use it to decide whether a particular flight is within policy: travel_search_flights
    rules on every option it returns, and that ruling is the only one that counts. You do not know
    a flight's travel time or fare name before a search. It covers flights only: it has no hotel,
    rental car or rail rules, and it cannot show another person's policy or change a policy.
    """
    # SHORTCUT: no audit event and no skill / permission check per call (as in the worked example).
    # Real fix: one wrapper that every tool goes through.
    return travel_policy(runtime.context).model_dump_json()


# The tools an agent is offered. Keep it short: every entry costs prompt tokens and a chance to mis-pick.
TOOLS = [travel_get_traveler_context, travel_get_policy, travel_search_flights]
