"""Flight search and ruling, written once. The graph nodes (trip_workflow.py) and the agent tool
(travel_tools.py) both call these, so the two cannot drift apart.

Pure functions: no LangChain, no audit events, no clock of their own. The caller records what
happened and says what time it is.
"""

import datetime as dt

from domain_models import FlightOffer, RuledOffers, SearchResult, TravelPolicyGroup, TripRequest
from policy import evaluate
from vendors import FlightVendor

SEARCH_POOL = 20  # how many offers to fetch and rank
SHOW = 5  # how many to keep after the policy check


def search_offers(request: TripRequest, vendor: FlightVendor) -> SearchResult:
    """Search the vendor for a validated request and rank the offers. Raises VendorError.

    A hard constraint is a filter (nonstop "require" -> the vendor returns no connections); a soft
    one is ranking (nonstop "prefer" -> nonstop first, then by price).
    """
    result = vendor.search(
        request.origin,
        request.destination,
        request.date.isoformat(),
        return_date=request.return_date.isoformat() if request.return_date else None,
        max_price=request.max_price,
        max_stops=0 if request.nonstop == "require" else None,
        currency=request.currency,
        limit=SEARCH_POOL,
        cabin=request.cabin,
    )
    if request.nonstop != "prefer":
        return result  # cheapest first, as the vendor returned them
    ranked = sorted(result.offers, key=lambda o: (o.max_stops > 0, o.price))
    return result.model_copy(update={"offers": tuple(ranked)})


def _offers(n: int) -> str:
    return f"{n} offer was" if n == 1 else f"{n} offers were"


def skipped_note(result: SearchResult, request: TripRequest) -> str | None:
    """What the search left out, in words; None when nothing was."""
    notes = []
    if result.skipped_over_cap:
        notes.append(f"{_offers(result.skipped_over_cap)} over your {request.max_price} {request.currency} cap")
    if result.skipped_other_currency:
        notes.append(f"{_offers(result.skipped_other_currency)} priced in another currency and left out")
    if result.skipped_malformed:
        notes.append(f"{_offers(result.skipped_malformed)} unreadable as sent by the vendor")
    return "; ".join(notes) or None


def rule_offers(
    offers: tuple[FlightOffer, ...], group: TravelPolicyGroup, now: dt.datetime, today: dt.date
) -> RuledOffers:
    """Decide which offers may be shown: drop the expired, rule on the rest, drop what policy
    blocks, keep the first SHOW. Counts what it dropped.

    Two clocks on purpose: `now` is an instant, compared with each offer's expiry; `today` is the
    traveler's calendar date (Worker.local_date), which policy counts days ahead from."""
    # Rule on the whole pool, then cut: a blocked offer near the top must not crowd out a bookable
    # one further down the list.
    live = [o for o in offers if o.expires_at > now]
    ruled = [(o, evaluate(o, group, booked_on=today)) for o in live]
    bookable = [(o, v) for o, v in ruled if v.bookable]
    return RuledOffers(
        shown=tuple(bookable[:SHOW]),
        expired=len(offers) - len(live),
        blocked=len(ruled) - len(bookable),
    )


def nothing_left_note(ruled: RuledOffers) -> str | None:
    """Why the policy check left nothing to show, in words; None when it left something."""
    if ruled.shown:
        return None
    notes = []
    if ruled.blocked:
        notes.append(f"{_offers(ruled.blocked)} blocked by travel policy")
    if ruled.expired:
        notes.append(f"{_offers(ruled.expired)} no longer on sale")
    return "; ".join(notes) or None
