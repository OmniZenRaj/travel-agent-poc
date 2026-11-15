"""The run verifier: takes one finished flight search and reports what it found. It decides
nothing and gates nothing (shadow mode): the report is a record for a person, and later the data
that thresholds are set from. Spec: temp/.planning/spec-2026-11-14-1858.md.

Three parts, cheapest first:
  1. verify_options      exact code checks: the offers match the request, the right policy ruled,
                         each verdict replays, each offer still exists at the vendor.
  2. verify_intake       a judge model says what the traveler stated, one narrow question per
                         aspect; code compares each answer with the request.
  3. cross_check_policy  for offers the verdict calls within policy: a second reading of four
                         policy rules, separate from policy.evaluate. Code works out which limit
                         applies (PolicyFacts, written apart from policy.py); a judge model
                         compares each fact with its limit.

"Not run" is never "passed". The checks a run calls for are worked out first (expected_...), by
code that does not run them; a report is clean only when each of those ran once and passed.
"""

import datetime as dt
import uuid
from collections.abc import Mapping, Sequence
from decimal import Decimal

from domain_models import (
    CABIN_RANK,
    CallerContext,
    CheckOutcome,
    CheckResult,
    ConversationTurn,
    FlightOffer,
    FlightRules,
    FlightSearchRun,
    IntakeCandidates,
    IntakeEvidence,
    Judgment,
    PolicyFacts,
    PolicyVerdict,
    TravelPolicyGroup,
    TripRequest,
    VerificationReport,
    Worker,
)
from judge import BANDS, Judge, JudgeError, Question, UnavailableJudge, choice, noul, read_choice, read_noul
from policy import _max_price, evaluate, policy_for
from seed import AIRPORT_CITIES, POLICY_GROUPS, worker_in
from trip import RETURN_MISSING
from vendors import FlightVendor, VendorError

# Version of the questions below. Change it whenever a question or its criteria is reworded:
# recorded answers and any thresholds set from them belong to the wording that produced them.
CATALOGUE_VERSION = "2026-11-15.1"

RUN = "run"  # subject of a check about the run as a whole
REQUEST = "request"  # subject of a check about what the traveler asked for

Key = tuple[str, str]  # (check, subject)
Verdict = tuple[CheckOutcome, str | None]  # an outcome and its detail


# ============================================================ 1. code checks
def _policy_ids(x: TravelPolicyGroup | PolicyVerdict | FlightSearchRun) -> tuple[str, dt.date, str]:
    effective = x.effective_from if isinstance(x, TravelPolicyGroup) else x.policy_effective_from
    return (x.policy_id, effective, x.rules_fingerprint)


def _group_ruled_by(run: FlightSearchRun, tenant_id: str, groups: Sequence[TravelPolicyGroup]) -> TravelPolicyGroup | None:
    """The exact policy version the run says it used, found by its id, effective date and rules
    fingerprint, never by who the worker is today."""
    return next((g for g in groups if g.tenant_id == tenant_id and _policy_ids(g) == _policy_ids(run)), None)


def expected_option_checks(run: FlightSearchRun) -> list[Key]:
    keys: list[Key] = [("right_policy", RUN)]
    if not run.shown:
        return keys
    keys.append(("in_policy_first", RUN))
    for offer, _ in run.shown:
        subject = offer.offer_id
        keys += [(check, subject) for check in ("route", "dates", "currency", "cabin", "not_blocked", "verdict_replays", "offer_exists")]
        if run.request.nonstop == "require":
            keys.append(("nonstop", subject))
        if run.request.max_price is not None:
            keys.append(("price_cap", subject))
    return keys


def _differences(a: object, b: object, path: str = "") -> list[str]:
    """Paths at which two JSON-like values differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        return [d for k in sorted(set(a) | set(b)) for d in _differences(a.get(k), b.get(k), f"{path}.{k}" if path else k)]
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in _differences(x, y, f"{path}[{i}]")]
    return [] if a == b else [path]


def _offer_exists(offer: FlightOffer, run: FlightSearchRun, vendor: FlightVendor, now: dt.datetime) -> Verdict:
    if offer.expires_at <= now:
        return "skipped", f"the offer expired at {offer.expires_at.isoformat()}, before it could be checked"
    try:
        current = vendor.get_offer(offer.offer_id, run.request.cabin)
    except VendorError as e:
        return "not_run", f"the vendor could not answer: {e}"
    if current is None:
        return "failed", "the vendor no longer has this offer"
    if current.expires_at <= now:  # the vendor still answers for it, but it can no longer be booked
        return "failed", f"the offer expired at the vendor at {current.expires_at.isoformat()}"
    if (current.price, current.currency) != (offer.price, offer.currency):
        return "failed", f"shown at {offer.total}, now {current.total}"
    if current.fingerprint != offer.fingerprint:
        # A single-offer fetch can carry details the search did not, so this is not always a
        # change of terms. A person reads the fields named.
        volatile = {"offer_id", "expires_at", "hold_terms"}
        fields = _differences(offer.model_dump(mode="json", exclude=volatile), current.model_dump(mode="json", exclude=volatile))
        return "uncertain", "same price, but these fields differ from what was shown: " + ", ".join(fields)
    return "passed", None


def _flies_what_was_asked(offer: FlightOffer, req: TripRequest) -> tuple[bool, bool]:
    """(route matches, dates match): the requested origin and destination on the requested date,
    and the reverse route on the return date, or no return leg for a one-way."""
    out, back = offer.outbound, offer.inbound
    route_ok = (out.origin, out.destination) == (req.origin, req.destination)
    dates_ok = out.depart[:10] == req.date.isoformat()
    if req.return_date is None:
        return route_ok and back is None, dates_ok and back is None
    route_ok = route_ok and back is not None and (back.origin, back.destination) == (req.destination, req.origin)
    dates_ok = dates_ok and back is not None and back.depart[:10] == req.return_date.isoformat()
    return route_ok, dates_ok


def _check_offer(
    offer: FlightOffer,
    verdict: PolicyVerdict,
    run: FlightSearchRun,
    tenant_id: str,
    groups: Sequence[TravelPolicyGroup],
    vendor: FlightVendor,
    now: dt.datetime,
    cheapest_as_asked: Decimal | None,
) -> dict[str, Verdict]:
    req = run.request
    checks: dict[str, Verdict] = {}

    route_ok, dates_ok = _flies_what_was_asked(offer, req)
    flown = " / ".join(f"{leg.origin}-{leg.destination} {leg.depart[:10]}" for leg in offer.legs)
    asked = f"{req.origin}-{req.destination} {req.date}" + (f", back {req.return_date}" if req.return_date else ", one-way")
    checks["route"] = ("passed", None) if route_ok else ("failed", f"asked {asked}; offer flies {flown}")
    checks["dates"] = ("passed", None) if dates_ok else ("failed", f"asked {asked}; offer flies {flown}")

    checks["currency"] = (
        ("passed", None) if offer.currency == req.currency else ("failed", f"asked in {req.currency}; offer is in {offer.currency}")
    )
    if req.nonstop == "require":
        checks["nonstop"] = ("passed", None) if offer.max_stops == 0 else ("failed", f"nonstop required; offer has {offer.max_stops} stop(s)")
    if req.max_price is not None:
        # The traveler's own limit. The policy's cap is a different rule: an offer over it may be
        # shown, with approval.
        over = offer.currency == req.currency and offer.price > req.max_price
        checks["price_cap"] = ("failed", f"{offer.total} is over the traveler's {req.max_price} {req.currency} limit") if over else ("passed", None)

    cabins = ", ".join(f"{leg.origin}-{leg.destination} {leg.cabin}" for leg in offer.legs)
    asked_rank = CABIN_RANK[req.cabin]
    if any(CABIN_RANK[leg.cabin] < asked_rank for leg in offer.legs):
        checks["cabin"] = ("failed", f"asked {req.cabin}; offer flies a lower cabin: {cabins}")
    elif any(CABIN_RANK[leg.cabin] > asked_rank for leg in offer.legs):
        # Ranjit, 2026-11-14: a higher cabin than asked for is a failure unless it is a free
        # upgrade. "Free" is read as: it costs no more than the cheapest offer shown that flies
        # the requested cabin on every leg, on the requested route and dates. With no such offer
        # to compare with, it is not shown to be free.
        if offer.currency != req.currency:
            checks["cabin"] = ("failed", f"asked {req.cabin}; offer flies {cabins}, priced in {offer.currency}, so it cannot be shown to be a free upgrade")
        elif cheapest_as_asked is not None and offer.price <= cheapest_as_asked:
            if all(leg.cabin_confirmed for leg in offer.legs):
                checks["cabin"] = ("passed", f"a higher cabin at no extra cost: {cabins}, at or under {cheapest_as_asked} {req.currency} for {req.cabin}")
            else:
                checks["cabin"] = ("uncertain", f"a higher cabin at no extra cost ({cabins}), but the vendor did not confirm the cabin on every leg")
        else:
            beside = f"the cheapest {req.cabin} offer shown is {cheapest_as_asked} {req.currency}" if cheapest_as_asked is not None else f"no {req.cabin} offer is shown to compare with"
            checks["cabin"] = ("failed", f"asked {req.cabin}; offer flies {cabins} at {offer.total}, and {beside}")
    elif not all(leg.cabin_confirmed for leg in offer.legs):
        checks["cabin"] = ("uncertain", "the vendor did not confirm the cabin on every leg")
    else:
        checks["cabin"] = ("passed", None)

    checks["not_blocked"] = ("passed", None) if verdict.bookable else ("failed", "policy blocks this offer, yet it was shown")

    group = next((g for g in groups if g.tenant_id == tenant_id and _policy_ids(g) == _policy_ids(verdict)), None)
    if verdict.offer_id != offer.offer_id:
        checks["verdict_replays"] = ("failed", f"the verdict is for offer {verdict.offer_id}")
    elif group is None:
        checks["verdict_replays"] = ("failed", f"no policy {verdict.policy_id} with the verdict's effective date and rules fingerprint")
    elif evaluate(offer, group, booked_on=verdict.evaluated_on) != verdict:
        checks["verdict_replays"] = ("failed", "ruling on the same offer with the same policy and date gives a different verdict")
    else:
        checks["verdict_replays"] = ("passed", None)

    checks["offer_exists"] = _offer_exists(offer, run, vendor, now)
    return checks


def verify_options(
    run: FlightSearchRun, worker: Worker, groups: Sequence[TravelPolicyGroup], vendor: FlightVendor, now: dt.datetime
) -> tuple[CheckResult, ...]:
    """Exact checks on what was shown. `worker` is the signed-in traveler; `now` is when the
    verifier runs (an offer past its expiry cannot be re-fetched)."""
    results: list[CheckResult] = []

    # The right policy: replay alone cannot show this, because a run ruled under the wrong group
    # replays perfectly. On a stored run a failure can also mean the worker has since moved group.
    try:
        applies = _policy_ids(policy_for(worker, run.evaluated_on, groups))
    except LookupError as e:
        results.append(CheckResult(check="right_policy", subject=RUN, outcome="failed", detail=str(e)))
    else:
        strays = [v.offer_id for _, v in run.shown if _policy_ids(v) != applies or v.evaluated_on != run.evaluated_on]
        if _policy_ids(run) != applies:
            detail = f"the run used policy {run.policy_id} ({run.policy_effective_from}); {applies[0]} ({applies[1]}) applies to this traveler"
            results.append(CheckResult(check="right_policy", subject=RUN, outcome="failed", detail=detail))
        elif strays:
            results.append(CheckResult(check="right_policy", subject=RUN, outcome="failed", detail="verdicts from another policy or date: " + ", ".join(strays)))
        else:
            results.append(CheckResult(check="right_policy", subject=RUN, outcome="passed"))

    if not run.shown:
        return tuple(results)

    flags = [verdict.in_policy for _, verdict in run.shown]
    ordered = flags == sorted(flags, reverse=True)
    results.append(
        CheckResult(check="in_policy_first", subject=RUN, outcome="passed" if ordered else "failed", detail=None if ordered else "an offer outside policy is listed ahead of one within it")
    )
    # The price to beat for a free upgrade: the cheapest shown offer that is what the traveler
    # asked for. It must fly the requested route on the requested dates (Ranjit, 2026-11-14), in
    # the requested cabin throughout and in the request's currency: a cheap fare to somewhere else,
    # or on another day, is not a price for this trip.
    req = run.request
    as_asked = [
        o.price
        for o, _ in run.shown
        if o.currency == req.currency and all(leg.cabin == req.cabin for leg in o.legs) and all(_flies_what_was_asked(o, req))
    ]
    cheapest_as_asked = min(as_asked, default=None)
    for offer, verdict in run.shown:
        for check, (outcome, detail) in _check_offer(offer, verdict, run, worker.tenant_id, groups, vendor, now, cheapest_as_asked).items():
            results.append(CheckResult(check=check, subject=offer.offer_id, outcome=outcome, detail=detail))
    return tuple(results)


# ============================================================ 2. intake check
_INSPECT = "Judge only what the traveler said in `conversation`. The assistant's turns are context for what an answer refers to."


def presence_questions() -> dict[str, Question]:
    """What did the traveler state? Asked of the conversation alone: nothing the extracting model
    wrote is in the state, so these answers are independent of it."""
    return {
        "departure_day_stated": noul(
            "Did the traveler state when they want to depart, precisely enough to name one calendar day?",
            yes="The traveler names a specific day: a date, or a relative day such as 'next Tuesday' or 'tomorrow'.",
            no="No departure day is given, or only a vague period such as 'next month' or 'in the spring'.",
            examples=("December 8", "on the 8th", "next Tuesday", "tomorrow"),
            inspect=_INSPECT,
        ),
        "return_day_stated": noul(
            "Did the traveler state the day they come back?",
            yes="The traveler names a specific return day.",
            no="No return day is given, or only a vague period.",
            examples=("back December 11", "returning on the 20th", "home on Friday"),
            inspect=_INSPECT,
        ),
        "one_way_stated": noul(
            "Did the traveler say the trip is one-way, or that they are not coming back?",
            yes="The traveler says one-way or no return, or answers yes when asked whether the trip is one-way.",
            no="Nothing the traveler said makes the trip one-way.",
            inspect=_INSPECT,
        ),
        "price_limit_stated": noul(
            "Did the traveler give a maximum price for the trip?",
            yes="The traveler states an amount the fare must not exceed.",
            no="No price limit is stated. A mention of what a past trip cost is not a limit.",
            examples=("under $500", "budget 600 CAD", "no more than 400"),
            inspect=_INSPECT,
        ),
        "origin_stated": noul(
            "Did the traveler say where they are departing from?",
            yes=(
                "The traveler names the place or airport the trip starts from. A place the assistant listed as "
                "understood or assumed (such as 'your home airport') is not stated by the traveler unless they repeat or confirm it."
            ),
            no="Only a destination is named, or no place at all.",
            inspect=_INSPECT,
        ),
        "destination_stated": noul(
            "Did the traveler say where they are going?",
            yes="The traveler names the place or airport they want to travel to. A single place named with no direction counts as the destination.",
            no="No destination is named.",
            inspect=_INSPECT,
        ),
        "cabin_asked": choice(
            "Which cabin did the traveler ask for?",
            {
                "economy": "They asked for economy or coach.",
                "premium_economy": "They asked for premium economy.",
                "business": "They asked for business class.",
                "first": "They asked for first class.",
                "not_stated": "No cabin is mentioned.",
            },
            inspect=_INSPECT,
        ),
        "nonstop_asked": choice(
            "What did the traveler say about nonstop flights?",
            {
                "require": "Nonstop is a hard requirement: 'nonstop only', 'no connections', 'direct flights only'.",
                "prefer": "Nonstop is a wish, not a requirement: 'ideally direct', 'nonstop if possible'.",
                "not_mentioned": "Nothing is said about nonstop, direct flights or connections.",
            },
            inspect=_INSPECT,
        ),
        "more_than_one_traveler": noul(
            "Does the traveler ask for flights for more than one person?",
            yes="The request is for two or more people.",
            no="The request is for the traveler alone, or does not say.",
            examples=("for 3 people", "me and my manager", "two tickets"),
            inspect=_INSPECT,
        ),
        "time_of_day_asked": noul(
            "Does the traveler ask for a time of day to depart or arrive?",
            yes="The traveler asks for a time or part of the day: 'morning flight', 'after 6pm', 'arrive before noon'.",
            no="Only days are mentioned, with no time of day.",
            inspect=_INSPECT,
        ),
        "airline_asked": noul(
            "Does the traveler ask for, or rule out, a particular airline?",
            yes="The traveler names an airline they want or do not want.",
            no="No airline is named.",
            inspect=_INSPECT,
        ),
        "hotel_or_car_asked": noul(
            "Does the traveler also ask for a hotel or a rental car?",
            yes="The traveler asks for a hotel, lodging or a rental car.",
            no="The request is for flights only.",
            inspect=_INSPECT,
        ),
    }


def value_questions(candidates: IntakeCandidates) -> dict[str, Question]:
    """Is the value the request holds the one the traveler meant? The state holds the candidate,
    so these answers confirm or reject it; they are not independent of the extraction."""
    questions: dict[str, Question] = {
        "departure_value": noul(
            "Is `departure_candidate` the day the traveler wants to depart?",
            yes="The traveler's departure day, read against `today` and `today_weekday`, is `departure_candidate`. A date given with no year means the next time that date comes.",
            no="The traveler meant another day, or gave no day that settles on `departure_candidate`.",
            inspect=_INSPECT,
        )
    }
    if candidates.return_candidate is not None:
        questions["return_value"] = noul(
            "Is `return_candidate` the day the traveler wants to come back?",
            yes="The traveler's return day, read against `today` and `today_weekday`, is `return_candidate`.",
            no="The traveler meant another day, or gave no return day that settles on `return_candidate`.",
            inspect=_INSPECT,
        )
    if candidates.price_limit_candidate is not None:
        questions["price_value"] = noul(
            "Did the traveler set `price_limit_candidate` in `currency_candidate` as the most they will pay for this trip?",
            yes="The traveler states a limit for this trip, the amount equals `price_limit_candidate`, and the currency they named, if any, is `currency_candidate`. A limit given with no currency fits any currency.",
            no="The traveler set no limit for this trip, gave a different amount, or named a different currency. An amount mentioned for another reason, such as what a past trip cost, is not a limit.",
            inspect=_INSPECT,
        )
    if candidates.origin_city is not None and candidates.destination_city is not None:
        questions["direction"] = noul(
            "Is the traveler going from `origin_city` to `destination_city`?",
            yes="The outbound trip the traveler describes starts in or near `origin_city` and ends in or near `destination_city`. If the traveler named no starting place, only the destination has to match.",
            no="The traveler is going the other way, or to or from a different place.",
            inspect=_INSPECT,
        )
    return questions


# Check name -> the question it reads. One check per aspect of the request.
_MISSING_FIELDS = {"date": "date", "origin": "origin", "destination": "destination", RETURN_MISSING: "return"}
_UNSUPPORTED = {
    "intake.one_traveler": ("more_than_one_traveler", "the traveler asked for more than one person; the search prices one adult"),
    "intake.no_time_of_day": ("time_of_day_asked", "the traveler asked for a time of day; the search cannot filter by time"),
    "intake.no_named_airline": ("airline_asked", "the traveler named an airline; the search cannot filter by airline"),
    "intake.flights_only": ("hotel_or_car_asked", "the traveler asked for a hotel or a car; the search covers flights only"),
}


def expected_intake_checks(run: FlightSearchRun, cities: Mapping[str, str] = AIRPORT_CITIES) -> list[Key]:
    req = run.request
    if req is None:
        # Only problems that say something is missing are judged. One that says the input is
        # invalid (a date in the past, a return before the departure) is code's exact rule.
        return [("intake.not_wrongly_missing", _MISSING_FIELDS[p]) for p in run.problems if p in _MISSING_FIELDS]
    # intake.origin reads the model's draft, not the request: the request's origin may be the
    # traveler's home airport, filled by code, and a stated origin the model dropped must still show.
    checks = ["intake.departure_day", "intake.return_day", "intake.one_way", "intake.price_limit", "intake.origin", "intake.destination"]
    checks += ["intake.cabin", "intake.nonstop", *_UNSUPPORTED, "intake.departure_value"]
    if req.return_date is not None:
        checks.append("intake.return_value")
    if req.max_price is not None:
        checks.append("intake.price_value")
    if req.origin in cities and req.destination in cities:
        checks.append("intake.direction")
    return [(check, REQUEST) for check in checks]


def _yes_no(
    judgments: Mapping[str, Judgment], question: str, *, on_yes: Verdict = ("passed", None), on_no: Verdict = ("passed", None)
) -> Verdict | None:
    """Read one yes/no judgment. None when the judge gave no valid answer to that question."""
    judgment = judgments.get(question)
    if judgment is None:
        return None
    reading = read_noul(judgment)
    if reading == "uncertain":
        return "uncertain", f"the judge is unsure ({question}: {judgment.probability('true'):.2f})"
    return on_yes if reading == "yes" else on_no


_STRENGTH = {"failed": 3, "uncertain": 2, "passed": 0}


def _strongest(*verdicts: Verdict | None) -> Verdict | None:
    """One verdict from several readings of the same check: a failure outranks an unsure reading,
    which outranks a missing answer (None, reported as not run), which outranks a pass. A confirmed
    failure must not be hidden by a second question the judge could not settle."""
    return max(verdicts, key=lambda v: 1 if v is None else _STRENGTH[v[0]])


def _stated_against_field(
    judgments: Mapping[str, Judgment], question: str, what: str, in_request: bool, holder: str = "the request"
) -> Verdict | None:
    """A thing the traveler may or may not have stated, against whether the request (or `holder`) holds it."""
    invented: Verdict = ("failed", f"{holder} has {what}, but the traveler did not state one (invented)")
    missed: Verdict = ("failed", f"the traveler stated {what}, but {holder} has none (missed)")
    return _yes_no(
        judgments,
        question,
        on_yes=("passed", None) if in_request else missed,
        on_no=invented if in_request else ("passed", None),
    )


def _choice_against(judgments: Mapping[str, Judgment], question: str, not_stated: str, default: str, actual: str) -> Verdict | None:
    """A choice question against the request's value, where "not stated" equals the default."""
    judgment = judgments.get(question)
    if judgment is None:
        return None
    chosen = read_choice(judgment)
    if chosen is None:
        option, p = judgment.top
        return "uncertain", f"the judge is unsure ({question}: {option} at {p:.2f})"
    meant = default if chosen == not_stated else chosen
    if meant == actual:
        return "passed", None
    said = "said nothing about it" if chosen == not_stated else f"asked for {chosen}"
    return "failed", f"the traveler {said}; the request has {actual}"


def compare_intake(
    run: FlightSearchRun, judgments: Mapping[str, Judgment], cities: Mapping[str, str] = AIRPORT_CITIES
) -> dict[Key, Verdict | None]:
    """Each expected intake check, read from the judgments. Pure: no judge is called here. A value
    of None means the judge gave no valid answer for a question that check needs."""
    req = run.request
    out: dict[Key, Verdict | None] = {}
    if req is None:
        for check, field in expected_intake_checks(run, cities):
            wrongly: Verdict = ("failed", f"the traveler stated the {field}, yet it was reported missing")
            if field == "return":
                # Missing means neither a return day nor a one-way was understood.
                day = _yes_no(judgments, "return_day_stated", on_yes=wrongly)
                one_way = _yes_no(judgments, "one_way_stated", on_yes=("failed", "the traveler said one-way, yet a return date was asked for"))
                found = _strongest(day, one_way)
            else:
                question = "departure_day_stated" if field == "date" else f"{field}_stated"
                found = _yes_no(judgments, question, on_yes=wrongly)
            out[(check, field)] = found
        return out

    def put(check: str, verdict: Verdict | None) -> None:
        out[(check, REQUEST)] = verdict

    # A request always has a departure date and a destination: if the traveler stated none, the
    # model made one up.
    put("intake.departure_day", _stated_against_field(judgments, "departure_day_stated", "a departure date", True))
    put("intake.destination", _stated_against_field(judgments, "destination_stated", "a destination", True))
    # Against what the model wrote (blank is none, as trip.complete reads it), not the request.
    drafted_origin = bool((run.draft.origin or "").strip())
    put("intake.origin", _stated_against_field(judgments, "origin_stated", "an origin", drafted_origin, holder="the model's draft"))
    put("intake.return_day", _stated_against_field(judgments, "return_day_stated", "a return date", req.return_date is not None))
    put("intake.price_limit", _stated_against_field(judgments, "price_limit_stated", "a price limit", req.max_price is not None))
    is_one_way = req.return_date is None
    put(
        "intake.one_way",
        _yes_no(
            judgments,
            "one_way_stated",
            on_yes=("passed", None) if is_one_way else ("failed", "the traveler said one-way, but the request has a return date"),
            on_no=("failed", "the request is one-way, but the traveler did not say so") if is_one_way else ("passed", None),
        ),
    )
    put("intake.cabin", _choice_against(judgments, "cabin_asked", "not_stated", "economy", req.cabin))
    put("intake.nonstop", _choice_against(judgments, "nonstop_asked", "not_mentioned", "any", req.nonstop))
    for check, (question, why) in _UNSUPPORTED.items():
        put(check, _yes_no(judgments, question, on_yes=("failed", why)))

    put("intake.departure_value", _yes_no(judgments, "departure_value", on_no=("failed", f"the traveler did not mean {req.date}")))
    if req.return_date is not None:
        put("intake.return_value", _yes_no(judgments, "return_value", on_no=("failed", f"the traveler did not mean {req.return_date}")))
    if req.max_price is not None:
        put("intake.price_value", _yes_no(judgments, "price_value", on_no=("failed", f"the traveler's limit is not {req.max_price} {req.currency}")))
    if req.origin in cities and req.destination in cities:
        route = f"{cities[req.origin]} to {cities[req.destination]}"
        put("intake.direction", _yes_no(judgments, "direction", on_no=("failed", f"the traveler is not going from {route}")))
    return out


def _ask(judge: Judge, state: Mapping[str, object], questions: Mapping[str, Question], subject: str) -> tuple[dict[str, Judgment], str | None]:
    """The judgments, and why there are none when the judge could not be asked."""
    try:
        return judge.ask(state, questions, subject), None
    except JudgeError as e:
        return {}, str(e)


def _to_results(verdicts: Mapping[Key, Verdict | None], failure: str | None) -> list[CheckResult]:
    """A check whose question got no valid answer is "not run", with the reason."""
    reason = failure or "the judge gave no valid answer"
    return [
        CheckResult(check=check, subject=subject, outcome=v[0] if v else "not_run", detail=v[1] if v else reason)
        for (check, subject), v in verdicts.items()
    ]


def verify_intake(
    conversation: tuple[ConversationTurn, ...],
    today: dt.date,
    run: FlightSearchRun,
    judge: Judge,
    cities: Mapping[str, str] = AIRPORT_CITIES,
) -> tuple[tuple[CheckResult, ...], tuple[Judgment, ...]]:
    """Does the request say what the traveler said? Two requests to the judge: the presence
    questions see the conversation only; the value questions also see the request's values."""
    if not expected_intake_checks(run, cities):
        return (), ()
    evidence = IntakeEvidence(conversation=conversation, today=today, today_weekday=today.strftime("%A"))
    judgments, failure = _ask(judge, evidence.model_dump(mode="json"), presence_questions(), REQUEST)
    if run.request is not None:
        candidates = IntakeCandidates.from_run(conversation, today, run.request, dict(cities))
        values, value_failure = _ask(judge, candidates.model_dump(mode="json"), value_questions(candidates), REQUEST)
        judgments, failure = {**judgments, **values}, failure or value_failure
    return tuple(_to_results(compare_intake(run, judgments, cities), failure)), tuple(judgments.values())


# ============================================================ 3. policy cross-check
# Every flight rule is either read by the judge or left to code, with the reason. A new field on
# FlightRules fails a test until it is put in one of these two.
CROSS_CHECKED = {
    "highest_cabin": "policy.cabin",
    "highest_cabin_by_duration": "policy.cabin",
    "max_price": "policy.price_cap",
    "max_price_by_duration": "policy.price_cap",
    "booking_window_days": "policy.booking_window",
}
NOT_CROSS_CHECKED = {
    "allow_basic_economy": "an unknown fare brand counts as broken: a convention of the code, which a judge reading the rule would not share",
    "refundable": "'the vendor did not say' counts as broken and partial_only is read as full_only: conventions of the code",
    "changeable": "'the vendor did not say' counts as broken and partial_only is read as full_only: conventions of the code",
    "dynamic_budget": "policy.evaluate does not apply it yet",
    "out_of_policy_action": "an approval action, not a rule an offer can break",
}
# Outside FlightRules: the fare's currency is cross-checked (policy.currency). Restricted
# suppliers, an unconfirmed cabin and an unknown route country are left to code.

_FACTS = "Use only the values in `facts`. Compare numbers exactly."
_MET = "The facts satisfy the rule."
_BROKEN = "The facts break the rule."
_LEG_NAMES = ("outbound", "inbound")


def policy_questions(facts: PolicyFacts) -> dict[str, Question]:
    """One comparison per question: a fact against the limit that applies to it. Code has already
    worked out which limit applies (PolicyFacts); the judge is asked nothing it has to compute.
    The cabin rule is asked once per leg, so one leg cannot hide behind another. Only rules the
    policy group actually sets are asked."""
    questions: dict[str, Question] = {}
    for i, name in zip(range(len(facts.legs)), _LEG_NAMES):
        questions[f"policy.cabin.{name}"] = noul(
            f"Is the cabin on the {name} leg within the cabin allowed?",
            yes=_MET,
            no=_BROKEN,
            rule=(
                f"`facts.legs[{i}].cabin` must not be a higher cabin than `facts.legs[{i}].cabin_allowed`. "
                "Cabins from lowest to highest: economy, premium_economy, business, first. The same cabin meets the rule."
            ),
            inspect=_FACTS,
        )
    questions["policy.currency"] = noul(
        "Is the fare in the policy's currency?",
        yes=_MET,
        no=_BROKEN,
        rule="`facts.currency` must be the same as `facts.policy_currency`.",
        inspect=_FACTS,
    )
    if facts.price_cap is not None:
        questions["policy.price_cap"] = noul(
            "Is the price within the price cap?",
            yes=_MET,
            no=_BROKEN,
            rule="`facts.price` must not be more than `facts.price_cap`. A price equal to the cap meets the rule.",
            inspect=_FACTS,
        )
    if facts.required_days_ahead is not None:
        questions["policy.booking_window"] = noul(
            "Was the trip booked far enough ahead?",
            yes=_MET,
            no=_BROKEN,
            rule="`facts.days_ahead` must be at least `facts.required_days_ahead`. Equal meets the rule.",
            inspect=_FACTS,
        )
    return questions


def expected_policy_checks(run: FlightSearchRun, group: TravelPolicyGroup | None) -> list[Key]:
    """One way only: an offer the verdict calls within policy must meet every rule asked. An offer
    already out of policy is not cross-checked (its reasons are sentences, not rule ids)."""
    within = [offer for offer, verdict in run.shown if verdict.in_policy]
    if not within:
        return []
    if group is None:
        return [("policy.rules_available", RUN)]
    # Read from the rules themselves, by policy.py's reading of them, and not from the questions
    # that PolicyFacts leads to: if PolicyFacts lost a limit, its question would vanish, and the
    # missing result must show.
    keys: list[Key] = []
    for offer in within:
        rules = group.air_international if offer.is_international else group.air_domestic
        checks = [f"policy.cabin.{name}" for _, name in zip(offer.legs, _LEG_NAMES)] + ["policy.currency"]
        if _max_price(rules, max(leg.duration_hours for leg in offer.legs)) is not None:
            checks.append("policy.price_cap")
        if rules.booking_window_days is not None:
            checks.append("policy.booking_window")
        keys += [(check, offer.offer_id) for check in checks]
    return keys


def compare_policy(offer_id: str, questions: Mapping[str, Question], judgments: Mapping[str, Judgment]) -> dict[Key, Verdict | None]:
    """Pure: each rule asked about one within-policy offer, read from the judgments."""
    broken: Verdict = ("failed", "the verdict says within policy, but the judge reads this rule as broken")
    return {(check, offer_id): _yes_no(judgments, check, on_no=broken) for check in questions}


def cross_check_policy(
    run: FlightSearchRun, group: TravelPolicyGroup | None, judge: Judge
) -> tuple[tuple[CheckResult, ...], tuple[Judgment, ...]]:
    """A second reading of four policy rules for each offer marked within policy. The judge never
    changes a verdict: a difference is a failed check for a person to read. It can mean the judge
    misread a comparison, or that policy.evaluate and PolicyFacts resolved a limit differently."""
    within = [offer for offer, verdict in run.shown if verdict.in_policy]
    if not within:
        return (), ()
    if group is None:
        missing = f"no policy {run.policy_id} with the run's effective date and rules fingerprint"
        return (CheckResult(check="policy.rules_available", subject=RUN, outcome="failed", detail=missing),), ()
    results: list[CheckResult] = []
    judgments: list[Judgment] = []
    for offer in within:
        facts = PolicyFacts.from_offer(offer, group, run.evaluated_on)
        questions = policy_questions(facts)
        answered, failure = _ask(judge, {"facts": facts.model_dump(mode="json")}, questions, offer.offer_id)
        results += _to_results(compare_policy(offer.offer_id, questions, answered), failure)
        judgments += answered.values()
    return tuple(results), tuple(judgments)


# ============================================================ the report
class _StopsAfterAFailure:
    """A judge that is not asked again once it has failed. With the service down, each further
    question would wait out its own timeout; the first failure answers for the rest."""

    def __init__(self, judge: Judge):
        self._judge, self._failure = judge, None
        self.model = judge.model

    def ask(self, state: Mapping[str, object], questions: Mapping[str, Question], subject: str) -> dict[str, Judgment]:
        if self._failure is not None:
            raise self._failure
        try:
            return self._judge.ask(state, questions, subject)
        except JudgeError as e:
            self._failure = e
            raise


def verify_run(
    ctx: CallerContext,
    run: FlightSearchRun,
    conversation: tuple[ConversationTurn, ...],
    vendor: FlightVendor,
    judge: Judge,
    now: dt.datetime | None = None,
    groups: Sequence[TravelPolicyGroup] = POLICY_GROUPS,
    cities: Mapping[str, str] = AIRPORT_CITIES,
) -> VerificationReport:
    """Verify one run and return the record. The conversation is read against the traveler's date
    on which the run ruled (run.evaluated_on)."""
    now = now if now is not None else dt.datetime.now(dt.UTC)
    worker = worker_in(ctx.tenant_id, ctx.user_id)
    group = _group_ruled_by(run, ctx.tenant_id, groups)

    expected = expected_option_checks(run) + expected_intake_checks(run, cities) + expected_policy_checks(run, group)
    options = verify_options(run, worker, groups, vendor, now)
    asked = _StopsAfterAFailure(judge)
    intake, intake_judgments = verify_intake(conversation, run.evaluated_on, run, asked, cities)
    policy, policy_judgments = cross_check_policy(run, group, asked)
    judgments = intake_judgments + policy_judgments

    return VerificationReport(
        tenant_id=ctx.tenant_id,
        report_id=f"vrf_{uuid.uuid4().hex}",
        trip_id=ctx.trip_id,
        verified_at=now,
        run=run,
        conversation=conversation,
        today=run.evaluated_on,
        expected=tuple(expected),
        results=options + intake + policy,
        judgments=judgments,
        judge_model=None if isinstance(judge, UnavailableJudge) else judge.model,
        catalogue_version=CATALOGUE_VERSION,
        bands=BANDS,
    )
