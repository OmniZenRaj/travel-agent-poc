"""The verifier against the real services: a judge model and Duffel test mode. Left out of the
default run; `uv run pytest -m live -s` runs these and prints what each judge answer was.

The judge is the one JUDGE_BACKEND names (Jev when unset), so the same cases run against each:
    JUDGE_BACKEND=openai_decisions uv run pytest -m live -s
    JUDGE_BACKEND=gemini_decisions uv run pytest -m live -s
The questions and the bands were written and set for Jev. There is no Jev sandbox, so this is the
only place its answers are tested: a failure under Jev is a question to reword (and
CATALOGUE_VERSION to bump), or a real limit of the model to record. A failure under another judge
is a measurement of that judge, not a regression.
"""

import datetime as dt
from decimal import Decimal

import pytest
from dotenv import load_dotenv

from domain_models import CabinByDuration, CallerContext, FlightRules, PolicyFacts, PriceCapByDuration, SearchResult
from judge import UnavailableJudge, judge_from_env, read_noul
from seed import EXAMPLE, POLICY_GROUPS, WORKERS
from tests.conftest import StubVendor, make_leg, make_offer
from tests.verifier_cases import CASES, NOW, TODAY
from travel_tools import run_flight_search
from vendors import DuffelVendor
from verifier import expected_intake_checks, policy_questions, verify_intake

pytestmark = pytest.mark.live
load_dotenv(".env")

CTX = CallerContext(tenant_id=EXAMPLE, user_id="W-1001", trip_id="trip_live")
DEFAULT = next(g for g in POLICY_GROUPS if g.tenant_id == EXAMPLE and g.policy_id == "DEFAULT")


@pytest.fixture(scope="module")
def judge():
    chosen = judge_from_env()
    if isinstance(chosen, UnavailableJudge):
        pytest.fail(f"no judge to test: {chosen.reason}")
    print(f"\njudge: {chosen.model}")
    yield chosen
    chosen.close()


# ------------------------------------------------------------ intake
@pytest.mark.parametrize(("name", "conversation", "draft", "expected"), CASES, ids=[c[0] for c in CASES])
def test_intake_case(judge, name, conversation, draft, expected):
    """The run is built from the labelled draft (the vendor is a stub: only intake is under test),
    with the traveler's home airport filling a missing origin, as the graph does."""
    home = WORKERS[CTX.user_id].home_airport
    run = run_flight_search(CTX, draft, StubVendor(SearchResult(offers=(make_offer(),))), now=NOW, home_airport=home)
    results, judgments = verify_intake(conversation, TODAY, run, judge)

    found = {r.check: r for r in results}
    print(f"\n  {name}")
    for j in judgments:
        print(f"    {j.question_id:24} " + "  ".join(f"{option}={p:.2f}" for option, p in j.probabilities if p >= 0.01 or option == "true"))
    for r in results:
        if r.outcome != "passed":
            print(f"    -> {r.check} [{r.subject}]: {r.outcome}  {r.detail}")

    assert {(r.check, r.subject) for r in results} == set(expected_intake_checks(run))
    assert {check: r.outcome for check, r in found.items()} == {check: expected.get(check, "passed") for check in found}


# ------------------------------------------------------------ policy rules, at and around each edge
STEPPED = DEFAULT.model_copy(
    update={
        "air_domestic": FlightRules(
            highest_cabin="economy",
            highest_cabin_by_duration=(CabinByDuration(min_hours=Decimal("6"), cabin="premium_economy"), CabinByDuration(min_hours=Decimal("7.02"), cabin="business")),
            max_price=Decimal("1200"),
            max_price_by_duration=(PriceCapByDuration(min_hours=Decimal("6"), max_price=Decimal("2500")),),
            booking_window_days=7,
        )
    }
)
BOOKED = dt.date(2026, 11, 14)


def offer(cabin="economy", duration="PT5H", price="1000.00", depart="2026-12-08T08:00:00", currency="USD", back=None):
    inbound = make_leg(origin="YYZ", destination="YVR", depart="2026-12-11T09:00:00", **back) if back else None
    return make_offer(price=price, currency=currency, outbound=make_leg(cabin=cabin, duration=duration, depart=depart), inbound=inbound)


GRID = [
    # (what, offer, {rule: met?})
    ("well inside every rule", offer(), {"policy.cabin": True, "policy.price_cap": True, "policy.currency": True, "policy.booking_window": True}),
    ("premium economy one minute short of the 6-hour step", offer(cabin="premium_economy", duration="PT5H59M"), {"policy.cabin": False}),
    ("premium economy at exactly 6 hours", offer(cabin="premium_economy", duration="PT6H"), {"policy.cabin": True}),
    ("business on a 6-hour leg: the 7.02-hour step does not apply", offer(cabin="business", duration="PT6H"), {"policy.cabin": False}),
    ("business at 7h01m: 421 minutes is under the 421.2-minute step", offer(cabin="business", duration="PT7H1M"), {"policy.cabin": False}),
    ("business at 7h02m: the step applies", offer(cabin="business", duration="PT7H2M"), {"policy.cabin": True}),
    ("economy out, business back on a short leg", offer(back=dict(cabin="business", duration="PT5H")), {"policy.cabin": False}),
    ("one cent over the cap", offer(price="1200.01"), {"policy.price_cap": False}),
    ("exactly at the cap", offer(price="1200.00"), {"policy.price_cap": True}),
    ("over the base cap, but the longer-leg cap applies", offer(price="1300.00", duration="PT6H"), {"policy.price_cap": True}),
    ("over the base cap, one minute short of the longer-leg cap", offer(price="1300.00", duration="PT5H59M"), {"policy.price_cap": False}),
    ("the longer-leg cap comes from the return leg", offer(price="1300.00", back=dict(duration="PT6H30M")), {"policy.price_cap": True}),
    ("over the longer-leg cap too", offer(price="2500.01", duration="PT8H"), {"policy.price_cap": False}),
    ("booked exactly 7 days ahead", offer(depart="2026-11-21T08:00:00"), {"policy.booking_window": True}),
    ("booked 6 days ahead", offer(depart="2026-11-20T08:00:00"), {"policy.booking_window": False}),
    ("another currency", offer(currency="CAD"), {"policy.currency": False}),
]


@pytest.mark.parametrize(("what", "an_offer", "expected"), GRID, ids=[g[0] for g in GRID])
def test_policy_rule(judge, what, an_offer, expected):
    """`policy.cabin` in the grid means every leg: met only when the judge says yes for each leg."""
    facts = PolicyFacts.from_offer(an_offer, STEPPED, BOOKED)
    answers = judge.ask({"facts": facts.model_dump(mode="json")}, policy_questions(facts), an_offer.offer_id)
    print(f"\n  {what}: " + "  ".join(f"{name.removeprefix('policy.')}={j.probability('true'):.2f}" for name, j in answers.items()))

    def reading(rule: str) -> str:
        readings = {read_noul(j) for name, j in answers.items() if name == rule or name.startswith(rule + ".")}
        return "uncertain" if "uncertain" in readings else "no" if "no" in readings else "yes"

    assert {rule: reading(rule) for rule in expected} == {rule: "yes" if met else "no" for rule, met in expected.items()}


# ------------------------------------------------------------ Duffel: the offer still exists
def test_a_freshly_searched_offer_can_be_fetched_again():
    vendor = DuffelVendor()
    found = vendor.search("YVR", "YYZ", "2026-12-08", return_date="2026-12-11", limit=2)
    shown = found.offers[0]
    current = vendor.get_offer(shown.offer_id, "economy")
    assert current is not None and (current.price, current.currency) == (shown.price, shown.currency)
    print(f"\n  same fingerprint after the re-fetch: {current.fingerprint == shown.fingerprint}")
    assert vendor.get_offer("off_0000000000000000000000") is None
