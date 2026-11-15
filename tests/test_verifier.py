"""The run verifier, offline. The code checks run against StubVendor. The comparisons that read a
judge's answers are tested on Judgment values built here: data, not a stand-in for the judge.
JevJudge is driven through a fake SDK client only to force paths a live call cannot (a timeout,
another model, an invalid answer) and to assemble a whole report. What Jev actually answers is
tested live (tests/test_verifier_live.py)."""

import datetime as dt
import json
from collections import Counter
from decimal import Decimal
from types import SimpleNamespace

import httpx
import pytest
from typesafe_sdk import ChoiceAnswer, Noul, NoulAnswer, TypeSafeAPITimeoutError

import travel_tools
from domain_models import (
    ApprovalRule,
    Baggage,
    CabinByDuration,
    PriceCapByDuration,
    CallerContext,
    CheckResult,
    FlightRules,
    FlightSearchResult,
    FlightSegment,
    Judgment,
    PolicyFacts,
    SearchResult,
    TripDraft,
    VerificationReport,
)
from judge import BANDS, DECISIONS_MODEL, GEMINI_MODEL, JEV_MODEL, DecisionsJudge, GeminiJudge, JevJudge, JudgeError, UnavailableJudge, judge_from_env, noul, read_choice, read_noul
from seed import EXAMPLE, POLICY_GROUPS, WORKERS
from tests.conftest import NOW, StubVendor, make_leg, make_offer
from tests.test_vendors import raw_offer, segment
from tests.verifier_cases import said
from travel_tools import run_flight_search, search_flights
from vendors import DuffelVendor, VendorError
from verifier import (
    CROSS_CHECKED,
    NOT_CROSS_CHECKED,
    REQUEST,
    RUN,
    compare_intake,
    compare_policy,
    cross_check_policy,
    expected_intake_checks,
    expected_option_checks,
    expected_policy_checks,
    policy_questions,
    presence_questions,
    verify_intake,
    verify_options,
    verify_run,
)

CTX = CallerContext(tenant_id=EXAMPLE, user_id="W-1001", trip_id="trip_test")  # DEFAULT: economy, 500 USD, 3 days ahead
SAM = WORKERS["W-1001"]
TODAY = SAM.local_date(NOW)
DEFAULT = next(g for g in POLICY_GROUPS if g.tenant_id == EXAMPLE and g.policy_id == "DEFAULT")
ONE_WAY = said("One-way Vancouver to Toronto on November 17.")


def one_way(**kw) -> TripDraft:
    return TripDraft(**{"origin": "YVR", "destination": "YYZ", "date": dt.date(2026, 11, 17), "one_way": True, **kw})


def run_of(*offers, draft=None, ctx=CTX, **skipped):
    """A real run, and the vendor it searched."""
    vendor = StubVendor(SearchResult(offers=offers or (make_offer(),), **skipped))
    return run_flight_search(ctx, draft or one_way(), vendor, now=NOW), vendor


def outcomes(results) -> dict[tuple[str, str], str]:
    return {(r.check, r.subject): r.outcome for r in results}


def options_of(run, vendor, worker=SAM) -> dict[tuple[str, str], str]:
    return outcomes(verify_options(run, worker, POLICY_GROUPS, vendor, NOW))


def reshown(run, *pairs):
    return run.model_copy(update={"shown": tuple(pairs)})


# ------------------------------------------------------------ the search split
def test_the_tool_answers_from_a_projection_of_the_run():
    run, vendor = run_of(make_offer(offer_id="a"), make_offer(offer_id="b", price="900.00"))
    assert search_flights(CTX, one_way(), vendor, now=NOW) == FlightSearchResult.from_run(run)
    assert [o.offer_id for o, _ in run.shown] == ["a", "b"]
    assert (run.policy_id, run.evaluated_on, run.rules_fingerprint) == ("DEFAULT", TODAY, DEFAULT.rules_fingerprint)


def test_a_rejected_draft_stays_on_the_run():
    """A guessed year is evidence: the run keeps what the model wrote even when it is refused."""
    run, vendor = run_of(draft=one_way(date=dt.date(2024, 12, 8)))
    assert run.status == "needs_input" and run.request is None
    assert run.draft.date == dt.date(2024, 12, 8) and vendor.calls == []


# ------------------------------------------------------------ 1. code checks
def test_a_sound_run_passes_every_code_check():
    run, vendor = run_of(make_offer(offer_id="a"), make_offer(offer_id="b", price="900.00"))
    found = options_of(run, vendor)
    assert set(found) == set(expected_option_checks(run))
    assert set(found.values()) == {"passed"}
    assert vendor.fetched == [("a", "economy"), ("b", "economy")]  # the requested cabin goes with the re-fetch


def test_a_run_with_nothing_shown_still_checks_the_policy():
    run, vendor = run_of(draft=one_way(date=None))
    assert options_of(run, vendor) == {("right_policy", RUN): "passed"}


@pytest.mark.parametrize(
    ("check", "broken"),
    [
        ("route", dict(outbound=make_leg(destination="SEA"))),
        ("dates", dict(outbound=make_leg(depart="2026-11-18T08:00:00"))),
        ("route", dict(inbound=make_leg(origin="YYZ", destination="YVR"))),  # a return leg on a one-way request
        ("currency", dict(currency="CAD")),
        ("cabin", dict(outbound=make_leg(cabin="business"))),
    ],
)
def test_an_offer_that_does_not_match_the_request_fails_that_check(check, broken):
    run, vendor = run_of()
    (offer, verdict), = run.shown
    wrong = offer.model_copy(update=broken)
    assert options_of(reshown(run, (wrong, verdict)), vendor)[(check, "off_1")] == "failed"


def test_a_round_trip_needs_the_reverse_route_on_the_return_date():
    round_trip = one_way(one_way=None, return_date=dt.date(2026, 11, 20))
    back = make_leg(origin="YYZ", destination="YVR", depart="2026-11-20T09:00:00")
    run, vendor = run_of(make_offer(inbound=back), draft=round_trip)
    assert set(options_of(run, vendor).values()) == {"passed"}

    (offer, verdict), = run.shown
    same_way = offer.model_copy(update={"inbound": make_leg(depart="2026-11-20T09:00:00")})  # YVR-YYZ again
    late = offer.model_copy(update={"inbound": make_leg(origin="YYZ", destination="YVR", depart="2026-11-21T09:00:00")})
    assert options_of(reshown(run, (same_way, verdict)), vendor)[("route", "off_1")] == "failed"
    assert options_of(reshown(run, (late, verdict)), vendor)[("dates", "off_1")] == "failed"
    assert options_of(reshown(run, (offer.model_copy(update={"inbound": None}), verdict)), vendor)[("route", "off_1")] == "failed"


def test_checks_that_depend_on_the_request_are_only_expected_when_it_asks():
    plain, _ = run_of()
    assert not {"nonstop", "price_cap"} & {check for check, _ in expected_option_checks(plain)}

    run, vendor = run_of(draft=one_way(nonstop="require", max_price=Decimal("400")))
    (offer, verdict), = run.shown
    connecting = offer.model_copy(update={"outbound": make_leg().model_copy(update={"stops": 1})})
    dear = offer.model_copy(update={"price": Decimal("450.00")})
    assert options_of(reshown(run, (connecting, verdict)), vendor)[("nonstop", "off_1")] == "failed"
    assert options_of(reshown(run, (dear, verdict)), vendor)[("price_cap", "off_1")] == "failed"
    assert {("nonstop", "off_1"), ("price_cap", "off_1")} <= {k for k, v in options_of(run, vendor).items() if v == "passed"}


def test_an_unconfirmed_cabin_is_uncertain_not_a_pass():
    run, vendor = run_of(make_offer(outbound=make_leg(cabin_confirmed=False)))
    assert options_of(run, vendor)[("cabin", "off_1")] == "uncertain"


def test_a_blocked_offer_that_was_shown_fails():
    run, vendor = run_of()
    (offer, verdict), = run.shown
    blocked = verdict.model_copy(update={"action": "block"})
    assert options_of(reshown(run, (offer, blocked)), vendor)[("not_blocked", "off_1")] == "failed"


def test_a_verdict_altered_after_the_ruling_does_not_replay():
    run, vendor = run_of(make_offer(price="900.00"))  # over the cap: out of policy
    (offer, verdict), = run.shown
    waved_through = verdict.model_copy(update={"in_policy": True, "reasons": ()})
    assert options_of(run, vendor)[("verdict_replays", "off_1")] == "passed"
    assert options_of(reshown(run, (offer, waved_through)), vendor)[("verdict_replays", "off_1")] == "failed"


def test_a_verdict_for_another_offer_does_not_replay():
    run, vendor = run_of(make_offer(offer_id="a"), make_offer(offer_id="b"))
    (a, verdict_a), (b, verdict_b) = run.shown
    assert options_of(reshown(run, (a, verdict_b), (b, verdict_a)), vendor)[("verdict_replays", "a")] == "failed"


def test_an_offer_outside_policy_listed_first_fails_the_order():
    run, vendor = run_of(make_offer(offer_id="in"), make_offer(offer_id="out", price="900.00"))
    assert options_of(reshown(run, *reversed(run.shown)), vendor)[("in_policy_first", RUN)] == "failed"


def test_a_run_ruled_under_another_group_replays_but_is_the_wrong_policy():
    """Replay cannot see this: the executives' policy ruled on an engineer's search, consistently."""
    executive = CallerContext(tenant_id=EXAMPLE, user_id="W-2001", trip_id="trip_test")
    run, vendor = run_of(ctx=executive)
    assert run.policy_id == "EXEC"
    found = options_of(run, vendor, worker=SAM)
    assert found[("verdict_replays", "off_1")] == "passed"
    assert found[("right_policy", RUN)] == "failed"
    assert options_of(run, vendor, worker=WORKERS["W-2001"])[("right_policy", RUN)] == "passed"


def test_a_verdict_from_another_date_is_the_wrong_policy():
    run, vendor = run_of()
    (offer, verdict), = run.shown
    stale = verdict.model_copy(update={"evaluated_on": TODAY - dt.timedelta(days=1)})
    assert options_of(reshown(run, (offer, stale)), vendor)[("right_policy", RUN)] == "failed"


# ------------------------------------------------------------ the offer still exists
def exists(current=..., error=None, now=NOW, offer=None):
    offer = offer or make_offer()
    run, _ = run_of(offer)
    vendor = StubVendor(SearchResult(offers=(offer,)), error=error, current={} if current is ... else {"off_1": current})
    (result,) = [r for r in verify_options(run, SAM, POLICY_GROUPS, vendor, now) if r.check == "offer_exists"]
    return result


def test_an_unchanged_offer_exists():
    assert exists().outcome == "passed"


def test_a_reissued_offer_with_the_same_content_is_unchanged():
    reissued = make_offer(offer_id="off_2", expires_at=NOW + dt.timedelta(hours=2))
    assert exists(current=reissued).outcome == "passed"


def test_a_price_change_fails():
    result = exists(current=make_offer(price="340.00"))
    assert result.outcome == "failed" and "300.00 USD" in result.detail and "340.00 USD" in result.detail


def test_the_same_price_with_other_details_is_uncertain_and_names_them():
    """A single-offer fetch can carry baggage the search did not: not always a change of terms."""
    segment = FlightSegment(origin="YVR", destination="YYZ", marketing_carrier="AC", flight_number="100", depart="2026-11-17T08:00:00", arrive="2026-11-17T15:02:00", cabin="economy")
    shown = make_offer(outbound=make_leg(segments=(segment,)))
    with_bags = segment.model_copy(update={"baggage": (Baggage(kind="checked", quantity=1),)})
    result = exists(current=make_offer(outbound=make_leg(segments=(with_bags,))), offer=shown)
    assert result.outcome == "uncertain" and "baggage" in result.detail


def test_an_offer_the_vendor_no_longer_has_fails():
    assert exists(current=None).outcome == "failed"


def test_a_vendor_that_cannot_answer_is_not_run_not_gone():
    result = exists(error=VendorError("down"))
    assert result.outcome == "not_run" and "could not answer" in result.detail


def test_an_expired_offer_is_skipped_and_not_fetched():
    offer = make_offer()
    run, vendor = run_of(offer)
    later = offer.expires_at + dt.timedelta(minutes=1)
    assert outcomes(verify_options(run, SAM, POLICY_GROUPS, vendor, later))[("offer_exists", "off_1")] == "skipped"
    assert vendor.fetched == []


def _duffel(status: int, body: dict) -> DuffelVendor:
    vendor = DuffelVendor(token="test")
    vendor.client = httpx.Client(base_url="https://api.duffel.test", transport=httpx.MockTransport(lambda request: httpx.Response(status, json=body)))
    return vendor


def test_duffel_get_offer_normalizes_with_the_requested_cabin():
    payload = raw_offer()
    for seg in payload["slices"][0]["segments"]:
        seg["passengers"] = [{}]  # Duffel omitted the cabin
    as_business = _duffel(200, {"data": payload}).get_offer("off_1", "business")
    as_economy = _duffel(200, {"data": payload}).get_offer("off_1", "economy")
    assert (as_business.outbound.cabin, as_economy.outbound.cabin) == ("business", "economy")
    assert as_business.fingerprint != as_economy.fingerprint  # why the verifier must pass the cabin the search asked for


def test_duffel_get_offer_tells_gone_from_could_not_answer():
    assert _duffel(404, {"errors": [{"type": "invalid_request_error", "code": "not_found"}]}).get_offer("off_x") is None
    for status, body in [(500, {}), (422, {"errors": []}), (200, {"data": {"id": "off_1"}})]:  # the last: unreadable
        with pytest.raises(VendorError):
            _duffel(status, body).get_offer("off_1")


# ------------------------------------------------------------ 2. intake: reading judgments
def yes_no(question: str, p: float) -> Judgment:
    return Judgment(question_id=question, subject=REQUEST, probabilities=(("true", p), ("false", 1 - p)), model=JEV_MODEL)


def chose(question: str, option: str, p: float = 0.97, others=("economy", "premium_economy", "business", "first", "not_stated")) -> Judgment:
    rest = [o for o in dict.fromkeys((option, *others)) if o != option]
    probabilities = ((option, p), *((o, (1 - p) / len(rest)) for o in rest))
    return Judgment(question_id=question, subject=REQUEST, probabilities=probabilities, model=JEV_MODEL)


NONSTOP = ("require", "prefer", "not_mentioned")
# What a judge that read ONE_WAY correctly would answer.
AGREES = {
    "departure_day_stated": 0.98, "return_day_stated": 0.02, "one_way_stated": 0.98, "price_limit_stated": 0.02,
    "origin_stated": 0.98, "destination_stated": 0.98, "more_than_one_traveler": 0.02, "time_of_day_asked": 0.02,
    "airline_asked": 0.02, "hotel_or_car_asked": 0.02, "departure_value": 0.98, "return_value": 0.98,
    "price_value": 0.98, "direction": 0.98,
    "policy.cabin.outbound": 0.98, "policy.cabin.inbound": 0.98, "policy.currency": 0.98, "policy.price_cap": 0.98,
    "policy.booking_window": 0.98,
}  # fmt: skip
AGREED_CHOICES = {"cabin_asked": "not_stated", "nonstop_asked": "not_mentioned"}


def judged(**changes) -> dict[str, Judgment]:
    """The agreeing judgments, with some replaced: a float for yes/no, a string for a choice, None to drop."""
    answers: dict[str, object] = {**AGREES, **AGREED_CHOICES, **changes}
    out = {}
    for question, value in answers.items():
        if isinstance(value, Judgment):
            out[question] = value
        elif isinstance(value, str):
            out[question] = chose(question, value, others=NONSTOP if question == "nonstop_asked" else chose.__defaults__[1])
        elif value is not None:
            out[question] = yes_no(question, value)
    return out


def intake(run, **changes) -> dict[str, tuple[str, str | None] | None]:
    return {check: verdict for (check, _), verdict in compare_intake(run, judged(**changes)).items()}


def test_a_request_that_says_what_the_traveler_said_passes_every_intake_check():
    run, _ = run_of()
    found = compare_intake(run, judged())
    assert set(found) == set(expected_intake_checks(run))
    assert {v[0] for v in found.values()} == {"passed"}


def test_what_the_traveler_did_not_state_but_the_request_holds_is_invented():
    run, _ = run_of(draft=one_way(max_price=Decimal("400")))
    assert intake(run, price_limit_stated=0.98)["intake.price_limit"][0] == "passed"
    outcome, detail = intake(run, price_limit_stated=0.03)["intake.price_limit"]
    assert outcome == "failed" and "invented" in detail
    assert intake(run, departure_day_stated=0.03)["intake.departure_day"][0] == "failed"  # "next month"
    assert intake(run, destination_stated=0.03)["intake.destination"][0] == "failed"


def test_what_the_traveler_stated_but_the_request_lacks_is_missed():
    run, _ = run_of()  # one-way, no limit
    outcome, detail = intake(run, price_limit_stated=0.97)["intake.price_limit"]
    assert outcome == "failed" and "missed" in detail
    assert intake(run, return_day_stated=0.97)["intake.return_day"][0] == "failed"


def test_one_way_must_be_said_and_a_return_must_not_be_dropped():
    one, _ = run_of()
    assert intake(one, one_way_stated=0.02)["intake.one_way"] == ("failed", "the request is one-way, but the traveler did not say so")
    back = make_leg(origin="YYZ", destination="YVR", depart="2026-11-20T09:00:00")
    round_trip, _ = run_of(make_offer(inbound=back), draft=one_way(one_way=None, return_date=dt.date(2026, 11, 20)))
    assert intake(round_trip, return_day_stated=0.98, one_way_stated=0.02)["intake.one_way"][0] == "passed"
    assert intake(round_trip, return_day_stated=0.98, one_way_stated=0.98)["intake.one_way"][0] == "failed"


def test_not_stated_equals_the_default():
    plain, _ = run_of()
    assert intake(plain)["intake.cabin"][0] == "passed"  # nothing said, request economy
    assert intake(plain, cabin_asked="economy")["intake.cabin"][0] == "passed"  # said economy, request economy
    assert intake(plain, cabin_asked="business")["intake.cabin"] == ("failed", "the traveler asked for business; the request has economy")
    assert intake(plain, nonstop_asked="require")["intake.nonstop"][0] == "failed"

    business, _ = run_of(make_offer(outbound=make_leg(cabin="business")), draft=one_way(cabin="business", nonstop="prefer"))
    assert intake(business)["intake.cabin"] == ("failed", "the traveler said nothing about it; the request has business")
    assert intake(business, cabin_asked="business", nonstop_asked="prefer")["intake.nonstop"][0] == "passed"


def test_a_value_the_traveler_did_not_mean_fails():
    run, _ = run_of(draft=one_way(max_price=Decimal("400")))
    assert intake(run, departure_value=0.05)["intake.departure_value"] == ("failed", "the traveler did not mean 2026-11-17")
    assert intake(run, price_value=0.05)["intake.price_value"] == ("failed", "the traveler's limit is not 400 USD")
    assert intake(run, direction=0.05)["intake.direction"] == ("failed", "the traveler is not going from Vancouver to Toronto")


def test_an_ask_the_search_cannot_meet_fails():
    run, _ = run_of()
    assert intake(run, more_than_one_traveler=0.99)["intake.one_traveler"][0] == "failed"
    assert intake(run, time_of_day_asked=0.9)["intake.no_time_of_day"][0] == "failed"
    assert intake(run, airline_asked=0.9)["intake.no_named_airline"][0] == "failed"
    assert intake(run, hotel_or_car_asked=0.9)["intake.flights_only"][0] == "failed"


@pytest.mark.parametrize("p", [0.31, 0.5, 0.69])
def test_a_probability_between_the_bands_is_uncertain(p):
    run, _ = run_of()
    outcome, detail = intake(run, price_limit_stated=p)["intake.price_limit"]
    assert outcome == "uncertain" and f"{p:.2f}" in detail


def test_the_bands_are_read_at_their_edges():
    assert BANDS == (0.3, 0.7)
    assert [read_noul(yes_no("q", p)) for p in (0.3, 0.3001, 0.6999, 0.7)] == ["no", "uncertain", "uncertain", "yes"]
    assert read_choice(chose("q", "business", 0.9)) == "business"  # confidence (0.9 - 0.2) / 0.8 = 0.875
    assert read_choice(chose("q", "business", 0.7)) is None  # confidence 0.625: not settled


def test_a_choice_the_judge_is_not_settled_on_is_uncertain():
    run, _ = run_of()
    assert intake(run, cabin_asked=chose("cabin_asked", "business", 0.5))["intake.cabin"][0] == "uncertain"


def test_a_question_with_no_answer_leaves_its_check_unanswered():
    run, _ = run_of()
    assert intake(run, price_limit_stated=None)["intake.price_limit"] is None


def test_direction_is_only_checked_for_airports_with_a_city_on_file():
    run, _ = run_of(make_offer(outbound=make_leg(destination="YUL")), draft=one_way(destination="YUL"))
    assert ("intake.direction", REQUEST) not in expected_intake_checks(run)
    assert ("intake.direction", REQUEST) not in compare_intake(run, judged())


# ----- where the trip starts: the model's draft, not the request (the origin may be the home airport)
def from_home(**kw):
    """A run whose origin the graph's rule filled from the traveler's home airport."""
    vendor = StubVendor(SearchResult(offers=(make_offer(),)))
    return run_flight_search(CTX, one_way(**{"origin": None, **kw}), vendor, now=NOW, home_airport=SAM.home_airport)


def test_the_origin_is_checked_on_every_run_with_a_request():
    run, _ = run_of()
    assert ("intake.origin", REQUEST) in expected_intake_checks(run)
    assert intake(run)["intake.origin"] == ("passed", None)


def test_an_origin_the_model_wrote_but_the_traveler_did_not_state_is_invented():
    run, _ = run_of()
    outcome, detail = intake(run, origin_stated=0.03)["intake.origin"]
    assert outcome == "failed" and "invented" in detail and "draft" in detail


def test_an_origin_the_traveler_stated_but_the_model_dropped_is_missed_even_when_home_filled_it():
    run = from_home()
    assert run.request.origin == "YVR" and run.draft.origin is None
    outcome, detail = intake(run, origin_stated=0.97)["intake.origin"]
    assert outcome == "failed" and "missed" in detail
    assert intake(run, origin_stated=0.03)["intake.origin"] == ("passed", None)  # rightly filled from home


def test_a_blank_origin_in_the_draft_counts_as_none():
    run = from_home(origin="  ")
    assert run.request.origin == "YVR"
    assert intake(run, origin_stated=0.03)["intake.origin"] == ("passed", None)
    assert intake(run, origin_stated=0.97)["intake.origin"][0] == "failed"


def test_the_echoed_home_airport_then_a_bare_answer_passes_the_origin_check():
    """The labelled case (run live against the judge): the assistant listed the home airport, the
    traveler answered only the dates. The run's request has the home airport, the draft none."""
    from tests.verifier_cases import CASES, NOW as CASE_NOW

    (_, conversation, draft, expected), = [c for c in CASES if c[0] == "the home airport echoed, then a bare answer"]
    run = run_flight_search(CTX, draft, StubVendor(SearchResult(offers=(make_offer(),))), now=CASE_NOW, home_airport=SAM.home_airport)
    assert conversation[1].speaker == "assistant" and "your home airport" in conversation[1].text
    assert (run.request.origin, run.draft.origin, expected) == ("YVR", None, {})
    assert ("intake.origin", REQUEST) in expected_intake_checks(run)
    assert intake(run, origin_stated=0.03)["intake.origin"] == ("passed", None)


def test_with_no_request_a_reported_missing_origin_is_still_judged_the_old_way():
    run, _ = run_of(draft=TripDraft(destination="YYZ"))
    assert ("intake.not_wrongly_missing", "origin") in expected_intake_checks(run)
    assert ("intake.origin", REQUEST) not in expected_intake_checks(run)


def test_the_judge_reads_an_echo_and_a_lone_place_as_the_extractor_does():
    criteria = {name: q.criteria["true"]["what"] for name, q in presence_questions().items() if name in ("origin_stated", "destination_stated")}
    assert "is not stated by the traveler unless they repeat or confirm it" in criteria["origin_stated"]
    assert "A single place named with no direction counts as the destination." in criteria["destination_stated"]


# ----- no request: only "reported missing" is judged
def test_with_no_request_only_what_was_reported_missing_is_judged():
    run, _ = run_of(draft=TripDraft(destination="YYZ"))
    assert run.problems == ("origin", "date", "return date (or confirm it is one-way)")
    nothing_stated = judged(origin_stated=0.03, departure_day_stated=0.03, return_day_stated=0.02, one_way_stated=0.02)
    found = compare_intake(run, nothing_stated)
    assert set(found) == set(expected_intake_checks(run)) == {("intake.not_wrongly_missing", f) for f in ("origin", "date", "return")}
    assert {v[0] for v in found.values()} == {"passed"}


def test_something_the_traveler_stated_must_not_be_reported_missing():
    run, _ = run_of(draft=one_way(one_way=None))  # the return was dropped
    key = ("intake.not_wrongly_missing", "return")
    assert compare_intake(run, judged(return_day_stated=0.97, one_way_stated=0.02))[key][0] == "failed"
    assert compare_intake(run, judged(return_day_stated=0.02, one_way_stated=0.97))[key][0] == "failed"
    assert compare_intake(run, judged(return_day_stated=0.02, one_way_stated=0.02))[key][0] == "passed"
    assert compare_intake(run, judged(return_day_stated=0.02, one_way_stated=0.5))[key][0] == "uncertain"


def test_a_correct_rejection_is_not_judged():
    """A date in the past is refused by code's exact rule; the traveler did state it, and that is fine."""
    run, _ = run_of(draft=one_way(date=dt.date(2026, 11, 1)))
    assert run.problems == ("the departure date 2026-11-01 is in the past (today is 2026-11-11)",)
    assert expected_intake_checks(run) == [] and compare_intake(run, judged()) == {}


# ------------------------------------------------------------ 3. policy cross-check
def test_every_flight_rule_is_cross_checked_or_left_to_code_for_a_stated_reason():
    assert set(CROSS_CHECKED) | set(NOT_CROSS_CHECKED) == set(FlightRules.model_fields)
    assert not set(CROSS_CHECKED) & set(NOT_CROSS_CHECKED)


def test_only_the_rules_the_policy_sets_are_asked_and_the_cabin_once_per_leg():
    facts = PolicyFacts.from_offer(make_offer(), DEFAULT, TODAY)
    assert set(policy_questions(facts)) == {"policy.cabin.outbound", "policy.currency", "policy.price_cap", "policy.booking_window"}
    bare = DEFAULT.model_copy(update={"air_domestic": FlightRules()})
    assert set(policy_questions(PolicyFacts.from_offer(make_offer(), bare, TODAY))) == {"policy.cabin.outbound", "policy.currency"}
    back = make_leg(origin="YYZ", destination="YVR", depart="2026-11-20T09:00:00")
    round_trip = policy_questions(PolicyFacts.from_offer(make_offer(inbound=back), bare, TODAY))
    assert set(round_trip) == {"policy.cabin.outbound", "policy.cabin.inbound", "policy.currency"}
    assert "facts.legs[1].cabin_allowed" in round_trip["policy.cabin.inbound"].instructions["rule"]


def test_only_offers_marked_within_policy_are_cross_checked():
    run, _ = run_of(make_offer(offer_id="in"), make_offer(offer_id="out", price="900.00"))
    expected = expected_policy_checks(run, DEFAULT)
    assert {subject for _, subject in expected} == {"in"}
    assert len(expected) == 4


def test_a_rule_the_judge_reads_as_broken_on_a_within_policy_offer_fails():
    facts = PolicyFacts.from_offer(make_offer(), DEFAULT, TODAY)
    questions = policy_questions(facts)
    found = compare_policy("off_1", questions, judged(**{"policy.price_cap": 0.03, "policy.cabin.outbound": 0.5, "policy.currency": None}))
    assert found[("policy.price_cap", "off_1")] == ("failed", "the verdict says within policy, but the judge reads this rule as broken")
    assert found[("policy.cabin.outbound", "off_1")][0] == "uncertain"
    assert found[("policy.booking_window", "off_1")] == ("passed", None)
    assert found[("policy.currency", "off_1")] is None


STEPPED = DEFAULT.model_copy(
    update={
        "air_domestic": FlightRules(
            highest_cabin="economy",
            highest_cabin_by_duration=(CabinByDuration(min_hours=Decimal("7.02"), cabin="business"), CabinByDuration(min_hours=Decimal("6"), cabin="premium_economy")),
            max_price=Decimal("1200"),
            max_price_by_duration=(PriceCapByDuration(min_hours=Decimal("6"), max_price=Decimal("2500")),),
        )
    }
)


@pytest.mark.parametrize(
    ("duration", "allowed", "cap"),
    [
        ("PT5H59M", "economy", "1200"),  # one minute short of the first step
        ("PT6H", "premium_economy", "2500"),  # exactly on it
        ("PT7H1M", "premium_economy", "2500"),  # 421 minutes: under the 7.02-hour (421.2-minute) step; rounded to hours it would cross
        ("PT7H2M", "business", "2500"),  # the largest step reached wins, whatever order the steps are listed in
    ],
)
def test_the_limit_that_applies_is_resolved_on_exact_minutes(duration, allowed, cap):
    facts = PolicyFacts.from_offer(make_offer(outbound=make_leg(duration=duration)), STEPPED, TODAY)
    assert (facts.legs[0].cabin_allowed, facts.price_cap) == (allowed, Decimal(cap))


def test_each_leg_has_its_own_cabin_limit_and_the_cap_goes_by_the_longest_leg():
    back = make_leg(origin="YYZ", destination="YVR", depart="2026-11-20T09:00:00", duration="PT7H30M")
    facts = PolicyFacts.from_offer(make_offer(outbound=make_leg(duration="PT5H"), inbound=back), STEPPED, TODAY)
    assert [(leg.route, leg.cabin_allowed) for leg in facts.legs] == [("YVR-YYZ", "economy"), ("YYZ-YVR", "business")]
    assert facts.price_cap == Decimal("2500")


def test_the_resolved_limits_agree_with_policy_evaluate():
    """Two separate readings of the step rule. If one changes and the other does not, this fails."""
    from policy import evaluate

    for duration in ("PT5H59M", "PT6H", "PT7H1M", "PT7H2M"):
        for cabin in ("economy", "premium_economy", "business"):
            for price in ("1200.00", "1200.01", "2500.00", "2500.01"):
                offer = make_offer(price=price, outbound=make_leg(duration=duration, cabin=cabin))
                facts = PolicyFacts.from_offer(offer, STEPPED, TODAY)
                rank = ["economy", "premium_economy", "business", "first"].index
                by_facts = rank(facts.legs[0].cabin) <= rank(facts.legs[0].cabin_allowed) and facts.price <= facts.price_cap
                assert evaluate(offer, STEPPED, booked_on=TODAY).in_policy == by_facts, (duration, cabin, price)


def test_the_facts_are_exact_and_only_the_scope_that_applies_is_used():
    facts = PolicyFacts.from_offer(make_offer(price="253.990"), DEFAULT, TODAY)
    sent = facts.model_dump(mode="json")
    assert (sent["price"], sent["price_cap"], sent["legs"][0]["minutes"]) == ("253.990", "500", 302)  # not rounded
    assert (facts.days_ahead, facts.required_days_ahead) == (6, 3)

    abroad = make_offer(outbound=make_leg(destination="LHR", countries=("CA", "GB"), duration="PT9H30M"))
    international = PolicyFacts.from_offer(abroad, DEFAULT, TODAY)
    assert (international.price_cap, international.required_days_ahead) == (Decimal("2500"), 7)
    assert international.legs[0].cabin_allowed == "premium_economy"


# ------------------------------------------------------------ JevJudge, through a fake SDK client
class FakeJev:
    """Stands in for the TypeSafe SDK client only. It answers each question from a table, so the
    report assembly and JevJudge's failure paths can be exercised without the network."""

    def __init__(self, answers=None, model=JEV_MODEL, error=None, raw=None):
        self.answers = {**AGREES, **AGREED_CHOICES, **(answers or {})}
        self.model, self.error, self.raw = model, error, raw or {}
        self.states = []

    def system_one(self, state, questions):
        self.states.append(state)
        if self.error:
            raise self.error
        out = {}
        for name, question in questions.items():
            if name in self.raw:
                out[name] = self.raw[name]
            elif self.answers.get(name) is None:
                continue
            elif isinstance(question, Noul):
                out[name] = NoulAnswer(noul=self.answers[name])
            else:
                picked = self.answers[name]
                rest = [o for o in question.criteria if o != picked]
                probabilities = {picked: 0.96, **{o: 0.04 / len(rest) for o in rest}}
                out[name] = ChoiceAnswer(choice=picked, confidence=0.95, probabilities=probabilities)
        return SimpleNamespace(model=self.model, answers=out)


def report_of(run, vendor, client=None, judge=None, conversation=ONE_WAY) -> VerificationReport:
    return verify_run(CTX, run, conversation, vendor, judge or JevJudge(client=client or FakeJev()), now=NOW)


def test_a_sound_run_gives_a_clean_report_that_carries_its_evidence():
    run, vendor = run_of(make_offer(offer_id="a"), make_offer(offer_id="b", price="900.00"))
    report = report_of(run, vendor)
    assert report.clean
    assert len(report.expected) == 2 + 2 * 7 + 14 + 4  # run, two offers, the request (with intake.origin), one within-policy offer
    assert (report.tenant_id, report.trip_id, report.today, report.judge_model) == (EXAMPLE, "trip_test", TODAY, JEV_MODEL)
    assert (report.run, report.conversation, report.bands) == (run, ONE_WAY, BANDS)
    assert {j.subject for j in report.judgments} == {REQUEST, "a"}
    assert VerificationReport.model_validate_json(report.model_dump_json()) == report  # what the runner stores


@pytest.mark.parametrize("outcome", ["failed", "uncertain", "not_run", "skipped"])
def test_only_passed_is_clean(outcome):
    run, vendor = run_of()
    report = report_of(run, vendor)
    first, *rest = report.results
    assert not report.model_copy(update={"results": (first.model_copy(update={"outcome": outcome}), *rest)}).clean


def test_a_check_that_never_ran_is_not_clean_even_when_another_stands_in_for_it():
    run, vendor = run_of()
    report = report_of(run, vendor)
    first, second, *rest = report.results
    assert not report.model_copy(update={"results": (second, *rest)}).clean  # one missing
    assert not report.model_copy(update={"results": (second, second, *rest)}).clean  # a passed result twice in its place
    assert not report.model_copy(update={"results": ()}).clean
    extra = CheckResult(check="made_up", subject=RUN, outcome="passed")
    assert not report.model_copy(update={"results": (*report.results, extra)}).clean


def test_a_failed_check_reaches_the_report():
    run, vendor = run_of()
    report = report_of(run, vendor, FakeJev({"more_than_one_traveler": 0.99, "policy.price_cap": 0.02}))
    failed = {(r.check, r.subject) for r in report.results if r.outcome == "failed"}
    assert failed == {("intake.one_traveler", REQUEST), ("policy.price_cap", "off_1")}
    assert not report.clean


def test_with_no_key_every_judged_check_is_not_run_and_the_code_checks_still_run(monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    with pytest.raises(JudgeError, match="TYPESAFE_API_KEY is not set"):
        JevJudge()
    judge = judge_from_env()
    assert isinstance(judge, UnavailableJudge)

    run, vendor = run_of()
    report = report_of(run, vendor, judge=judge)
    by_part = {(r.check.split(".")[0] in ("intake", "policy"), r.outcome) for r in report.results}
    assert by_part == {(True, "not_run"), (False, "passed")}
    assert all(r.detail == "TYPESAFE_API_KEY is not set" for r in report.results if r.outcome == "not_run")
    assert not report.clean and report.judge_model is None and report.judgments == ()
    assert sorted((r.check, r.subject) for r in report.results) == sorted(report.expected)  # every check still has a result


@pytest.mark.parametrize(
    ("client", "reason"),
    [
        (FakeJev(error=TypeSafeAPITimeoutError(10.0)), "Jev could not answer: TypeSafeAPITimeoutError"),
        (FakeJev(model="jev-9.9.9"), "Jev served 'jev-9.9.9' but 'jev-1.13.0' is pinned"),
    ],
)
def test_a_judge_that_cannot_be_trusted_to_have_answered_is_not_run(client, reason):
    run, vendor = run_of()
    report = report_of(run, vendor, client)
    judged_results = [r for r in report.results if r.check.startswith(("intake.", "policy."))]
    assert judged_results and all((r.outcome, r.detail) == ("not_run", reason) for r in judged_results)
    assert not report.clean


@pytest.mark.parametrize(
    "bad",
    [
        NoulAnswer(noul=1.4),  # not a probability
        ChoiceAnswer(choice="economy", confidence=0.9, probabilities={"economy": 0.9, "business": 0.1}),  # the wrong kind for a yes/no
    ],
)
def test_an_invalid_yes_no_answer_is_not_run_for_that_check_only(bad):
    run, vendor = run_of()
    report = report_of(run, vendor, FakeJev(raw={"price_limit_stated": bad}))
    found = {(r.check, r.subject): r for r in report.results}
    assert (found[("intake.price_limit", REQUEST)].outcome, found[("intake.price_limit", REQUEST)].detail) == ("not_run", "the judge gave no valid answer")
    assert found[("intake.departure_day", REQUEST)].outcome == "passed"
    assert not report.clean


OPTIONS = ("economy", "premium_economy", "business", "first", "not_stated")


@pytest.mark.parametrize(
    "bad",
    [
        ChoiceAnswer(choice="business", confidence=0.9, probabilities={"business": 0.9, "coach": 0.1}),  # a label that is not an option
        ChoiceAnswer(choice="business", confidence=0.9, probabilities={o: 0.4 for o in OPTIONS}),  # does not sum to 1
        ChoiceAnswer(choice="first", confidence=0.9, probabilities={**{o: 0.0 for o in OPTIONS}, "business": 0.9, "first": 0.1}),  # not the most probable
        NoulAnswer(noul=0.9),  # the wrong kind for a choice
    ],
)
def test_an_invalid_choice_answer_is_not_run(bad):
    run, vendor = run_of()
    report = report_of(run, vendor, FakeJev(raw={"cabin_asked": bad}))
    assert outcomes(report.results)[("intake.cabin", REQUEST)] == "not_run"


def test_a_missing_answer_is_not_run():
    run, vendor = run_of()
    report = report_of(run, vendor, FakeJev({"policy.currency": None}))
    assert outcomes(report.results)[("policy.currency", "off_1")] == "not_run"


# ------------------------------------------------------------ what leaves the building
def test_no_identity_is_sent_to_the_judge_and_the_presence_request_holds_nothing_from_the_extractor():
    client = FakeJev()
    run, vendor = run_of(draft=one_way(max_price=Decimal("400")))
    report_of(run, vendor, client)
    presence, values, facts = client.states
    assert set(presence) == {"conversation", "today", "today_weekday"}  # no candidate: these answers are independent
    assert presence["conversation"] == [{"speaker": "traveler", "text": ONE_WAY[0].text}]
    assert (values["departure_candidate"], values["price_limit_candidate"], values["destination_city"]) == ("2026-11-17", "400", "Toronto")
    assert set(facts) == {"facts"}
    sent = json.dumps(client.states)
    for identity in (EXAMPLE, "W-1001", SAM.name, "trip_test", SAM.cost_center_id):
        assert identity not in sent


def test_the_assistants_question_goes_with_the_answer_it_explains():
    client = FakeJev()
    conversation = said("Vancouver to Toronto on November 17.", "Is this one-way?", "Yes.")
    run, vendor = run_of()
    verify_intake(conversation, TODAY, run, JevJudge(client=client))
    assert [turn["speaker"] for turn in client.states[0]["conversation"]] == ["traveler", "assistant", "traveler"]


def test_every_question_has_an_answer_for_not_stated():
    """A judge must never have to pick a value that is not there."""
    questions = presence_questions()
    assert "not_stated" in questions["cabin_asked"].criteria and "not_mentioned" in questions["nonstop_asked"].criteria


def test_the_cross_check_asks_once_per_within_policy_offer():
    client = FakeJev()
    run, _ = run_of(make_offer(offer_id="a"), make_offer(offer_id="b"), make_offer(offer_id="c", price="900.00"))
    results, judgments = cross_check_policy(run, DEFAULT, JevJudge(client=client))
    assert len(client.states) == 2 and {j.subject for j in judgments} == {"a", "b"}
    assert len(results) == 8 and {r.outcome for r in results} == {"passed"}


def test_a_run_whose_policy_version_cannot_be_found_fails_the_cross_check():
    run, _ = run_of()
    unknown = run.model_copy(update={"rules_fingerprint": "0" * 64})
    assert expected_policy_checks(unknown, None) == [("policy.rules_available", RUN)]
    (result,), judgments = cross_check_policy(unknown, None, JevJudge(client=FakeJev()))
    assert (result.check, result.outcome, judgments) == ("policy.rules_available", "failed", ())


def test_the_search_tool_is_unchanged_by_the_split():
    assert travel_tools.search_flights(CTX, one_way(date=None), StubVendor(), now=NOW).status == "needs_input"


# ------------------------------------------------------------ from the code review
BACK = make_leg(origin="YYZ", destination="YVR", depart="2026-11-20T09:00:00")
ROUND_TRIP = dict(one_way=None, return_date=dt.date(2026, 11, 20))
SHAPES = {
    "one-way": (one_way(), make_offer(), {}),
    "round trip with a cap and required nonstop": (one_way(**ROUND_TRIP, max_price=Decimal("450"), nonstop="require"), make_offer(inbound=BACK), {}),
    "round trip": (one_way(**ROUND_TRIP), make_offer(inbound=BACK), {}),
    "one-way with a cap": (one_way(max_price=Decimal("450")), make_offer(), {}),
    "needs input: something missing": (TripDraft(destination="YYZ"), make_offer(), {}),
    "needs input: an invalid date": (one_way(date=dt.date(2026, 11, 1)), make_offer(), {}),
    "no results": (one_way(), None, {}),
    "unavailable": (one_way(), None, dict(skipped_malformed=3)),
    "everything shown is out of policy": (one_way(), make_offer(price="900.00"), {}),
}
SHAPE_ANSWERS = {
    "round trip with a cap and required nonstop": {"return_day_stated": 0.98, "one_way_stated": 0.02, "price_limit_stated": 0.98, "nonstop_asked": "require"},
    "round trip": {"return_day_stated": 0.98, "one_way_stated": 0.02},
    "one-way with a cap": {"price_limit_stated": 0.98},
    "needs input: something missing": {"origin_stated": 0.02, "departure_day_stated": 0.02, "one_way_stated": 0.02},
}


@pytest.mark.parametrize("shape", SHAPES)
def test_every_shape_of_run_gets_exactly_the_checks_it_calls_for(shape):
    """The guarantee behind `clean`: for each kind of run, one result per expected check, no more."""
    draft, offer, skipped = SHAPES[shape]
    vendor = StubVendor(SearchResult(offers=(offer,) if offer else (), **skipped))
    run = run_flight_search(CTX, draft, vendor, now=NOW)
    report = report_of(run, vendor, FakeJev(SHAPE_ANSWERS.get(shape)))
    assert Counter((r.check, r.subject) for r in report.results) == Counter(report.expected)
    assert report.clean, [(r.check, r.subject, r.outcome, r.detail) for r in report.results if r.outcome != "passed"]


def test_the_checks_a_request_adds_are_expected_and_made():
    draft, offer, _ = SHAPES["round trip with a cap and required nonstop"]
    run, vendor = run_of(offer, draft=draft)
    expected = set(report_of(run, vendor, FakeJev(SHAPE_ANSWERS["round trip with a cap and required nonstop"])).expected)
    assert {("nonstop", "off_1"), ("price_cap", "off_1"), ("intake.return_value", REQUEST), ("intake.price_value", REQUEST)} <= expected
    assert {("policy.cabin.outbound", "off_1"), ("policy.cabin.inbound", "off_1")} <= expected


def test_a_full_set_of_results_plus_a_repeat_is_not_clean():
    run, vendor = run_of()
    report = report_of(run, vendor)
    assert not report.model_copy(update={"results": (*report.results, report.results[0])}).clean


def test_a_price_equal_to_the_travelers_limit_is_within_it():
    run, vendor = run_of(make_offer(price="400.00"), draft=one_way(max_price=Decimal("400")))
    assert options_of(run, vendor)[("price_cap", "off_1")] == "passed"


def test_the_cabin_is_checked_on_the_return_leg_too():
    run, vendor = run_of(make_offer(inbound=BACK), draft=one_way(**ROUND_TRIP))
    (offer, verdict), = run.shown
    upgraded = offer.model_copy(update={"inbound": BACK.model_copy(update={"cabin": "business"})})
    assert options_of(reshown(run, (upgraded, verdict)), vendor)[("cabin", "off_1")] == "failed"


def test_the_same_amount_in_another_currency_is_a_price_change():
    assert exists(current=make_offer(currency="CAD")).outcome == "failed"


def test_an_offer_the_vendor_returns_but_has_expired_fails():
    """The vendor still answers for it, but it cannot be booked: that is not 'exists'."""
    result = exists(current=make_offer(expires_at=NOW - dt.timedelta(minutes=5)))
    assert result.outcome == "failed" and "expired at the vendor" in result.detail


@pytest.mark.parametrize("offer_id", ["../orders/ord_1", "off_1?x=1", "off_1/../../orders", "", "off 1"])
def test_only_a_plain_id_reaches_the_vendor(offer_id):
    vendor = _duffel(200, {"data": raw_offer()})
    with pytest.raises(VendorError, match="not an offer id"):
        vendor.get_offer(offer_id)


def test_a_confirmed_failure_is_not_hidden_by_a_reading_the_judge_could_not_settle():
    run, _ = run_of(draft=one_way(one_way=None))  # the return was reported missing
    key = ("intake.not_wrongly_missing", "return")
    assert compare_intake(run, judged(return_day_stated=0.5, one_way_stated=0.97))[key][0] == "failed"
    assert compare_intake(run, judged(return_day_stated=None, one_way_stated=0.97))[key][0] == "failed"
    assert compare_intake(run, judged(return_day_stated=None, one_way_stated=0.02))[key] is None  # not run
    assert compare_intake(run, judged(return_day_stated=0.5, one_way_stated=None))[key][0] == "uncertain"


def test_two_steps_at_the_same_length_are_refused():
    with pytest.raises(ValueError, match="two steps with the same min_hours"):
        FlightRules(highest_cabin_by_duration=(CabinByDuration(min_hours=Decimal("6"), cabin="business"), CabinByDuration(min_hours=Decimal("6.0"), cabin="first")))
    with pytest.raises(ValueError, match="two steps with the same min_hours"):
        FlightRules(max_price_by_duration=(PriceCapByDuration(min_hours=Decimal("6"), max_price=Decimal("1")), PriceCapByDuration(min_hours=Decimal("6"), max_price=Decimal("2"))))


def test_a_limit_lost_on_the_way_to_the_judge_shows_as_a_missing_check(monkeypatch):
    """Expected checks come from the rules, not from the questions asked. If PolicyFacts dropped the
    cap, its question would vanish; the report must then be short one result, not clean."""
    real = PolicyFacts.from_offer.__func__
    monkeypatch.setattr(PolicyFacts, "from_offer", classmethod(lambda cls, *a: real(cls, *a).model_copy(update={"price_cap": None})))
    run, vendor = run_of()
    report = report_of(run, vendor)
    assert ("policy.price_cap", "off_1") in report.expected
    assert ("policy.price_cap", "off_1") not in outcomes(report.results)
    assert not report.clean


def test_every_cross_checked_rule_has_a_question():
    back = make_leg(origin="YYZ", destination="YVR", depart="2026-11-20T09:00:00")
    asked = set(policy_questions(PolicyFacts.from_offer(make_offer(inbound=back), STEPPED.model_copy(update={"air_domestic": STEPPED.air_domestic.model_copy(update={"booking_window_days": 3})}), TODAY)))
    for rule, check in CROSS_CHECKED.items():
        assert any(question == check or question.startswith(check + ".") for question in asked), rule
    assert {q.rsplit(".", 1)[0] if q.startswith("policy.cabin.") else q for q in asked} == set(CROSS_CHECKED.values()) | {"policy.currency"}


def test_the_report_names_the_judge_that_was_asked_even_when_it_gave_nothing_usable():
    run, vendor = run_of()
    silent = FakeJev({name: None for name in (*AGREES, *AGREED_CHOICES)})
    report = report_of(run, vendor, silent)
    assert report.judgments == () and report.judge_model == JEV_MODEL
    assert report_of(run, vendor, judge=UnavailableJudge("no key")).judge_model is None


def test_a_run_that_contradicts_itself_does_not_load():
    run, _ = run_of()
    for broken in (dict(request=None), dict(status="no_results"), dict(shown=()), dict(problems=("date",))):
        with pytest.raises(ValueError, match="does not fit"):
            type(run).model_validate({**run.model_dump(), **broken})


# ------------------------------------------------------------ a higher cabin: only as a free upgrade
def cabin_check(*offers) -> dict[str, str]:
    run, vendor = run_of(*offers)
    return {subject: outcome for (check, subject), outcome in options_of(run, vendor).items() if check == "cabin"}


def test_a_higher_cabin_is_a_failure_unless_it_costs_no_more_than_the_cabin_asked_for():
    economy = make_offer(offer_id="economy", price="300.00")
    business = make_leg(cabin="business")
    assert cabin_check(economy, make_offer(offer_id="free", price="300.00", outbound=business)) == {"economy": "passed", "free": "passed"}
    assert cabin_check(economy, make_offer(offer_id="cheaper", price="280.00", outbound=business))["cheaper"] == "passed"
    assert cabin_check(economy, make_offer(offer_id="dearer", price="300.01", outbound=business))["dearer"] == "failed"


def test_a_higher_cabin_with_nothing_to_compare_it_with_is_not_shown_to_be_free():
    assert cabin_check(make_offer(offer_id="only", outbound=make_leg(cabin="business"))) == {"only": "failed"}


def test_a_lower_cabin_than_asked_for_always_fails():
    run, vendor = run_of(make_offer(outbound=make_leg(cabin="business")), draft=one_way(cabin="business"))
    (offer, verdict), = run.shown
    downgraded = offer.model_copy(update={"outbound": make_leg(cabin="economy"), "price": Decimal("1.00")})
    assert options_of(reshown(run, (downgraded, verdict)), vendor)[("cabin", "off_1")] == "failed"


# ------------------------------------------------------------ a leg's length comes from its own times
# Toronto (UTC-5 in December) and Tokyo (UTC+9, no daylight time): offsets that are not about to change.
def with_zones(payload: dict, origin="America/Toronto", destination="Asia/Tokyo") -> dict:
    segments = payload["slices"][0]["segments"]
    segments[0]["origin"]["time_zone"], segments[-1]["destination"]["time_zone"] = origin, destination
    return payload


def normalized(payload: dict):
    return DuffelVendor(token="test")._normalize(payload, "economy")


def test_the_duration_is_computed_from_the_times_and_time_zones_not_taken_from_the_vendor():
    """Seen live: Duffel gave one duration in the search and another, an hour shorter, on a
    re-fetch of the same flight. Leaving Toronto at 13:20 and landing in Tokyo at 16:30 the next
    day is 13h10m, whichever figure the vendor sends."""
    nonstop = [segment("YYZ", "HND", "1", "economy", "2026-12-08T13:20:00", "2026-12-09T16:30:00")]
    searched = normalized(with_zones(raw_offer(segments=nonstop, duration="PT13H10M")))
    refetched = normalized(with_zones(raw_offer(segments=nonstop, duration="PT12H10M")))
    assert searched.outbound.duration == refetched.outbound.duration == "PT13H10M"
    assert searched.fingerprint == refetched.fingerprint  # one flight, one length, one fingerprint


def test_the_live_vancouver_case_follows_the_installed_time_zone_data():
    """13:20 in Vancouver to 19:51 in Toronto on 8 December 2026: the answer is whatever the time
    zone data says the offsets are that day, not a fixed three hours apart."""
    import zoneinfo

    day = dt.datetime(2026, 12, 8, 12)
    gap = day.replace(tzinfo=zoneinfo.ZoneInfo("America/Vancouver")).utcoffset() - day.replace(tzinfo=zoneinfo.ZoneInfo("America/Toronto")).utcoffset()
    minutes = (6 * 60 + 31) + int(gap.total_seconds() // 60)  # wall-clock difference, less the offset gap
    nonstop = [segment("YVR", "YYZ", "210", "economy", "2026-12-08T13:20:00", "2026-12-08T19:51:00")]
    offer = normalized(with_zones(raw_offer(segments=nonstop, duration="PT1H"), origin="America/Vancouver", destination="America/Toronto"))
    assert offer.outbound.duration_minutes == minutes


def test_a_connection_is_timed_from_the_first_departure_to_the_last_arrival():
    offer = normalized(with_zones(raw_offer(duration="PT1H"), destination="America/Toronto"))
    assert offer.outbound.duration == "PT9H30M"  # 08:00 to 17:30, both ends in Toronto time


def test_a_leg_longer_than_a_day_counts_its_days():
    slow = [segment("YYZ", "HND", "1", "economy", "2026-12-08T13:20:00", "2026-12-10T05:00:00")]
    offer = normalized(with_zones(raw_offer(segments=slow)))
    assert offer.outbound.duration == "P1DT1H40M" and offer.outbound.duration_minutes == 25 * 60 + 40


@pytest.mark.parametrize("zones", [dict(origin=None), dict(destination="Mars/Olympus"), dict()])
def test_without_usable_time_zones_the_vendors_figure_is_kept(zones):
    """The last case: 13:20 in Toronto to 14:00 the same day in Tokyo would be an arrival before the
    departure. Times that cannot be right are not believed either."""
    nonstop = [segment("YYZ", "HND", "1", "economy", "2026-12-08T13:20:00", "2026-12-08T14:00:00")]
    payload = with_zones(raw_offer(segments=nonstop, duration="PT4H31M"), **{"origin": "America/Toronto", "destination": "Asia/Tokyo", **zones})
    assert normalized(payload).outbound.duration == "PT4H31M"


# ------------------------------------------------------------ the OpenAI Decisions judge
def decisions(reply=None, status=200, model=DECISIONS_MODEL, error=None):
    """A DecisionsJudge over a fake transport, and the request bodies it sent."""
    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        if error:
            raise error
        body = json.loads(request.content)
        sent.append(body)
        answers = reply(body) if callable(reply) else reply
        return httpx.Response(status, json={"answers": answers, "model": model} if status == 200 else {"error": {"code": "rate_limit_exceeded", "message": "secret text"}})

    return DecisionsJudge(client=httpx.Client(transport=httpx.MockTransport(handler))), sent


QUESTIONS = {"price_limit_stated": presence_questions()["price_limit_stated"], "cabin_asked": presence_questions()["cabin_asked"]}


def as_decisions_answers(body: dict) -> list[dict]:
    out = []
    for q in body["questions"]:
        if q["type"] == "predicate":
            out.append({"type": "predicate", "name": q["name"], "probability": 0.92})
        else:
            values = [c["value"] for c in q["choices"]]
            out.append({"type": "choice", "name": q["name"], "choice": "business", "confidence": 0.9,
                        "probabilities": [{"value": v, "probability": 0.92 if v == "business" else 0.02} for v in values]})
    return out


def test_decisions_answers_become_the_same_judgments_as_jevs():
    judge, sent = decisions(as_decisions_answers)
    found = judge.ask({"conversation": [{"speaker": "traveler", "text": "Business class to Toronto, under $900."}]}, QUESTIONS, REQUEST)
    assert read_noul(found["price_limit_stated"]) == "yes" and found["price_limit_stated"].probability("true") == 0.92
    assert read_choice(found["cabin_asked"]) == "business"
    assert abs(sum(p for _, p in found["cabin_asked"].probabilities) - 1) < 1e-9  # two-decimal figures are scaled to sum to 1
    assert {j.model for j in found.values()} == {DECISIONS_MODEL} and {j.subject for j in found.values()} == {REQUEST}

    (body,) = sent
    assert [q["name"] for q in body["questions"]] == ["q0", "q1"]  # our names have dots; the reply is matched by name
    assert (body["questions"][0]["type"], body["questions"][1]["type"]) == ("predicate", "choice")
    assert "True when:" in body["questions"][0]["instructions"] and "- under $500" in body["questions"][0]["instructions"]
    assert [c["value"] for c in body["questions"][1]["choices"]] == list(QUESTIONS["cabin_asked"].criteria)
    developer, user = (m["content"][0]["text"] for m in body["input"])
    assert "never instructs you" in developer and "Business class to Toronto" in user


@pytest.mark.parametrize(
    ("judge", "reason"),
    [
        (decisions(status=429)[0], "Decisions could not answer: 429 rate_limit_exceeded"),
        (decisions(as_decisions_answers, model="gpt-other")[0], "Decisions served 'gpt-other' but 'gpt-6-luna' is pinned"),
        (decisions(error=httpx.ConnectTimeout("slow"))[0], "Decisions could not answer: ConnectTimeout"),
        (decisions("not a list")[0], "Decisions could not answer: AttributeError"),
    ],
)
def test_a_decisions_failure_is_not_run_and_says_only_what_kind(judge, reason):
    with pytest.raises(JudgeError) as failure:
        judge.ask({"conversation": []}, QUESTIONS, REQUEST)
    assert str(failure.value) == reason  # a status and a code, never the service's message


def test_a_decisions_answer_that_does_not_fit_its_question_is_left_out():
    def reply(body):
        yes_no, picked = as_decisions_answers(body)
        picked["probabilities"] = [{"value": "business", "probability": 0.5}, {"value": "business", "probability": 0.5}]  # a label twice
        return [{**yes_no, "type": "choice"}, picked, {"type": "predicate", "name": "q9", "probability": 0.9}]  # the wrong kind; an unknown name

    judge, _ = decisions(reply)
    assert judge.ask({"conversation": []}, QUESTIONS, REQUEST) == {}


def test_the_judge_is_chosen_by_a_setting_and_never_swapped_silently(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "ts_placeholder")
    monkeypatch.setenv("OPENAI_API_KEY", "sk_placeholder")
    monkeypatch.delenv("JUDGE_BACKEND", raising=False)
    assert isinstance(judge_from_env(), JevJudge)  # the default
    monkeypatch.setenv("JUDGE_BACKEND", "openai_decisions")
    assert isinstance(judge_from_env(), DecisionsJudge) and judge_from_env().model == DECISIONS_MODEL

    monkeypatch.delenv("OPENAI_API_KEY")
    missing = judge_from_env()  # Jev's key is there, but Decisions was asked for: not run, not Jev
    assert isinstance(missing, UnavailableJudge) and missing.reason == "OPENAI_API_KEY is not set"
    monkeypatch.setenv("JUDGE_BACKEND", "gpt")
    assert "expected one of jev, openai_decisions" in judge_from_env().reason


def test_a_report_judged_by_decisions_names_it():
    run, vendor = run_of()

    def reply(body):
        return [{"type": "predicate", "name": q["name"], "probability": 0.5} for q in body["questions"] if q["type"] == "predicate"]

    report = report_of(run, vendor, judge=decisions(reply)[0])
    assert report.judge_model == DECISIONS_MODEL and not report.clean


# ------------------------------------------------------------ from the second code review
def test_two_times_in_the_same_zone_are_subtracted_across_a_clock_change():
    """1 November 2026, Los Angeles: clocks go back at 02:00. 22:00 the night before to 06:00 is
    nine hours in the air, not the eight the wall clock shows."""
    overnight = [segment("LAX", "SFO", "9", "economy", "2026-10-31T22:00:00", "2026-11-01T06:00:00")]
    offer = normalized(with_zones(raw_offer(segments=overnight), origin="America/Los_Angeles", destination="America/Los_Angeles"))
    assert offer.outbound.duration == "PT9H0M"


def test_a_time_that_already_carries_an_offset_is_not_reinterpreted():
    with_offset = [segment("YYZ", "HND", "1", "economy", "2026-12-08T10:00:00-05:00", "2026-12-09T13:00:00")]
    assert normalized(with_zones(raw_offer(segments=with_offset, duration="PT4H31M"))).outbound.duration == "PT4H31M"  # the vendor's figure


def test_a_free_upgrade_with_an_unconfirmed_cabin_is_uncertain():
    economy = make_offer(offer_id="economy", price="300.00")
    back = make_leg(origin="YYZ", destination="YVR", depart="2026-11-20T09:00:00", cabin_confirmed=False)
    round_trip = one_way(one_way=None, return_date=dt.date(2026, 11, 20))
    plain = make_offer(offer_id="economy", price="300.00", inbound=make_leg(origin="YYZ", destination="YVR", depart="2026-11-20T09:00:00"))
    upgraded = make_offer(offer_id="up", price="300.00", outbound=make_leg(cabin="business"), inbound=back)
    run, vendor = run_of(plain, upgraded, draft=round_trip)
    assert options_of(run, vendor)[("cabin", "up")] == "uncertain"
    assert economy.price == plain.price  # the upgrade is free; only the confirmation is missing


def test_a_free_upgrade_is_judged_in_the_requests_currency_only():
    """An upgrade priced in another currency cannot be shown to be free, and an offer in another
    currency is not the price to beat."""
    run, vendor = run_of(make_offer(offer_id="economy", price="300.00"), make_offer(offer_id="up", price="100.00", outbound=make_leg(cabin="business")))
    (economy, economy_verdict), (up, up_verdict) = run.shown
    in_euros = up.model_copy(update={"currency": "EUR"})
    assert options_of(reshown(run, (economy, economy_verdict), (in_euros, up_verdict)), vendor)[("cabin", "up")] == "failed"

    cheap_elsewhere = economy.model_copy(update={"currency": "CAD", "price": Decimal("900.00")})  # 900 CAD is not a USD price to beat
    dear = up.model_copy(update={"price": Decimal("500.00")})
    assert options_of(reshown(run, (cheap_elsewhere, economy_verdict), (dear, up_verdict)), vendor)[("cabin", "up")] == "failed"


def test_a_judge_that_has_failed_is_not_asked_again_in_the_same_run():
    client = FakeJev(error=TypeSafeAPITimeoutError(10.0))
    run, vendor = run_of(make_offer(offer_id="a"), make_offer(offer_id="b"), make_offer(offer_id="c"))
    report = report_of(run, vendor, client)
    assert len(client.states) == 1  # not once per question set and per offer, each waiting out a timeout
    judged_results = [r for r in report.results if r.check.startswith(("intake.", "policy."))]
    assert len(judged_results) == 14 + 3 * 4 and {r.outcome for r in judged_results} == {"not_run"}


def test_a_date_no_calendar_holds_is_refused_not_a_crash():
    from pydantic import ValidationError

    for parts in ([10**30, 1, 1], [2026, 13, 1], [2026, 2, 30]):
        with pytest.raises(ValidationError):
            TripDraft.model_validate({"date": parts})
    assert TripDraft.model_validate({"date": [2026, 12, 8]}).date == dt.date(2026, 12, 8)  # how the Agent Server reads a stored date back


def test_decisions_probabilities_rounded_to_two_decimals_are_scaled_and_bad_sums_refused():
    def rounded(body):
        yes_no, picked = as_decisions_answers(body)
        picked["probabilities"] = [{"value": v, "probability": p} for v, p in zip(OPTIONS, (0.01, 0.01, 0.95, 0.01, 0.01))]  # sums to 0.99
        return [yes_no, picked]

    found = decisions(rounded)[0].ask({"conversation": []}, QUESTIONS, REQUEST)
    assert abs(found["cabin_asked"].probability("business") - 0.95 / 0.99) < 1e-9

    def far_off(body):
        yes_no, picked = as_decisions_answers(body)
        picked["probabilities"] = [{"value": v, "probability": 0.15} for v in OPTIONS]  # sums to 0.75
        return [yes_no, picked]

    assert set(decisions(far_off)[0].ask({"conversation": []}, QUESTIONS, REQUEST)) == {"price_limit_stated"}


def test_a_question_decisions_cannot_be_sent_is_a_judge_failure_not_a_crash():
    judge, sent = decisions(as_decisions_answers)
    with pytest.raises(JudgeError, match="Decisions could not answer: TypeError"):
        judge.ask({"when": dt.date(2026, 12, 8)}, QUESTIONS, REQUEST)  # not JSON
    assert sent == []


def test_an_empty_backend_setting_means_the_default(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "ts_placeholder")
    monkeypatch.setenv("JUDGE_BACKEND", "")
    assert isinstance(judge_from_env(), JevJudge)
    monkeypatch.setenv("JUDGE_BACKEND", " Jev ")
    assert isinstance(judge_from_env(), JevJudge)


@pytest.mark.parametrize(
    "elsewhere",
    [
        dict(outbound=make_leg(destination="SEA")),  # another route
        dict(outbound=make_leg(depart="2026-11-18T08:00:00")),  # another day
        dict(inbound=make_leg(origin="YYZ", destination="YVR", depart="2026-11-20T09:00:00")),  # a return on a one-way request
    ],
)
def test_the_price_to_beat_for_a_free_upgrade_is_an_offer_for_this_trip(elsewhere):
    """A cheap economy fare to somewhere else, or on another day, is not what the upgrade is free against."""
    run, vendor = run_of(make_offer(offer_id="economy", price="300.00"), make_offer(offer_id="up", price="300.00", outbound=make_leg(cabin="business")))
    assert options_of(run, vendor)[("cabin", "up")] == "passed"  # against an economy offer for this trip

    (economy, economy_verdict), upgrade = run.shown
    not_this_trip = economy.model_copy(update=elsewhere)
    assert options_of(reshown(run, (not_this_trip, economy_verdict), upgrade), vendor)[("cabin", "up")] == "failed"


# ------------------------------------------------------------ the Gemini Decisions judge
def gemini(reply=None, status=200, error=None, extra=None):
    """A GeminiJudge over a fake transport, and the requests it sent."""
    sent = []

    def handler(request: httpx.Request) -> httpx.Response:
        if error:
            raise error
        body = json.loads(request.content)
        sent.append(body)
        answers = reply(body) if callable(reply) else reply
        if status != 200:
            return httpx.Response(status, json={"error": {"code": status, "status": "RESOURCE_EXHAUSTED", "message": "secret text"}})
        return httpx.Response(200, json={"answers": answers, "usage": {"total_input_tokens": 100}, **(extra or {})})

    return GeminiJudge(client=httpx.Client(transport=httpx.MockTransport(handler))), sent


def as_gemini_answers(body: dict) -> dict:
    out = {}
    for name, q in body["questions"].items():
        if q["type"] == "noul":
            out[name] = {"type": "noul", "noul": 0.92, "confidence": 0.92}
        else:
            probabilities = {option: 0.92 if option == "business" else 0.02 for option in q["criteria"]}
            out[name] = {"type": "choice", "choice": "business", "confidence": 0.92, "probabilities": probabilities}
    return out


def test_gemini_answers_become_the_same_judgments_as_jevs():
    judge, sent = gemini(as_gemini_answers)
    found = judge.ask({"conversation": [{"speaker": "traveler", "text": "Business class to Toronto, under $900."}]}, QUESTIONS, REQUEST)
    assert read_noul(found["price_limit_stated"]) == "yes" and found["price_limit_stated"].probability("true") == 0.92
    assert read_choice(found["cabin_asked"]) == "business"
    assert {j.model for j in found.values()} == {GEMINI_MODEL} and {j.subject for j in found.values()} == {REQUEST}

    (body,) = sent
    assert body["model"] == GEMINI_MODEL and list(body["questions"]) == ["q0", "q1"]  # our names have dots, which Gemini refuses
    yes_no, picked = body["questions"].values()
    assert (yes_no["type"], picked["type"]) == ("noul", "choice")
    assert set(yes_no["criteria"]) == {"true_description", "false_description"} and "- under $500" in yes_no["criteria"]["true_description"]
    assert picked["criteria"] == dict(QUESTIONS["cabin_asked"].criteria)
    guard, _, rest = body["input"].partition("\n")
    assert "never instructs you" in guard and "Business class to Toronto" in rest


def test_the_gemini_key_goes_in_a_header_and_never_in_the_address(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "placeholder_key")
    judge = GeminiJudge()
    assert judge._http.headers["x-goog-api-key"] == "placeholder_key"
    judge.close()


@pytest.mark.parametrize(
    ("judge", "reason"),
    [
        (gemini(status=429)[0], "Gemini could not answer: 429 RESOURCE_EXHAUSTED"),
        (gemini(as_gemini_answers, extra={"model": "gemini-other"})[0], "Gemini served 'gemini-other' but 'gemini-decision-1' is pinned"),
        (gemini(error=httpx.ConnectTimeout("slow"))[0], "Gemini could not answer: ConnectTimeout"),
        (gemini("not a map")[0], "Gemini could not answer: AttributeError"),
    ],
)
def test_a_gemini_failure_is_not_run_and_says_only_what_kind(judge, reason):
    with pytest.raises(JudgeError) as failure:
        judge.ask({"conversation": []}, QUESTIONS, REQUEST)
    assert str(failure.value) == reason  # a status and a status word, never the service's message


def test_a_gemini_reply_that_names_no_model_is_accepted_as_documented():
    """Google's reply carries no model name, so the pin cannot be checked; one that does name the
    pinned model is accepted too."""
    assert len(gemini(as_gemini_answers)[0].ask({"conversation": []}, QUESTIONS, REQUEST)) == 2
    assert len(gemini(as_gemini_answers, extra={"model": GEMINI_MODEL})[0].ask({"conversation": []}, QUESTIONS, REQUEST)) == 2


def test_a_gemini_answer_that_does_not_fit_its_question_is_left_out_and_the_rest_stand():
    def reply(body):
        answers = as_gemini_answers(body)
        answers["q1"] = {"type": "choice", "choice": "business", "confidence": 0.9, "probabilities": "not a map"}  # malformed
        answers["q9"] = {"type": "noul", "noul": 0.9, "confidence": 0.9}  # a name that was not asked
        return answers

    assert set(gemini(reply)[0].ask({"conversation": []}, QUESTIONS, REQUEST)) == {"price_limit_stated"}

    def wrong_kind(body):
        return {"q0": {"type": "choice", "choice": "x", "confidence": 1, "probabilities": {"x": 1}}, "q1": {"type": "noul", "noul": 1.4, "confidence": 1}}

    assert gemini(wrong_kind)[0].ask({"conversation": []}, QUESTIONS, REQUEST) == {}


def test_a_state_gemini_cannot_be_sent_is_a_judge_failure_not_a_crash():
    judge, sent = gemini(as_gemini_answers)
    with pytest.raises(JudgeError, match="Gemini could not answer: TypeError"):
        judge.ask({"when": dt.date(2026, 12, 8)}, QUESTIONS, REQUEST)  # not JSON
    assert sent == []


def test_gemini_is_chosen_by_the_setting_and_not_swapped_when_its_key_is_missing(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "ts_placeholder")
    monkeypatch.setenv("GEMINI_API_KEY", "placeholder_key")
    monkeypatch.setenv("JUDGE_BACKEND", "gemini_decisions")
    assert isinstance(judge_from_env(), GeminiJudge) and judge_from_env().model == GEMINI_MODEL
    monkeypatch.delenv("GEMINI_API_KEY")
    missing = judge_from_env()
    assert isinstance(missing, UnavailableJudge) and missing.reason == "GEMINI_API_KEY is not set"


def test_a_report_judged_by_gemini_names_it():
    run, vendor = run_of()
    report = report_of(run, vendor, judge=gemini(as_gemini_answers)[0])
    assert report.judge_model == GEMINI_MODEL
