import datetime as dt
from decimal import Decimal

import pytest

from domain_models import (
    ApprovalRule,
    FlightRules,
    FlightSegment,
    SupplierRule,
    TravelPolicyGroup,
)
from policy import evaluate, policy_for
from seed import POLICY_GROUPS, WORKERS
from tests.conftest import make_leg, make_offer

ON = dt.date(2026, 11, 11)
DEFAULT = policy_for(WORKERS["W-1001"], ON, POLICY_GROUPS)
EXEC = policy_for(WORKERS["W-2001"], ON, POLICY_GROUPS)


def test_group_selection():
    assert DEFAULT.policy_id == "DEFAULT"
    assert EXEC.policy_id == "EXEC"


def test_in_policy_offer_gets_the_in_policy_action():
    v = evaluate(make_offer(price="300"), DEFAULT, booked_on=ON)
    assert (v.in_policy, v.reasons, v.action) == (True, (), "passive")


def test_verdict_records_what_is_needed_to_replay_it():
    offer = make_offer(price="900", outbound=make_leg(cabin="business"))
    v = evaluate(offer, DEFAULT, booked_on=ON)
    assert (v.policy_effective_from, v.evaluated_on, v.rules_fingerprint) == (DEFAULT.effective_from, ON, DEFAULT.rules_fingerprint)
    assert evaluate(offer, DEFAULT, booked_on=v.evaluated_on) == v  # same inputs, same verdict


def test_every_reason_is_reported_not_just_the_first():
    v = evaluate(make_offer(price="900", outbound=make_leg(cabin="business")), DEFAULT, booked_on=ON)
    assert v.reasons == ("YVR-YYZ: business above allowed economy", "900 over the 500 USD cap")
    assert v.action == "hard"


def test_other_currency_is_always_flagged_even_with_no_cap():
    no_cap = DEFAULT.model_copy(update={"air_domestic": FlightRules()})
    v = evaluate(make_offer(price="100", currency="CAD"), no_cap, booked_on=ON)
    assert v.reasons == ("fare in CAD, policy in USD",)


def test_unknown_country_never_passes_silently():
    v = evaluate(make_offer(outbound=make_leg(countries=(None, None))), DEFAULT, booked_on=ON)
    assert not v.in_policy
    assert "route country unknown" in v.reasons[0]


def test_international_rules_apply_across_a_border():
    cross = make_offer(price="600", outbound=make_leg("YVR", "SEA", countries=("CA", "US"), duration="PT51M"))
    # 600 is over the 500 domestic cap but under the 1200 international cap; the 7-day window fails.
    v = evaluate(cross, DEFAULT, booked_on=ON)
    assert v.reasons == ("booked 6 days out; policy requires 7",)


def test_cabin_by_leg_length():
    long_haul = make_leg("YVR", "LHR", cabin="premium_economy", duration="PT9H", countries=("CA", "GB"))
    short_hop = make_leg("YVR", "SEA", cabin="premium_economy", duration="PT51M", countries=("CA", "US"))
    early = dt.date(2026, 11, 1)
    assert evaluate(make_offer(outbound=long_haul), DEFAULT, booked_on=early).in_policy
    assert not evaluate(make_offer(outbound=short_hop), DEFAULT, booked_on=early).in_policy


def test_booking_window_can_flip_a_verdict_between_approval_and_commit():
    offer = make_offer()
    assert evaluate(offer, DEFAULT, booked_on=dt.date(2026, 11, 14)).in_policy
    assert not evaluate(offer, DEFAULT, booked_on=dt.date(2026, 11, 15)).in_policy


def test_block_action_is_not_bookable():
    blocking = DEFAULT.model_copy(update={"approvals": (ApprovalRule(booking_type="air", out_of_policy="block"),)})
    v = evaluate(make_offer(price="900"), blocking, booked_on=ON)
    assert (v.action, v.bookable) == ("block", False)


def test_executives_get_their_own_rules():
    business = make_offer(price="1600", outbound=make_leg(cabin="business", duration="PT5H2M"))
    assert evaluate(business, EXEC, booked_on=ON).in_policy
    assert not evaluate(business, DEFAULT, booked_on=ON).in_policy


def test_effective_dating_picks_the_version_in_force():
    newer = TravelPolicyGroup(tenant_id="examplecorp_sbx", policy_id="DEFAULT", name="Default", effective_from=dt.date(2026, 12, 1), currency="USD")
    groups = [*POLICY_GROUPS, newer]
    assert policy_for(WORKERS["W-1001"], dt.date(2026, 11, 30), groups).effective_from == dt.date(2026, 1, 1)
    assert policy_for(WORKERS["W-1001"], dt.date(2026, 12, 1), groups).effective_from == dt.date(2026, 12, 1)


@pytest.mark.parametrize("price,ok", [("500", True), ("500.01", False)])
def test_cap_boundary(price, ok):
    assert evaluate(make_offer(price=price), DEFAULT, booked_on=ON).in_policy is ok
    assert isinstance(Decimal(price), Decimal)


# ---- unknown facts and suppliers (peer review M3, M4)
def test_unconfirmed_cabin_never_passes_silently():
    v = evaluate(make_offer(outbound=make_leg(cabin_confirmed=False)), DEFAULT, booked_on=ON)
    assert v.reasons == ("YVR-YYZ: vendor did not confirm the cabin",)


def test_basic_economy_rule_needs_a_known_fare_brand():
    no_basic = DEFAULT.model_copy(update={"air_domestic": FlightRules(allow_basic_economy=False)})
    assert evaluate(make_offer(), no_basic, booked_on=ON).reasons == (
        "YVR-YYZ: fare brand unknown, cannot rule out basic economy",
    )
    assert evaluate(make_offer(outbound=make_leg(fare_brand="Flex")), no_basic, booked_on=ON).in_policy
    assert evaluate(make_offer(outbound=make_leg(fare_brand="Basic")), no_basic, booked_on=ON).reasons == (
        "YVR-YYZ: basic economy fare not allowed",
    )


def test_restricted_supplier_is_out_of_policy_including_the_operating_carrier():
    rule = SupplierRule(booking_type="air", supplier_code="ZZ", status="restricted")
    restricted = DEFAULT.model_copy(update={"suppliers": (rule,)})
    assert evaluate(make_offer(), restricted, booked_on=ON).in_policy  # AC100: not restricted
    codeshare = FlightSegment(
        origin="YVR",
        destination="YYZ",
        marketing_carrier="AC",
        operating_carrier="ZZ",
        flight_number="100",
        depart="2026-11-17T08:00:00",
        arrive="2026-11-17T15:30:00",
        cabin="economy",
    )
    v = evaluate(make_offer(outbound=make_leg(segments=(codeshare,))), restricted, booked_on=ON)
    assert v.reasons == ("YVR-YYZ: ZZ is a restricted supplier",)


def test_a_group_that_blocks_in_policy_flights_cannot_book_any():
    no_flights = DEFAULT.model_copy(update={"approvals": (ApprovalRule(booking_type="air", in_policy="block"),)})
    v = evaluate(make_offer(price="300"), no_flights, booked_on=ON)
    assert (v.in_policy, v.action, v.bookable) == (True, "block", False)


def test_a_scopes_own_out_of_policy_action_wins_in_that_scope_only():
    strict_abroad = DEFAULT.model_copy(
        update={"air_international": DEFAULT.air_international.model_copy(update={"out_of_policy_action": "block"})}
    )
    abroad = make_offer(price="5000", outbound=make_leg("YVR", "SEA", countries=("CA", "US"), duration="PT51M"))
    assert evaluate(abroad, strict_abroad, booked_on=ON).action == "block"
    assert evaluate(make_offer(price="5000"), strict_abroad, booked_on=ON).action == "hard"  # domestic: the group's rule
    assert strict_abroad.approval_action("international", in_policy=True) == "passive"
