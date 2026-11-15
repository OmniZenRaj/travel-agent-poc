"""travel_get_policy: the projection, that it says exactly what policy.evaluate enforces, and the
contract the model sees (the tool description and the JSON values, nothing else)."""

import datetime as dt
import inspect
import itertools
import json
import re
from decimal import Decimal

import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import travel_tools
from domain_models import (
    CABIN_RANK,
    ApprovalRule,
    CabinByDuration,
    CallerContext,
    DynamicBudget,
    FlightPolicyRules,
    FlightRules,
    PriceCapByDuration,
    SupplierRule,
    TravelPolicyGroup,
    TravelPolicySummary,
    _bands,
)
from policy import evaluate
from seed import POLICY_GROUPS
from tests.conftest import make_leg, make_offer
from travel_tools import travel_get_policy, travel_get_traveler_context, travel_policy

ON = dt.date(2026, 11, 11)
NOON = dt.datetime(2026, 11, 11, 20, 0, tzinfo=dt.UTC)  # midday on the 11th in Vancouver and Toronto
D = Decimal
DESCRIPTION = " ".join(travel_get_policy.description.split())  # the docstring's line breaks are not part of the wording


def _ctx(tenant_id: str, traveler_id: str) -> CallerContext:
    return CallerContext(tenant_id=tenant_id, traveler_id=traveler_id, trip_id="trip_test")


def group(**changes) -> TravelPolicyGroup:
    base = dict(tenant_id="examplecorp_sbx", policy_id="DEFAULT", name="Default", effective_from=dt.date(2026, 1, 1), currency="USD")
    return TravelPolicyGroup(**(base | changes))


def cabin_bands(rules: FlightPolicyRules):
    return [(b.from_hours, b.up_to_hours, b.highest_cabin) for b in rules.highest_cabin_by_leg_hours]


def price_bands(rules: FlightPolicyRules):
    return [(b.from_hours, b.up_to_hours, b.max_price.amount if b.max_price else None) for b in rules.max_price_by_longest_leg_hours]


# ----------------------------------------------------------- core function
def test_the_default_policy_is_stated_for_both_scopes():
    policy = travel_policy(_ctx("examplecorp_sbx", "W-1001"), now=NOON)

    assert (policy.policy_id, policy.policy_name, policy.currency) == ("DEFAULT", "Default", "USD")
    assert (policy.effective_from, policy.as_of) == (dt.date(2026, 1, 1), ON)
    assert cabin_bands(policy.domestic) == [(0, None, "economy")]
    assert price_bands(policy.domestic) == [(0, None, D("500"))]
    assert policy.domestic.required_days_ahead == 3
    assert cabin_bands(policy.international) == [(0, 6, "economy"), (6, None, "premium_economy")]
    assert price_bands(policy.international) == [(0, 6, D("1200")), (6, None, D("2500"))]
    assert policy.international.required_days_ahead == 7
    assert policy.international.max_price_by_longest_leg_hours[0].max_price.currency == "USD"


def test_an_executive_gets_the_executive_rules():
    policy = travel_policy(_ctx("examplecorp_sbx", "W-2001"), now=NOON)
    assert policy.policy_id == "EXEC"
    assert cabin_bands(policy.domestic) == [(0, 4, "premium_economy"), (4, None, "business")]
    assert policy.domestic.required_days_ahead is None  # EXEC sets none (inheritance is not resolved)


def test_the_policy_does_not_cross_tenants():
    # Same job title in both tenants; Globex's engineers may fly business, Example Corp's may not.
    assert cabin_bands(travel_policy(_ctx("globex_sbx", "G-7001"), now=NOON).domestic) == [(0, None, "business")]
    assert cabin_bands(travel_policy(_ctx("examplecorp_sbx", "W-1001"), now=NOON).domestic) == [(0, None, "economy")]
    with pytest.raises(LookupError):
        travel_policy(_ctx("globex_sbx", "W-1001"), now=NOON)


def test_the_version_in_force_on_the_travelers_date_is_the_one_stated(monkeypatch):
    tomorrow = group(effective_from=dt.date(2026, 11, 12), air_domestic=FlightRules(max_price=D("999")))
    monkeypatch.setattr(travel_tools, "POLICY_GROUPS", [*POLICY_GROUPS, tomorrow])
    ctx = _ctx("examplecorp_sbx", "W-1001")  # Vancouver

    # 06:30 UTC on the 12th is still the evening of the 11th in Vancouver (whether it keeps UTC-7 or
    # UTC-8 in November): the old version, read for the 11th. The server's date is already the 12th.
    before = travel_policy(ctx, now=dt.datetime(2026, 11, 12, 6, 30, tzinfo=dt.UTC))
    assert (before.as_of, before.effective_from, price_bands(before.domestic)) == (ON, dt.date(2026, 1, 1), [(0, None, D("500"))])

    after = travel_policy(ctx, now=dt.datetime(2026, 11, 12, 9, 0, tzinfo=dt.UTC))  # past midnight on the 12th there
    assert (after.as_of, after.effective_from, price_bands(after.domestic)) == (dt.date(2026, 11, 12), dt.date(2026, 11, 12), [(0, None, D("999"))])


# ------------------------------------------------------------------- bands
def test_no_steps_is_one_band_with_no_upper_end():
    assert _bands("economy", []) == [(0, None, "economy")]


def test_steps_come_back_in_order_and_cover_every_length_once():
    bands = _bands("economy", [(D("8"), "business"), (D("3"), "premium_economy")])
    assert bands == [(0, 3, "economy"), (3, 8, "premium_economy"), (8, None, "business")]
    assert all(end == next_start for (_, end, _), (next_start, _, _) in itertools.pairwise(bands))


def test_a_step_at_zero_hours_replaces_the_base():
    assert _bands("economy", [(D("0"), "business")]) == [(0, None, "business")]


def test_no_base_limit_with_a_long_haul_limit_is_not_reported_as_no_limit():
    rules = FlightRules(max_price=None, max_price_by_duration=(PriceCapByDuration(min_hours=D("6"), max_price=D("2500")),))
    stated = FlightPolicyRules.from_group(group(air_domestic=rules), "domestic")
    assert price_bands(stated) == [(0, 6, None), (6, None, D("2500"))]


# ---------------------------------------------------------------- approval
ACTIONS = ["none", "passive", "soft", "hard", "pre_booking", "block"]


@pytest.mark.parametrize("action", ACTIONS)
def test_outside_the_rules_is_blocked_only_when_the_action_is_block(action):
    expected = "blocked" if action == "block" else "needs_approval"
    by_group = group(approvals=(ApprovalRule(booking_type="air", out_of_policy=action),))
    assert FlightPolicyRules.from_group(by_group, "domestic").when_outside_rules == expected
    # The scope's own action wins over the group's, in that scope only.
    by_scope = group(
        approvals=(ApprovalRule(booking_type="air", out_of_policy="hard"),),
        air_international=FlightRules(out_of_policy_action=action),
    )
    assert FlightPolicyRules.from_group(by_scope, "international").when_outside_rules == expected
    assert FlightPolicyRules.from_group(by_scope, "domestic").when_outside_rules == "needs_approval"


@pytest.mark.parametrize("action", ACTIONS)
def test_within_the_rules_is_blocked_only_when_the_action_is_block(action):
    """A group whose in-policy action is block may not book flights at all."""
    stated = FlightPolicyRules.from_group(group(approvals=(ApprovalRule(booking_type="air", in_policy=action),)), "domestic")
    assert stated.when_within_rules == ("blocked" if action == "block" else "needs_approval")


def test_an_approval_rule_for_hotels_does_not_block_flights():
    stated = FlightPolicyRules.from_group(group(approvals=(ApprovalRule(booking_type="hotel", out_of_policy="block"),)), "domestic")
    assert stated.when_outside_rules == "needs_approval"


# ------------------------------------------------------------- other rules
def test_only_restricted_airlines_are_listed():
    suppliers = (
        SupplierRule(booking_type="air", supplier_code="WS", status="restricted"),
        SupplierRule(booking_type="air", supplier_code="AA", status="restricted"),
        SupplierRule(booking_type="air", supplier_code="AC", status="preferred"),
        SupplierRule(booking_type="hotel", supplier_code="HH", status="restricted"),
    )
    assert TravelPolicySummary.from_group(group(suppliers=suppliers), ON).restricted_airlines == ("AA", "WS")


@pytest.mark.parametrize("setting, required", [("any", False), ("full_only", True), ("partial_only", True)])
def test_refundable_and_changeable_are_required_unless_any(setting, required):
    assert FlightPolicyRules.from_group(group(air_domestic=FlightRules(refundable=setting)), "domestic").must_be_refundable is required
    assert FlightPolicyRules.from_group(group(air_domestic=FlightRules(changeable=setting)), "domestic").must_be_changeable is required


def test_basic_economy_follows_the_policy():
    assert FlightPolicyRules.from_group(group(), "domestic").basic_economy_allowed is True
    off = group(air_domestic=FlightRules(allow_basic_economy=False))
    assert FlightPolicyRules.from_group(off, "domestic").basic_economy_allowed is False


# ------------------------------------------------------------------- drift
# A rule that differs from the default, for each field of FlightRules. A field added to FlightRules
# has to be given a value here (and so reach the summary) or a reason in NOT_SHOWN.
RULE_VARIANTS = {
    "allow_basic_economy": False,
    "highest_cabin": "business",
    "highest_cabin_by_duration": (CabinByDuration(min_hours=D("5"), cabin="first"),),
    "max_price": D("750"),
    "max_price_by_duration": (PriceCapByDuration(min_hours=D("5"), max_price=D("900")),),
    "booking_window_days": 10,
    "refundable": "full_only",
    "changeable": "partial_only",
    "out_of_policy_action": "block",
}
RULES_NOT_SHOWN = {"dynamic_budget": DynamicBudget(benchmark="lowest_fare", percent_over=D("20"))}  # policy.evaluate does not enforce it

GROUP_VARIANTS = {
    "policy_id": "OTHER",
    "name": "Other",
    "effective_from": dt.date(2026, 6, 1),
    "currency": "CAD",
    "approvals": (ApprovalRule(booking_type="air", in_policy="block"),),
    "air_domestic": FlightRules(max_price=D("1")),
    "air_international": FlightRules(max_price=D("1")),
    "suppliers": (SupplierRule(booking_type="air", supplier_code="WS", status="restricted"),),
}
GROUP_NOT_SHOWN = {
    "tenant_id": "identity: comes from the session",
    "parent_id": "internal; inheritance is not resolved",
    "members": "other people's identity",
    "approver_type": "who approves is not the traveler's question",
    "designated_approver_ids": "other people's identity",
    "hotel": "nothing rules on hotels yet",
    "car": "nothing rules on cars yet",
    "allow_booker_override": "not enforced",
}


def test_every_flight_rule_is_accounted_for():
    assert set(RULE_VARIANTS) | set(RULES_NOT_SHOWN) == set(FlightRules.model_fields)
    assert set(GROUP_VARIANTS) | set(GROUP_NOT_SHOWN) == set(TravelPolicyGroup.model_fields)


@pytest.mark.parametrize("field", RULE_VARIANTS)
def test_changing_a_flight_rule_changes_what_is_stated(field):
    default = FlightPolicyRules.from_group(group(), "domestic")
    changed = FlightPolicyRules.from_group(group(air_domestic=FlightRules(**{field: RULE_VARIANTS[field]})), "domestic")
    assert changed != default


def test_a_rule_that_is_not_enforced_is_not_stated():
    changed = FlightPolicyRules.from_group(group(air_domestic=FlightRules(**RULES_NOT_SHOWN)), "domestic")
    assert changed == FlightPolicyRules.from_group(group(), "domestic")


@pytest.mark.parametrize("field", GROUP_VARIANTS)
def test_changing_the_group_changes_what_is_stated(field):
    assert TravelPolicySummary.from_group(group(**{field: GROUP_VARIANTS[field]}), ON) != TravelPolicySummary.from_group(group(), ON)


# ----------------------------------------- every reason evaluate gives is explained
# A policy with every rule switched on, and an offer that breaks none of them.
STRICT = group(
    approvals=(ApprovalRule(booking_type="air", in_policy="passive", out_of_policy="hard"),),
    air_domestic=FlightRules(
        allow_basic_economy=False,
        highest_cabin="economy",
        highest_cabin_by_duration=(CabinByDuration(min_hours=D("4"), cabin="premium_economy"),),
        max_price=None,
        max_price_by_duration=(PriceCapByDuration(min_hours=D("3"), max_price=D("800")),),
        booking_window_days=5,
        refundable="full_only",
        changeable="partial_only",
    ),
    air_international=FlightRules(
        allow_basic_economy=False,
        highest_cabin="premium_economy",
        highest_cabin_by_duration=(CabinByDuration(min_hours=D("6"), cabin="business"),),
        max_price=D("1500"),
        booking_window_days=7,
        refundable="full_only",
        out_of_policy_action="block",
    ),
    suppliers=(SupplierRule(booking_type="air", supplier_code="WS", status="restricted"),),
)


def leg(days_ahead=30, **kw):
    kw.setdefault("fare_brand", "Flex")
    flight = kw.pop("flight", None)
    made = make_leg(depart=f"{(ON + dt.timedelta(days=days_ahead)).isoformat()}T08:00:00", **kw)
    return made.model_copy(update={"flight": flight}) if flight else made


def clean_offer(outbound=None, **kw):
    kw.setdefault("refundable", True)
    kw.setdefault("changeable", True)
    return make_offer(outbound=outbound or leg(), **kw)


# One offer for each kind of reason policy.evaluate can give, with the words in the tool
# description that tell the model about it.
REASONS = {
    "cabin above the band": (clean_offer(leg(cabin="business")), "highest_cabin_by_leg_hours"),
    "cabin not confirmed": (clean_offer(leg(cabin_confirmed=False)), "the cabin is not confirmed"),
    "fare name unknown": (clean_offer(leg(fare_brand=None)), "the fare name is unknown while basic economy is not allowed"),
    "basic economy": (clean_offer(leg(fare_brand="Basic Economy")), "basic_economy_allowed"),
    "restricted airline": (clean_offer(leg(flight="WS200")), "restricted_airlines"),
    "over the limit": (clean_offer(price="800.01"), "max_price_by_longest_leg_hours"),
    "another currency": (clean_offer(currency="CAD"), "the price is not in the policy's currency"),
    "booked too late": (clean_offer(leg(days_ahead=4)), "required_days_ahead"),
    "not refundable": (clean_offer(refundable=False), "must_be_refundable"),
    "refund terms unknown": (clean_offer(refundable=None), "the refund or change terms are unknown while they are required"),
    "not changeable": (clean_offer(changeable=False), "must_be_changeable"),
    "change terms unknown": (clean_offer(changeable=None), "the refund or change terms are unknown while they are required"),
    "countries unknown": (clean_offer(leg(countries=(None, None))), "the countries of the route are unknown"),
}


def test_a_new_reason_in_evaluate_is_not_added_without_telling_the_model():
    """The table above is kept by hand, so count the places evaluate can give a reason. A new one
    fails here until it has a row in REASONS, a line in read_from_summary and words in the tool
    description; then raise the count."""
    assert inspect.getsource(evaluate).count("reasons.append(") == 11


def test_the_clean_offer_breaks_no_rule():
    assert evaluate(clean_offer(), STRICT, booked_on=ON).reasons == ()


@pytest.mark.parametrize("kind", REASONS)
def test_every_reason_evaluate_gives_is_explained_to_the_model(kind):
    offer, words = REASONS[kind]
    assert len(evaluate(offer, STRICT, booked_on=ON).reasons) == 1, kind
    assert words in DESCRIPTION


# ------------------------------------------------- agreement with policy.evaluate
def _band(bands, hours):
    return next(b for b in bands if b.from_hours <= hours and (b.up_to_hours is None or hours < b.up_to_hours))


def read_from_summary(policy: TravelPolicySummary, offer, booked_on: dt.date) -> tuple[int, bool]:
    """How many rules an offer breaks and whether it can be booked, worked out from the summary and
    the reading rules in the tool description alone: the way a model is told to read it.

    Not independent of evaluate: it follows it rule for rule and uses the same offer properties
    (duration_hours, carriers, is_international). It proves the summary carries every rule with
    the right value; a misreading the two share would pass."""
    broken = 0
    international = offer.is_international
    rules = policy.international if international else policy.domestic
    if international is None:
        broken += 1  # countries unknown: judged by the domestic rules, and outside policy
    for flown in offer.legs:
        allowed = _band(rules.highest_cabin_by_leg_hours, flown.duration_hours).highest_cabin
        broken += CABIN_RANK[flown.cabin] > CABIN_RANK[allowed]
        broken += not flown.cabin_confirmed
        if not rules.basic_economy_allowed:
            broken += flown.fare_brand is None or "basic" in flown.fare_brand.lower()
        broken += len(set(flown.carriers) & set(policy.restricted_airlines))
    limit = _band(rules.max_price_by_longest_leg_hours, max(flown.duration_hours for flown in offer.legs)).max_price
    if offer.currency != policy.currency:
        broken += 1
    elif limit is not None:
        broken += offer.price > limit.amount
    if rules.required_days_ahead is not None:
        broken += (dt.date.fromisoformat(offer.outbound.depart[:10]) - booked_on).days < rules.required_days_ahead
    broken += rules.must_be_refundable and offer.refundable is not True
    broken += rules.must_be_changeable and offer.changeable is not True
    outcome = rules.when_outside_rules if broken else rules.when_within_rules
    return broken, outcome != "blocked"


NO_FLIGHTS = group(approvals=(ApprovalRule(booking_type="air", in_policy="block", out_of_policy="block"),))
POLICIES = {f"{g.tenant_id}:{g.policy_id}": g for g in POLICY_GROUPS} | {"strict": STRICT, "no_flights": NO_FLIGHTS}
LENGTHS = ["PT2H59M", "PT3H", "PT3H59M", "PT4H", "PT5H59M", "PT6H", "PT6H1M"]  # just under, at and over every threshold used


def grid():
    for cabin, price, days, length, countries in itertools.product(
        ["economy", "premium_economy", "business", "first"],
        ["100", "500", "500.01", "800", "800.01", "2500.01", "9000.01"],
        [2, 3, 4, 5, 7, 30],
        LENGTHS,
        [("CA", "CA"), ("CA", "GB")],
    ):
        yield clean_offer(leg(days_ahead=days, cabin=cabin, duration=length, countries=countries), price=price)
    # Round trips whose two directions fall in different bands, both ways round.
    for out, back in itertools.permutations(LENGTHS, 2):
        for cabin in ["economy", "premium_economy", "business"]:
            yield clean_offer(
                leg(duration=out, cabin=cabin, countries=("CA", "GB")),
                inbound=leg(origin="YYZ", destination="YVR", duration=back, cabin="economy", countries=("GB", "CA"), days_ahead=33),
                price="1300",
            )
    yield from (offer for offer, _ in REASONS.values())  # each missing or unwelcome fact
    yield clean_offer()


@pytest.mark.parametrize("name", POLICIES)
def test_reading_the_summary_gives_the_ruling_evaluate_gives(name):
    """If the summary dropped a rule, mislabelled one, or the description's reading rules were
    wrong, some offer here would be read one way and ruled the other."""
    policy = TravelPolicySummary.from_group(POLICIES[name], ON)
    checked = 0
    for offer in grid():
        verdict = evaluate(offer, POLICIES[name], booked_on=ON)
        assert read_from_summary(policy, offer, ON) == (len(verdict.reasons), verdict.bookable), offer.describe()
        checked += 1
    assert checked > 2000


# ------------------------------------------------------------ tool contract
class _ScriptedModel(GenericFakeChatModel):
    """A chat model that replays the messages it was given: no network, no model call."""

    def bind_tools(self, tools, **kwargs):
        return self


def _call_through_an_agent(tool, args: dict) -> ToolMessage:
    call = AIMessage("", tool_calls=[{"name": tool.name, "id": "call_1", "args": args}])
    agent = create_agent(_ScriptedModel(messages=iter([call, AIMessage("done")])), [tool], context_schema=CallerContext)
    out = agent.invoke({"messages": [HumanMessage("what may I book?")]}, context=_ctx("examplecorp_sbx", "W-1001"))
    return next(m for m in out["messages"] if isinstance(m, ToolMessage))


@pytest.mark.parametrize("tool", [travel_get_policy, travel_get_traveler_context], ids=lambda t: t.name)
def test_a_tool_with_no_arguments_shows_the_model_none(tool):
    assert tool.tool_call_schema.model_json_schema().get("properties", {}) == {}


def test_through_an_agent_the_policy_comes_back_for_the_signed_in_traveler():
    message = _call_through_an_agent(travel_get_policy, {})
    assert message.status == "success"
    assert TravelPolicySummary.model_validate_json(message.content).policy_id == "DEFAULT"


@pytest.mark.parametrize("tool", [travel_get_policy, travel_get_traveler_context], ids=lambda t: t.name)
@pytest.mark.parametrize("extra", [{"booking_type": "hotel"}, {"tenant_id": "globex_sbx"}, {"traveler_id": "W-2001"}])
def test_through_an_agent_an_invented_argument_is_refused_not_dropped(tool, extra):
    """Dropping booking_type="hotel" would return flight rules the model reports as hotel rules."""
    message = _call_through_an_agent(tool, extra)
    assert message.status == "error" and next(iter(extra)) in message.content


def test_the_description_says_what_the_tool_is_not_for():
    assert "Do not use it to decide whether a particular flight is within policy" in DESCRIPTION
    assert "travel_search_flights rules on every option it returns" in DESCRIPTION
    assert "Every booking needs a person's approval" in DESCRIPTION
    assert "flights only" in DESCRIPTION
    assert "inside one country" in DESCRIPTION and "A price equal to max_price is allowed" in DESCRIPTION


def test_the_description_gives_the_cabins_in_the_order_code_ranks_them():
    assert ", ".join(sorted(CABIN_RANK, key=CABIN_RANK.get)) in DESCRIPTION


def _keys(value) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {k for v in value.values() for k in _keys(v)}
    if isinstance(value, list):
        return {k for v in value for k in _keys(v)}
    return set()


def test_the_model_is_told_how_to_read_every_field_it_receives():
    """The model gets the JSON values and the description, never the field descriptions. So every
    key in the result is named in the description, except the few that need no explaining."""
    result = json.loads(TravelPolicySummary.from_group(STRICT, ON).model_dump_json())
    self_evident = {"policy_id", "policy_name", "currency", "domestic", "international", "amount"}
    unexplained = {key for key in _keys(result) - self_evident if not re.search(rf"\b{key}\b", DESCRIPTION)}
    assert unexplained == set()


def test_the_result_carries_no_identity_and_nothing_internal():
    keys = _keys(json.loads(travel_policy(_ctx("examplecorp_sbx", "W-2001"), now=NOON).model_dump_json()))
    assert keys == {
        "policy_id", "policy_name", "effective_from", "as_of", "currency", "domestic", "international", "restricted_airlines",
        "highest_cabin_by_leg_hours", "max_price_by_longest_leg_hours", "required_days_ahead", "basic_economy_allowed",
        "must_be_refundable", "must_be_changeable", "when_within_rules", "when_outside_rules",
        "from_hours", "up_to_hours", "highest_cabin", "max_price", "amount",
    }  # fmt: skip
