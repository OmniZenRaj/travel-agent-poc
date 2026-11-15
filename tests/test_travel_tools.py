"""Tools are tested in two layers: the core function, and the contract the model sees."""

import datetime as dt
import os
import subprocess
import sys
from decimal import Decimal

import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import travel_tools
from domain_models import ApprovalRule, CallerContext, FlightSearchResult, Money, SearchResult, TripDraft
from seed import POLICY_GROUPS
from tests.conftest import NOW, StubVendor, make_leg, make_offer
from travel_tools import TOOLS, search_flights, travel_get_traveler_context, travel_search_flights, traveler_context
from vendors import VendorError

ON = dt.datetime(2026, 11, 12, 18, 0, tzinfo=dt.UTC)


def _ctx(tenant_id: str, traveler_id: str) -> CallerContext:
    return CallerContext(tenant_id=tenant_id, traveler_id=traveler_id, trip_id="trip_test")


# ----------------------------------------------------------- core function
def test_traveler_context_is_for_the_signed_in_traveler():
    result = traveler_context(_ctx("examplecorp_sbx", "W-1001"), now=ON)
    assert (result.name, result.home_airport, result.policy_id) == ("Sam Okafor", "YVR", "DEFAULT")


def test_traveler_context_does_not_cross_tenants():
    with pytest.raises(LookupError):
        traveler_context(_ctx("globex_sbx", "W-1001"), now=ON)


# ------------------------------------------------------------ tool contract
@pytest.mark.parametrize("t", TOOLS, ids=lambda t: t.name)
def test_every_tool_follows_the_conventions(t):
    assert t.name.startswith("travel_")
    assert len(t.description) >= 200, "say what it does, when to use it and when not to"
    # Identity comes from the session: the model must not be able to supply it.
    model_args = set(t.tool_call_schema.model_json_schema().get("properties", {}))
    assert not model_args & {"tenant_id", "traveler_id", "worker_id", "runtime"}


def test_traveler_context_tool_takes_no_arguments_from_the_model():
    assert travel_get_traveler_context.tool_call_schema.model_json_schema().get("properties", {}) == {}


# ------------------------------------------------- search_flights: core function
CTX = _ctx("examplecorp_sbx", "W-1001")  # DEFAULT policy: domestic cap 500 USD, over it needs approval


def trip(**kw) -> TripDraft:
    base = dict(origin="YVR", destination="YYZ", date=dt.date(2026, 11, 17), return_date=dt.date(2026, 11, 20))
    return TripDraft(**{**base, **kw})


def found(*offers, **skipped) -> StubVendor:
    return StubVendor(SearchResult(offers=offers, **skipped))


@pytest.fixture
def blocking_policy(monkeypatch):
    """The same seed policies, except that an out-of-policy flight is blocked instead of sent for approval."""
    blocking = [
        g.model_copy(update={"approvals": (ApprovalRule(booking_type="air", out_of_policy="block"),)})
        if g.policy_id == "DEFAULT"
        else g
        for g in POLICY_GROUPS
    ]
    monkeypatch.setattr(travel_tools, "POLICY_GROUPS", blocking)


def test_a_complete_request_returns_the_bookable_options():
    vendor = found(make_offer(offer_id="a", price="300.00"), make_offer(offer_id="b", price="420.00"))
    result = search_flights(CTX, trip(), vendor, now=NOW)
    assert result.status == "ok"
    assert [o.offer_id for o in result.options] == ["a", "b"]
    assert all(o.in_policy for o in result.options) and result.note is None


def test_at_most_five_options_come_back():
    vendor = found(*(make_offer(offer_id=f"o{i}") for i in range(8)))
    assert len(search_flights(CTX, trip(), vendor, now=NOW).options) == 5


def test_the_clock_defaults_to_now():
    """No `now` given: the default path must work (it once passed None into the policy lookup)."""
    future = dt.date.today() + dt.timedelta(days=30)
    offer = make_offer(
        outbound=make_leg(depart=f"{future.isoformat()}T08:00:00"),
        expires_at=dt.datetime.now(dt.UTC) + dt.timedelta(minutes=30),
    )
    result = search_flights(CTX, trip(date=future, return_date=None, one_way=True), found(offer))
    assert result.status == "ok"


def test_an_incomplete_request_asks_and_never_calls_the_vendor():
    vendor = found(make_offer())
    result = search_flights(CTX, trip(return_date=None), vendor, now=NOW)
    assert result.status == "needs_input"
    assert result.problems == ("return date (or confirm it is one-way)",)
    assert vendor.calls == []


def test_the_search_uses_the_travelers_policy_currency(monkeypatch):
    """Every seed policy is in USD, so the policy is switched to CAD: a hard-coded USD must fail here."""
    monkeypatch.setattr(travel_tools, "POLICY_GROUPS", [g.model_copy(update={"currency": "CAD"}) for g in POLICY_GROUPS])
    vendor = found(make_offer(currency="CAD"))
    result = search_flights(CTX, trip(), vendor, now=NOW)
    assert vendor.calls[0]["currency"] == "CAD"
    assert result.options[0].price.currency == "CAD" and result.options[0].in_policy


def test_a_currency_named_without_a_cap_does_not_change_the_search_currency():
    vendor = found(make_offer())
    search_flights(CTX, trip(currency="EUR"), vendor, now=NOW)
    assert vendor.calls[0]["currency"] == "USD"


def test_a_vendor_failure_is_unavailable_with_what_to_do():
    result = search_flights(CTX, trip(), StubVendor(error=VendorError("down")), now=NOW)
    assert result.status == "unavailable"
    assert "airport codes" in result.note and "once more" in result.note


def test_a_pool_of_only_unreadable_offers_is_unavailable_not_no_flights():
    result = search_flights(CTX, trip(), found(skipped_malformed=20), now=NOW)
    assert result.status == "unavailable"
    assert result.note.startswith("20 offers were unreadable as sent by the vendor")


def test_nothing_found_is_no_results():
    assert search_flights(CTX, trip(), found(), now=NOW).note == "No flights matched that request."
    over_cap = search_flights(CTX, trip(max_price=Decimal("200")), found(skipped_over_cap=7, skipped_malformed=1), now=NOW)
    assert over_cap.status == "no_results"
    assert over_cap.note == "7 offers were over your 200 USD cap; 1 offer was unreadable as sent by the vendor"


def test_every_offer_expired_is_no_results():
    result = search_flights(CTX, trip(), found(make_offer(expires_at=NOW)), now=NOW)
    assert (result.status, result.note) == ("no_results", "1 offer was no longer on sale")


def test_every_offer_blocked_is_blocked_by_policy(blocking_policy):
    vendor = found(make_offer(price="900.00"), make_offer(price="950.00"), make_offer(expires_at=NOW))
    result = search_flights(CTX, trip(), vendor, now=NOW)
    assert result.status == "blocked_by_policy"
    assert result.note == "2 offers were blocked by travel policy; 1 offer was no longer on sale"


def test_an_out_of_policy_offer_that_needs_approval_is_still_an_option():
    result = search_flights(CTX, trip(), found(make_offer(price="900.00")), now=NOW)
    (option,) = result.options
    assert option.in_policy is False
    assert option.reasons == ("900.00 over the 500 USD cap",)


def test_a_blocked_offer_does_not_crowd_out_a_bookable_one(blocking_policy):
    vendor = found(*(make_offer(offer_id=f"b{i}", price="900.00") for i in range(6)), make_offer(offer_id="good"))
    result = search_flights(CTX, trip(), vendor, now=NOW)
    assert [o.offer_id for o in result.options] == ["good"]


def test_what_was_left_out_is_noted_beside_the_options():
    result = search_flights(CTX, trip(max_price=Decimal("400")), found(make_offer(), skipped_over_cap=3), now=NOW)
    assert (result.status, result.note) == ("ok", "3 offers were over your 400 USD cap")


def test_a_one_way_option_has_no_inbound_and_a_round_trip_has_one():
    one_way = search_flights(CTX, trip(return_date=None, one_way=True), found(make_offer()), now=NOW)
    round_trip = search_flights(
        CTX, trip(), found(make_offer(inbound=make_leg(origin="YYZ", destination="YVR", depart="2026-11-20T09:00:00"))), now=NOW
    )
    assert one_way.options[0].inbound is None
    assert round_trip.options[0].inbound.depart == "2026-11-20T09:00:00"


def test_fees_reach_the_option_with_their_own_currency():
    offer = make_offer(refundable=True, refund_penalty=Money(amount=Decimal("40.00"), currency="CAD"))
    (option,) = search_flights(CTX, trip(), found(offer), now=NOW).options
    assert (option.refund_fee.amount, option.refund_fee.currency, option.change_fee) == (Decimal("40.00"), "CAD", None)


def test_search_does_not_cross_tenants():
    with pytest.raises(LookupError):
        search_flights(_ctx("globex_sbx", "W-1001"), trip(), found(make_offer()), now=NOW)


# ------------------------------------------- travel_search_flights: tool contract
def test_search_tool_arguments_are_exactly_the_trip_draft():
    model_args = set(travel_search_flights.tool_call_schema.model_json_schema()["properties"])
    assert model_args == set(TripDraft.model_fields)


def test_the_tool_description_tells_the_model_what_each_status_means():
    for word in ("needs_input", "no_results", "blocked_by_policy", "unavailable", "offer_id", "one_way"):
        assert word in travel_search_flights.description


class _ScriptedModel(GenericFakeChatModel):
    """A chat model that replays the messages it was given: no network, no model call."""

    def bind_tools(self, tools, **kwargs):
        return self


def _run_tool_through_an_agent(args: dict, monkeypatch, vendor: StubVendor) -> ToolMessage:
    monkeypatch.setattr(travel_tools, "get_vendor", lambda: vendor)
    call = AIMessage("", tool_calls=[{"name": "travel_search_flights", "id": "call_1", "args": args}])
    agent = create_agent(_ScriptedModel(messages=iter([call, AIMessage("done")])), TOOLS, context_schema=CallerContext)
    out = agent.invoke({"messages": [HumanMessage("find me a flight")]}, context=CTX)
    return next(m for m in out["messages"] if isinstance(m, ToolMessage))


def test_through_an_agent_the_runtime_is_injected_and_the_result_parses(monkeypatch):
    future = dt.date.today() + dt.timedelta(days=30)
    offer = make_offer(
        outbound=make_leg(depart=f"{future.isoformat()}T08:00:00"),
        expires_at=dt.datetime.now(dt.UTC) + dt.timedelta(minutes=30),
    )
    vendor = found(offer)
    args = {"origin": "yvr", "destination": "YYZ", "date": future.isoformat(), "one_way": True}

    message = _run_tool_through_an_agent(args, monkeypatch, vendor)

    result = FlightSearchResult.model_validate_json(message.content)
    assert result.status == "ok" and result.options[0].offer_id == offer.offer_id
    assert vendor.calls[0]["origin"] == "YVR"  # normalized by finalize


@pytest.mark.parametrize("extra", [{"tenant_id": "globex_sbx"}, {"passengers": 3}, {"depart_after": "18:00"}])
def test_through_an_agent_an_unknown_argument_is_refused_not_dropped(monkeypatch, extra):
    """Dropping `passengers: 3` would return a one-person price the model reports as a price for three."""
    vendor = found(make_offer())
    args = {"origin": "YVR", "destination": "YYZ", "date": "2027-01-12", "one_way": True, **extra}
    message = _run_tool_through_an_agent(args, monkeypatch, vendor)
    assert message.status == "error" and next(iter(extra)) in message.content
    assert vendor.calls == []


def test_the_tool_description_says_it_searches_for_one_adult():
    assert "one adult" in travel_search_flights.description


def test_through_an_agent_an_impossible_date_comes_back_as_a_repairable_error(monkeypatch):
    vendor = found(make_offer())
    message = _run_tool_through_an_agent({"origin": "YVR", "destination": "YYZ", "date": "2026-02-30"}, monkeypatch, vendor)
    assert message.status == "error" and "date" in message.content
    assert vendor.calls == []


def test_importing_the_tools_does_not_need_the_duffel_token():
    env = {k: v for k, v in os.environ.items() if k != "DUFFEL_ACCESS_TOKEN"}
    code = "import os; assert 'DUFFEL_ACCESS_TOKEN' not in os.environ; import travel_tools"
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, cwd=os.getcwd())
    assert done.returncode == 0, done.stderr


# ------------------------------------------------ "today" is the traveler's, not the server's
LATE_EVENING_PACIFIC = dt.datetime(2026, 11, 15, 6, 30, tzinfo=dt.UTC)  # Nov 14 22:30 in Vancouver, Nov 15 01:30 in Toronto


def test_traveler_context_gives_the_date_where_the_traveler_is():
    vancouver = traveler_context(_ctx("examplecorp_sbx", "W-1001"), now=LATE_EVENING_PACIFIC)
    toronto = traveler_context(_ctx("examplecorp_sbx", "W-2001"), now=LATE_EVENING_PACIFIC)
    assert (vancouver.time_zone, vancouver.today) == ("America/Vancouver", dt.date(2026, 11, 14))
    assert (toronto.time_zone, toronto.today) == ("America/Toronto", dt.date(2026, 11, 15))


def test_a_trip_leaving_today_for_the_traveler_is_not_in_the_past():
    """It is already Nov 15 in UTC, but still Nov 14 for the traveler in Vancouver."""
    offer = make_offer(outbound=make_leg(depart="2026-11-14T23:30:00"), expires_at=LATE_EVENING_PACIFIC + dt.timedelta(minutes=30))
    result = search_flights(CTX, trip(date=dt.date(2026, 11, 14), return_date=None, one_way=True), found(offer), now=LATE_EVENING_PACIFIC)
    assert result.status == "ok"
    assert result.options[0].reasons == ("booked 0 days out; policy requires 3",)  # counted from the traveler's date


def test_the_past_date_problem_states_the_travelers_today():
    result = search_flights(CTX, trip(date=dt.date(2026, 11, 13), return_date=None, one_way=True), found(), now=LATE_EVENING_PACIFIC)
    assert result.problems == ("the departure date 2026-11-13 is in the past (today is 2026-11-14)",)
