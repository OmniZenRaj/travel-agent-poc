"""TripState must survive the Agent Server's read path.

The server (LangSmith Studio, thread history, get state) decodes checkpoints with a JSON-friendly
hook, not back into Python objects, and LangGraph then validates TripState from those values for
every checkpoint that has a node still to run. A value that does not validate there makes the
whole thread unreadable (HTTP 400 in Studio). No network, no model calls.
"""

import datetime as dt
from decimal import Decimal

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer, _msgpack_ext_hook_to_json

from domain_models import CallerContext, TripRequest
from policy import evaluate, policy_for
from seed import EXAMPLE, POLICY_GROUPS, WORKERS
from tests.conftest import NOW, make_leg, make_offer
from trip_workflow import TripState, _record, builder

TODAY = dt.date(2026, 11, 13)
CTX = CallerContext(tenant_id=EXAMPLE, traveler_id="W-1001", trip_id="trip_test")


def _full_state() -> dict:
    """Every state field filled in, as it is after the policy check."""
    offer = make_offer()
    group = policy_for(WORKERS["W-1001"], TODAY, POLICY_GROUPS)
    return {
        "messages": [HumanMessage("Vancouver to Toronto on Dec 8, back Dec 11, under $500")],
        "request": TripRequest(
            origin="YVR",
            destination="YYZ",
            date=dt.date(2026, 12, 8),
            return_date=dt.date(2026, 12, 11),
            max_price=Decimal("500"),
        ),
        "offers": [offer],
        "verdicts": [evaluate(offer, group, booked_on=TODAY)],
        "audit": _record(CTX, "policy_evaluated", subject_id=group.policy_id),
    }


def _as_the_server_reads_it(value: object) -> object:
    """Write with the checkpoint serializer, read back with the server's JSON-friendly hook."""
    kind, data = JsonPlusSerializer().dumps_typed(value)
    return JsonPlusSerializer(__unpack_ext_hook__=_msgpack_ext_hook_to_json).loads_typed((kind, data))


def test_state_validates_from_the_servers_json_view():
    state = _full_state()
    seen = {name: _as_the_server_reads_it(value) for name, value in state.items() if name != "messages"}
    loaded = TripState.model_validate({"messages": state["messages"], **seen})
    assert loaded.request == state["request"]
    assert loaded.offers == state["offers"]
    assert loaded.verdicts == state["verdicts"]
    assert loaded.audit == state["audit"]


def test_thread_history_is_readable_while_a_node_is_pending():
    """The Studio failure itself: history of a thread stopped after intake, with planner still to run."""
    written = InMemorySaver()
    config = {"configurable": {"thread_id": "t1"}}
    state = _full_state()
    builder.compile(checkpointer=written).update_state(
        config, {"messages": state["messages"], "request": state["request"]}, as_node="intake"
    )

    reader = InMemorySaver(serde=JsonPlusSerializer(__unpack_ext_hook__=_msgpack_ext_hook_to_json))
    reader.writes, reader.blobs, reader.storage = written.writes, written.blobs, written.storage
    history = list(builder.compile(checkpointer=reader).get_state_history(config))

    assert history[0].next == ("planner",)


# ------------------------------------------------- nodes use the shared search logic
def _runtime():
    from langgraph.runtime import Runtime

    return Runtime(context=CTX)


def test_planner_searches_through_the_shared_function(monkeypatch):
    import trip_workflow
    from domain_models import SearchResult
    from tests.conftest import StubVendor

    stub = StubVendor(SearchResult(offers=(make_offer(),), skipped_over_cap=2, skipped_malformed=1))
    monkeypatch.setattr(trip_workflow, "get_vendor", lambda: stub)
    state = TripState.model_validate({"messages": [], "request": _full_state()["request"]})

    update = trip_workflow.planner(state, _runtime())

    assert stub.calls[0]["limit"] == 20 and stub.calls[0]["max_price"] == Decimal("500")
    assert [o.offer_id for o in update["offers"]] == ["off_1"]
    assert update["search_note"] == "2 offers were over your 500 USD cap; 1 offer was unreadable as sent by the vendor"
    assert update["search_status"] is None
    assert update["audit"][0].event_type == "offers_searched"
    assert dict(update["audit"][0].detail) == {"vendor": "duffel", "returned": "1", "skipped_over_cap": "2", "skipped_malformed": "1"}


def test_policy_check_drops_expired_offers_and_says_why_nothing_is_left():
    import trip_workflow

    expired = make_offer(expires_at=dt.datetime.now(dt.UTC) - dt.timedelta(minutes=1))
    state = TripState.model_validate({"messages": [], "request": _full_state()["request"], "offers": [expired]})

    update = trip_workflow.policy_check(state, _runtime())

    assert update["offers"] == [] and update["verdicts"] == []
    assert update["search_note"] == "1 offer was no longer on sale"
    assert update["search_status"] == "no_results"
    assert update["audit"][0].event_type == "policy_evaluated"


def test_policy_check_records_how_many_it_ruled_on_and_how_many_are_bookable(monkeypatch):
    import trip_workflow

    monkeypatch.setattr(trip_workflow, "_now", lambda: NOW)
    monkeypatch.setattr(trip_workflow, "POLICY_GROUPS", _blocking(POLICY_GROUPS))
    offers = [make_offer(offer_id="good"), make_offer(offer_id="over", price="900.00"), make_offer(offer_id="old", expires_at=NOW)]
    state = TripState.model_validate({"messages": [], "request": _full_state()["request"], "offers": offers})

    detail = dict(trip_workflow.policy_check(state, _runtime())["audit"][0].detail)

    assert (detail["ruled"], detail["expired"], detail["bookable"], detail["shown"]) == ("2", "1", "1", "good")


# ------------------------------------- why there is nothing to show, and what the traveler is told
def _blocking(groups):
    from domain_models import ApprovalRule

    return [g.model_copy(update={"approvals": (ApprovalRule(booking_type="air", out_of_policy="block"),)}) for g in groups]


def _said(state_values: dict) -> str:
    import trip_workflow

    state = TripState.model_validate({"messages": [], **state_values})
    return trip_workflow.no_results(state)["messages"][0].content


def test_a_pool_of_only_unreadable_offers_is_a_failed_search_in_the_graph_too(monkeypatch):
    """The tool calls this `unavailable`; the graph must not tell the traveler to change the request."""
    import trip_workflow
    from domain_models import SearchResult
    from tests.conftest import StubVendor

    monkeypatch.setattr(trip_workflow, "get_vendor", lambda: StubVendor(SearchResult(skipped_malformed=20)))
    state = TripState.model_validate({"messages": [], "request": _full_state()["request"]})

    update = trip_workflow.planner(state, _runtime())

    assert (update["offers"], update["search_status"]) == ([], "unavailable")
    said = _said({"search_note": update["search_note"], "search_status": update["search_status"]})
    assert said.startswith("The flight search failed") and "20 offers were unreadable" in said
    assert "change the request" not in said


def test_a_vendor_failure_is_a_failed_search(monkeypatch):
    import trip_workflow
    from tests.conftest import StubVendor
    from vendors import VendorError

    monkeypatch.setattr(trip_workflow, "get_vendor", lambda: StubVendor(error=VendorError("down")))
    state = TripState.model_validate({"messages": [], "request": _full_state()["request"]})

    update = trip_workflow.planner(state, _runtime())

    assert update["search_status"] == "unavailable"
    assert _said({"search_status": "unavailable"}) == (
        "The flight search failed, so I cannot show flights right now. Please try again in a few minutes."
    )


def test_every_offer_blocked_is_a_policy_block_not_a_request_to_change(monkeypatch):
    import trip_workflow

    monkeypatch.setattr(trip_workflow, "_now", lambda: NOW)
    monkeypatch.setattr(trip_workflow, "POLICY_GROUPS", _blocking(POLICY_GROUPS))
    state = TripState.model_validate({"messages": [], "request": _full_state()["request"], "offers": [make_offer(price="900.00")]})

    update = trip_workflow.policy_check(state, _runtime())

    assert update["search_status"] == "blocked_by_policy"
    said = _said({"search_note": update["search_note"], "search_status": update["search_status"]})
    assert "travel policy does not allow" in said and "1 offer was blocked by travel policy" in said


def test_nothing_matching_still_suggests_changing_the_request():
    assert _said({"search_status": "no_results"}) == (
        "I found no bookable flights. No flights matched that request. "
        "You can change the request, or ask a travel admin to book it."
    )


# --------------------------------------- "today" in the graph is the traveler's, not the server's
LATE_EVENING_PACIFIC = dt.datetime(2026, 11, 15, 6, 30, tzinfo=dt.UTC)  # still Nov 14 in Vancouver


def test_policy_check_counts_days_from_the_travelers_date(monkeypatch):
    import trip_workflow

    monkeypatch.setattr(trip_workflow, "_now", lambda: LATE_EVENING_PACIFIC)
    offer = make_offer(outbound=make_leg(depart="2026-11-17T08:00:00"), expires_at=LATE_EVENING_PACIFIC + dt.timedelta(minutes=30))
    state = TripState.model_validate({"messages": [], "request": _full_state()["request"], "offers": [offer]})

    update = trip_workflow.policy_check(state, _runtime())

    assert update["verdicts"][0].evaluated_on == dt.date(2026, 11, 14)
    assert update["verdicts"][0].in_policy  # 3 days out from Nov 14; from the server's Nov 15 it would be 2
    assert dict(update["audit"][0].detail)["evaluated_on"] == "2026-11-14"


def test_intake_reads_the_past_date_rule_and_the_prompt_from_the_travelers_date(monkeypatch):
    import trip_workflow
    from domain_models import TripDraft

    class Extractor:
        def invoke(self, messages):
            self.system = messages[0].content
            return TripDraft(origin="YVR", destination="YYZ", date=dt.date(2026, 11, 14), one_way=True)

    extractor = Extractor()
    monkeypatch.setattr(trip_workflow, "_now", lambda: LATE_EVENING_PACIFIC)
    monkeypatch.setattr(trip_workflow, "extractor", extractor)
    state = TripState.model_validate({"messages": [HumanMessage("Vancouver to Toronto tonight, one-way")]})

    update = trip_workflow.intake(state, _runtime())

    assert "Today is 2026-11-14" in extractor.system
    assert update["problems"] == [] and update["request"].date == dt.date(2026, 11, 14)  # not "in the past"
