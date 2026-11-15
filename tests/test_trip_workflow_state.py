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
from tests.conftest import make_offer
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
    monkeypatch.setattr(trip_workflow, "vendor", stub)
    state = TripState.model_validate({"messages": [], "request": _full_state()["request"]})

    update = trip_workflow.planner(state, _runtime())

    assert stub.calls[0]["limit"] == 20 and stub.calls[0]["max_price"] == Decimal("500")
    assert [o.offer_id for o in update["offers"]] == ["off_1"]
    assert update["search_note"] == "2 offers were over your 500 USD cap; 1 offer was unreadable as sent by the vendor"
    assert update["audit"][0].event_type == "offers_searched"


def test_policy_check_drops_expired_offers_and_says_why_nothing_is_left():
    import trip_workflow

    expired = make_offer(expires_at=dt.datetime.now(dt.UTC) - dt.timedelta(minutes=1))
    state = TripState.model_validate({"messages": [], "request": _full_state()["request"], "offers": [expired]})

    update = trip_workflow.policy_check(state, _runtime())

    assert update["offers"] == [] and update["verdicts"] == []
    assert update["search_note"] == "1 offer was no longer on sale"
    assert update["audit"][0].event_type == "policy_evaluated"
