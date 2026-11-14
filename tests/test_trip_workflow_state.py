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
