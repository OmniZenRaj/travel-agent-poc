"""Intake through the graph: the origin defaults to the traveler's home airport in code, the
traveler is told what was understood, and the flag that says so never outlives its run. A real
checkpointer in memory; the model, the vendor and the clock are stand-ins. Spec:
temp/.planning/spec-2026-11-15-1124.md."""

import datetime as dt

import pytest
from langchain_core.messages import AIMessage, HumanMessage

import trip_workflow
from domain_models import CallerContext, SearchResult, TripDraft
from records import MemoryTripRecords
from seed import EXAMPLE, WORKERS
from tests.conftest import NOW, StubVendor, make_leg, make_offer
from travel_tools import run_flight_search

SAM = CallerContext(tenant_id=EXAMPLE, user_id="W-1001", trip_id="trip_1")  # home airport YVR
DANA = CallerContext(tenant_id=EXAMPLE, user_id="W-2001", trip_id="trip_2")  # home airport YYZ
MON, THU = dt.date(2026, 11, 16), dt.date(2026, 11, 19)
TO_TORONTO = TripDraft(destination="YYZ", date=MON, return_date=THU)
HOME_REPLY = "Searching from your home airport, Vancouver (YVR). If you're leaving from somewhere else, say so."


class Flow:
    """Threads of the workflow, with an extractor that returns the drafts it is given, in order."""

    def __init__(self, monkeypatch):
        self.drafts: list[TripDraft | None] = []
        flow = self

        class Extractor:
            def invoke(self, messages):
                return flow.drafts.pop(0)

        back = make_leg(origin="YYZ", destination="YVR", depart="2026-11-19T09:00:00")
        offer = make_offer(outbound=make_leg(depart="2026-11-16T08:00:00"), inbound=back)
        self.records = MemoryTripRecords(now=lambda: NOW)
        monkeypatch.setattr(trip_workflow, "get_records", lambda: self.records)
        monkeypatch.setattr(trip_workflow, "extractor", Extractor())
        monkeypatch.setattr(trip_workflow, "get_vendor", lambda: StubVendor(SearchResult(offers=(offer,))))
        monkeypatch.setattr(trip_workflow, "_now", lambda: NOW)
        trip_workflow.builder.nodes["verify"].runnable.func = lambda state, runtime: {}  # tested elsewhere
        self.graph = trip_workflow.build_graph()

    def say(self, text: str, draft: TripDraft | None, who: CallerContext = SAM) -> dict:
        self.drafts.append(draft)
        thread = {"configurable": {"thread_id": who.trip_id}}
        return self.graph.invoke({"messages": [HumanMessage(text)]}, thread, context=who)


@pytest.fixture
def flow(monkeypatch):
    original = trip_workflow.builder.nodes["verify"].runnable.func
    yield Flow(monkeypatch)
    trip_workflow.builder.nodes["verify"].runnable.func = original


def replies(values: dict) -> list[str]:
    return [m.text for m in values["messages"] if isinstance(m, AIMessage)]


def test_a_lone_destination_searches_from_the_home_airport_and_says_so(flow):
    values = flow.say("Toronto next week Monday, return Thursday", TO_TORONTO)

    assert values["request"].origin == "YVR" and values["request"].destination == "YYZ"
    assert values["draft"].origin is None  # what the model read, unchanged
    assert values["origin_from_profile"] is True
    (captured,) = [e for e in values["audit"] if e.event_type == "request_captured"]
    assert dict(captured.detail)["origin_source"] == "home_airport"
    assert replies(values) == [HOME_REPLY]


def test_a_stated_origin_is_not_marked_as_the_home_airport(flow):
    values = flow.say("Vancouver to Toronto Monday, back Thursday", TO_TORONTO.model_copy(update={"origin": "YVR"}))
    assert values["origin_from_profile"] is False
    (captured,) = [e for e in values["audit"] if e.event_type == "request_captured"]
    assert "origin_source" not in dict(captured.detail)
    assert HOME_REPLY not in replies(values)


def test_with_only_dates_the_traveler_is_asked_where_to_and_told_what_was_understood(flow):
    values = flow.say("Monday, back Thursday", TripDraft(date=MON, return_date=THU))

    assert values["request"] is None and values["problems"] == ["destination"]  # bare codes, for the verifier
    assert replies(values) == ["I have: from Vancouver (YVR), your home airport, leaving Mon Nov 16, back Thu Nov 19. Where are you going?"]


def test_a_traveler_going_home_is_asked_where_from(flow):
    assert WORKERS["W-2001"].home_airport == "YYZ"
    values = flow.say("Toronto Monday, back Thursday", TO_TORONTO, who=DANA)

    assert values["request"] is None and values["origin_from_profile"] is False
    assert replies(values) == ["I have: to Toronto (YYZ), leaving Mon Nov 16, back Thu Nov 19. Where are you flying from?"]


# ------------------------------------------------------------ the flag never outlives its run
def test_a_defaulted_run_then_a_stated_origin_clears_the_flag(flow):
    assert flow.say("Toronto Monday, back Thursday", TO_TORONTO)["origin_from_profile"] is True
    values = flow.say("Actually from Seattle", TO_TORONTO.model_copy(update={"origin": "SEA"}))
    assert values["origin_from_profile"] is False and values["request"].origin == "SEA"


def test_a_defaulted_run_then_an_unreadable_one_clears_the_flag(flow):
    assert flow.say("Toronto Monday, back Thursday", TO_TORONTO)["origin_from_profile"] is True
    values = flow.say("Make that for 3 people.", None)  # the model wrote no draft
    assert values["origin_from_profile"] is False and values["problems"] == [trip_workflow.UNREAD]
    assert replies(values)[-1] == f"Before I search, I need: {trip_workflow.UNREAD}."


def test_intake_with_no_traveler_message_writes_the_flag_false(monkeypatch):
    from langgraph.runtime import Runtime

    monkeypatch.setattr(trip_workflow, "_now", lambda: NOW)
    state = trip_workflow.TripState.model_validate({"opened_by": SAM, "messages": [], "origin_from_profile": True})
    assert trip_workflow.intake(state, Runtime(context=SAM))["origin_from_profile"] is False


# ------------------------------------------------------------ the graph and the tool apply one rule
@pytest.mark.parametrize(
    "draft",
    [TO_TORONTO, TripDraft(date=MON, return_date=THU), TripDraft(origin=" ", destination="yvr", date=MON, one_way=True), TripDraft()],
    ids=["destination only", "dates only", "going home", "nothing"],
)
def test_the_graph_and_run_flight_search_give_the_same_request_and_problems(monkeypatch, draft):
    from langgraph.runtime import Runtime

    monkeypatch.setattr(trip_workflow, "_now", lambda: NOW)
    monkeypatch.setattr(trip_workflow, "extractor", type("E", (), {"invoke": lambda self, m: draft})())
    state = trip_workflow.TripState.model_validate({"opened_by": SAM, "messages": [HumanMessage("a request")]})
    graph = trip_workflow.intake(state, Runtime(context=SAM))
    tool = run_flight_search(SAM, draft, StubVendor(SearchResult(offers=(make_offer(),))), now=NOW, home_airport=WORKERS["W-1001"].home_airport)

    assert (graph["request"], tuple(graph["problems"])) == (tool.request, tool.problems)
    assert graph["draft"] == tool.draft == draft  # both keep what the model wrote
