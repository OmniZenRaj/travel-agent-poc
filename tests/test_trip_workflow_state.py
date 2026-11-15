"""TripState must survive the Agent Server's read path.

The server (LangSmith Studio, thread history, get state) decodes checkpoints with a JSON-friendly
hook, not back into Python objects, and LangGraph then validates TripState from those values for
every checkpoint that has a node still to run. A value that does not validate there makes the
whole thread unreadable (HTTP 400 in Studio). No network, no model calls.
"""

import datetime as dt
from decimal import Decimal

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer, _msgpack_ext_hook_to_json

from domain_models import CallerContext, TripDraft, TripRequest
from policy import evaluate, policy_for
from seed import EXAMPLE, POLICY_GROUPS, WORKERS
from tests.conftest import NOW, make_leg, make_offer
from trip_workflow import TripState, _record, builder

TODAY = dt.date(2026, 11, 13)
CTX = CallerContext(tenant_id=EXAMPLE, user_id="W-1001", trip_id="trip_test")


def _full_state() -> dict:
    """Every state field filled in, as it is after the policy check."""
    offer = make_offer()
    group = policy_for(WORKERS["W-1001"], TODAY, POLICY_GROUPS)
    return {
        "messages": [HumanMessage("Vancouver to Toronto on Dec 8, back Dec 11, under $500")],
        "draft": TripDraft(origin="YVR", destination="YYZ", date=dt.date(2026, 12, 8), return_date=dt.date(2026, 12, 11), max_price=Decimal("500")),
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
    loaded = TripState.model_validate({"opened_by": CTX, "messages": state["messages"], **seen})
    assert loaded.request == state["request"]
    assert loaded.draft == state["draft"]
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
    state = TripState.model_validate({"opened_by": CTX, "messages": [], "request": _full_state()["request"]})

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
    state = TripState.model_validate({"opened_by": CTX, "messages": [], "request": _full_state()["request"], "offers": [expired]})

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
    state = TripState.model_validate({"opened_by": CTX, "messages": [], "request": _full_state()["request"], "offers": offers})

    detail = dict(trip_workflow.policy_check(state, _runtime())["audit"][0].detail)

    assert (detail["ruled"], detail["expired"], detail["bookable"], detail["shown"]) == ("2", "1", "1", "good")


# ------------------------------------- why there is nothing to show, and what the traveler is told
def _blocking(groups):
    from domain_models import ApprovalRule

    return [g.model_copy(update={"approvals": (ApprovalRule(booking_type="air", out_of_policy="block"),)}) for g in groups]


def _said(state_values: dict) -> str:
    import trip_workflow

    state = TripState.model_validate({"opened_by": CTX, "messages": [], **state_values})
    return trip_workflow.no_results(state)["messages"][0].content


def test_a_pool_of_only_unreadable_offers_is_a_failed_search_in_the_graph_too(monkeypatch):
    """The tool calls this `unavailable`; the graph must not tell the traveler to change the request."""
    import trip_workflow
    from domain_models import SearchResult
    from tests.conftest import StubVendor

    monkeypatch.setattr(trip_workflow, "get_vendor", lambda: StubVendor(SearchResult(skipped_malformed=20)))
    state = TripState.model_validate({"opened_by": CTX, "messages": [], "request": _full_state()["request"]})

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
    state = TripState.model_validate({"opened_by": CTX, "messages": [], "request": _full_state()["request"]})

    update = trip_workflow.planner(state, _runtime())

    assert update["search_status"] == "unavailable"
    assert _said({"search_status": "unavailable"}) == (
        "The flight search failed, so I cannot show flights right now. Please try again in a few minutes."
    )


def test_every_offer_blocked_is_a_policy_block_not_a_request_to_change(monkeypatch):
    import trip_workflow

    monkeypatch.setattr(trip_workflow, "_now", lambda: NOW)
    monkeypatch.setattr(trip_workflow, "POLICY_GROUPS", _blocking(POLICY_GROUPS))
    state = TripState.model_validate({"opened_by": CTX, "messages": [], "request": _full_state()["request"], "offers": [make_offer(price="900.00")]})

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
    state = TripState.model_validate({"opened_by": CTX, "messages": [], "request": _full_state()["request"], "offers": [offer]})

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
    state = TripState.model_validate({"opened_by": CTX, "messages": [HumanMessage("Vancouver to Toronto tonight, one-way")]})

    update = trip_workflow.intake(state, _runtime())

    assert "Today is 2026-11-14" in extractor.system
    assert update["draft"] == TripDraft(origin="YVR", destination="YYZ", date=dt.date(2026, 11, 14), one_way=True)  # kept for the verifier
    assert update["problems"] == [] and update["request"].date == dt.date(2026, 11, 14)  # not "in the past"


# ------------------------------------------------------------ the verify node (shadow mode)
@pytest.fixture
def shadow(monkeypatch, tmp_path):
    """The graph's verify node with a stub vendor, a judge over a fake SDK client, and a temp report file."""
    import trip_workflow
    from domain_models import SearchResult
    from judge import JevJudge
    from tests.conftest import StubVendor
    from tests.test_verifier import FakeJev

    offer = make_offer(outbound=make_leg(depart="2026-11-17T08:00:00"))
    monkeypatch.delenv("VERIFIER", raising=False)
    monkeypatch.setattr(trip_workflow, "_now", lambda: NOW)
    monkeypatch.setattr(trip_workflow, "get_vendor", lambda: StubVendor(SearchResult(offers=(offer,))))
    monkeypatch.setattr(trip_workflow, "get_judge", lambda: JevJudge(client=FakeJev()))
    monkeypatch.setattr(trip_workflow, "VERIFIER_REPORTS", tmp_path / "reports.jsonl")
    return trip_workflow, offer


def _shown_state(offer) -> TripState:
    from langchain_core.messages import AIMessage

    group = policy_for(WORKERS["W-1001"], NOW.date(), POLICY_GROUPS)
    draft = TripDraft(origin="YVR", destination="YYZ", date=dt.date(2026, 11, 17), one_way=True)
    return TripState.model_validate(
        {"opened_by": CTX, 
            "messages": [HumanMessage("One-way Vancouver to Toronto on November 17."), AIMessage("Here are your options.")],
            "draft": draft,
            "request": TripRequest(origin="YVR", destination="YYZ", date=dt.date(2026, 11, 17)),
            "offers": [offer],
            "verdicts": [evaluate(offer, group, booked_on=NOW.date())],
        }
    )


def test_every_way_a_run_can_end_passes_through_verify():
    edges = {(e.source, e.target) for e in builder.compile().get_graph().edges}
    assert {("clarify", "verify"), ("no_results", "verify"), ("policy_check", "verify"), ("verify", "__end__")} <= edges
    assert not {(source, "__end__") for source in ("clarify", "no_results", "policy_check")} & edges


def test_verify_stores_a_report_and_records_one_audit_event_and_changes_nothing_else(shadow):
    from domain_models import VerificationReport

    trip_workflow, offer = shadow
    update = trip_workflow.verify(_shown_state(offer), _runtime())

    assert set(update) == {"audit"}  # shadow mode: nothing the traveler sees is touched
    (event,) = update["audit"]
    detail = dict(event.detail)
    report = VerificationReport.model_validate_json(trip_workflow.VERIFIER_REPORTS.read_text())
    assert (event.event_type, event.subject_id) == ("run_verified", report.report_id)
    assert (detail["clean"], detail["judge"], int(detail["checks"]), int(detail["passed"])) == ("True", "jev-1.13.0", len(report.expected), len(report.expected))
    assert report.clean and report.tenant_id == CTX.tenant_id and report.run.draft.one_way is True
    # The assistant's reply in this run is not evidence of what the traveler asked.
    assert [(t.speaker, t.text) for t in report.conversation] == [("traveler", "One-way Vancouver to Toronto on November 17.")]


def test_verify_names_what_failed_in_the_audit_event(shadow, monkeypatch):
    from judge import JevJudge
    from tests.test_verifier import FakeJev

    trip_workflow, offer = shadow
    monkeypatch.setattr(trip_workflow, "get_judge", lambda: JevJudge(client=FakeJev({"more_than_one_traveler": 0.99})))
    detail = dict(trip_workflow.verify(_shown_state(offer), _runtime())["audit"][0].detail)
    assert (detail["clean"], detail["failed"]) == ("False", "intake.one_traveler [request]")


def test_verify_covers_a_run_that_ended_in_a_clarification(shadow):
    from domain_models import VerificationReport
    from langchain_core.messages import AIMessage

    trip_workflow, _ = shadow
    state = TripState.model_validate(
        {"opened_by": CTX, 
            "messages": [HumanMessage("I need to get to Toronto."), AIMessage("I have: to Toronto (YYZ). Where are you flying from? What day do you leave? What day do you come back, or is it one-way?")],
            "draft": TripDraft(destination="YYZ"),
            "problems": ["origin", "date", "return date (or confirm it is one-way)"],
        }
    )
    trip_workflow.verify(state, _runtime())
    report = VerificationReport.model_validate_json(trip_workflow.VERIFIER_REPORTS.read_text())
    assert (report.run.status, report.run.policy_id, report.run.evaluated_on) == ("needs_input", "DEFAULT", dt.date(2026, 11, 11))
    assert {check for check, _ in report.expected} == {"right_policy", "intake.not_wrongly_missing"}


@pytest.mark.parametrize(("status", "note"), [("no_results", None), ("unavailable", None), ("blocked_by_policy", "1 offer was blocked by travel policy")])
def test_verify_covers_a_run_with_nothing_to_show(shadow, status, note):
    from domain_models import VerificationReport

    trip_workflow, _ = shadow
    state = TripState.model_validate(
        {"opened_by": CTX, 
            "messages": [HumanMessage("One-way Vancouver to Toronto on November 17.")],
            "draft": TripDraft(origin="YVR", destination="YYZ", date=dt.date(2026, 11, 17), one_way=True),
            "request": TripRequest(origin="YVR", destination="YYZ", date=dt.date(2026, 11, 17)),
            "search_status": status,
            "search_note": note,
        }
    )
    (event,) = trip_workflow.verify(state, _runtime())["audit"]
    report = VerificationReport.model_validate_json(trip_workflow.VERIFIER_REPORTS.read_text())
    assert report.run.status == status and report.run.note and event.subject_id == report.report_id


def test_a_fault_in_the_verifier_does_not_fail_the_run_and_is_not_hidden(shadow, monkeypatch):
    trip_workflow, offer = shadow

    def broken(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(trip_workflow, "verify_run", broken)
    (event,) = trip_workflow.verify(_shown_state(offer), _runtime())["audit"]
    assert (event.event_type, dict(event.detail)) == ("run_verified", {"outcome": "not verified: RuntimeError"})
    assert not trip_workflow.VERIFIER_REPORTS.exists()


def test_the_verifier_can_be_switched_off(shadow, monkeypatch):
    trip_workflow, offer = shadow
    monkeypatch.setenv("VERIFIER", "off")
    assert trip_workflow.verify(_shown_state(offer), _runtime()) == {}
    assert not trip_workflow.VERIFIER_REPORTS.exists()


@pytest.mark.parametrize("value", ["0", "false", "no", "disabled", "of", "shadow-mode"])
def test_only_shadow_runs_the_verifier_a_value_it_does_not_know_turns_it_off(shadow, monkeypatch, value):
    """A mistyped switch must not send a traveler's words out."""
    trip_workflow, offer = shadow
    monkeypatch.setenv("VERIFIER", value)
    assert trip_workflow.verify(_shown_state(offer), _runtime()) == {}
    assert not trip_workflow.VERIFIER_REPORTS.exists()


@pytest.mark.parametrize("value", ["", " Shadow "])
def test_unset_empty_or_shadow_runs_the_verifier(shadow, monkeypatch, value):
    trip_workflow, offer = shadow
    monkeypatch.setenv("VERIFIER", value)
    assert trip_workflow.verify(_shown_state(offer), _runtime())["audit"][0].event_type == "run_verified"


def test_the_run_is_dated_by_its_own_ruling_not_by_when_it_is_verified(shadow, monkeypatch):
    """Midnight passes between the policy check and verify: the report still names the ruling's date."""
    from domain_models import VerificationReport

    trip_workflow, _ = shadow
    group = policy_for(WORKERS["W-1001"], NOW.date(), POLICY_GROUPS)
    ruled_on = dt.date(2026, 11, 10)
    ruling = _record(CTX, "policy_evaluated", subject_id=group.policy_id, policy_effective_from=group.effective_from, rules_fingerprint=group.rules_fingerprint, evaluated_on=ruled_on)
    state = TripState.model_validate(
        {"opened_by": CTX, 
            "messages": [HumanMessage("One-way Vancouver to Toronto on November 17.")],
            "draft": TripDraft(origin="YVR", destination="YYZ", date=dt.date(2026, 11, 17), one_way=True),
            "request": TripRequest(origin="YVR", destination="YYZ", date=dt.date(2026, 11, 17)),
            "search_status": "blocked_by_policy",
            "search_note": "1 offer was blocked by travel policy",
            "audit": [*_record(CTX, "request_captured"), *ruling],
        }
    )
    trip_workflow.verify(state, _runtime())
    report = VerificationReport.model_validate_json(trip_workflow.VERIFIER_REPORTS.read_text())
    assert report.run.evaluated_on == ruled_on and report.run.rules_fingerprint == group.rules_fingerprint

    # A ruling left over from an earlier run on the thread is not this run's: a new intake follows it.
    trip_workflow.VERIFIER_REPORTS.unlink()
    later = state.model_copy(update={"audit": [*state.audit, *_record(CTX, "request_captured")], "search_status": "no_results", "search_note": None})
    trip_workflow.verify(later, _runtime())
    assert VerificationReport.model_validate_json(trip_workflow.VERIFIER_REPORTS.read_text()).run.evaluated_on == NOW.date()


def test_a_report_that_cannot_be_stored_is_still_a_verified_run(shadow, monkeypatch):
    trip_workflow, offer = shadow

    def full_disk(report):
        raise OSError("no space left")

    monkeypatch.setattr(trip_workflow, "_store", full_disk)
    detail = dict(trip_workflow.verify(_shown_state(offer), _runtime())["audit"][0].detail)
    assert (detail["clean"], detail["stored"]) == ("True", "False")


def test_a_fault_is_logged_without_the_words_it_was_about(shadow, monkeypatch, caplog):
    trip_workflow, offer = shadow

    def broken(*args, **kwargs):
        raise ValueError("One-way Vancouver to Toronto on November 17.")  # an error that quotes the traveler

    monkeypatch.setattr(trip_workflow, "verify_run", broken)
    with caplog.at_level("ERROR"):
        trip_workflow.verify(_shown_state(offer), _runtime())
    assert "verifier failed: ValueError" in caplog.text and "Vancouver" not in caplog.text


def test_a_draft_with_nothing_stated_survives_the_servers_read_path():
    empty = TripDraft(destination="YYZ")
    assert TripState.model_validate({"opened_by": CTX, "messages": [], "draft": _as_the_server_reads_it(empty)}).draft == empty


# ------------------------------------------------------------ the model returns no draft
def _intake_with(monkeypatch, extractor) -> dict:
    import trip_workflow

    monkeypatch.setattr(trip_workflow, "_now", lambda: NOW)
    monkeypatch.setattr(trip_workflow, "extractor", extractor)
    state = TripState.model_validate(
        {"opened_by": CTX, "messages": [HumanMessage("Vancouver to Toronto on December 8, back December 11."), HumanMessage("Make that for 3 people.")]}
    )
    return trip_workflow.intake(state, _runtime())


def test_a_model_that_returns_no_draft_asks_the_traveler_to_restate_and_does_not_crash(monkeypatch):
    """Seen in Studio: two traveler messages in a row, and the model wrote its tool call as text.
    with_structured_output then returns None, which used to reach finalize and raise."""
    import trip_workflow

    class NoToolCall:
        def invoke(self, messages):
            return None

    update = _intake_with(monkeypatch, NoToolCall())
    assert update["request"] is None and update["problems"] == [trip_workflow.UNREAD]
    assert update["draft"] == TripDraft()
    assert update["audit"][0].event_type == "clarification_requested"

    said = trip_workflow.clarify(TripState.model_validate({"opened_by": CTX, "messages": [], "problems": update["problems"]}), _runtime())["messages"][0].content
    assert said == f"Before I search, I need: {trip_workflow.UNREAD}."
    assert said.startswith("Before I search, I need: your request again in one message")
    assert "origin" not in said  # it does not claim the traveler left anything out


def test_a_draft_the_schema_refuses_is_handled_the_same_way(monkeypatch):
    """The failure is produced by LangChain's own tool parser, the one structured output uses, so
    this test follows whatever exception it really raises."""
    import trip_workflow
    from langchain_core.exceptions import OutputParserException
    from langchain_core.messages import AIMessage
    from langchain_core.output_parsers.openai_tools import PydanticToolsParser

    class StrayField:
        def invoke(self, messages):
            call = AIMessage("", tool_calls=[{"name": "TripDraft", "id": "1", "args": {"origin": "YVR", "passengers": 3}}])
            return PydanticToolsParser(tools=[TripDraft], first_tool_only=True).invoke(call)

    assert _intake_with(monkeypatch, StrayField())["problems"] == [trip_workflow.UNREAD]

    class Unparseable:
        def invoke(self, messages):
            raise OutputParserException("not JSON")

    assert _intake_with(monkeypatch, Unparseable())["problems"] == [trip_workflow.UNREAD]


def test_a_run_whose_request_could_not_be_read_is_still_verified(shadow):
    from domain_models import VerificationReport

    trip_workflow, _ = shadow
    state = TripState.model_validate({"opened_by": CTX, "messages": [HumanMessage("Vancouver to Toronto.")], "draft": TripDraft(), "problems": [trip_workflow.UNREAD]})
    (event,) = trip_workflow.verify(state, _runtime())["audit"]
    report = VerificationReport.model_validate_json(trip_workflow.VERIFIER_REPORTS.read_text())
    assert event.event_type == "run_verified" and report.run.status == "needs_input"
    assert report.expected == (("right_policy", "run"),)  # nothing was reported missing, so nothing more to judge
