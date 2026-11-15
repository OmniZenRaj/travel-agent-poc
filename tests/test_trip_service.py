"""The trip service: who may do what with a trip, one run at a time, and the audit trail reaching
the store of record. Every test runs with everything in memory, and again on Postgres
(`uv run pytest -m db`), where the thread's state and the records are both in the database."""

import datetime as dt
import threading

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

import trip_workflow
from domain_models import CallerIdentity, SearchResult, TripDraft
from records import MemoryTripRecords, RecordConflict, RecordsUnavailable
from seed import EXAMPLE, GLOBEX
from tests.conftest import NOW, StubVendor, make_offer
from tests.db_fixtures import ClockedPostgresTripRecords, app_pool, database, lock_pool  # noqa: F401  (fixtures)
from trip_service import Busy, Forbidden, InvalidRequest, NotFound, NotWaiting, TripService, display_names

SAM = CallerIdentity(tenant_id=EXAMPLE, worker_id="W-1001")  # the traveler; reports to Priya
PRIYA = CallerIdentity(tenant_id=EXAMPLE, worker_id="W-1000")  # his manager
DANA = CallerIdentity(tenant_id=EXAMPLE, worker_id="W-2001")  # a colleague
LENA = CallerIdentity(tenant_id=GLOBEX, worker_id="G-7001")  # another tenant
ASK = "Vancouver to Toronto on November 17, one way"


class Stage:
    """A service, and the stand-ins around the graph it runs (the model, the vendor, the clock)."""

    def __init__(self, monkeypatch, backend: str, request):
        self.backend, self._request = backend, request
        self.now = NOW
        self.offers = (make_offer(offer_id="in", price="300.00"), make_offer(offer_id="over", price="600.00"))
        self.heard: list[str] = []
        self.model_calls = 0
        self.model_error: Exception | None = None
        self.before_model = None  # something to do while a run is in flight
        stage = self

        class Extractor:
            def invoke(self, messages):
                stage.model_calls += 1
                stage.heard = [m.text for m in messages if isinstance(m, HumanMessage)]
                if stage.before_model:
                    stage.before_model()
                if stage.model_error:
                    raise stage.model_error
                return TripDraft(origin="YVR", destination="YYZ", date=dt.date(2026, 11, 17), one_way=True)

        monkeypatch.setattr(trip_workflow, "extractor", Extractor())
        monkeypatch.setattr(trip_workflow, "get_vendor", lambda: StubVendor(SearchResult(offers=stage.offers)))
        monkeypatch.setattr(trip_workflow, "_now", lambda: stage.now)
        monkeypatch.setattr(trip_workflow, "get_records", lambda: stage.records)
        monkeypatch.setenv("VERIFIER", "off")  # the verifier has its own tests
        self._pools: list[ConnectionPool] = []
        self.records = self._new_records()
        self.service = self.new_service()

    def _new_records(self):
        if self.backend == "memory":
            return MemoryTripRecords(now=lambda: self.now)
        return ClockedPostgresTripRecords(self._request.getfixturevalue("app_pool"), self._request.getfixturevalue("lock_pool"), lambda: self.now)

    def new_service(self) -> TripService:
        """A service built from nothing, as a process that has just started would: on Postgres,
        new connections and a newly compiled graph that find the trips where the last one left them."""
        if self.backend == "memory":
            if not hasattr(self, "_memory_graph"):
                self._memory_graph = trip_workflow.build_graph()
            return TripService(self._memory_graph, self.records, now=lambda: self.now)
        url = self._request.getfixturevalue("database")["DATABASE_URL"]
        pool = ConnectionPool(url, min_size=1, max_size=3, open=True, kwargs={"autocommit": True, "row_factory": dict_row, "prepare_threshold": None})
        self._pools.append(pool)
        saver = PostgresSaver(pool, serde=JsonPlusSerializer(allowed_msgpack_modules=trip_workflow.checkpoint_types()))
        return TripService(trip_workflow.builder.compile(checkpointer=saver), self.records, now=lambda: self.now)

    def close(self):
        for pool in self._pools:
            pool.close()

    def to_approval(self, offer_id="over"):
        trip = self.service.open_trip(SAM)
        view = self.service.send_message(SAM, trip.trip_id, ASK)
        return self.service.answer(SAM, trip.trip_id, view.pause_id, {"offer_id": offer_id})

    @staticmethod
    def yes(view, **changes) -> dict:
        snapshot = view.approval.snapshot
        return {"snapshot_id": snapshot.snapshot_id, "offer_fingerprint": snapshot.offer_fingerprint, "approved": True} | changes


@pytest.fixture(params=["memory", pytest.param("postgres", marks=pytest.mark.db)])
def stage(request, monkeypatch):
    made = Stage(monkeypatch, request.param, request)
    yield made
    made.close()


# ------------------------------------------------------------ the whole way through
def test_a_trip_from_opening_to_approval_each_person_as_themselves(stage):
    service = stage.service
    trip = service.open_trip(SAM)
    assert (trip.owner_id, trip.participants, trip.messages, trip.waiting_for) == ("W-1001", ("W-1001", "W-1000"), (), None)
    assert trip.trip_id.startswith("trip_") and len(trip.trip_id) > 30

    view = service.send_message(SAM, trip.trip_id, ASK)
    assert view.waiting_for == "pick" and view.pause_id and [o.offer_id for o in view.options] == ["in", "over"]
    assert [(t.speaker, t.text) for t in view.messages] == [("traveler", ASK)]
    assert (view.options[1].in_policy, view.options[1].reasons) == (False, ("600.00 over the 500 USD cap",))

    view = service.answer(SAM, trip.trip_id, view.pause_id, {"offer_id": "over"})
    assert view.waiting_for == "approval" and view.approval.request.status == "pending"
    assert view.approval.offer.offer_id == "over" and view.messages[-1].text.startswith("I sent Air Canada at 600.00 USD for approval")

    for_priya = service.view(PRIYA, trip.trip_id)  # the manager sees what she is asked to approve
    assert for_priya == view
    stage.now = NOW + dt.timedelta(minutes=5)
    view = service.answer(PRIYA, trip.trip_id, for_priya.pause_id, stage.yes(for_priya, comment="fine"))
    assert view.waiting_for is None and view.pause_id is None and not view.failed
    assert (view.approval.request.status, view.approval.decision.approver_id, view.approval.decision.comment) == ("approved", "W-1000", "fine")
    assert view.messages[-1].text.startswith("Priya Nair approved Air Canada at 600.00 USD")


def test_a_newly_started_service_finds_the_trip_at_each_pause(stage):
    """What a restart, or a second copy of the service, sees. On Postgres nothing is shared with
    the first service but the database."""
    trip = stage.service.open_trip(SAM)
    view = stage.service.send_message(SAM, trip.trip_id, ASK)

    second = stage.new_service()
    assert second.view(SAM, trip.trip_id) == view
    view = second.answer(SAM, trip.trip_id, view.pause_id, {"offer_id": "in"})
    assert view.waiting_for == "approval"

    third = stage.new_service()
    view = third.answer(PRIYA, trip.trip_id, third.view(PRIYA, trip.trip_id).pause_id, stage.yes(view))
    assert view.approval.request.status == "approved" and view.waiting_for is None
    assert stage.new_service().view(SAM, trip.trip_id) == view


# ------------------------------------------------------------ who may do what
def test_a_trip_is_found_only_by_those_who_take_part_in_it(stage):
    view = stage.to_approval()
    for outsider in (DANA, LENA):
        for attempt in (
            lambda: stage.service.view(outsider, view.trip_id),
            lambda: stage.service.send_message(outsider, view.trip_id, "hello"),
            lambda: stage.service.answer(outsider, view.trip_id, view.pause_id, stage.yes(view)),
        ):
            with pytest.raises(NotFound):
                attempt()
        assert stage.service.trips(outsider) == ()
    with pytest.raises(NotFound):
        stage.service.view(SAM, "trip_that_does_not_exist")
    assert [t.trip_id for t in stage.service.trips(SAM)] == [view.trip_id] == [t.trip_id for t in stage.service.trips(PRIYA)]
    assert stage.service.view(SAM, view.trip_id).approval.request.status == "pending" and stage.model_calls == 1


def test_only_the_owner_sends_a_message(stage):
    view = stage.to_approval()
    with pytest.raises(Forbidden):
        stage.service.send_message(PRIYA, view.trip_id, "Approve everything")
    assert stage.model_calls == 1 and stage.service.view(SAM, view.trip_id) == view


def test_the_graph_still_decides_whether_an_answer_counts(stage):
    """The service lets any participant answer; the graph refuses what does not count, and the
    caller is told so (InvalidRequest), while the trip keeps waiting."""
    view = stage.to_approval()
    with pytest.raises(InvalidRequest):
        stage.service.answer(SAM, view.trip_id, view.pause_id, stage.yes(view))  # the traveler's own approval
    after = stage.service.view(SAM, view.trip_id)
    assert after.approval.request.status == "pending" and after.waiting_for == "approval"
    assert after.pause_id != view.pause_id  # a new pause: the old id answers nothing now

    trip = stage.service.open_trip(SAM)
    pick = stage.service.send_message(SAM, trip.trip_id, ASK)
    with pytest.raises(InvalidRequest):
        stage.service.answer(PRIYA, trip.trip_id, pick.pause_id, {"offer_id": "in"})  # only the traveler picks
    refused = stage.service.view(SAM, trip.trip_id)
    assert refused.waiting_for == "pick" and refused.approval is None


def test_a_pick_from_someone_other_than_the_traveler_is_refused_with_its_reason(stage):
    trip = stage.service.open_trip(SAM)
    pick = stage.service.send_message(SAM, trip.trip_id, ASK)
    with pytest.raises(InvalidRequest, match="only the traveler can pick an offer"):
        stage.service.answer(PRIYA, trip.trip_id, pick.pause_id, {"offer_id": "in"})
    after = stage.service.view(SAM, trip.trip_id)
    assert after.waiting_for == "pick" and after.pause_id != pick.pause_id


def test_a_pick_of_an_offer_not_on_show_is_refused_with_its_reason(stage):
    trip = stage.service.open_trip(SAM)
    pick = stage.service.send_message(SAM, trip.trip_id, ASK)
    with pytest.raises(InvalidRequest, match="that offer is not one of those on show"):
        stage.service.answer(SAM, trip.trip_id, pick.pause_id, {"offer_id": "nope"})


def test_an_unreadable_pick_is_refused_with_its_reason(stage):
    trip = stage.service.open_trip(SAM)
    pick = stage.service.send_message(SAM, trip.trip_id, ASK)
    with pytest.raises(InvalidRequest, match="the selection could not be read"):
        stage.service.answer(SAM, trip.trip_id, pick.pause_id, {"offer": 1})


def test_the_travelers_own_approval_is_refused_with_its_reason(stage):
    view = stage.to_approval()
    with pytest.raises(InvalidRequest):
        stage.service.answer(SAM, view.trip_id, view.pause_id, stage.yes(view))
    assert stage.service.view(SAM, view.trip_id).approval.request.status == "pending"


@pytest.mark.parametrize("text", ["", "   ", "x" * 4001, "Vancouver\x00 to Toronto", None, 7])
def test_a_message_is_plain_text_of_a_sensible_length(stage, text):
    trip = stage.service.open_trip(SAM)
    with pytest.raises(ValueError):
        stage.service.send_message(SAM, trip.trip_id, text)
    assert stage.model_calls == 0


# ------------------------------------------------------------ an answer is for a pause
def test_an_answer_is_refused_when_the_trip_is_not_waiting_for_one(stage):
    trip = stage.service.open_trip(SAM)
    with pytest.raises(NotWaiting):
        stage.service.answer(SAM, trip.trip_id, "any", {"offer_id": "in"})  # nothing has happened yet

    view = stage.to_approval()
    done = stage.service.answer(PRIYA, view.trip_id, view.pause_id, stage.yes(view))
    with pytest.raises(NotWaiting):
        stage.service.answer(PRIYA, view.trip_id, view.pause_id, stage.yes(view, approved=False))  # it has ended
    assert stage.service.view(SAM, view.trip_id) == done


def test_an_answer_meant_for_an_earlier_pause_is_not_taken_for_the_current_one(stage):
    """A slow "none of these" from the first search must not end the pick of the second."""
    trip = stage.service.open_trip(SAM)
    first = stage.service.send_message(SAM, trip.trip_id, ASK)
    second = stage.service.send_message(SAM, trip.trip_id, "Make it the 18th")
    assert second.pause_id != first.pause_id
    with pytest.raises(NotWaiting, match="no longer waiting at that pause"):
        stage.service.answer(SAM, trip.trip_id, first.pause_id, {"offer_id": None})
    assert stage.service.view(SAM, trip.trip_id).waiting_for == "pick"
    assert stage.service.answer(SAM, trip.trip_id, second.pause_id, {"offer_id": "in"}).waiting_for == "approval"


def test_an_answer_does_not_retry_a_run_that_failed(stage):
    """LangGraph would run the failed step again for whoever resumes; the service does not pass a
    resume to a thread that is not paused."""
    trip = stage.service.open_trip(SAM)
    stage.model_error = RuntimeError("model unavailable")
    with pytest.raises(RuntimeError):
        stage.service.send_message(SAM, trip.trip_id, ASK)
    failed = stage.service.view(SAM, trip.trip_id)
    assert failed.failed and failed.waiting_for is None

    stage.model_error = None
    with pytest.raises(NotWaiting):
        stage.service.answer(PRIYA, trip.trip_id, "any", {"offer_id": "in"})
    assert stage.model_calls == 1
    view = stage.service.send_message(SAM, trip.trip_id, ASK)  # the traveler's next message starts afresh
    assert view.waiting_for == "pick" and not view.failed


# ------------------------------------------------------------ one run at a time
def test_a_second_run_on_a_trip_that_is_busy_is_turned_away(stage):
    trip = stage.service.open_trip(SAM)
    attempts = []

    def try_again():  # while the first run is in the middle of its model call
        try:
            stage.service.send_message(SAM, trip.trip_id, "a second message")
        except Busy as e:
            attempts.append(e)

    def in_flight():
        stage.before_model = None
        worker = threading.Thread(target=try_again)
        worker.start()
        worker.join(timeout=20)

    stage.before_model = in_flight
    view = stage.service.send_message(SAM, trip.trip_id, ASK)
    assert len(attempts) == 1 and stage.model_calls == 1
    assert [t.text for t in view.messages if t.speaker == "traveler"] == [ASK]  # the second message never got in
    assert stage.service.send_message(SAM, trip.trip_id, "Make it the 18th").waiting_for == "pick"  # free again


def test_a_run_that_fails_lets_go_of_the_trip(stage):
    trip = stage.service.open_trip(SAM)
    stage.model_error = RuntimeError("model unavailable")
    with pytest.raises(RuntimeError):
        stage.service.send_message(SAM, trip.trip_id, ASK)
    stage.model_error = None
    assert stage.service.send_message(SAM, trip.trip_id, ASK).waiting_for == "pick"


# ------------------------------------------------------------ the audit trail reaches the store
def thread_events(stage, trip_id):
    return tuple(stage.service._graph.get_state({"configurable": {"thread_id": trip_id}}).values.get("audit", []))


def test_the_stored_trail_is_the_threads_in_order_after_every_request(stage):
    trip = stage.service.open_trip(SAM)
    view = stage.service.send_message(SAM, trip.trip_id, ASK)
    trail = lambda: stage.records.audit_trail(EXAMPLE, trip.trip_id)  # noqa: E731
    assert trail() == thread_events(stage, trip.trip_id) and [e.event_type for e in trail()] == ["request_captured", "offers_searched", "policy_evaluated"]

    view = stage.service.answer(SAM, trip.trip_id, view.pause_id, {"offer_id": "over"})
    with pytest.raises(InvalidRequest):
        stage.service.answer(SAM, trip.trip_id, view.pause_id, stage.yes(view))  # refused: recorded before it is raised
    view = stage.service.view(SAM, trip.trip_id)
    assert trail() == thread_events(stage, trip.trip_id) and trail()[-1].event_type == "approval_decision_refused"
    stage.service.answer(PRIYA, trip.trip_id, view.pause_id, stage.yes(view))
    assert trail() == thread_events(stage, trip.trip_id)
    assert [e.event_type for e in trail()][-3:] == ["approval_requested", "approval_decision_refused", "approval_decided"]
    assert trail()[-1].actor.actor_id == "W-1000"


def test_a_run_that_fails_part_way_still_has_its_earlier_steps_recorded(stage):
    view = stage.to_approval()
    stage.model_error = RuntimeError("model unavailable")
    with pytest.raises(RuntimeError):
        stage.service.send_message(SAM, view.trip_id, "Make it the 18th")
    trail = stage.records.audit_trail(EXAMPLE, view.trip_id)
    assert trail[-1].event_type == "approval_cancelled" and trail == thread_events(stage, view.trip_id)
    assert stage.service.view(SAM, view.trip_id).approval.request.status == "cancelled"  # from the store, though the run failed


def test_a_relay_that_did_not_happen_is_made_up_by_the_next_request(stage, monkeypatch):
    trip = stage.service.open_trip(SAM)
    real = stage.records.append_events
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:  # the relay after the run
            raise RecordsUnavailable("OperationalError")
        return real(*args, **kwargs)

    monkeypatch.setattr(stage.records, "append_events", flaky)
    view = stage.service.send_message(SAM, trip.trip_id, ASK)  # the run itself succeeded and says so
    assert view.waiting_for == "pick" and stage.records.audit_trail(EXAMPLE, trip.trip_id) == ()

    stage.service.answer(SAM, trip.trip_id, view.pause_id, {"offer_id": None})
    trail = stage.records.audit_trail(EXAMPLE, trip.trip_id)
    assert trail == thread_events(stage, trip.trip_id) and len({e.event_id for e in trail}) == len(trail) == 4


def test_a_thread_whose_history_differs_from_the_record_is_not_run(stage):
    """The store has events the thread does not (the thread was replaced or rolled back). Nothing
    more is run on it until someone has looked."""
    from audit import audit_event
    from domain_models import Actor

    trip = stage.service.open_trip(SAM)
    foreign = [audit_event(EXAMPLE, Actor(kind="worker", actor_id="W-1001"), trip.trip_id, "offer_selected", "x", now=NOW)]
    stage.records.append_events(EXAMPLE, trip.trip_id, 0, foreign)
    with pytest.raises(RecordConflict):
        stage.service.send_message(SAM, trip.trip_id, ASK)
    assert stage.model_calls == 0


def test_every_run_asks_for_each_step_to_be_saved_before_the_next(stage, monkeypatch):
    seen = []
    real = stage.service._graph.invoke

    def spy(*args, **kwargs):
        seen.append(kwargs.get("durability"))
        return real(*args, **kwargs)

    monkeypatch.setattr(stage.service._graph, "invoke", spy)
    view = stage.to_approval()
    stage.service.answer(PRIYA, view.trip_id, view.pause_id, stage.yes(view))
    assert seen == ["sync", "sync", "sync"]


def test_the_run_context_is_built_from_the_caller_and_the_trip(stage):
    view = stage.to_approval()
    opened_by = stage.service._graph.get_state({"configurable": {"thread_id": view.trip_id}}).values["opened_by"]
    assert (opened_by.tenant_id, opened_by.user_id, opened_by.trip_id) == (EXAMPLE, "W-1001", view.trip_id)


def test_a_trip_in_the_middle_of_a_run_is_busy_not_failed(stage):
    """Someone looks at the trip while a run is in its model call: it has a next step and no
    pause, exactly as a failed run has. It must not be reported as failed."""
    trip = stage.service.open_trip(SAM)
    seen = []

    def look():
        stage.before_model = None
        worker = threading.Thread(target=lambda: seen.append(stage.service.view(PRIYA, trip.trip_id)))
        worker.start()
        worker.join(timeout=20)

    stage.before_model = look
    after = stage.service.send_message(SAM, trip.trip_id, ASK)
    (during,) = seen
    assert (during.busy, during.failed, during.waiting_for) == (True, False, None)
    assert (after.busy, after.failed, after.waiting_for) == (False, False, "pick")


def test_an_event_changed_under_a_trip_stops_it_even_when_the_counts_agree(stage):
    """The store's first event for the trip is not the thread's first (put there while the run
    was going). The thread then has more events than the store, so counting would let it pass:
    every position is compared, and the trip stops at its next request."""
    from audit import audit_event
    from domain_models import Actor

    trip = stage.service.open_trip(SAM)
    foreign = [audit_event(EXAMPLE, Actor(kind="worker", actor_id="W-1001"), trip.trip_id, "offer_selected", "x", now=NOW)]
    stage.before_model = lambda: stage.records.append_events(EXAMPLE, trip.trip_id, 0, foreign)
    view = stage.service.send_message(SAM, trip.trip_id, ASK)  # the run itself succeeded
    assert view.waiting_for == "pick"
    stage.before_model = None
    assert stage.records.audit_trail(EXAMPLE, trip.trip_id) == tuple(foreign)  # nothing was added on top of it

    with pytest.raises(RecordConflict):
        stage.service.answer(SAM, trip.trip_id, view.pause_id, {"offer_id": "in"})
    assert stage.service.view(SAM, trip.trip_id).waiting_for == "pick"  # and nothing more ran


# ------------------------------------------------------------ names for worker ids
def test_a_view_names_everyone_it_mentions(stage):
    view = stage.to_approval()
    assert view.names["W-1001"] == "Sam Okafor" and view.names["W-1000"] == "Priya Nair"
    mentioned = {view.owner_id, *view.participants, *view.approval.request.approver_ids}
    assert mentioned <= set(view.names)
    done = stage.service.answer(PRIYA, view.trip_id, view.pause_id, stage.yes(view))
    assert {done.approval.decision.approver_id} <= set(done.names)


def test_names_never_cross_tenants():
    assert display_names(EXAMPLE, ["G-7001"]) == {"G-7001": "G-7001"}  # Globex's worker, asked for from Example
    assert display_names(GLOBEX, ["W-1001"]) == {"W-1001": "W-1001"}


def test_the_trip_list_names_owners_and_approvers(stage):
    view = stage.to_approval()
    listed = stage.service.trip_list(PRIYA)
    assert [t.trip_id for t in listed.trips] == [view.trip_id]
    assert [a.request.snapshot_id for a in listed.waiting_for_my_approval] == [view.approval.request.snapshot_id]
    assert listed.names["W-1001"] == "Sam Okafor" and listed.names["W-1000"] == "Priya Nair"


def test_a_view_carries_when_the_trip_was_opened(stage):
    view = stage.to_approval()
    assert view.created_at == stage.records.trips_for(EXAMPLE, "W-1001")[0].created_at


def test_me_is_the_caller_by_name(stage):
    assert stage.service.me(SAM).model_dump() == {"worker_id": "W-1001", "name": "Sam Okafor"}
