"""The trip service: everything a client may do with a trip, and nothing else.

    open a trip · list my trips · look at one · send it a message · answer what it is waiting for

This is the application layer between the web API (api.py) and the graph (trip_workflow.py). It
does for our own runtime what the LangGraph server and server_auth.py do for a served graph:

  who may do what    from the store of record's trip row: a trip is found only by its
                     participants, only its owner sends it messages
  one run at a time  a trip is held for the length of a run (records.run_lock)
  the run's context  built here from who a verified token says is calling, never from a request
  what a run may be  a message, or an answer to the pause the trip is waiting at. There is no way
                     to send a state update, a jump to a node, an earlier checkpoint or another
                     graph, because nothing here takes one
  every step saved   each run is made with durability="sync"
  the audit trail    copied from the thread into the store of record before and after every run

Callers pass a CallerIdentity that api.py made from a verified token.
"""

import datetime as dt
import logging
import uuid
from collections.abc import Callable, Iterable
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from approval import participants_for
from domain_models import CallerContext, CallerIdentity, ApprovalRecord, ConversationTurn, FlightOption, TripList, TripRecord, TripView, Viewer
from records import RecordConflict, TripRecords
from seed import WORKERS, worker_in

logger = logging.getLogger(__name__)

MAX_MESSAGE_CHARACTERS = 4000
_WAITING_FOR = {"select_offer": "pick", "approve_trip": "approval"}
_REFUSALS = ("offer_selection_refused", "approval_decision_refused")  # the graph's way of saying "that answer does not count"


class NotFound(Exception):
    """No such trip, or not one the caller takes part in. The same answer for both: a caller is
    not told whether a trip they may not see exists."""


class Forbidden(Exception):
    """The caller takes part in the trip but may not do this (only its owner sends it messages)."""


class Busy(Exception):
    """Another run is in progress on this trip. Try again when it has finished."""


class NotWaiting(Exception):
    """An answer was sent, but the trip is not waiting for one, or not for that one."""


class InvalidRequest(ValueError):
    """What the caller sent is not something this service accepts. Its message is written here,
    for the caller: it never repeats what was sent."""


def display_names(tenant_id: str, ids: Iterable[str]) -> dict[str, str]:
    """A display name for each worker id, from that tenant's workers only. An id with no name
    here (another tenant's, or unknown) maps to itself, so nothing about it is revealed.
    SHORTCUT: reads the seed table. Real fix: a Workday worker directory adapter behind a Protocol."""
    return {i: WORKERS[i].name if i in WORKERS and WORKERS[i].tenant_id == tenant_id else i for i in ids}


def _approval_ids(approval: ApprovalRecord) -> set[str]:
    ids = {*approval.request.approver_ids, approval.request.traveler_id}
    if approval.decision:
        ids.add(approval.decision.approver_id)
    return ids


class TripService:
    def __init__(self, graph: Any, records: TripRecords, now: Callable[[], dt.datetime] | None = None):
        """`graph` is the compiled workflow with a checkpointer (trip_workflow.build_graph)."""
        self._graph, self._records = graph, records
        self._now = now or (lambda: dt.datetime.now(dt.UTC))

    # ------------------------------------------------------------ reading
    def open_trip(self, caller: CallerIdentity) -> TripView:
        """A new, empty trip for the caller. Its id is random, and is also its thread's id."""
        worker = worker_in(caller.tenant_id, caller.worker_id)
        now = self._now()
        trip = TripRecord(
            tenant_id=caller.tenant_id,
            trip_id=f"trip_{uuid.uuid4().hex}",
            owner_id=caller.worker_id,
            participants=participants_for(worker, now),
            created_at=now,
        )
        return self._view(self._records.open_trip(trip))

    def trips(self, caller: CallerIdentity) -> tuple[TripRecord, ...]:
        """The trips the caller takes part in: their own, and those they could be asked to approve."""
        return self._records.trips_for(caller.tenant_id, caller.worker_id)

    def me(self, caller: CallerIdentity) -> Viewer:
        return Viewer(worker_id=caller.worker_id, name=display_names(caller.tenant_id, [caller.worker_id])[caller.worker_id])

    def trip_list(self, caller: CallerIdentity) -> TripList:
        trips = self.trips(caller)
        waiting = self._records.pending_approvals(caller.tenant_id, caller.worker_id)
        ids = {caller.worker_id}
        for t in trips:
            ids |= {t.owner_id, *t.participants}
        for a in waiting:
            ids |= _approval_ids(a)
        return TripList(trips=trips, waiting_for_my_approval=waiting, names=display_names(caller.tenant_id, sorted(ids)))

    def view(self, caller: CallerIdentity, trip_id: str) -> TripView:
        return self._view(self._trip(caller, trip_id))

    # ------------------------------------------------------------ the two things a client may send
    def send_message(self, caller: CallerIdentity, trip_id: str, text: str) -> TripView:
        """The traveler says something. Only the trip's owner may."""
        trip = self._trip(caller, trip_id)
        if caller.worker_id != trip.owner_id:
            raise Forbidden("only the traveler whose trip this is can send it a message")
        if not isinstance(text, str) or not text.strip() or len(text) > MAX_MESSAGE_CHARACTERS:
            raise InvalidRequest(f"a message is text of 1 to {MAX_MESSAGE_CHARACTERS} characters")
        if "\x00" in text:
            raise InvalidRequest("a message cannot hold a NUL character")
        return self._run(caller, trip, {"messages": [HumanMessage(text)]})

    def answer(self, caller: CallerIdentity, trip_id: str, pause_id: str, answer: Any) -> TripView:
        """An answer to the pause the trip is waiting at: the traveler's pick, or an approver's
        yes or no. Any participant may send one; whether it counts is the graph's and the
        store's to decide (only the traveler picks, only an approver approves). An answer the graph
        refuses raises InvalidRequest with the graph's reason; the trip waits again at a new pause."""
        trip = self._trip(caller, trip_id)
        if answer is None:
            raise InvalidRequest("an answer is required")
        return self._run(caller, trip, Command(resume=answer), answering=pause_id)

    # ------------------------------------------------------------ inside
    def _trip(self, caller: CallerIdentity, trip_id: str) -> TripRecord:
        trip = self._records.trip(caller.tenant_id, trip_id)
        if trip is None or caller.worker_id not in trip.participants:
            raise NotFound(trip_id)
        return trip

    @staticmethod
    def _config(trip: TripRecord) -> dict:
        # metadata lands on the trace, so runs can be filtered by tenant. Set here, not by a client.
        return {"configurable": {"thread_id": trip.trip_id}, "metadata": {"tenant_id": trip.tenant_id}}

    def _run(self, caller: CallerIdentity, trip: TripRecord, what: Any, answering: str | None = None) -> TripView:
        with self._records.run_lock(trip.tenant_id, trip.trip_id) as mine:
            if not mine:
                raise Busy(trip.trip_id)
            config = self._config(trip)
            self._relay(trip)  # anything an earlier run left unrecorded goes in first
            if answering is not None:
                # LangGraph treats a resume on a thread that is not paused as "run the step that
                # failed again", so an answer is only passed on to a pause, and to the one it names.
                pauses = self._graph.get_state(config).interrupts
                if not pauses:
                    raise NotWaiting("the trip is not waiting for an answer")
                if pauses[0].id != answering:
                    raise NotWaiting("the trip is no longer waiting at that pause")
            context = CallerContext(tenant_id=caller.tenant_id, user_id=caller.worker_id, trip_id=trip.trip_id)
            before = len(self._graph.get_state(config).values.get("audit", []))
            try:
                # durability="sync": every step is saved before the next begins, so what a later
                # step puts in the store of record is never ahead of the thread it came from.
                self._graph.invoke(what, config, context=context, durability="sync")
            finally:
                # Whatever the run got as far as recording in the thread is relayed, also when it
                # failed: the steps before the failure happened. A failure here must not hide the
                # run's own.
                try:
                    self._relay(trip)
                except Exception:  # noqa: BLE001
                    logger.exception("the audit trail of trip %s could not be relayed; the next request will try again", trip.trip_id)
            if answering is not None:
                # Raised after the relay, so the refusal is on record. The graph never raises after
                # interrupt(); it records a refusal and waits again, so the events are where to look.
                added = self._graph.get_state(config).values.get("audit", [])[before:]
                for event in added:
                    if event.event_type in _REFUSALS:
                        raise InvalidRequest(dict(event.detail).get("reason", "that answer was refused"))
            return self._view(trip)

    def _relay(self, trip: TripRecord) -> None:
        """Copy the thread's audit events into the store of record. The whole list is sent every
        time and the store checks each position against what it has: identical events are left,
        a different one is a conflict (the trip would have two histories)."""
        events = self._graph.get_state(self._config(trip)).values.get("audit", [])
        recorded = self._records.recorded_events(trip.tenant_id, trip.trip_id)
        if recorded > len(events):
            raise RecordConflict(f"trip {trip.trip_id} has {recorded} events on record and its thread has {len(events)}")
        self._records.append_events(trip.tenant_id, trip.trip_id, 0, events)

    def _view(self, trip: TripRecord) -> TripView:
        state = self._graph.get_state(self._config(trip))
        values = state.values
        turns = tuple(
            ConversationTurn(speaker="traveler" if isinstance(m, HumanMessage) else "assistant", text=m.text)
            for m in values.get("messages", [])
            if isinstance(m, (HumanMessage, AIMessage)) and m.text
        )
        pause = state.interrupts[0] if state.interrupts else None
        kind = pause.value.get("kind") if pause is not None and isinstance(pause.value, dict) else None
        approvals = self._records.approvals_for_trip(trip.tenant_id, trip.trip_id)
        # A thread with a next step and no pause is either part-way through a run right now, or
        # was left there by a run that failed. The run lock tells them apart: it is asked for an
        # instant, and only in this case.
        unfinished = bool(state.next) and pause is None
        busy = False
        if unfinished:
            with self._records.run_lock(trip.tenant_id, trip.trip_id) as free:
                busy = not free
        approval = approvals[-1] if approvals else None  # from the store of record, not the thread
        ids = {trip.owner_id, *trip.participants} | (_approval_ids(approval) if approval else set())
        return TripView(
            trip_id=trip.trip_id,
            owner_id=trip.owner_id,
            participants=trip.participants,
            created_at=trip.created_at,
            names=display_names(trip.tenant_id, sorted(ids)),
            messages=turns,
            options=tuple(FlightOption.from_offer(o, v) for o, v in zip(values.get("offers", []), values.get("verdicts", []))),
            waiting_for=_WAITING_FOR.get(kind),
            pause_id=pause.id if pause is not None else None,
            approval=approval,
            busy=busy,
            failed=unfinished and not busy,
        )
