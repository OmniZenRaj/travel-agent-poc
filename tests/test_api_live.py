"""The whole thing as it runs: the API process on the local Postgres, the real intake model and
Duffel test mode. `uv run pytest -m "live and db" tests/test_api_live.py -s`.

The test starts `uvicorn api:app` on a free port, takes a trip from opening to approval with a
token per person, stops the process half-way and starts another, and then reads the database
directly to see that the trip, the approval, its transitions and the audit trail are there.
"""

import datetime as dt
import os
import pathlib
import socket
import subprocess
import time

import httpx
import psycopg
import pytest
from dotenv import dotenv_values

from domain_models import CallerIdentity
from seed import EXAMPLE
from server_auth import SECRET_VARIABLE, mint
from tests.db_fixtures import database  # noqa: F401  (fixture)

pytestmark = [pytest.mark.live, pytest.mark.db]
REPO = pathlib.Path(__file__).resolve().parent.parent
SETTINGS = {k: v for k, v in dotenv_values(REPO / ".env").items() if v is not None}


class Server:
    def __init__(self):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            self.port = probe.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.process: subprocess.Popen | None = None

    def start(self) -> None:
        # Tracing off, and the verifier off: this test is about the service and the database.
        settings = SETTINGS | {"LANGSMITH_TRACING": "false", "LANGCHAIN_TRACING_V2": "false", "VERIFIER": "off"}
        self.process = subprocess.Popen(
            ["uv", "run", "uvicorn", "api:app", "--port", str(self.port), "--log-level", "warning"],
            cwd=REPO,
            env=os.environ | settings,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for _ in range(120):
            if self.process.poll() is not None:
                pytest.fail(f"the service exited with {self.process.returncode} instead of starting")
            try:
                if httpx.get(f"{self.url}/healthz", timeout=1).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        pytest.fail("the service did not start")

    def stop(self) -> None:
        if self.process is not None:
            self.process.terminate()
            try:
                self.process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.process.kill()
            self.process = None

    def as_(self, worker_id: str) -> httpx.Client:
        token = mint(CallerIdentity(tenant_id=EXAMPLE, worker_id=worker_id), SETTINGS[SECRET_VARIABLE], dt.timedelta(minutes=10))
        return httpx.Client(base_url=self.url, timeout=180, headers={"Authorization": f"Bearer {token}"})


@pytest.fixture
def server(database):
    made = Server()
    made.start()
    yield made
    made.stop()


def test_a_trip_survives_the_service_being_restarted_and_ends_up_in_the_database(server, database):
    sam, priya, dana = server.as_("W-1001"), server.as_("W-1000"), server.as_("W-2001")
    assert httpx.post(f"{server.url}/trips").status_code == 401

    trip_id = sam.post("/trips").json()["trip_id"]
    soon = dt.date.today() + dt.timedelta(days=24)
    view = sam.post(f"/trips/{trip_id}/messages", json={"text": f"Vancouver to Toronto on {soon:%B %d, %Y}, one way."}).json()
    if view.get("waiting_for") != "pick":
        pytest.skip(f"the search did not reach a pick: {view.get('messages', [{}])[-1]}")
    print(f"\n  {len(view['options'])} options; first: {view['options'][0]['airline']} {view['options'][0]['price']}")
    assert dana.get(f"/trips/{trip_id}").status_code == 404

    server.stop()  # the process goes away with the trip waiting for a pick
    server.start()
    assert sam.get(f"/trips/{trip_id}").json() == view  # and a new one finds it as it was

    view = sam.post(f"/trips/{trip_id}/answers", json={"pause_id": view["pause_id"], "answer": {"offer_id": view["options"][0]["offer_id"]}}).json()
    assert view["waiting_for"] == "approval", view["messages"][-1]
    snapshot = view["approval"]["snapshot"]

    server.stop()  # and again, waiting for the approver
    server.start()
    assert [a["snapshot"]["snapshot_id"] for a in priya.get("/trips").json()["waiting_for_my_approval"]] == [snapshot["snapshot_id"]]
    yes = {"snapshot_id": snapshot["snapshot_id"], "offer_fingerprint": snapshot["offer_fingerprint"], "approved": True}
    own = sam.post(f"/trips/{trip_id}/answers", json={"pause_id": view["pause_id"], "answer": yes}).json()
    assert own["approval"]["request"]["status"] == "pending"  # the traveler cannot approve their own trip
    done = priya.post(f"/trips/{trip_id}/answers", json={"pause_id": own["pause_id"], "answer": yes}).json()
    assert done["approval"]["request"]["status"] == "approved" and done["approval"]["decision"]["approver_id"] == "W-1000"
    print(f"  {done['messages'][-1]['text']}")

    # What the database itself now holds, read as the owner role with the tenant set.
    with psycopg.connect(database["DATABASE_OWNER_URL"]) as conn, conn.transaction():
        conn.execute("SELECT set_config('app.tenant_id', %s, true)", (EXAMPLE,))
        assert conn.execute("SELECT owner_id, participants FROM records.trip WHERE trip_id = %s", (trip_id,)).fetchone() == ("W-1001", ["W-1001", "W-1000"])
        status, approver, offer_airline = conn.execute(
            "SELECT status, decision ->> 'approver_id', offer ->> 'airline' FROM records.approval WHERE trip_id = %s", (trip_id,)
        ).fetchone()
        assert (status, approver) == ("approved", "W-1000") and offer_airline
        moves = conn.execute("SELECT from_status, to_status, actor_id FROM records.approval_transition WHERE snapshot_id = %s ORDER BY ordinal", (snapshot["snapshot_id"],)).fetchall()
        assert moves == [(None, "pending", "W-1001"), ("pending", "approved", "W-1000")]
        trail = [row[0] for row in conn.execute("SELECT event_type FROM records.audit_event WHERE trip_id = %s ORDER BY position", (trip_id,))]
        assert trail == ["request_captured", "offers_searched", "policy_evaluated", "offer_selected", "approval_requested", "approval_decision_refused", "approval_decided"]
        checkpoints = conn.execute("SELECT count(*) FROM langgraph.checkpoints WHERE thread_id = %s", (trip_id,)).fetchone()[0]
        assert checkpoints > 5
    print(f"  in the database: 1 trip, 1 approval ({status}), {len(moves)} transitions, {len(trail)} audit events, {checkpoints} checkpoints")
