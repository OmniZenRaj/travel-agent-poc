"""The web API: the trip service over HTTP, for the UI and for other services.

    uv run uvicorn api:app --port 8080        # needs DATABASE_URL and AUTH_TOKEN_SECRET (.env)

    POST /trips                     open a trip                          any signed-in worker
    GET  /me                        the signed-in worker, by name
    GET  /trips                     my trips, and approvals waiting for me
    GET  /trips/{id}                one trip                             a participant
    POST /trips/{id}/messages       {"text": "..."}                      its owner
    POST /trips/{id}/answers        {"pause_id": "...", "answer": {...}} a participant
    GET  /healthz                   the database answers

Every request but /healthz carries `Authorization: Bearer <token>` (the same tokens as
server_auth.py; `uv run python mint_token.py W-1001` prints one). This file turns a request into
a call on TripService and its result or refusal into a response. What a caller may do is decided
there and in the store, not here.

Endpoints are plain `def`: FastAPI runs each in a worker thread, so the synchronous graph,
checkpointer and store are used as they are.
SHORTCUT: a request holds its thread for as long as the model takes, and the worker threads are
shared with reads. Real fix: runs on a queue with their own workers, and a streamed reply.
"""

import json
import logging
import os
import sys
from contextlib import asynccontextmanager
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from domain_models import CallerIdentity, Refusal, TripList, TripView, Viewer
from records import RecordConflict, RecordsUnavailable, TripRecords
from server_auth import MIN_SECRET_BYTES, SECRET_VARIABLE, TokenRefused, caller_from_token
from trip_service import MAX_MESSAGE_CHARACTERS, Busy, Forbidden, InvalidRequest, NotFound, NotWaiting, TripService

logger = logging.getLogger(__name__)

MAX_BODY_BYTES = 64 * 1024  # a message is at most a few thousand characters; an answer is smaller
UI_ORIGIN_VARIABLE = "UI_ORIGIN"  # the one web origin allowed to call this API from a browser
DEFAULT_UI_ORIGIN = "http://localhost:5173"


class MessageBody(BaseModel):
    """What the traveler typed. Nothing else is accepted."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARACTERS)


class AnswerBody(BaseModel):
    """An answer to the pause a trip is waiting at: `pause_id` from the trip's view, and the
    answer itself ({"offer_id": ...} for a pick; snapshot_id, offer_fingerprint, approved and an
    optional comment for an approval). The graph and the store check the answer."""

    model_config = ConfigDict(extra="forbid")

    pause_id: str = Field(min_length=1, max_length=200)
    answer: dict[str, Any] = Field(max_length=10)


def service_from_env() -> tuple[TripService, TripRecords]:
    """The service as it runs: thread state and records both in Postgres. Refuses to start with
    no database, a weak signing secret, or a database connection that is more than the
    restricted role. There is no in-memory mode for the service."""
    import db
    import trip_workflow
    from records import PostgresTripRecords

    if len(os.environ.get(SECRET_VARIABLE, "").encode()) < MIN_SECRET_BYTES:
        raise RuntimeError(f"{SECRET_VARIABLE} is missing or shorter than {MIN_SECRET_BYTES} bytes")
    url = db.checked_url("DATABASE_URL")
    problems = db.service_problems(url)
    if problems:
        raise RuntimeError("the database is not ready for the service: " + "; ".join(problems))
    records = PostgresTripRecords(db.records_pool(), db.lock_pool())
    # The graph's own steps use the same store (trip_workflow.get_records reads DATABASE_URL too).
    graph = trip_workflow.build_graph(db.checkpointer(trip_workflow.checkpoint_types()))
    return TripService(graph, records), records


def create_app(service: TripService | None = None, records: TripRecords | None = None, secret: str | None = None) -> FastAPI:
    """The app. With no arguments it builds the real service when it starts (and fails to start
    if it cannot); tests pass a service of their own."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if service is None:
            from dotenv import load_dotenv

            load_dotenv(".env")
            app.state.service, app.state.records = service_from_env()
        else:
            app.state.service, app.state.records = service, records
        yield
        if service is None:
            import db

            db.close_pools()

    app = FastAPI(title="Travel agent", lifespan=lifespan)
    # The UI's own origin, and no other. (The LangGraph dev server answers any origin.)
    origin = os.environ.get(UI_ORIGIN_VARIABLE, "").strip() or DEFAULT_UI_ORIGIN
    app.add_middleware(CORSMiddleware, allow_origins=[origin], allow_methods=["GET", "POST"], allow_headers=["authorization", "content-type"])

    @app.middleware("http")
    async def no_large_bodies(request: Request, call_next):
        """A request body larger than anything this API takes is refused before it is read."""
        declared = request.headers.get("content-length", "0")
        if not declared.isdigit() or int(declared) > MAX_BODY_BYTES:
            return JSONResponse(status_code=413, content={"detail": "The request is too large"})
        return await call_next(request)

    def caller(authorization: Annotated[str | None, Header()] = None) -> CallerIdentity:
        scheme, _, token = (authorization or "").partition(" ")
        try:
            if scheme.lower() != "bearer" or not token:
                raise TokenRefused("no bearer token")
            return caller_from_token(token.strip(), secret if secret is not None else os.environ.get(SECRET_VARIABLE, ""))
        except TokenRefused as e:
            logger.warning("request refused: %s", e)  # the reason stays here
            raise HTTPException(status_code=401, detail="Not authenticated") from None

    Caller = Annotated[CallerIdentity, Depends(caller)]

    def trips_of(request: Request) -> TripService:
        return request.app.state.service

    Service = Annotated[TripService, Depends(trips_of)]

    def refusals(*statuses: int) -> dict[int | str, dict[str, Any]]:
        """The error statuses a route can return, each with the body shape of `Refusal`. Every
        signed-in route can answer 401, 413, 500 and 503; the others are named per route.
        SHORTCUT: declaring 422 with `Refusal` replaces FastAPI's own validation-error shape in the
        schema (a malformed body still gets that shape at runtime: a `detail` list). Real fix: one
        refusal shape for both."""
        return {status: {"model": Refusal} for status in (401, 413, 500, 503, *statuses)}

    @app.post("/trips", status_code=201, responses=refusals())
    def open_trip(who: Caller, service: Service) -> TripView:
        return service.open_trip(who)

    @app.get("/trips", responses=refusals())
    def my_trips(who: Caller, service: Service) -> TripList:
        return service.trip_list(who)

    @app.get("/me", responses=refusals())
    def me(who: Caller, service: Service) -> Viewer:
        return service.me(who)

    @app.get("/trips/{trip_id}", responses=refusals(404))
    def one_trip(trip_id: str, who: Caller, service: Service) -> TripView:
        return service.view(who, trip_id)

    @app.post("/trips/{trip_id}/messages", responses=refusals(403, 404, 409, 422))
    def send_message(trip_id: str, body: MessageBody, who: Caller, service: Service) -> TripView:
        return service.send_message(who, trip_id, body.text)

    @app.post("/trips/{trip_id}/answers", responses=refusals(404, 409, 422))
    def answer(trip_id: str, body: AnswerBody, who: Caller, service: Service) -> TripView:
        return service.answer(who, trip_id, body.pause_id, body.answer)

    @app.get("/healthz", responses={500: {"model": Refusal}, 503: {"model": Refusal}})
    def healthz(request: Request) -> dict[str, str]:
        request.app.state.records.recorded_events("healthcheck", "none")  # a round trip to the store
        return {"status": "ok"}

    def refuse(status: int, detail: str):
        async def handler(request: Request, error: Exception) -> JSONResponse:
            return JSONResponse(status_code=status, content={"detail": detail})

        return handler

    # A refusal says what kind it is and nothing about what is on the other side of it.
    app.add_exception_handler(NotFound, refuse(404, "No such trip"))
    app.add_exception_handler(Forbidden, refuse(403, "Only the traveler whose trip this is can do that"))
    app.add_exception_handler(Busy, refuse(409, "The trip is busy with another request; try again in a moment"))
    app.add_exception_handler(RecordConflict, refuse(409, "The trip's record and its conversation disagree; it needs looking at"))
    app.add_exception_handler(RecordsUnavailable, refuse(503, "The record store cannot be reached; try again in a moment"))

    @app.exception_handler(NotWaiting)
    async def not_waiting(request: Request, error: NotWaiting) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(error)})

    # Only the service's own refusals of what was sent, whose text was written for the caller.
    # Any other error, a ValueError from deep inside included, is a 500 with nothing in it.
    @app.exception_handler(InvalidRequest)
    async def invalid_request(request: Request, error: InvalidRequest) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(error)})

    @app.exception_handler(Exception)
    async def anything_else(request: Request, error: Exception) -> JSONResponse:
        logger.error("request failed: %s", type(error).__name__, exc_info=error)
        return JSONResponse(status_code=500, content={"detail": "Something went wrong"})

    return app


app = create_app()


if __name__ == "__main__":
    if sys.argv[1:] == ["--openapi"]:
        sys.stdout.write(json.dumps(create_app().openapi(), indent=2, sort_keys=True) + "\n")
    else:
        sys.exit("usage: uv run python api.py --openapi > web/openapi.json")
