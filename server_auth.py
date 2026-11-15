"""Who is calling the LangGraph server, and what they may do. The server runs this before it
touches a thread or starts a run (langgraph.auth.json: "auth": {"path": "./server_auth.py:auth"}).

This is the security boundary. The checks inside the graph (trip_workflow.py) are a second line:
graph state can be rewritten by anyone the server lets write it, so the server must not.

  - authenticate: a signed, short-lived bearer token says which worker in which tenant is calling.
  - Everything is refused unless a handler below allows it.
  - A thread belongs to the worker who created it. The server writes its metadata (tenant, owner,
    participants, trip id); a client's metadata is dropped.
  - A run is allowed in two shapes only: a message from the owner, or an answer to a pause from a
    participant. The server builds the run's context from the token and the thread.
  - A client must send an answer with multitask_strategy="reject" (the server's default, enqueue,
    is refused for answers), and cannot use a route that creates its thread through the run.

Checked against langgraph-api 0.18.0 and langgraph-sdk 0.4.12 on 2026-11-14, on a running server.

SHORTCUT: tokens are signed with a secret both sides hold, and are minted by a script
(mint_token.py). Real fix: tokens from an identity provider, verified with its public keys
(Workday: OAuth with the tenant alias). There is no refresh and no revocation: a token is good
until it expires.
"""

import datetime as dt
import logging
import os
from typing import Any, Literal

import jwt
from langgraph_sdk import Auth

from approval import approvers_for
from domain_models import CallerIdentity
from policy import policy_for
from seed import POLICY_GROUPS, worker_in

logger = logging.getLogger(__name__)

SECRET_VARIABLE = "AUTH_TOKEN_SECRET"
MIN_SECRET_BYTES = 32  # HS256 wants a key at least as long as its hash
ALGORITHM = "HS256"
ISSUER = "travelagent-dev"
AUDIENCE = "travelagent-langgraph"
MAX_LIFETIME = dt.timedelta(minutes=60)  # the length of a Workday delegate token
CLOCK_LEEWAY = dt.timedelta(seconds=5)  # two hosts' clocks are never exactly together
REQUIRED_CLAIMS = ("sub", "tenant_id", "iat", "exp", "iss", "aud")

auth = Auth()


# ------------------------------------------------------------ who is calling
class TokenRefused(Exception):
    """Why a token was not accepted. For the log only: the caller is told nothing but 401."""


def caller_from_token(token: str, secret: str) -> CallerIdentity:
    """The worker a token names, once everything about the token has been checked.
    Raises TokenRefused for any token that is not exactly right; never returns a guess."""
    if len(secret.encode()) < MIN_SECRET_BYTES:
        raise TokenRefused(f"{SECRET_VARIABLE} is missing or shorter than {MIN_SECRET_BYTES} bytes")
    try:
        claims = jwt.decode(
            token,
            secret,
            algorithms=[ALGORITHM],  # one algorithm, named here: never the one the token asks for
            audience=AUDIENCE,
            issuer=ISSUER,
            options={"require": list(REQUIRED_CLAIMS)},
            leeway=CLOCK_LEEWAY,
        )
    except jwt.PyJWTError as e:
        raise TokenRefused(type(e).__name__) from e
    tenant_id, worker_id, issued, expires = claims["tenant_id"], claims["sub"], claims["iat"], claims["exp"]
    if not isinstance(tenant_id, str) or not isinstance(worker_id, str):
        raise TokenRefused("tenant_id and sub must be text")
    if not isinstance(issued, (int, float)) or not isinstance(expires, (int, float)) or isinstance(issued, bool) or isinstance(expires, bool):
        raise TokenRefused("iat and exp must be numbers")
    if expires - issued > MAX_LIFETIME.total_seconds():
        raise TokenRefused("lifetime is longer than allowed")
    try:
        worker_in(tenant_id, worker_id)  # a token for a worker who is not in that tenant names nobody
    except LookupError as e:
        raise TokenRefused("no such worker in that tenant") from e
    return CallerIdentity(tenant_id=tenant_id, worker_id=worker_id)


def mint(identity: CallerIdentity, secret: str, lifetime: dt.timedelta = MAX_LIFETIME, now: dt.datetime | None = None) -> str:
    """A token for one worker. For mint_token.py and the tests; a real deployment never mints."""
    if len(secret.encode()) < MIN_SECRET_BYTES:
        raise ValueError(f"{SECRET_VARIABLE} is missing or shorter than {MIN_SECRET_BYTES} bytes")
    issued = now or dt.datetime.now(dt.UTC)
    claims = {"sub": identity.worker_id, "tenant_id": identity.tenant_id, "iat": issued, "exp": issued + lifetime, "iss": ISSUER, "aud": AUDIENCE}
    return jwt.encode(claims, secret, algorithm=ALGORITHM)


_UNAUTHORIZED = Auth.exceptions.HTTPException(status_code=401, detail="Not authenticated")


@auth.authenticate
async def authenticate(authorization: str | None) -> Auth.types.MinimalUserDict:
    """Every request. A missing secret refuses everyone: the server never falls back to open."""
    scheme, _, token = (authorization or "").partition(" ")
    try:
        if scheme.lower() != "bearer" or not token:
            raise TokenRefused("no bearer token")
        caller = caller_from_token(token.strip(), os.environ.get(SECRET_VARIABLE, ""))
    except TokenRefused as e:
        logger.warning("request refused: %s", e)  # the reason stays here; the caller gets 401 and nothing else
        raise _UNAUTHORIZED from None
    return {
        "identity": f"{caller.tenant_id}:{caller.worker_id}",
        "is_authenticated": True,
        "tenant_id": caller.tenant_id,
        "worker_id": caller.worker_id,
    }


def _caller(ctx: Auth.types.AuthContext) -> CallerIdentity:
    return CallerIdentity(tenant_id=ctx.user["tenant_id"], worker_id=ctx.user["worker_id"])


# ------------------------------------------------------------ what they may do
def _refuse(why: str) -> Auth.exceptions.HTTPException:
    return Auth.exceptions.HTTPException(status_code=403, detail=why)


@auth.on
async def deny(ctx: Auth.types.AuthContext, value: Any) -> bool:
    """Everything not allowed below: updating or deleting a thread (that covers update_state, a
    metadata patch and cancelling a run, and a thread holds its own audit trail), the store, crons,
    and assistants. A run names its graph without needing to read an assistant (seen on a running
    server). A new kind of action in a later server version lands here too.
    SHORTCUT: nobody can cancel a stuck run. Real fix: an operator role."""
    return False


def trip_id_for(thread_id: object) -> str:
    """One thread is one trip, so the trip's id is the thread's."""
    return f"trip_{thread_id}"


def _participants(caller: CallerIdentity) -> list[str]:
    """The caller and the workers who could approve their trip today. Fixed on the thread when it
    is created.
    SHORTCUT: an approver named by a later policy version cannot reach the thread, and the request
    lapses. Real fix: the approval is routed through a Workday business process, not this thread."""
    worker = worker_in(caller.tenant_id, caller.worker_id)
    try:
        group = policy_for(worker, worker.local_date(dt.datetime.now(dt.UTC)), POLICY_GROUPS)
    except LookupError:
        return [caller.worker_id]
    approvers = []
    for approver_id in approvers_for(worker, group):
        try:
            worker_in(caller.tenant_id, approver_id)
        except LookupError:
            continue  # an approver id that is not a worker in this tenant opens nothing
        approvers.append(approver_id)
    return [caller.worker_id, *approvers]


def _owner_only(caller: CallerIdentity) -> dict:
    return {"tenant_id": caller.tenant_id, "owner": caller.worker_id}


def _participant(caller: CallerIdentity) -> dict:
    return {"tenant_id": caller.tenant_id, "participants": {"$contains": caller.worker_id}}


@auth.on.threads.create
async def create_thread(ctx: Auth.types.AuthContext, value: Auth.types.on.threads.create.value) -> bool:
    """Any signed-in worker may open a trip. The server writes all of the thread's metadata."""
    caller = _caller(ctx)
    # Creating a thread under an id that exists, with "do_nothing", hands back the existing thread:
    # a read that never passes the read filter.
    if value.get("if_exists", "raise") != "raise":
        raise _refuse("if_exists must be raise")
    # A copy of a thread arrives here as a bare thread id, with none of what a real creation
    # carries. A copy would be a second thread holding the same pending approval.
    if "metadata" not in value and "if_exists" not in value:
        raise _refuse("copying a thread is not allowed")
    # SHORTCUT: a `ttl` on the request (a thread that deletes itself, audit trail included) is not
    # among what the server shows this handler, so it cannot be refused here. The in-memory server
    # ignores it; a Postgres-backed one may honour it. Real fix: the trail is kept in our own
    # store of record, and ttl is refused in front of the server (a route middleware).
    # The server keeps the dict it handed us, so it is emptied and refilled in place: assigning a
    # new dict to value["metadata"] changes nothing (seen on a running server). Emptied first, so
    # nothing the client sent survives.
    metadata = value.setdefault("metadata", {})
    metadata.clear()
    metadata.update(
        tenant_id=caller.tenant_id,
        owner=caller.worker_id,
        participants=_participants(caller),
        trip_id=trip_id_for(value.get("thread_id")),
    )
    return True


@auth.on.threads.read
async def read_thread(ctx: Auth.types.AuthContext, value: Auth.types.on.threads.read.value) -> dict:
    """A thread, its state, its history and its runs: for its participants."""
    return _participant(_caller(ctx))


@auth.on.threads.search
async def search_threads(ctx: Auth.types.AuthContext, value: Auth.types.on.threads.search.value) -> dict:
    return _participant(_caller(ctx))


# What a run's arguments may hold besides the message or the answer, whatever their value
# (on_disconnect and on_completion among the stream settings: seen on a running server, a client
# that drops its connection does not stop the run).
_HARMLESS_RUN_ARGUMENTS = frozenset({"stream_mode", "subgraphs", "resumable", "checkpoint_during", "durability", "temporary"})
# Arguments the server always passes, which must be empty. Any other name is refused outright.
_MUST_BE_EMPTY_RUN_ARGUMENTS = frozenset({"webhook", "interrupt_before", "interrupt_after", "feedback_keys"})


def _empty(value: object) -> bool:
    """Nothing was asked for. 0 and "" are not empty: for some settings they mean something."""
    return value is None or value is False or (isinstance(value, (dict, list, tuple)) and not value)
# The run's context, which the server builds, and its mirror in config.configurable.
_CONTEXT_KEYS = frozenset({"tenant_id", "user_id", "trip_id"})
# What the server itself puts in config.configurable before this handler runs (langgraph-api
# 0.18.0: models/run.py and validation.RESERVED_CONFIGURABLE_KEYS, which a client may not set).
# The server also copies the client's whole `context` in there, so any other key is the client's.
_SERVER_CONFIGURABLE_KEYS = frozenset(
    {
        "langgraph_auth_user",
        "langgraph_auth_user_id",
        "langgraph_auth_permissions",
        "langgraph_request_id",
        "__context_provided__",
        "__after_seconds__",
        "__request_start_time_ms__",
        # Written by the server itself when OpenTelemetry or Datadog tracing is on.
        "__otel_traceparent__",
        "__otel_tracestate__",
        "__dd_trace_headers__",
    }
)
# Not on that list on purpose: __langsmith_project__ and __langsmith_example_id__ (a client's
# `langsmith_tracer` would choose where the run is traced), and `langsmith-trace`, which the
# server copies in from a request header of that name: a client that sends the header is refused.
# A test compares this list with the server's own list of reserved keys.
_CONFIG_KEYS = frozenset({"configurable"})
_MESSAGE_KEYS = frozenset({"role", "type", "content"})
MAX_MESSAGE_CHARACTERS = 4000
MAX_MESSAGES = 5


def allowed_run(value: dict) -> Literal["message", "answer"]:
    """Which of the two allowed shapes a run request is. Raises a 403 naming the first thing that
    does not belong: the request is checked field by field, and a field this function does not
    know is refused, so a new server feature is closed until someone decides.

      message   input == {"messages": [what a person typed, ...]}, and no command
      answer    command == {"resume": <the answer>}, and no input
    """
    if value.get("thread_id") is None:
        raise _refuse("a run needs a thread")
    if value.get("if_not_exists", "reject") != "reject":
        raise _refuse("if_not_exists must be reject")  # "create" would open a thread through the run
    # "interrupt" and "rollback" cancel or undo a run that is in flight. "enqueue" (the server's
    # default when a client names none) is checked below: it is for the owner's messages only.
    strategy = value.get("multitask_strategy", "reject")
    if strategy not in ("reject", "enqueue"):
        raise _refuse("multitask_strategy must be reject or enqueue")
    if value.get("after_seconds"):
        raise _refuse("after_seconds is not allowed")
    # A run's own metadata is copied onto its checkpoints and its trace. A client's would let it
    # label a run with another tenant or owner there. (The thread's metadata, which decides who
    # may see the thread, is not affected.)
    if value.get("metadata"):
        raise _refuse("metadata is not allowed on a run")
    kwargs = value.get("kwargs") or {}
    if kwargs.get("temporary"):
        raise _refuse("a run needs a thread")
    # Each step is saved as it happens. "exit" would hold every step back until the run ends, and
    # the audit trail lives in those steps.
    if kwargs.get("durability") not in (None, "async", "sync") or kwargs.get("checkpoint_during") is False:
        raise _refuse("durability must be async or sync")
    for name, argument in kwargs.items():
        if name in ("input", "command", "config", "context") or name in _HARMLESS_RUN_ARGUMENTS:
            continue
        if name not in _MUST_BE_EMPTY_RUN_ARGUMENTS or not _empty(argument):
            raise _refuse(f"{name} is not allowed")  # a webhook, a breakpoint, or an argument not known here
    # The run's configuration. By now the server has copied the client's `context` into
    # config.configurable, so a key there that is neither the server's own nor the run context is
    # something the client sent. A checkpoint id among them would start the run from an earlier
    # point of the thread, where an approval that was since cancelled could be answered again.
    # Nothing unknown is let through, checkpoint or not.
    config = kwargs.get("config") or {}
    for name in config:
        if name not in _CONFIG_KEYS and not _empty(config[name]):
            raise _refuse(f"config.{name} is not allowed")
    for name in config.get("configurable") or {}:
        if name not in _SERVER_CONFIGURABLE_KEYS and name not in _CONTEXT_KEYS:
            raise _refuse(f"{name} is not allowed")
    context = kwargs.get("context") or {}
    for name in context:
        if name not in _SERVER_CONFIGURABLE_KEYS and name not in _CONTEXT_KEYS:
            raise _refuse(f"{name} is not allowed")

    message, command = kwargs.get("input"), kwargs.get("command")
    if message is not None and command is not None:
        raise _refuse("send a message or an answer, not both")
    if command is not None:
        if not isinstance(command, dict) or set(command) != {"resume"}:
            raise _refuse("command may hold resume and nothing else")  # no update, no goto
        if command["resume"] is None:
            # An empty command, not an answer. LangGraph fails on it inside its own loop and
            # leaves the thread in error (seen on a running server).
            raise _refuse("command.resume must hold an answer")
        # An answer never waits in a queue: a participant could otherwise stack answers behind a
        # run until the offer expires. With "reject" a second run on a busy thread is refused.
        if strategy != "reject":
            raise _refuse("multitask_strategy must be reject for an answer")
        return "answer"
    if not isinstance(message, dict) or set(message) != {"messages"}:
        raise _refuse("input may hold messages and nothing else")
    said = message["messages"]
    if not isinstance(said, list) or not 1 <= len(said) <= MAX_MESSAGES:
        raise _refuse(f"messages must be a list of 1 to {MAX_MESSAGES} messages")
    for one in said:
        # Only what a person typed: no system or assistant message, no id (an id that exists
        # would replace the message that has it), nothing but text.
        if not isinstance(one, dict) or not set(one) <= _MESSAGE_KEYS or "content" not in one:
            raise _refuse("a message may hold role or type, and content")
        said_by = [one[name] for name in ("role", "type") if name in one]
        if not said_by or any(who not in ("user", "human") for who in said_by):
            raise _refuse("a message must be from the user")
        if not isinstance(one["content"], str) or len(one["content"]) > MAX_MESSAGE_CHARACTERS:
            raise _refuse(f"a message must be text of at most {MAX_MESSAGE_CHARACTERS} characters")
    return "message"


@auth.on.threads.create_run
async def create_run(ctx: Auth.types.AuthContext, value: Auth.types.on.threads.create_run.value) -> dict:
    """A message from the thread's owner, or an answer from one of its participants. The run's
    context is built here, from the token and the thread: whatever the client sent as context is
    replaced, so a node's CallerContext is the server's word and nobody else's."""
    caller = _caller(ctx)
    kind = allowed_run(value)
    theirs = {"tenant_id": caller.tenant_id, "user_id": caller.worker_id, "trip_id": trip_id_for(value["thread_id"])}
    kwargs = value["kwargs"]
    kwargs["context"] = dict(theirs)
    # The server mirrors a client's context into config.configurable; keep the two the same.
    kwargs.setdefault("config", {}).setdefault("configurable", {}).update(theirs)
    return _owner_only(caller) if kind == "message" else _participant(caller)
