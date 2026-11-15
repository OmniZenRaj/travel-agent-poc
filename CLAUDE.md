# TravelAgentPOC

Corporate travel agent POC to learn the Workday Agent Factory stack (LangChain v1, LangGraph, LangSmith, Django, React + TS) and produce a principal-level design. Design source of truth: `docs/travel-agent-system-design.excalidraw` (PDF alongside).

## How we work
- Ranjit types code when he has time and it is worth learning (core LangChain / LangGraph / React concepts). Otherwise Claude writes it (plumbing, config, adapters, scripts) and Ranjit reviews. Don't slow the process down.
- From an approved spec Claude writes the code and its tests; Ranjit reviews with a short guide to what matters in each piece (`temp/review-guide.md`). He decides the design, the names and the trade-offs; he types code only when he asks to (tried 2026-11-14: typing step by step taught little, since this code is normally AI-generated).
- Check current docs before using a new LangChain / LangGraph / LangSmith / Duffel API; they change often. Verify against the installed package version when possible.
- Never commit or print secrets. Keys live only in `.env` (gitignored).
- Reviews: `/design-spec` before code for anything touching money, policy, approvals, bookings, tenancy or a tool contract; `/code-qc` on a diff before it is committed. Both start with the structure questions in `.claude/skills/design-spec/checklist.md`. Run those questions on a design before writing code from it.

## Engineering conventions
- Production shape from the first version: Pydantic v2 models at every boundary (`model_validate`, `model_dump(mode="json")`), `typing.Protocol` for adapters, no loose dicts crossing module boundaries.
- No mocks where a real or sandbox service exists (Duffel test mode). Seed data only for Workday-owned data (travelers, cost-center budgets, policy).
- Money is `Decimal`, never float, in code that compares or stores prices. Always carry currency.
- Mark deliberate shortcuts in code with `# SHORTCUT:` and a note on the real fix.

## Design principles
- Thin AI layer: the LLM turns requests into structured constraints and explains trade-offs; deterministic code owns money, policy, budget and booking.
- Human approves before any booking (LangGraph `interrupt()` + resume).
- WOC (Windowed Optimistic Commit): quote -> hold -> approve snapshot -> revalidate -> commit. Approval stores the offer's fingerprint (a hash of its content) + expiry (like an ETag); commit is an If-Match that also fails if the window expired; every step has an undo.
- Vendor adapter: one interface per capability; vendors normalize to our models (e.g. Duffel has no price filter, so the adapter sorts by `total_amount` and cuts).
- Policy as config, effective-dated, checked by code.

## Running
- `uv run python <file>` (deactivate the JevZen venv first). Debug with VS Code "Debug current file" (loads `.env`).
- `uv run pytest -q` runs the Python tests (`tests/`). Run them before every commit. They use no database and send no traces (`tests/conftest.py` clears both).
- `docker compose up -d` starts the project's Postgres 17 on `127.0.0.1:5433`; `uv run python db.py local-setup` creates its roles, schemas and tables (and generates the passwords and URLs into `.env`). `uv run python db.py migrate` applies new migrations. An applied migration is never edited: add the next numbered file in `db/migrations/`.
- `uv run pytest -m db` runs the database tests against that Postgres (they empty its tables first, and refuse to run against a database that is not on this machine).
- `uv run uvicorn api:app --port 8080` runs the trip service (needs `DATABASE_URL` and `AUTH_TOKEN_SECRET`; it refuses to start without them). `docker compose --profile api up --build` runs it in its container. `uv run python mint_token.py W-1001` prints a token for a seed worker.
- `uv run pytest -m live -s` runs the live tests (real Jev and Duffel test mode; needs `TYPESAFE_API_KEY` in `.env`). They are left out of the default run. `JUDGE_BACKEND=openai_decisions` or `gemini_decisions` in front runs the same cases against that judge (needs `OPENAI_API_KEY` / `GEMINI_API_KEY`); the questions and bands were set for Jev, so a failure there measures the other judge. Run them after changing a judge question, and bump `CATALOGUE_VERSION` in `verifier.py` when you reword one.
- `uv run python verify_cases.py` runs conversations through the real intake model, Duffel and Jev, verifies each run and appends the reports to `temp/verifier/reports.jsonl`.
- `uv run langgraph dev --config langgraph.auth.json` serves `trip_workflow` with authorization on (`server_auth.py`): every request needs `Authorization: Bearer <token>`, and `uv run python mint_token.py W-1001` prints one for a seed worker (signed with `AUTH_TOKEN_SECRET` in `.env`, 60 minutes at most). A client sends an answer to a pause with `multitask_strategy="reject"`, and must not send a `langsmith-trace` header. The plain `langgraph.json` has no authorization and is for Studio on your own machine only: its server lets any web page in your browser call it.
- `uv run pytest -m live tests/test_server_auth_live.py` starts its own secured server and checks what it refuses.
- `uv run langgraph dev` serves the graphs in `langgraph.json` (`trip_workflow`, `agent`) on port 2024 and opens LangSmith Studio in the browser (use Chrome; Safari blocks the local connection). Both graphs need a run context: tenant_id, user_id (the signed-in worker), trip_id.
- `cd web && npm run dev` runs the UI on 5173 against the trip service on 8080 (start both). It has a dev-only sign-in page: the Vite server mints a token for a seed worker with `mint_token.py` (`web/dev/signIn.ts`), so the UI needs the same `.env` and Postgres as the service. `npm run build` (tsc + vite), `npm run lint` (oxlint) and `npm test` (Vitest) must pass before a commit.
- `uv run python api.py --openapi > web/openapi.json` writes the service's OpenAPI contract; `cd web && npm run gen:api` turns it into `web/src/api/schema.d.ts` (the dev, build, lint and test scripts run it first). A Python test fails when the committed `web/openapi.json` is stale: regenerate it after changing an API model.

## Layout
- `domain_models.py`: all Pydantic models, grouped by bounded context. Shared by the graph, adapters and tests. Don't add models elsewhere.
  Every model inherits from one of three bases, never `BaseModel` directly: `BusinessObject` (a record owned by a tenant; carries `tenant_id`), `Fact` (anything else immutable: offers, verdicts, money, rules) and `AgentSchema` (what a language model reads or writes; every field needs a `description`). All three are frozen.
- `intake_chain.py` (was `day1.py`): the intake step by itself, a plain LangChain chain. `trip_workflow.py` (was `day2.py`): the LangGraph workflow: admit -> intake -> clarify or planner -> policy check, then verify, then the approval step (the traveler picks an offer, code builds the approval snapshot, an approver answers). The approval step pauses twice with `interrupt()`; a paused node only reads state above the pause and never raises after it. The served `graph` has no checkpointer (the server supplies one); anything else uses `build_graph()`. `TripState` stays in `trip_workflow.py` because it depends on LangGraph.
- `policy.py`, `seed.py`, `vendors.py`, `trip.py`, `llm.py`: policy check, Workday-owned seed data, Duffel adapter, intake prompt, model factory.
- `travel_tools.py`: the tools an AI agent can call. Each is a core function (plain typed Python, unit-tested) plus a `@tool` contract (name, description, arguments). Tenant and traveler come from `CallerContext` through `ToolRuntime`, never from the model. A tool returns an `AgentSchema` built from internal models by a `from_...` constructor.
- `flight_search.py`: flight search and policy ruling, written once as pure functions; the graph nodes and the flight tool both call it.
- `agent.py`: a small `create_agent` harness that exercises the tools. A test client, not the product.
- `judge.py`: judge models behind one `Judge` Protocol. A judge answers a narrow question with a probability per possible answer, not with text. Three adapters: `JevJudge` (TypeSafe's Jev, the default), `DecisionsJudge` (OpenAI Decisions) and `GeminiJudge` (Gemini Decisions); `JUDGE_BACKEND=jev|openai_decisions|gemini_decisions` in `.env` picks one, and a judge that cannot be built reports "not run", it is never swapped for another. Models are pinned. A judge advises; code decides. Patterns come from `~/DEV/JevZen`.
- `verifier.py`: the run verifier, in shadow mode: it records what it finds and gates nothing. Exact code checks on a finished search (`verify_options`), what the traveler stated against the request (`verify_intake`), and a second reading of four policy rules (`cross_check_policy`). A check that did not run is never a pass: a report is clean only when every expected check ran once and passed. The graph's last node, `verify`, runs it on every run, stores the report (in the store of record when there is a database, else in `temp/verifier/reports.jsonl`) and records a `run_verified` audit event; `VERIFIER=off` skips it.
- `approval.py`: who approves a trip, the snapshot and request they are asked about, and whether an answer counts. Pure functions over the WOC models; the graph nodes call them. Approval only: no hold, revalidation or booking yet.
- `server_auth.py`: the security boundary for a served graph. Who is calling (a signed token), deny by default, who may see a thread (its owner and their approvers, stamped by the server), and the two shapes a run may take (a message from the owner, an answer from a participant). The server builds the run's `CallerContext`. The in-graph checks are a second line.
- `records.py`: the store of record behind one `TripRecords` Protocol: who owns a trip, approvals with their offer and decision, the audit trail, verifier reports. `PostgresTripRecords` and `MemoryTripRecords` pass the same contract tests (`tests/test_records.py`). The store decides: an approver's answer is checked and applied in one transaction (`answer_approval`), and the graph reports what it returned. The database enforces tenancy (row-level security), the allowed status moves, write-once decisions and the append-only trail itself (`db/migrations/0001_records.sql`, `tests/test_db.py`).
- `db.py`: the three database roles and URLs (master for bootstrap, owner for migrations, app for the service), the connection pools, the migration runner and the Postgres checkpointer. A URL for another host must say `sslmode=verify-full`.
- `trip_service.py`: everything a client may do with a trip: open one, list, view, send a message (owner only), answer the pause it is waiting at. It holds the trip for the run, builds the run's `CallerContext` from a verified token and the trip's record, runs the graph with `durability="sync"`, and copies the thread's audit events into the store. `api.py` is the same over HTTP (FastAPI). This is the runtime; the LangGraph dev server is for Studio.
- `audit.py`: the agent's delegate actor (agent on behalf of a traveler, same tenant) and the audit event builder. Every decision node in the graph records one.
- `web/`: Vite + React 19 + TypeScript. Uses npm, not uv.
- `web/openapi.json` is the API contract, generated from the Python models; `web/src/api/` holds the generated `schema.d.ts`, the typed client (`client.ts`), the type aliases the UI imports (`types.ts`) and the TanStack Query keys, queries and writes (`trips.ts`). Nothing mirrors a Python model by hand.
- `docs/`: system design diagram (excalidraw, PDF, PNG). Regeneration steps are in `temp/design-tools/` (gitignored).

## UI
- Build the UI with Workday Canvas Kit (`@workday/canvas-kit-react`), its tokens and the Sana Canvas theme. This is the Workday stack, so don't add another UI library or hand-rolled styling where Canvas Kit has the component.
- Canvas Kit components are the default. Use the Sana Canvas tokens for colour and spacing, not hard-coded values.
- Canvas Kit v16 deprecates style props (`gap="s"`, `margin="zero"`, `padding="l"`) and the `system.space` tokens. Style with `createStyles` + `system.gap` / `system.padding` and pass the class through `cs`. If VS Code shows a strikethrough, read the `@deprecated` note and use the replacement (some live in `@workday/canvas-kit-preview-react`).
