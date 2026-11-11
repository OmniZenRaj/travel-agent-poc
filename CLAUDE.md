# TravelAgentPOC

Corporate travel agent POC to learn the Workday Agent Factory stack (LangChain v1, LangGraph, LangSmith, Django, React + TS) and produce a principal-level design. Design source of truth: `docs/travel-agent-system-design.excalidraw` (PDF alongside).

## How we work
- Ranjit types code when he has time and it is worth learning (core LangChain / LangGraph / React concepts). Otherwise Claude writes it (plumbing, config, adapters, scripts) and Ranjit reviews. Don't slow the process down.
- Check current docs before using a new LangChain / LangGraph / LangSmith / Duffel API; they change often. Verify against the installed package version when possible.
- Never commit or print secrets. Keys live only in `.env` (gitignored).

## Engineering conventions
- Production shape from the first version: Pydantic v2 models at every boundary (`model_validate`, `model_dump(mode="json")`), `typing.Protocol` for adapters, no loose dicts crossing module boundaries.
- No mocks where a real or sandbox service exists (Duffel test mode). Seed data only for Workday-owned data (travelers, cost-center budgets, policy).
- Money is `Decimal`, never float, in code that compares or stores prices. Always carry currency.
- Mark deliberate shortcuts in code with `# SHORTCUT:` and a note on the real fix.

## Design principles
- Thin AI layer: the LLM turns requests into structured constraints and explains trade-offs; deterministic code owns money, policy, budget and booking.
- Human approves before any booking (LangGraph `interrupt()` + resume).
- WOC (Windowed Optimistic Commit): quote -> hold -> approve snapshot -> revalidate -> commit. Approval stores an offer hash + expiry (like an ETag); commit is an If-Match that also fails if the window expired; every step has an undo.
- Vendor adapter: one interface per capability; vendors normalize to our models (e.g. Duffel has no price filter, so the adapter sorts by `total_amount` and cuts).
- Policy as config, effective-dated, checked by code.

## Running
- `uv run python <file>` (deactivate the JevZen venv first). Debug with VS Code "Debug current file" (loads `.env`).
