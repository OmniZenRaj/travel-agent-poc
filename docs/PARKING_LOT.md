# Parking Lot

Good ideas that are not on the critical path yet. Add freely; pull one in only when the main plan is on track.

| Added | Idea | Why it matters | When |
|---|---|---|---|
| 2026-11-08 | Bulk / group logistics (Costco-style) | Room blocks, negotiated rates, cutoff dates for the $30K event = WOC at group scale | Design §6 (events) |
| 2026-11-08 | Plan-then-WOC solver | Brute force for POC; OR-Tools CP-SAT / MILP at real scale | After POC |
| 2026-11-08 | Embeddings for fuzzy preferences | Score venues/hotels on "quiet, walkable"; hotel de-dup across suppliers | Phase 2 |
| 2026-11-09 | Pydantic -> OpenAPI -> generated TS types | Shared contract Python <-> React (openapi-typescript / orval; Django Ninja or DRF + drf-spectacular) | React days (Nov 13-14) |
| 2026-11-09 | SQLModel vs Django ORM + Ninja schemas | Team uses Django; DB model and API model usually kept separate | Ask team |
| 2026-11-09 | Duffel paging (`meta.after`) | Adapter reads first 20 offers only (`# SHORTCUT` in vendors.py) | Before demo |
| 2026-11-09 | FX conversion | Duffel returns USD; budgets likely CAD; adapter skips other currencies (`# SHORTCUT`) | Policy/budget day |
| 2026-11-09 | Bedrock or LLM gateway | One-line swap in `get_model()`; wait to learn what the team uses | Week 1 at Workday |
| 2026-11-09 | Prompt caching | Long system prompt + tool defs; usage showed cache_read 0 | After graph works |
| 2026-11-09 | Talking points added in diagram v2 (from JobHunt design review) | Idempotency key = approval snapshot id + outbox/reconcile; prompt injection (untrusted traveler/vendor text, code gate for booking); Workday as system of record (approvals via business processes, budgets from Financials); per-trip token budget + degraded mode / handoff to travel admin. Strongest for Anmol: Workday as system of record | Explain on Nov 15 review; build idempotency on WOC day |
| 2026-11-09 | WOC one-pager | Ranjit writes, from lumber logistics experience; Claude reviews | Any evening |
| 2026-11-11 | Cabin class policy (business / first) | Requirement not in design v2. Adapter + `TripRequest` now carry `cabin`; missing rule: allowed cabin by traveler level + flight duration, over-policy ask -> downgrade or exception approval (`# SHORTCUT` in day1.py). Add to diagram + DESIGN.md policy section | Policy/budget day |

## Questions for Anmol (week 1)
- Model access: Bedrock, internal gateway, or direct?
- How does the team handle NDC offer expiry, holds and audit trails today?
- API contract tooling: DRF + drf-spectacular or Django Ninja? Generated TS types?
- What do they use with React for server state (React Query, etc.)?
