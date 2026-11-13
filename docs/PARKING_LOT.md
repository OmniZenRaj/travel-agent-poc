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
| 2026-11-12 | Compare CiscoITE web app theming with Canvas tokens | Ranjit built a lot of `data-theme` + CSS-variable theming there by hand. Compare with Canvas's layered tokens (base -> brand -> system, switched by `data-theme="sana-canvas"`); good talking point and a faster way to learn the Canvas model. Repo: `~/DEV/CiscoITE` (ASP.NET MVC 4 + jQuery Mobile, 2014-2017) | First pass done 2026-11-12 in chat; revisit if used as a talking point |
| 2026-11-12 | "UI output is not evidence" (governance line for DESIGN.md) | Anyone can edit the DOM in dev tools and print to PDF, so a screen, screenshot or printout proves nothing. Proof = server-side records with content hashes (approval offer hash, audit claim-check references). Official documents are generated on the server from the stored record and carry a lookup reference; traveler-uploaded receipts are claims to verify against the vendor booking, not facts | DESIGN.md governance section |
| 2026-11-12 | Tenant id in the design (open review finding QC F11) | A Workday customer has several tenants (production, sandbox, implementation), so carry the tenant's id, not the customer's. On every stored record (request, approval, booking, budget reservation, audit); taken from the session, never from the request body or the model; scopes policy, budget and worker lookups; goes in LangSmith trace metadata. AWS enforcement options: silo, pooled role with tenant session tags, Postgres row-level security. Workday passes tenant context as the tenant alias, in the OAuth URLs and a `wd-agent-tenant-alias` header on every Agent Gateway call, and agents are registered per tenant (Workday AI admin guide, Nov 2026) | Done 2026-11-12: diagram v4-v5 and code (`Tenant`, `tenant_id`, tests). Left: unwired models, vendor mode enforcement |
| 2026-11-12 | Agent identity and execution modes (from the Workday AI admin guide) | Workday agents are registered per tenant in the Agent System of Record with their own identity (Agent System User). Delegate mode = acts for the signed-in user (our chat, search, approval, booking). Ambient mode = acts as itself on a trigger (our deadline scheduler, reminders, hold release, reconcile) under a separate, narrow identity. Permission is an intersection: the user may do it AND the agent's skill allows it, checked on every tool call. Audit records By = agent, On behalf of = user. Our `Actor` model already has agent / system kinds and `on_behalf_of` | In diagram v5. Code: with the approval build (skill check before each tool; separate ambient actor for the scheduler) |
| 2026-11-12 | Policy Q&A with sources | Workday's Travel Agent answers travel-policy questions from the company Knowledge Base and links the source articles. We only enforce policy. Small feature: retrieval over policy text, answer with citations. The one real use for the Elasticsearch / OpenSearch deploy item | After the commit gate |

## Todo: build and deploy on the AWS stack Workday's Agent Factory uses
Added 2026-11-12, relayed from the JobHunt session (not verified here). Starts after the POC runs end to end locally; week-one focus stays LangGraph + LangSmith. Ranjit types this code himself. Anything that creates AWS resources or costs money needs his go-ahead at the time.

Team stack per the SDE posting JR-0110488 (read 2026-10-26): Python services (FastAPI / Django / Flask), PostgreSQL, AWS, Docker / Kubernetes, Elasticsearch, LangGraph, models through an AI Model Serving gateway fronting AWS Bedrock and Gemini, "you build it, you run it". Already known from JuriScripta, so no practice needed: ECS Fargate, Terraform, RDS PostgreSQL + pgvector, ALB + ACM, ECR, Secrets Manager, IAM, VPC.

Suggested order (Ranjit decides which to keep):
- [x] 1. Containerize the POC (Dockerfile; runs locally the way it will run in the cloud). Done 2026-11-12 for the `day2.py` script; a long-running API comes next.
- [ ] 2. Deploy to AWS on Kubernetes (EKS), which is new to him. ECS Fargate is the fallback.
- [ ] 3. Call the model through AWS Bedrock (Claude) behind his own small gateway/adapter, mirroring Workday's model-serving-gateway pattern (see the "Bedrock or LLM gateway" row above; swap point is `get_model()`). Partly done 2026-11-12: all models go through Bedrock; Claude on Bedrock still needs account model access.
- [ ] 4. Postgres on RDS for agent state / LangGraph checkpoints.
- [ ] 5. Elasticsearch / OpenSearch, only if the POC has a search need (places, policy text).
- [ ] 6. Observability: CloudWatch logs, metrics and an alarm, alongside LangSmith tracing.
- [ ] 7. S3, SQS and Lambda only where the POC has a real use; not confirmed as part of the team's stack.
- [ ] 8. Infrastructure as code (Terraform), a teardown step and a budget alarm so nothing is left running.

## Questions for Anmol (week 1)
- Model access: Bedrock, internal gateway, or direct?
- How does the team handle NDC offer expiry, holds and audit trails today?
- API contract tooling: DRF + drf-spectacular or Django Ninja? Generated TS types?
- What do they use with React for server state (React Query, etc.)?
- Tenancy: the admin guide shows external agents send the tenant alias in the OAuth URLs and a header on every Agent Gateway call. How do Workday-built agents receive it inside the platform? Is isolation enforced by the platform or by each service (session-tagged IAM, Postgres row-level security, silo per tenant)? Do sandbox tenants get their own agent config and vendor test mode?
- Agent modes: does the Travel Agent run only in delegate mode, or does it also have ambient skills (hold expiry, reminders, reconciliation)? How are the ambient identity's permissions kept narrow?
- Messaging: what does the team use for commands and events (SQS, Kafka/MSK, EventBridge)?
