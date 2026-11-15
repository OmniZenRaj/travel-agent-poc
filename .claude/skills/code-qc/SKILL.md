---
name: code-qc
description: Review code or a diff in TravelAgentPOC for structure, correctness and project conventions. Use before a commit that adds models, tools, graph nodes or policy logic, when Ranjit finishes typing a step, or when he asks for a code review. Use design-spec for a design that is not yet code.
---

# Code QC

Review what was written; do not rewrite it. When Ranjit typed the code, report findings and let
him fix them, since typing it is how he is learning it.

1. **Scope.** Default is the uncommitted diff (`git diff` plus untracked files). Leave unrelated
   changes out of the review.
2. **Run the checks.** `uv run pytest -q`; for UI changes also `npm run build` and `npm run lint`
   in `web/`. Report the real output. Do not claim something works from reading it.
3. **Structure pass.** Answer the structure questions in
   [../design-spec/checklist.md](../design-spec/checklist.md) for the changed code, then the detail
   list. Read the callers, not only the diff.
4. **Conventions.** Check against `CLAUDE.md`: Pydantic at every boundary, `Protocol` for adapters,
   no loose dicts across modules, no mocks where a sandbox exists, `Decimal` money with currency,
   Canvas Kit for UI.
5. **Independent read (when asked, or for money, policy, approval or booking code).** Launch the
   `quality-control-enforcer` agent with the file paths and the checklist. Give it the code, not
   your conclusions.
6. **Report** in the checklist's reporting format. Separate problems the change introduced from
   ones that were already there.
