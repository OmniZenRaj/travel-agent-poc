---
name: design-spec
description: Write or review a design spec for TravelAgentPOC before code is written. Use for a new tool, a new model family, a change to the graph, or anything touching money, policy, approvals, bookings or tenancy; also when Ranjit asks to challenge a design. Use code-qc for code that already exists.
---

# Design spec

A short spec, reviewed before code. Trimmed from the JevZen skill of the same name: no issue
tracking, pattern stamps, attestations or version tables. Add those only when they are missed.

## Tier
State the tier and a one-line reason before starting.
- **Critical**: money, policy, budget, approvals, bookings, tenancy, identity, or a tool contract
  another team's agent will call. Gets all three review steps.
- **Standard**: everything else worth a spec. Skips the Codex step.
- **No spec**: plumbing, renames, config. Just do it.

## Write
One file, `temp/.planning/spec-YYYY-MM-DD-HHMM.md` (gitignored). Aim for one or two pages.

```markdown
# <Feature> spec
Date: YYYY-MM-DD · Tier: Standard | Critical · Status: Design Review

## Request          what Ranjit asked for, in his words
## Design           what will be built and why; the alternatives considered and why not
## Models and names each new or changed model: its base, its fields, where each name comes from
## Files            what changes, and who types it (Ranjit for core concepts, Claude for plumbing)
## Tests            what proves it works, including the failure paths
## Shortcuts        what is deliberately left out, and the real fix
## Review           findings and what was done about each
```

## Review
1. **Structure pass.** Answer every structure question in [checklist.md](checklist.md) yourself,
   reading the actual source. Do this before writing a step-by-step for Ranjit to type.
2. **Independent QC.** Launch the `quality-control-enforcer` agent with the spec path, the source
   files it touches and the checklist. Give it the code, not your conclusions. It must read the
   source, not only the spec.
3. **Codex peer review (Critical only).** A second model catches what Claude misses twice.
   Codex sends what it reads to OpenAI, so it gets a clean copy: no `.env`, no `docs/reference/`
   (Workday proprietary), no `venv/`. Tell Ranjit before launching. Run it detached and poll;
   never wait on it inside a tool call.

   ```bash
   copy="<your scratchpad directory>/codex-review"; rm -rf "$copy"; mkdir -p "$copy/temp/.planning"
   git ls-files -co --exclude-standard -z | grep -zv '^venv/' | rsync -a --from0 --files-from=- . "$copy"
   cp "$spec" "$copy/temp/.planning/"
   nohup codex exec -C "$copy" -s read-only -c model_reasoning_effort='"medium"' -o "$copy/review.md" \
     "Review the design spec at temp/.planning/$(basename "$spec") against .claude/skills/design-spec/checklist.md. Read the source files it names. Report findings in the checklist's reporting format. Do not modify any file." \
     > "$copy/codex.log" 2>&1 < /dev/null &
   echo $! > "$copy/pid"; disown
   ```

   Poll with a background Bash call: `while kill -0 "$(cat "$copy/pid")" 2>/dev/null; do sleep 15; done`.
   Runs take 3 to 10 minutes.
4. **Resolve.** Verify each HIGH finding against the source. Fix it in the spec, or record
   Ranjit's decision not to. Put every finding and its outcome in the spec's Review section.

## Approval
Only Ranjit approves. Set `Status: Approved YYYY-MM-DD` when he says so, not before. After the code
is committed, move the spec to `docs/.planning/` only if he wants it kept.
