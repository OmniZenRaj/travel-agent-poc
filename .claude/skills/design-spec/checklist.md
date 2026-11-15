# Review checklist

Shared by `/design-spec` and `/code-qc`. Work through the structure questions first, before any
line-level detail. They are the questions that found the real problems in this project.

## Structure
1. **Kind.** Is every model a `BusinessObject`, a `Fact` or an `AgentSchema`, and the right one?
   Anything a language model reads or writes must be an `AgentSchema`.
2. **Boundary.** Does an internal model reach the language model without a projection (`from_...`)?
   Does the model supply identity, money, or anything a booking uses other than an id?
3. **Names.** Is it Workday's term where one exists (check `docs/reference/`), otherwise the
   established computer science term? Does the name say what the thing is for, not how it is made?
4. **Identity and time.** What identifies it: an id, or its fingerprint? Is "when" recorded on the
   step (audit event, checkpoint, stored record) and not on the value? Does an observation carry
   its own named time?
5. **Money.** `Decimal` with its currency. What happens when two currencies meet?
6. **Tenancy and actor.** Do tenant and traveler come from `CallerContext` only? Is who and when
   recorded for every decision?
7. **WOC.** Quote, hold, approve snapshot, revalidate, commit. Is the fingerprint pinned at approval
   and checked at commit? Does every step have an undo?
8. **Real cases.** Name three real situations that could break it (mixed airlines, one-way, another
   currency, an offer expiring during approval, a second approver, a retry after a timeout).
9. **Duplication.** Are the same fields or rules written twice? Put the mapping in one place and
   add a test that fails when the copies drift.
10. **Enforced or only stated.** Is each rule checked by a type or a test, or does it live in a comment?
11. **KISS and YAGNI.** What can be deleted? Is there a simpler shape? Is it needed now? If not, it
    goes to `docs/PARKING_LOT.md`, not into the code.
12. **Shortcuts.** Is every deliberate shortcut marked `# SHORTCUT:` with the real fix?

## Detail
- Breaking changes: every caller and consumer of what changed, including `web/src/types.ts`.
- Failure paths: vendor error, empty result, invalid input, partial success.
- Tests: does a test fail if the change is reverted? Is there a test for each failure path?
- Docs: check the current LangChain / LangGraph / Duffel docs for any API used for the first time.

## Reporting
A table of findings, most severe first: severity (HIGH, MEDIUM, LOW), where (`file:line` or spec
section), what is wrong and what triggers it, and the recommended fix. Then what was checked and
found sound, what was not checked, and a verdict: PASS, NEEDS REVISION or FAIL.
Verify a finding against the source before reporting it.
