"""Run conversations through the real pipeline and verify each run. Shadow mode: it prints what
the verifier found and appends every report to temp/verifier/reports.jsonl; it gates nothing.

    uv run python verify_cases.py

Real services throughout: the intake model (Bedrock), Duffel test mode, and Jev. Each report holds
its own evidence (the run and the conversation), so the file can be labelled and replayed later
to set the judge's thresholds.
"""

import datetime as dt
import pathlib
import uuid

from dotenv import load_dotenv

load_dotenv()

from langchain.messages import AIMessage, HumanMessage, SystemMessage  # noqa: E402

from domain_models import CallerContext, ConversationTurn, VerificationReport  # noqa: E402
from judge import judge_from_env  # noqa: E402
from seed import EXAMPLE, worker_in  # noqa: E402
from tests.verifier_cases import CASES  # noqa: E402
from travel_tools import run_flight_search  # noqa: E402
from trip import INTAKE_SYSTEM_PROMPT  # noqa: E402
from trip_workflow import extractor  # noqa: E402  (the same structured-output model the graph's intake uses)
from vendors import get_vendor  # noqa: E402
from verifier import verify_run  # noqa: E402

REPORTS = pathlib.Path("temp/verifier/reports.jsonl")
TRAVELER = "W-1001"


def verify_conversation(conversation: tuple[ConversationTurn, ...], judge) -> VerificationReport:
    ctx = CallerContext(tenant_id=EXAMPLE, user_id=TRAVELER, trip_id=f"trip_{uuid.uuid4().hex[:8]}")
    now = dt.datetime.now(dt.UTC)
    worker = worker_in(ctx.tenant_id, ctx.user_id)
    today = worker.local_date(now)
    messages = [HumanMessage(t.text) if t.speaker == "traveler" else AIMessage(t.text) for t in conversation]
    draft = extractor.invoke([SystemMessage(INTAKE_SYSTEM_PROMPT.format(today=today)), *messages])
    # The graph's rule: an origin the model left out is the traveler's home airport.
    run = run_flight_search(ctx, draft, get_vendor(), now, home_airport=worker.home_airport)
    return verify_run(ctx, run, conversation, get_vendor(), judge)


def show(report: VerificationReport) -> None:
    run = report.run
    print("\n" + " / ".join(f"{t.speaker}: {t.text}" for t in report.conversation))
    print(f"  draft:   {run.draft.model_dump(mode='json', exclude_none=True)}")
    print(f"  status:  {run.status}, {len(run.shown)} shown" + (f"; problems: {list(run.problems)}" if run.problems else ""))
    tally = {}
    for r in report.results:
        tally[r.outcome] = tally.get(r.outcome, 0) + 1
    print(f"  checks:  {len(report.expected)} expected; " + ", ".join(f"{n} {outcome}" for outcome, n in sorted(tally.items())) + f"  ->  {'CLEAN' if report.clean else 'NOT CLEAN'}")
    for r in report.results:
        if r.outcome != "passed":
            print(f"    {r.outcome:9} {r.check} [{r.subject[-8:]}]  {r.detail}")


if __name__ == "__main__":
    judge = judge_from_env()
    print(f"judge: {judge.model}")
    REPORTS.parent.mkdir(parents=True, exist_ok=True)
    conversations = list(dict.fromkeys(case[1] for case in CASES))  # each conversation once
    with REPORTS.open("a") as out:
        for conversation in conversations:
            report = verify_conversation(conversation, judge)
            show(report)
            out.write(report.model_dump_json() + "\n")
    print(f"\n{len(conversations)} reports appended to {REPORTS}")
