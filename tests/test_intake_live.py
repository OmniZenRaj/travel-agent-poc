"""The intake model against the prompt's place rules: a lone city is the destination, unless the
assistant's last message asked only where the traveler is leaving from. Real model (Bedrock, the
one trip_workflow's intake uses); left out of the default run. `uv run pytest -m live -s
tests/test_intake_live.py` prints each draft. Spec: temp/.planning/spec-2026-11-15-1124.md."""

import datetime as dt

import pytest
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

pytestmark = pytest.mark.live
load_dotenv(".env")

TODAY = dt.date(2026, 11, 12)  # a Thursday: "next week Monday" is 16 November, "Thursday" after it the 19th
MON, THU = dt.date(2026, 11, 16), dt.date(2026, 11, 19)
LONE_CITY = "Toronto next week Monday, return Thursday"


def extract(*turns):
    """Turns alternate, the traveler first, as the graph sends them."""
    from trip import INTAKE_SYSTEM_PROMPT
    from trip_workflow import extractor

    messages = [HumanMessage(t) if i % 2 == 0 else AIMessage(t) for i, t in enumerate(turns)]
    draft = extractor.invoke([SystemMessage(INTAKE_SYSTEM_PROMPT.format(today=TODAY)), *messages])
    print(f"\n  {' / '.join(turns)}\n    -> {draft.model_dump(mode='json', exclude_none=True) if draft else None}")
    assert draft is not None, "the model returned no draft"
    return draft


def test_a_lone_city_is_the_destination():
    draft = extract(LONE_CITY)
    assert (draft.origin, draft.destination) == (None, "YYZ")


@pytest.mark.xfail(
    reason=(
        "2026-11-15, Llama 4 Maverick: origin=YYZ, destination=null in 3 of 3 runs with the spec's prompt "
        "(and with two extra wordings tried). The echo makes it visible: 'I have: from Toronto (YYZ) ... "
        "Where are you going?'. Real fix undecided: start a new trip after a decided one (parked in the spec)."
    ),
    strict=False,
)
def test_a_lone_city_after_an_earlier_trip_is_still_the_destination():
    """The failure Ranjit saw: the message went into a thread that held a denied YVR -> YYZ trip."""
    draft = extract(
        "Vancouver to Toronto on November 17, back November 20.",
        "Priya Nair did not approve Air Canada at 450.00 USD.",
        LONE_CITY,
    )
    assert draft.destination == "YYZ"


def test_a_lone_city_answering_where_from_is_the_origin_and_the_rest_is_kept():
    draft = extract(
        LONE_CITY,
        "I have: to Toronto (YYZ), leaving Mon Nov 16, back Thu Nov 19. Where are you flying from?",
        "Seattle",
    )
    assert (draft.origin, draft.destination, draft.date, draft.return_date) == ("SEA", "YYZ", MON, THU)
