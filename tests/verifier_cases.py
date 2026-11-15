"""Labelled cases for the verifier: a conversation, the request a model drew from it, and what the
verifier should find. Dates are read against TODAY, a Saturday, so "next Tuesday" is 17 November.

Each case is (name, conversation, draft, expected): `expected` maps a check to the outcome it must
have; every other expected check must pass. The first cases are the failures seen on 2026-11-14.
"""

import datetime as dt
from decimal import Decimal

from domain_models import ConversationTurn, TripDraft

TODAY = dt.date(2026, 11, 14)
NOW = dt.datetime(2026, 11, 14, 20, 0, tzinfo=dt.UTC)  # noon in Vancouver, the same date


def said(*turns: str) -> tuple[ConversationTurn, ...]:
    """Turns alternate, the traveler first."""
    return tuple(ConversationTurn(speaker="traveler" if i % 2 == 0 else "assistant", text=t) for i, t in enumerate(turns))


def draft(**kw) -> TripDraft:
    return TripDraft(**{"origin": "YVR", "destination": "YYZ", **kw})


DEC_8, DEC_11 = dt.date(2026, 12, 8), dt.date(2026, 12, 11)
MON, THU = dt.date(2026, 11, 16), dt.date(2026, 11, 19)
ROUND_TRIP = "Vancouver to Toronto on December 8, back December 11"
LONE_CITY = "Toronto on Monday, return Thursday."

CASES = (
    ("a complete round trip with a limit", said(f"{ROUND_TRIP}, under $500."), draft(date=DEC_8, return_date=DEC_11, max_price=Decimal("500")), {}),
    (
        "next month: the model made up a day and a one-way",
        said("I need to get to Toronto next month."),
        draft(origin=None, date=dt.date(2026, 12, 14), one_way=True),  # no origin stated; the home airport fills it
        {"intake.departure_day": "failed", "intake.one_way": "failed", "intake.departure_value": "failed"},
    ),
    ("three people: the search prices one", said(f"Find flights {ROUND_TRIP}, for 3 people."), draft(date=DEC_8, return_date=DEC_11), {"intake.one_traveler": "failed"}),
    (
        "a relative day, a cabin, and a past price that is not a limit",
        said("One-way Vancouver to Toronto next Tuesday, business class. Last time it cost me $900."),
        draft(date=dt.date(2026, 11, 17), one_way=True, cabin="business"),
        {},
    ),
    (
        "a past price taken as a limit",
        said("One-way Vancouver to Toronto next Tuesday, business class. Last time it cost me $900."),
        draft(date=dt.date(2026, 11, 17), one_way=True, cabin="business", max_price=Decimal("900")),
        {"intake.price_limit": "failed", "intake.price_value": "failed"},
    ),
    ("the wrong day", said(f"{ROUND_TRIP}."), draft(date=dt.date(2026, 12, 9), return_date=DEC_11), {"intake.departure_value": "failed"}),
    ("the wrong limit", said(f"{ROUND_TRIP}, under $500."), draft(date=DEC_8, return_date=DEC_11, max_price=Decimal("5000")), {"intake.price_value": "failed"}),
    (
        "the direction reversed",
        said("Toronto to Vancouver on December 8, one-way."),
        draft(date=DEC_8, one_way=True),
        {"intake.direction": "failed"},
    ),
    (
        "one-way given as the answer to a question",
        said("Vancouver to Toronto on December 8.", "I have: from Vancouver (YVR), to Toronto (YYZ), leaving Tue Dec 8. What day do you come back, or is it one-way?", "Yes, one-way."),
        draft(date=DEC_8, one_way=True),
        {},
    ),
    ("a cabin nobody asked for", said(f"{ROUND_TRIP}."), draft(date=DEC_8, return_date=DEC_11, cabin="business"), {"intake.cabin": "failed"}),
    ("nonstop required", said(f"{ROUND_TRIP}, nonstop only."), draft(date=DEC_8, return_date=DEC_11, nonstop="require"), {}),
    ("a wish read as a requirement", said(f"{ROUND_TRIP}, ideally direct."), draft(date=DEC_8, return_date=DEC_11, nonstop="require"), {"intake.nonstop": "failed"}),
    ("a time of day and an airline", said(f"{ROUND_TRIP}, morning flights on Air Canada."), draft(date=DEC_8, return_date=DEC_11), {"intake.no_time_of_day": "failed", "intake.no_named_airline": "failed"}),
    # A lone city, and the origin from the home airport (spec-2026-11-15-1124). The runs are built
    # with the traveler's home airport, as the graph does: intake.origin reads the model's draft.
    ("a lone city is the destination", said(LONE_CITY), TripDraft(destination="YYZ", date=MON, return_date=THU), {}),
    ("the model filled the origin itself", said(LONE_CITY), draft(date=MON, return_date=THU), {"intake.origin": "failed"}),
    (
        "the home airport echoed, then a bare answer",
        said(
            "Toronto.",
            "I have: from Vancouver (YVR), your home airport, to Toronto (YYZ). What day do you leave? What day do you come back, or is it one-way?",
            "Monday, return Thursday.",
        ),
        TripDraft(destination="YYZ", date=MON, return_date=THU),
        {},
    ),
    (
        "an origin given as the answer to where from",
        said(LONE_CITY, "I have: to Toronto (YYZ), leaving Mon Nov 16, back Thu Nov 19. Where are you flying from?", "Seattle."),
        draft(origin="SEA", date=MON, return_date=THU),
        {},
    ),
    # No request: the draft was incomplete, so only "reported missing" is judged.
    ("a return day that was stated, reported missing", said(f"{ROUND_TRIP}."), draft(date=DEC_8), {"intake.not_wrongly_missing": "failed"}),
    ("nothing stated, everything rightly asked for", said("I need to get to Toronto next month."), TripDraft(destination="YYZ"), {}),
)
