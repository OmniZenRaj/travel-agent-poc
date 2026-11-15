import datetime as dt
from decimal import Decimal

from domain_models import TripDraft
from trip import finalize

TODAY = dt.date(2026, 11, 11)


def draft(**kw):
    base = dict(origin="YVR", destination="YYZ", date=dt.date(2026, 11, 17), return_date=dt.date(2026, 11, 20))
    return TripDraft(**(base | kw))


def test_complete_round_trip():
    request, problems = finalize(draft(), today=TODAY)
    assert problems == []
    assert (request.origin, request.return_date, request.cabin, request.nonstop) == (
        "YVR",
        dt.date(2026, 11, 20),
        "economy",
        "any",
    )


def test_missing_fields_are_listed_by_code_not_guessed():
    request, problems = finalize(TripDraft(destination="YYZ"), today=TODAY)
    assert request is None
    assert problems == ["origin", "date", "return date (or confirm it is one-way)"]


def test_one_way_must_be_explicit():
    assert finalize(draft(return_date=None), today=TODAY)[1] == ["return date (or confirm it is one-way)"]
    request, problems = finalize(draft(return_date=None, one_way=True), today=TODAY)
    assert problems == [] and request.return_date is None


def test_one_way_with_a_return_date_is_a_question_not_a_round_trip():
    request, problems = finalize(draft(one_way=True), today=TODAY)
    assert request is None
    assert problems == ["you said one-way but also gave a return date: which is it?"]


def test_past_departure_is_caught_at_intake():
    assert finalize(draft(date=dt.date(2026, 11, 10)), today=TODAY)[1] == [
        f"the departure date 2026-11-10 is in the past (today is {TODAY.isoformat()})"
    ]
    assert finalize(draft(date=TODAY, return_date=TODAY), today=TODAY)[1] == []  # same-day return is a day trip


def test_airport_codes_are_upper_cased():
    request, problems = finalize(draft(origin="yvr ", destination="yyz"), today=TODAY)
    assert problems == [] and (request.origin, request.destination) == ("YVR", "YYZ")


def test_cap_without_currency_uses_the_policy_currency():
    assert finalize(draft(max_price=400), today=TODAY, default_currency="CAD")[0].currency == "CAD"
    assert finalize(draft(max_price=400, currency="usd"), today=TODAY, default_currency="CAD")[0].currency == "USD"


def test_no_cap_still_searches_in_the_policy_currency():
    assert finalize(draft(), today=TODAY, default_currency="CAD")[0].currency == "CAD"


def test_a_currency_with_no_cap_is_dropped():
    """A currency is the cap's currency. Alone it would search in a currency policy cannot compare."""
    assert finalize(draft(currency="eur"), today=TODAY, default_currency="CAD")[0].currency == "CAD"
    assert finalize(draft(currency="euros"), today=TODAY, default_currency="CAD")[1] == []  # not even validated


def test_problems_are_plain_language():
    assert finalize(draft(origin="Vancouver"), today=TODAY)[1] == ["origin is not a 3-letter airport code"]
    assert finalize(draft(destination="YVR"), today=TODAY)[1] == ["origin and destination are the same"]
    assert finalize(draft(return_date=dt.date(2026, 11, 16)), today=TODAY)[1] == [
        "return date is before the departure date"
    ]


# ------------------------------------------------------------ the origin defaults to the home airport
from trip import (  # noqa: E402
    RETURN_MISSING,
    UNREAD,
    clarification,
    complete,
    is_past_date_problem,
    questions,
    understood,
)


def test_complete_fills_a_null_or_blank_origin_with_the_home_airport():
    for origin in (None, "", "  "):
        completed, filled = complete(TripDraft(origin=origin, destination="YYZ"), "YVR")
        assert (completed.origin, filled) == ("YVR", True)


def test_complete_leaves_a_stated_origin_even_one_equal_to_home():
    for origin in ("SEA", "YVR", "yvr"):
        stated = TripDraft(origin=origin, destination="YYZ")
        assert complete(stated, "YVR") == (stated, False)


def test_complete_does_not_send_a_traveler_home_from_home():
    for destination in ("YVR", "yvr ", " Yvr"):
        going_home = TripDraft(destination=destination)
        assert complete(going_home, "YVR") == (going_home, False)


def test_complete_does_nothing_without_a_home_airport():
    bare = TripDraft(destination="YYZ")
    assert complete(bare, None) == (bare, False)
    assert complete(bare, "") == (bare, False)


def test_complete_does_not_change_the_draft_it_was_given():
    bare = TripDraft(destination="YYZ")
    complete(bare, "YVR")
    assert bare.origin is None


# ------------------------------------------------------------ what clarify says
MON, THU = dt.date(2026, 11, 16), dt.date(2026, 11, 19)


def ask(d: TripDraft, from_profile: bool = False, today: dt.date = TODAY, currency: str = "USD") -> str:
    """What the traveler is told for this draft, with the problems finalize finds in it."""
    _, problems = finalize(d, today=today, default_currency=currency)
    return clarification(d, from_profile, problems, default_currency=currency)


def test_the_reply_says_what_was_understood_then_what_is_needed():
    assert ask(TripDraft(destination="YYZ", date=MON, return_date=THU)) == (
        "I have: to Toronto (YYZ), leaving Mon Nov 16, back Thu Nov 19. Where are you flying from?"
    )


def test_each_known_part_in_order():
    d = TripDraft(origin="SEA", date=MON, one_way=True, cabin="business", max_price=Decimal("800"), currency="cad")
    assert understood(d, False, ["destination"]) == "I have: from Seattle (SEA), leaving Mon Nov 16, one-way, business class, up to 800 CAD."
    assert understood(TripDraft(cabin="premium_economy", destination="YUL"), False, []) == "I have: to YUL, premium economy."


def test_a_cap_with_no_currency_is_shown_in_the_default_currency():
    assert understood(TripDraft(max_price=Decimal("400")), False, [], default_currency="CAD") == "I have: up to 400 CAD."


def test_the_home_airport_is_named_as_such():
    d = TripDraft(origin="YVR", date=MON, return_date=THU)
    assert understood(d, True, ["destination"]) == "I have: from Vancouver (YVR), your home airport, leaving Mon Nov 16, back Thu Nov 19."
    assert ask(d, from_profile=True) == (
        "I have: from Vancouver (YVR), your home airport, leaving Mon Nov 16, back Thu Nov 19. Where are you going?"
    )


def test_each_missing_part_is_a_question():
    assert questions(["origin", "destination", "date", RETURN_MISSING]) == [
        "Where are you flying from?",
        "Where are you going?",
        "What day do you leave?",
        "What day do you come back, or is it one-way?",
    ]


def test_a_past_date_is_not_echoed_and_is_put_as_a_check():
    d = TripDraft(origin="YVR", destination="YYZ", date=dt.date(2026, 11, 10), one_way=True)
    assert ask(d) == (
        "I have: from Vancouver (YVR), to Toronto (YYZ), one-way. "
        "I need to check: The departure date 2026-11-10 is in the past (today is 2026-11-11)"
    )


def test_one_way_with_a_return_echoes_neither():
    d = TripDraft(origin="YVR", destination="YYZ", date=MON, return_date=THU, one_way=True)
    assert ask(d) == (
        "I have: from Vancouver (YVR), to Toronto (YYZ), leaving Mon Nov 16. "
        "I need to check: You said one-way but also gave a return date: which is it?"
    )


def test_an_invalid_code_is_not_echoed():
    d = TripDraft(origin="Vancouver", destination="YYZ", date=MON, return_date=THU)
    assert ask(d) == (
        "I have: to Toronto (YYZ), leaving Mon Nov 16, back Thu Nov 19. I need to check: Origin is not a 3-letter airport code."
    )


def test_a_check_gets_a_full_stop_only_when_it_has_none():
    assert questions(["origin and destination are the same"]) == ["I need to check: Origin and destination are the same."]
    assert questions(["the price cap must be more than zero."]) == ["I need to check: The price cap must be more than zero."]


def test_hello_gets_questions_only_even_with_the_home_airport_filled():
    """A defaulted origin is not something the traveler said."""
    filled, from_profile = complete(TripDraft(), "YVR")
    assert ask(filled, from_profile=from_profile) == (
        "Where are you going? What day do you leave? What day do you come back, or is it one-way?"
    )


def test_a_draft_with_only_nonstop_gets_questions_only():
    assert understood(TripDraft(nonstop="require"), False, []) == ""


def test_a_draft_the_model_could_not_write_keeps_its_text():
    assert clarification(TripDraft(), False, [UNREAD]) == f"Before I search, I need: {UNREAD}."


def test_the_past_date_helper_and_finalize_agree():
    """Drift test: the past-date problem finalize builds is the one the helper recognises, and no
    other problem finalize can report is."""
    _, (past,) = finalize(draft(date=dt.date(2026, 11, 10)), today=TODAY)
    assert is_past_date_problem(past)
    others = [
        *finalize(TripDraft(), today=TODAY)[1],
        *finalize(draft(one_way=True), today=TODAY)[1],
        *finalize(draft(origin="Vancouver"), today=TODAY)[1],
        *finalize(draft(destination="YVR"), today=TODAY)[1],
        *finalize(draft(return_date=dt.date(2026, 11, 16)), today=TODAY)[1],
        *finalize(draft(max_price=0), today=TODAY)[1],
    ]
    assert others and not any(is_past_date_problem(p) for p in others)
