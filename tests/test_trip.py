import datetime as dt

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
