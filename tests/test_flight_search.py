"""The shared search and ruling logic. A StubVendor stands in for Duffel: no network."""

import datetime as dt
from decimal import Decimal

import pytest

from domain_models import ApprovalRule, SearchResult, TripRequest
from domain_models import FlightSearchResult
from flight_search import (
    SEARCH_POOL,
    SHOW,
    empty_pool_status,
    nothing_left_note,
    nothing_shown_status,
    rule_offers,
    search_offers,
    skipped_note,
)
from policy import policy_for
from seed import POLICY_GROUPS, WORKERS
from tests.conftest import NOW, StubVendor, make_leg, make_offer
from vendors import VendorError


def request(**kw) -> TripRequest:
    base = dict(origin="YVR", destination="YYZ", date=dt.date(2026, 12, 8), return_date=dt.date(2026, 12, 11))
    return TripRequest(**{**base, **kw})


def connecting(offer_id: str, price: str):
    return make_offer(offer_id=offer_id, price=price, outbound=make_leg().model_copy(update={"stops": 1}))


# ------------------------------------------------------------ search_offers
def test_the_request_reaches_the_vendor_unchanged():
    stub = StubVendor()
    search_offers(request(max_price=Decimal("500"), currency="CAD", cabin="business"), stub)
    assert stub.calls == [
        dict(
            origin="YVR",
            destination="YYZ",
            date="2026-12-08",
            return_date="2026-12-11",
            max_price=Decimal("500"),
            max_stops=None,
            currency="CAD",
            limit=SEARCH_POOL,
            cabin="business",
        )
    ]


def test_a_one_way_request_sends_no_return_date():
    stub = StubVendor()
    search_offers(request(return_date=None), stub)
    assert stub.calls[0]["return_date"] is None


@pytest.mark.parametrize(("nonstop", "max_stops"), [("require", 0), ("prefer", None), ("any", None)])
def test_only_a_required_nonstop_is_a_vendor_filter(nonstop, max_stops):
    stub = StubVendor()
    search_offers(request(nonstop=nonstop), stub)
    assert stub.calls[0]["max_stops"] == max_stops


def test_preferring_nonstop_ranks_nonstop_first_then_by_price():
    cheap_connection = connecting("c1", "200.00")
    dear_connection = connecting("c2", "450.00")
    nonstop_a = make_offer(offer_id="n1", price="400.00")
    nonstop_b = make_offer(offer_id="n2", price="300.00")
    # Deliberately not in price order: the ranking, not the input, must put the cheaper one first.
    found = SearchResult(offers=(dear_connection, nonstop_a, cheap_connection, nonstop_b), skipped_over_cap=2)

    result = search_offers(request(nonstop="prefer"), StubVendor(found))

    assert [o.offer_id for o in result.offers] == ["n2", "n1", "c1", "c2"]
    assert result.skipped_over_cap == 2  # what was left out stays on the result


def test_a_required_nonstop_is_checked_on_what_comes_back():
    """The vendor is asked for nonstop only, and not trusted to have obeyed."""
    found = SearchResult(offers=(connecting("c1", "200.00"), make_offer(offer_id="n1", price="400.00")), skipped_over_cap=1)
    result = search_offers(request(nonstop="require"), StubVendor(found))
    assert [o.offer_id for o in result.offers] == ["n1"]
    assert result.skipped_over_cap == 1


@pytest.mark.parametrize(
    ("counts", "status"),
    [
        (dict(), "no_results"),
        (dict(skipped_malformed=20), "unavailable"),  # the vendor answered with nothing we could read
        (dict(skipped_malformed=1, skipped_over_cap=7), "no_results"),
        (dict(skipped_malformed=1, skipped_other_currency=2), "no_results"),
        (dict(skipped_over_cap=3), "no_results"),
    ],
)
def test_an_empty_pool_is_unavailable_only_when_unreadable_offers_are_the_sole_reason(counts, status):
    assert empty_pool_status(SearchResult(**counts)) == status


def test_without_a_preference_the_vendors_order_is_kept():
    found = SearchResult(offers=(connecting("c1", "200.00"), make_offer(offer_id="n1", price="400.00")))
    assert search_offers(request(), StubVendor(found)) is found


def test_a_vendor_failure_is_the_callers_to_handle():
    with pytest.raises(VendorError):
        search_offers(request(), StubVendor(error=VendorError("down")))


# ------------------------------------------------------------- skipped_note
def test_nothing_skipped_means_no_note():
    assert skipped_note(SearchResult(), request()) is None


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        (dict(skipped_over_cap=3), "3 offers were over your 500 USD cap"),
        (dict(skipped_other_currency=2), "2 offers were priced in another currency and left out"),
        (dict(skipped_malformed=4), "4 offers were unreadable as sent by the vendor"),
    ],
)
def test_each_reason_is_named(counts, expected):
    assert skipped_note(SearchResult(**counts), request(max_price=Decimal("500"))) == expected


def test_several_reasons_are_joined():
    note = skipped_note(SearchResult(skipped_over_cap=1, skipped_malformed=1), request(max_price=Decimal("500")))
    assert note == "1 offer was over your 500 USD cap; 1 offer was unreadable as sent by the vendor"


# -------------------------------------------------------------- rule_offers
DEFAULT = policy_for(WORKERS["W-1001"], NOW.date(), POLICY_GROUPS)  # domestic cap 500 USD; over it needs approval
BLOCKING = DEFAULT.model_copy(update={"approvals": (ApprovalRule(booking_type="air", out_of_policy="block"),)})


def test_expired_and_blocked_offers_are_dropped_and_counted():
    expired = make_offer(offer_id="expired", expires_at=NOW - dt.timedelta(minutes=1))
    blocked = make_offer(offer_id="blocked", price="900.00")  # over the cap, and this group blocks
    good = make_offer(offer_id="good")

    ruled = rule_offers((expired, blocked, good), BLOCKING, NOW, NOW.date())

    assert [o.offer_id for o, _ in ruled.shown] == ["good"]
    assert (ruled.expired, ruled.blocked) == (1, 1)


def test_an_offer_expiring_exactly_now_is_expired():
    ruled = rule_offers((make_offer(expires_at=NOW),), DEFAULT, NOW, NOW.date())
    assert (ruled.shown, ruled.expired) == ((), 1)


def test_out_of_policy_is_shown_when_policy_only_requires_approval():
    ruled = rule_offers((make_offer(price="900.00"),), DEFAULT, NOW, NOW.date())
    (_, verdict), = ruled.shown
    assert (verdict.in_policy, verdict.bookable, ruled.blocked) == (False, True, 0)


def test_blocked_offers_do_not_crowd_out_bookable_ones():
    """Rule on the whole pool, then cut: ten blocked offers ahead of six good ones still shows five."""
    blocked = [make_offer(offer_id=f"b{i}", price="900.00") for i in range(10)]
    good = [make_offer(offer_id=f"g{i}") for i in range(6)]

    ruled = rule_offers((*blocked, *good), BLOCKING, NOW, NOW.date())

    assert [o.offer_id for o, _ in ruled.shown] == [f"g{i}" for i in range(SHOW)]
    assert ruled.blocked == 10


def test_each_verdict_belongs_to_its_offer():
    ruled = rule_offers((make_offer(offer_id="a"), make_offer(offer_id="b")), DEFAULT, NOW, NOW.date())
    assert all(verdict.offer_id == offer.offer_id for offer, verdict in ruled.shown)


def test_nothing_left_note_says_why():
    some = rule_offers((make_offer(),), DEFAULT, NOW, NOW.date())
    none_blocked = rule_offers((make_offer(price="900.00"), make_offer(expires_at=NOW)), BLOCKING, NOW, NOW.date())
    assert nothing_left_note(some) is None
    assert nothing_left_note(none_blocked) == "1 offer was blocked by travel policy; 1 offer was no longer on sale"


def test_nothing_shown_is_a_policy_block_when_anything_was_blocked():
    blocked = rule_offers((make_offer(price="900.00"), make_offer(expires_at=NOW)), BLOCKING, NOW, NOW.date())
    expired = rule_offers((make_offer(expires_at=NOW),), BLOCKING, NOW, NOW.date())
    assert (nothing_shown_status(blocked), nothing_shown_status(expired)) == ("blocked_by_policy", "no_results")


def test_offers_within_policy_come_first_and_keep_their_order():
    """Cheapest first from the search, but a fare that needs an exception goes behind one that does not."""
    pool = (
        make_offer(offer_id="out1", price="600.00"),  # over the 500 USD cap: bookable with approval
        make_offer(offer_id="in1", price="300.00"),
        make_offer(offer_id="out2", price="700.00"),
        make_offer(offer_id="in2", price="450.00"),
    )
    ruled = rule_offers(pool, DEFAULT, NOW, NOW.date())
    assert [o.offer_id for o, _ in ruled.shown] == ["in1", "in2", "out1", "out2"]


def test_an_offer_within_policy_is_not_cut_by_cheaper_ones_outside_it():
    """Five fares outside policy ranked ahead of one within it: the one within policy is still shown, first."""
    outside = [make_offer(offer_id=f"out{i}", price="900.00") for i in range(SHOW)]  # over the cap, ranked ahead
    ruled = rule_offers((*outside, make_offer(offer_id="in", price="400.00")), DEFAULT, NOW, NOW.date())
    assert [v.in_policy for _, v in ruled.shown] == [True] + [False] * (SHOW - 1)
    assert ruled.shown[0][0].offer_id == "in"


def test_the_result_holds_exactly_as_many_options_as_the_cut_keeps():
    """FlightSearchResult.options has its own copy of the limit; if the two differ the tool raises."""
    assert FlightSearchResult.model_json_schema()["properties"]["options"]["maxItems"] == SHOW
