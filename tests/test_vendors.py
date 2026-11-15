"""Adapter normalization against Duffel-shaped payloads. No network: _normalize and the cut logic only."""

from decimal import Decimal

import httpx
import pytest

from vendors import DuffelVendor, VendorError


def segment(origin, destination, flight, cabin, depart, arrive, carrier="AC"):
    return {
        "origin": {"iata_code": origin},
        "destination": {"iata_code": destination},
        "marketing_carrier": {"iata_code": carrier},
        "operating_carrier": {"iata_code": carrier},
        "marketing_carrier_flight_number": flight,
        "departing_at": depart,
        "arriving_at": arrive,
        "passengers": [{"cabin_class": cabin, "baggages": [{"type": "checked", "quantity": 1}]}],
        "aircraft": {"name": "Airbus A220"},
    }


def raw_offer(offer_id="off_1", amount="300.00", currency="USD", segments=None, duration="PT7H30M"):
    segments = segments or [
        segment("YVR", "YYC", "210", "economy", "2026-11-17T08:00:00", "2026-11-17T10:30:00"),
        segment("YYC", "YYZ", "140", "business", "2026-11-17T11:30:00", "2026-11-17T17:30:00"),
    ]
    return {
        "id": offer_id,
        "owner": {"name": "Air Canada"},
        "total_amount": amount,
        "total_currency": currency,
        "expires_at": "2026-11-11T18:30:00Z",
        "conditions": {
            "refund_before_departure": {"allowed": True, "penalty_amount": "40.00", "penalty_currency": "USD"},
            "change_before_departure": None,
        },
        "payment_requirements": {
            "requires_instant_payment": False,
            "price_guarantee_expires_at": None,
            "payment_required_by": "2026-11-13T00:12:00Z",
        },
        "slices": [
            {
                "origin": {"iata_code": "YVR", "iata_country_code": "CA"},
                "destination": {"iata_code": "YYZ", "iata_country_code": "CA"},
                "duration": duration,
                "fare_brand_name": "Flex",
                "segments": segments,
            }
        ],
    }


def vendor_returning(offers=None, error=None):
    def handler(request: httpx.Request) -> httpx.Response:
        if error:
            raise error
        if request.method == "POST":
            return httpx.Response(201, json={"data": {"id": "orq_1"}})
        return httpx.Response(200, json={"data": offers})

    v = DuffelVendor(token="test")
    v.client = httpx.Client(base_url="https://api.duffel.test", transport=httpx.MockTransport(handler))
    return v


def test_leg_is_normalized_from_all_segments():
    offer = DuffelVendor(token="test")._normalize(raw_offer(), requested_cabin="economy")
    leg = offer.outbound
    assert (leg.stops, leg.flight, leg.depart, leg.arrive) == (1, "AC210", "2026-11-17T08:00:00", "2026-11-17T17:30:00")
    assert leg.cabin == "business"  # the highest cabin flown, not the first segment's
    assert [s.destination for s in leg.segments] == ["YYC", "YYZ"]
    assert (offer.price, offer.refundable, offer.changeable) == (Decimal("300.00"), True, None)
    assert offer.is_international is False
    assert offer.expires_at.tzinfo is not None


def test_search_reports_what_it_left_out():
    offers = [
        raw_offer("a", "100.00"),
        raw_offer("b", "150.00", currency="CAD"),
        raw_offer("c", "200.00"),
        raw_offer("d", "250.00", duration="PT"),  # malformed duration
        raw_offer("e", "900.00"),
        raw_offer("f", "not a number"),  # malformed amount
    ]
    result = vendor_returning(offers).search("YVR", "YYZ", "2026-11-17", max_price=Decimal("500"))
    assert [o.offer_id for o in result.offers] == ["a", "c"]
    assert (result.skipped_other_currency, result.skipped_over_cap, result.skipped_malformed) == (1, 1, 2)


def test_limit_cuts_after_filtering():
    offers = [raw_offer(str(i), f"{100 + i}.00") for i in range(8)]
    assert len(vendor_returning(offers).search("YVR", "YYZ", "2026-11-17", limit=3).offers) == 3


@pytest.mark.parametrize("error", [httpx.ConnectTimeout("slow"), httpx.ConnectError("down")])
def test_vendor_failure_is_a_typed_error(error):
    with pytest.raises(VendorError):
        vendor_returning(error=error).search("YVR", "YYZ", "2026-11-17")


def test_http_error_status_is_a_typed_error():
    v = DuffelVendor(token="test")
    v.client = httpx.Client(
        base_url="https://api.duffel.test", transport=httpx.MockTransport(lambda r: httpx.Response(500))
    )
    with pytest.raises(VendorError):
        v.search("YVR", "YYZ", "2026-11-17")


def normalize(raw):
    return DuffelVendor(token="test")._normalize(raw, requested_cabin="economy")


def test_fare_terms_and_hold_terms_are_kept():
    offer = normalize(raw_offer())
    assert str(offer.refund_penalty) == "40.00 USD" and offer.change_penalty is None
    assert offer.outbound.segments[0].baggage[0].kind == "checked"
    assert offer.hold_terms.holdable and offer.hold_terms.price_guarantee_expires_at is None


def test_fare_terms_change_the_hash_but_hold_terms_do_not():
    base = normalize(raw_offer()).fingerprint
    pricier_refund = raw_offer()
    pricier_refund["conditions"]["refund_before_departure"]["penalty_amount"] = "150.00"
    no_bag = raw_offer()
    for seg in no_bag["slices"][0]["segments"]:
        seg["passengers"][0]["baggages"] = []
    later_deadline = raw_offer()
    later_deadline["payment_requirements"]["payment_required_by"] = "2026-11-14T00:00:00Z"
    assert normalize(pricier_refund).fingerprint != base
    assert normalize(no_bag).fingerprint != base
    assert normalize(later_deadline).fingerprint == base


def test_missing_cabin_is_flagged_not_assumed():
    raw = raw_offer()
    raw["slices"][0]["segments"][0]["passengers"] = [{}]
    assert normalize(raw).outbound.cabin_confirmed is False


def test_a_missing_token_is_a_clear_configuration_error(monkeypatch):
    monkeypatch.delenv("DUFFEL_ACCESS_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="DUFFEL_ACCESS_TOKEN is not set"):
        DuffelVendor()


def test_the_vendor_is_built_once(monkeypatch):
    import vendors

    monkeypatch.setenv("DUFFEL_ACCESS_TOKEN", "duffel_test_placeholder")
    vendors.get_vendor.cache_clear()
    try:
        assert vendors.get_vendor() is vendors.get_vendor()
    finally:
        vendors.get_vendor.cache_clear()
