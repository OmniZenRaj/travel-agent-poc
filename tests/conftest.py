"""Shared builders. Everything here is pure: no network, no model calls."""

import datetime as dt
from decimal import Decimal

import pytest

from domain_models import FlightLeg, FlightOffer, HotelOffer, Money

UTC = dt.UTC
NOW = dt.datetime(2026, 11, 11, 18, 0, tzinfo=UTC)


def make_leg(origin="YVR", destination="YYZ", cabin="economy", duration="PT5H2M", countries=("CA", "CA"), **kw):
    return FlightLeg(
        origin=origin,
        destination=destination,
        origin_country=countries[0],
        destination_country=countries[1],
        flight="AC100",
        depart=kw.pop("depart", "2026-11-17T08:00:00"),
        stops=0,
        cabin=cabin,
        duration=duration,
        **kw,
    )


def make_offer(price="300.00", currency="USD", outbound=None, inbound=None, **kw):
    return FlightOffer(
        offer_id=kw.pop("offer_id", "off_1"),
        vendor="duffel",
        airline="Air Canada",
        outbound=outbound or make_leg(),
        inbound=inbound,
        price=Decimal(price),
        currency=currency,
        expires_at=kw.pop("expires_at", NOW + dt.timedelta(minutes=30)),
        **kw,
    )


def make_hotel(total="920"):
    return HotelOffer(
        offer_id="h1",
        vendor="v",
        hotel_id="H",
        hotel_name="Hotel",
        city="Toronto",
        country="CA",
        check_in=dt.date(2026, 11, 17),
        check_out=dt.date(2026, 11, 21),
        room_type="King",
        nightly_rate=Money(amount=Decimal("200"), currency="USD"),
        total=Money(amount=Decimal(total), currency="USD"),
        expires_at=NOW + dt.timedelta(minutes=30),
    )


@pytest.fixture
def offer():
    return make_offer()
