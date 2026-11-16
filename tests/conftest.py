"""Shared builders. Everything here is pure: no network, no model calls."""

import datetime as dt
import os

# Tests must not send traces to LangSmith: .env turns tracing on, and a graph run in a test would
# upload the run and use up the account's trace allowance. Set before anything loads .env
# (load_dotenv does not override a variable that is already set).
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
# Nor may a test reach the database by accident: .env names a real one, and a test that used it
# would leave rows behind and find the last run's. Tests that mean to use it are marked `db` and
# read the URLs from .env themselves (tests/db_fixtures.py).
for _name in ("DATABASE_URL", "DATABASE_OWNER_URL", "DATABASE_MASTER_URL"):
    os.environ[_name] = ""
# Importing the workflow builds its Bedrock client, and boto3 will not build one without a region.
# A developer's ~/.aws/config supplies it; CI has none. No test here calls the model.
os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-2")
from decimal import Decimal

import pytest

from domain_models import CabinClass, FlightLeg, FlightOffer, HotelOffer, Money, SearchResult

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


class StubVendor():
    """A FlightVendor for tests: returns what it was given and records how it was called."""

    def __init__(
        self,
        result: SearchResult | None = None,
        error: Exception | None = None,
        current: dict[str, FlightOffer | None] | None = None,
    ):
        self.result = result if result is not None else SearchResult()
        self.error = error
        self.calls = []
        # What get_offer returns per offer id. An id not listed is returned as it was searched.
        self.current = current or {}
        self.fetched = []

    def get_offer(self, offer_id: str, requested_cabin: CabinClass = "economy") -> FlightOffer | None:
        self.fetched.append((offer_id, requested_cabin))
        if self.error:
            raise self.error
        if offer_id in self.current:
            return self.current[offer_id]
        return next((o for o in self.result.offers if o.offer_id == offer_id), None)

    def search(
            self,
            origin: str,
            destination: str,
            date: str,
            return_date: str | None = None,
            max_price: Decimal | None = None,
            max_stops: int | None = None,
            currency: str = "USD",
            limit: int = 5,
            cabin: CabinClass = "economy",
        ) -> SearchResult:

        args = dict(locals())
        args.pop("self")
        self.calls.append(args)

        if self.error:
            raise self.error

        return self.result