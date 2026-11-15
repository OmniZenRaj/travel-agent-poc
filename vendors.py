"""Vendor adapters: every flight vendor normalizes to FlightOffer behind FlightVendor."""

import functools
import os
from decimal import Decimal
from typing import Protocol

import httpx
from pydantic import ValidationError

from domain_models import (
    CABIN_RANK,
    Baggage,
    CabinClass,
    FlightLeg,
    FlightOffer,
    FlightSegment,
    HoldTerms,
    Money,
    SearchResult,
)


class VendorError(Exception):
    """The vendor could not answer (network, timeout, HTTP error). Callers degrade; they do not crash."""


class FlightVendor(Protocol):
    def search(
        self,
        origin: str,
        destination: str,
        date: str,
        return_date: str | None = None,  # None = one-way
        max_price: Decimal | None = None,  # cap on the itinerary total
        max_stops: int | None = None,  # per leg
        currency: str = "USD",
        limit: int = 5,
        cabin: CabinClass = "economy",
    ) -> SearchResult:
        """Cheapest first. Raises VendorError when the vendor cannot answer."""
        ...


class DuffelVendor:
    """Duffel flights (v2). Duffel has no price filter, so we sort by total_amount and cut."""

    name = "duffel"

    def __init__(self, token: str | None = None, base_url: str = "https://api.duffel.com"):
        token = token or os.environ.get("DUFFEL_ACCESS_TOKEN")
        if not token:  # a configuration fault, not an outage: say so instead of a bare KeyError
            raise RuntimeError("DUFFEL_ACCESS_TOKEN is not set: add the Duffel test-mode token to .env")
        self.client = httpx.Client(
            base_url=base_url,
            timeout=60,
            headers={
                "Authorization": f"Bearer {token}",
                "Duffel-Version": "v2",
                "Accept": "application/json",
                "Content-Type": "application/json",
            },
        )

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
        # Duffel's max_connections defaults to 1, so "no limit" must be sent explicitly as 2 (its max).
        max_connections = 2 if max_stops is None else max(0, min(max_stops, 2))
        # Round trip = two slices in one request, so Duffel prices the itinerary as a whole.
        slices = [{"origin": origin, "destination": destination, "departure_date": date}]
        if return_date:
            slices.append({"origin": destination, "destination": origin, "departure_date": return_date})
        try:
            # 1. Create the search without downloading every offer.
            r = self.client.post(
                "/air/offer_requests",
                params={"return_offers": "false"},
                json={
                    "data": {
                        "slices": slices,
                        "passengers": [{"type": "adult"}],  # SHORTCUT: one adult. Real fix: a passenger list.
                        "cabin_class": cabin,
                        "max_connections": max_connections,
                    }
                },
            )
            r.raise_for_status()
            request_id = r.json()["data"]["id"]

            # 2. Cheapest first; stop at the cap (sort-and-cut).
            # SHORTCUT: first page only (20). Real fix: follow meta.after while under the cap.
            r = self.client.get(
                "/air/offers",
                params={
                    "offer_request_id": request_id,
                    "sort": "total_amount",
                    "limit": 20,
                    "max_connections": max_connections,
                },
            )
            r.raise_for_status()
            raw_offers = r.json()["data"]
        except (httpx.HTTPError, KeyError, ValueError) as e:
            # SHORTCUT: no retry. Real fix: retry idempotent calls with backoff, then degrade.
            raise VendorError(f"{self.name} search failed: {type(e).__name__}") from e

        cap = Decimal(str(max_price)) if max_price is not None else None
        offers: list[FlightOffer] = []
        other_currency = over_cap = malformed = 0
        for raw in raw_offers:
            try:
                offer = self._normalize(raw, requested_cabin=cabin)
            except (KeyError, IndexError, TypeError, ArithmeticError, ValidationError):  # ArithmeticError: bad amount
                malformed += 1
                continue
            # SHORTCUT: no FX conversion; offers in other currencies are counted and skipped.
            if offer.currency != currency:
                other_currency += 1
            elif cap is not None and offer.price > cap:
                over_cap += 1
            elif len(offers) < limit:
                offers.append(offer)
        return SearchResult(
            offers=tuple(offers),
            skipped_other_currency=other_currency,
            skipped_over_cap=over_cap,
            skipped_malformed=malformed,
        )

    def _normalize(self, raw: dict, requested_cabin: CabinClass) -> FlightOffer:
        legs = [self._leg(sl, requested_cabin) for sl in raw["slices"]]
        conditions = raw.get("conditions") or {}
        refund = conditions.get("refund_before_departure") or {}
        change = conditions.get("change_before_departure") or {}
        pay = raw.get("payment_requirements")
        hold_terms = None
        if pay:
            hold_terms = HoldTerms(
                requires_instant_payment=pay["requires_instant_payment"],
                price_guarantee_expires_at=pay.get("price_guarantee_expires_at"),
                payment_required_by=pay.get("payment_required_by"),
            )
        return FlightOffer(
            offer_id=raw["id"],
            vendor=self.name,
            airline=raw["owner"]["name"],
            outbound=legs[0],
            inbound=legs[1] if len(legs) > 1 else None,
            price=Decimal(raw["total_amount"]),
            currency=raw["total_currency"],
            refundable=refund.get("allowed"),
            changeable=change.get("allowed"),
            refund_penalty=self._penalty(refund),
            change_penalty=self._penalty(change),
            hold_terms=hold_terms,
            expires_at=raw["expires_at"],
        )

    @staticmethod
    def _penalty(condition: dict) -> Money | None:
        if condition.get("penalty_amount") is None or condition.get("penalty_currency") is None:
            return None
        return Money(amount=Decimal(condition["penalty_amount"]), currency=condition["penalty_currency"])

    @staticmethod
    def _leg(sl: dict, requested_cabin: CabinClass) -> FlightLeg:
        segments = []
        cabin_confirmed = True
        for seg in sl["segments"]:
            # Cabin actually sold on this segment. Duffel can omit it; we then record the cabin we
            # asked for but flag it, so policy does not treat a guess as a fact.
            passengers = seg.get("passengers") or [{}]
            if not passengers[0].get("cabin_class"):
                cabin_confirmed = False
            marketing = seg["marketing_carrier"]["iata_code"]
            operating = (seg.get("operating_carrier") or {}).get("iata_code")
            segments.append(
                FlightSegment(
                    origin=seg["origin"]["iata_code"],
                    destination=seg["destination"]["iata_code"],
                    marketing_carrier=marketing,
                    operating_carrier=operating if operating != marketing else None,
                    flight_number=seg["marketing_carrier_flight_number"],
                    depart=seg["departing_at"],
                    arrive=seg["arriving_at"],
                    cabin=passengers[0].get("cabin_class") or requested_cabin,
                    aircraft=(seg.get("aircraft") or {}).get("name"),
                    baggage=tuple(
                        Baggage(kind=b["type"], quantity=b["quantity"])
                        for b in passengers[0].get("baggages") or []
                        if b.get("type") in ("checked", "carry_on")
                    ),
                )
            )
        first, last = segments[0], segments[-1]
        return FlightLeg(
            origin=sl["origin"]["iata_code"],
            destination=sl["destination"]["iata_code"],
            origin_country=sl["origin"].get("iata_country_code"),
            destination_country=sl["destination"].get("iata_country_code"),
            fare_brand=sl.get("fare_brand_name"),
            flight=first.marketing_carrier + first.flight_number,
            depart=first.depart,
            arrive=last.arrive,
            stops=len(segments) - 1,
            # Policy judges the highest cabin flown: a business segment must not hide behind an economy one.
            cabin=max((seg.cabin for seg in segments), key=CABIN_RANK.__getitem__),
            cabin_confirmed=cabin_confirmed,
            duration=sl["duration"],
            segments=tuple(segments),
        )


@functools.cache
def get_vendor() -> FlightVendor:
    """The flight vendor, built on first use. DuffelVendor reads its token when constructed, so a
    module that only imports this (tools, tests) does not need the token.
    SHORTCUT: one vendor in test mode for every tenant. Real fix: choose by Tenant.vendor_mode."""
    return DuffelVendor()


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    vendor: FlightVendor = DuffelVendor()
    print("--- round trip YVR-YYZ")
    result = vendor.search("YVR", "YYZ", "2026-11-17", return_date="2026-11-20", max_price=Decimal("600"))
    print("skipped:", result.model_dump(exclude={"offers"}))
    for o in result.offers:
        print(o.describe(), "|", o.fingerprint[:12], "| hold:", o.hold_terms.model_dump(mode="json"))
    print("--- round trip YXS-YHZ, nonstop only")
    for o in vendor.search("YXS", "YHZ", "2026-11-17", return_date="2026-11-20", max_stops=0).offers:
        print(o.describe())
    print("--- one-way business")
    for o in vendor.search("YVR", "YYZ", "2026-11-17", cabin="business", limit=3).offers:
        print(o.describe())
