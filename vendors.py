"""Vendor adapters: every flight vendor normalizes to FlightOffer behind FlightVendor."""

import os
from decimal import Decimal
from typing import Literal, Protocol

import httpx
from pydantic import BaseModel, ConfigDict, Field


# Duffel's cabin vocabulary doubles as ours; another vendor's adapter maps to these.
CabinClass = Literal["economy", "premium_economy", "business", "first"]


class FlightOffer(BaseModel):
    """One priced offer, normalized across vendors. Frozen: an offer is a snapshot (WOC)."""

    model_config = ConfigDict(frozen=True)

    offer_id: str
    vendor: str
    airline: str
    flight: str
    depart: str
    stops: int = Field(ge=0)
    cabin: CabinClass
    duration: str
    price: Decimal = Field(ge=0)
    currency: str
    expires_at: str  # WOC: the offer's window


class FlightVendor(Protocol):
    def search(
        self,
        origin: str,
        destination: str,
        date: str,
        max_price: Decimal | None = None,
        max_stops: int | None = None,
        currency: str = "USD",
        limit: int = 5,
        cabin: CabinClass = "economy",
    ) -> list[FlightOffer]: ...


class DuffelVendor:
    """Duffel flights (v2). Duffel has no price filter, so we sort by total_amount and cut."""

    name = "duffel"

    def __init__(self, token: str | None = None, base_url: str = "https://api.duffel.com"):
        self.client = httpx.Client(
            base_url=base_url,
            timeout=60,
            headers={
                "Authorization": f"Bearer {token or os.environ['DUFFEL_ACCESS_TOKEN']}",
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
        max_price: Decimal | None = None,
        max_stops: int | None = None,
        currency: str = "USD",
        limit: int = 5,
        cabin: CabinClass = "economy",
    ) -> list[FlightOffer]:
        # Duffel's max_connections defaults to 1, so "no limit" must be sent explicitly as 2 (its max).
        max_connections = 2 if max_stops is None else max(0, min(max_stops, 2))
        # 1. Create the search without downloading every offer.
        r = self.client.post(
            "/air/offer_requests",
            params={"return_offers": "false"},
            json={
                "data": {
                    "slices": [{"origin": origin, "destination": destination, "departure_date": date}],
                    "passengers": [{"type": "adult"}],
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

        cap = Decimal(str(max_price)) if max_price is not None else None
        results: list[FlightOffer] = []
        for raw in r.json()["data"]:
            offer = self._normalize(raw, requested_cabin=cabin)
            # SHORTCUT: no FX conversion; offers in other currencies are skipped.
            if offer.currency != currency:
                continue
            if cap is not None and offer.price > cap:
                break  # sorted ascending: everything after is over the cap
            results.append(offer)
            if len(results) == limit:
                break
        return results

    def _normalize(self, raw: dict, requested_cabin: CabinClass) -> FlightOffer:
        sl = raw["slices"][0]
        first = sl["segments"][0]
        # Cabin actually sold on the first segment; Duffel can omit it, so fall back to what we asked for.
        # SHORTCUT: mixed-cabin itineraries report the first segment only. Real fix: lowest cabin across segments.
        passengers = first.get("passengers") or [{}]
        cabin = passengers[0].get("cabin_class") or requested_cabin
        return FlightOffer(
            offer_id=raw["id"],
            vendor=self.name,
            airline=raw["owner"]["name"],
            flight=first["marketing_carrier"]["iata_code"] + first["marketing_carrier_flight_number"],
            depart=first["departing_at"],
            stops=len(sl["segments"]) - 1,
            cabin=cabin,
            duration=sl["duration"],
            price=Decimal(raw["total_amount"]),
            currency=raw["total_currency"],
            expires_at=raw["expires_at"],
        )


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    vendor: FlightVendor = DuffelVendor()
    for stops in (None, 0):
        print(f"--- max_stops={stops}")
        for o in vendor.search("YVR", "YYZ", "2026-11-17", max_price=Decimal("400"), max_stops=stops):
            print(o.flight, o.airline, o.price, o.currency, "stops:", o.stops)
    for cabin in ("premium_economy", "business", "first"):
        print(f"--- cabin={cabin}")
        for o in vendor.search("YVR", "YYZ", "2026-11-17", cabin=cabin, limit=3):
            print(o.flight, o.airline, o.price, o.currency, "stops:", o.stops, "cabin:", o.cabin)
