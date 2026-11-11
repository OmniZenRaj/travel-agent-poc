"""Vendor adapters: every flight vendor normalizes to FlightOffer behind FlightVendor."""

import os
from decimal import Decimal
from typing import Protocol

import httpx

from domain_models import CabinClass, FlightLeg, FlightOffer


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
        return_date: str | None = None,
        max_price: Decimal | None = None,
        max_stops: int | None = None,
        currency: str = "USD",
        limit: int = 5,
        cabin: CabinClass = "economy",
    ) -> list[FlightOffer]:
        # Duffel's max_connections defaults to 1, so "no limit" must be sent explicitly as 2 (its max).
        max_connections = 2 if max_stops is None else max(0, min(max_stops, 2))
        # Round trip = two slices in one request, so Duffel prices the itinerary as a whole.
        slices = [{"origin": origin, "destination": destination, "departure_date": date}]
        if return_date:
            slices.append({"origin": destination, "destination": origin, "departure_date": return_date})
        # 1. Create the search without downloading every offer.
        r = self.client.post(
            "/air/offer_requests",
            params={"return_offers": "false"},
            json={
                "data": {
                    "slices": slices,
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
        legs = [self._leg(sl, requested_cabin) for sl in raw["slices"]]
        return FlightOffer(
            offer_id=raw["id"],
            vendor=self.name,
            airline=raw["owner"]["name"],
            outbound=legs[0],
            inbound=legs[1] if len(legs) > 1 else None,
            price=Decimal(raw["total_amount"]),
            currency=raw["total_currency"],
            expires_at=raw["expires_at"],
        )

    @staticmethod
    def _leg(sl: dict, requested_cabin: CabinClass) -> FlightLeg:
        first = sl["segments"][0]
        # Cabin actually sold on the first segment; Duffel can omit it, so fall back to what we asked for.
        # SHORTCUT: mixed-cabin legs report the first segment only. Real fix: lowest cabin across segments.
        passengers = first.get("passengers") or [{}]
        return FlightLeg(
            flight=first["marketing_carrier"]["iata_code"] + first["marketing_carrier_flight_number"],
            depart=first["departing_at"],
            stops=len(sl["segments"]) - 1,
            cabin=passengers[0].get("cabin_class") or requested_cabin,
            duration=sl["duration"],
        )


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()
    vendor: FlightVendor = DuffelVendor()
    print("--- round trip YVR-YYZ")
    for o in vendor.search("YVR", "YYZ", "2026-11-17", return_date="2026-11-20", max_price=Decimal("600")):
        print(o.describe())
    print("--- round trip YXS-YHZ, nonstop only")
    for o in vendor.search("YXS", "YHZ", "2026-11-17", return_date="2026-11-20", max_stops=0):
        print(o.describe())
    print("--- one-way business")
    for o in vendor.search("YVR", "YYZ", "2026-11-17", cabin="business", limit=3):
        print(o.describe())
