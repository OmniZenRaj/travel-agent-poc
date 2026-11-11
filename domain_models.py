"""Domain models: every Pydantic model that crosses a module boundary lives here.

No framework imports (LangChain, LangGraph, httpx): this file is the shared vocabulary
for adapters, policy, the graph and, later, the API contract.
"""

import datetime as dt
from decimal import Decimal
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# ----------------------------------------------------------------- flights
# Duffel's cabin vocabulary doubles as ours; another vendor's adapter maps to these.
CabinClass = Literal["economy", "premium_economy", "business", "first"]


class FlightLeg(BaseModel):
    """One direction of travel (a Duffel "slice"): outbound or return."""

    model_config = ConfigDict(frozen=True)

    flight: str  # first segment's flight number
    depart: str
    stops: int = Field(ge=0)
    cabin: CabinClass
    duration: str


class FlightOffer(BaseModel):
    """One priced offer, normalized across vendors. Frozen: an offer is a snapshot (WOC).

    price is the total for the whole itinerary (both legs on a round trip).
    """

    model_config = ConfigDict(frozen=True)

    offer_id: str
    vendor: str
    airline: str
    outbound: FlightLeg
    inbound: FlightLeg | None = None  # None = one-way
    price: Decimal = Field(ge=0)
    currency: str
    expires_at: str  # WOC: the offer's window

    @property
    def legs(self) -> tuple[FlightLeg, ...]:
        return (self.outbound, self.inbound) if self.inbound else (self.outbound,)

    @property
    def max_stops(self) -> int:
        """Worst leg; what "nonstop" ranking and filtering look at."""
        return max(leg.stops for leg in self.legs)

    def describe(self) -> str:
        legs = " | ".join(f"{l.flight} {l.depart[:16]} stops:{l.stops} {l.cabin}" for l in self.legs)
        return f"{self.airline} {self.price} {self.currency}  {legs}"


# -------------------------------------------------------------------- trip
NonstopPreference = Literal["require", "prefer", "any"]


class TripDraft(BaseModel):
    """LLM-facing: every field optional, so the model can say "not stated" instead of guessing."""

    origin: str | None = Field(default=None, description="IATA airport code, e.g. YVR")
    destination: str | None = Field(default=None, description="IATA airport code, e.g. YYZ")
    date: dt.date | None = Field(default=None, description="Outbound departure date")
    return_date: dt.date | None = Field(default=None, description="Return date, only if stated")
    one_way: bool | None = Field(default=None, description="True only if the traveler explicitly said one-way")
    max_price: Decimal | None = Field(default=None, description="Cap on the whole trip, only if stated")
    currency: str | None = Field(default=None, description="ISO 4217 currency of max_price")
    nonstop: NonstopPreference | None = Field(default=None, description="require = hard filter, prefer = ranking only")
    cabin: CabinClass | None = Field(default=None, description="Cabin the traveler asked for")


class TripRequest(BaseModel):
    """Code-facing: complete and validated. Nothing downstream runs on a draft."""

    model_config = ConfigDict(frozen=True)

    origin: str = Field(pattern=r"^[A-Z]{3}$")
    destination: str = Field(pattern=r"^[A-Z]{3}$")
    date: dt.date
    return_date: dt.date | None = None  # None = an explicit one-way (finalize enforces "explicit")
    max_price: Decimal | None = Field(default=None, gt=0)  # cap on the itinerary total
    currency: str = Field(default="USD", pattern=r"^[A-Z]{3}$")
    nonstop: NonstopPreference = "any"
    cabin: CabinClass = "economy"  # the traveler's ASK; policy decides what is allowed

    @field_validator("date")
    @classmethod
    def _not_in_past(cls, v: dt.date) -> dt.date:
        if v < dt.date.today():
            raise ValueError("departure date is in the past")
        return v

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.origin == self.destination:
            raise ValueError("origin and destination are the same")
        if self.return_date and self.return_date < self.date:
            raise ValueError("return date is before the departure date")
        return self


# ------------------------------------------------------------------ policy
class Policy(BaseModel):
    """Travel policy as config, effective-dated."""

    model_config = ConfigDict(frozen=True)

    effective_from: dt.date
    max_fare: Decimal
    currency: str
    allowed_cabins: tuple[CabinClass, ...]


class PolicyVerdict(BaseModel):
    model_config = ConfigDict(frozen=True)

    offer_id: str
    in_policy: bool
    reasons: tuple[str, ...] = ()


# --------------------------------------------------------------------- WOC
class ApprovalSnapshot(BaseModel):
    """WOC: what the human approved. Like an ETag that also expires."""

    model_config = ConfigDict(frozen=True)

    offer_id: str
    offer_hash: str
    price: Decimal
    currency: str
    expires_at: str
