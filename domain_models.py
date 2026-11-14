"""Domain models: every Pydantic model that crosses a module boundary lives here.

No framework imports (LangChain, LangGraph, httpx): this file is the shared vocabulary
for adapters, policy, the graph and, later, the API contract.

Sections (one per bounded context; split into files when one grows too large):
  money       Money
  workday     Tenant, Worker, CostCenter, Budget, Worktags, AgentIdentity, Actor, CallerContext,
              TravelerContext  (Workday is system of record)
  traveler    TravelerProfile, TravelDocument, LoyaltyProgram, TravelerPreferences, HotelPreferences, PaymentMethodRef
  flights     FlightSegment, FlightLeg, FlightOffer, AirlineCredit (vendor adapters normalize to these)
  lodging     HotelOffer
  car         CarOffer
  trip        TripDraft, TripRequest (flight level); TripPlanDraft, TripPlanRequest (trip level);
              HotelRequest, CarRequest, Trip (aggregate root)
  itinerary   ItineraryItem, Itinerary, ItineraryChange
  policy      TravelPolicyGroup + rules, PolicyVerdict, PolicyException  (shape follows Workday "Set Up Travel Policy")
  WOC         VendorHold, ApprovalSnapshot, ApprovalRequest, ApprovalDecision, Booking (commit state machine),
              Cancellation, SpendCommitment
  expenses    SpendAuthorization, Receipt, CardTransaction, ExpenseLine, ExpenseReport
  audit       AuditEvent

DDD notes: models with an *_id are entities; the rest are value objects. Every model is frozen and
holds only immutable members (tuples, never dicts or lists): a change is a new version
(model_copy(update=...)), which is what WOC snapshots rely on.
Time: an instant (expiry, decision, booking) is a timezone-aware datetime. A local wall-clock time
at a place (flight departure, car pick-up) stays naive and travels with its location.
Tenancy: tenant_id is the Workday tenant (a customer has several: production, sandbox, ...). It is on
every Workday-owned object and every record we store, and always comes from the signed-in session.
SHORTCUT: the models not yet wired (traveler, itinerary, expenses) do not carry it yet; add it when
they are first stored.
Not yet wired into the graph: traveler, lodging, car, TripPlan*, itinerary, PolicyException, ApprovalRequest,
Cancellation, SpendCommitment, Receipt, CardTransaction, AuditEvent.
"""

import datetime as dt
import hashlib
import json
import re
from decimal import Decimal
from typing import Annotated, Literal, Self

from pydantic import (
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

AirportCode = Annotated[str, StringConstraints(pattern=r"^[A-Z]{3}$")]  # IATA


def _date_from_parts(value: object) -> object:
    """[2026, 12, 8] -> date(2026, 12, 8). Anything else is left for Pydantic to validate."""
    if isinstance(value, (list, tuple)) and len(value) == 3 and all(type(part) is int for part in value):
        return dt.date(*value)
    return value


# A calendar date held in graph state. Use it for every date on a model the graph stores.
# SHORTCUT: the Agent Server reads checkpoints back in a JSON-friendly form in which a date is
# [year, month, day], then validates the graph state from that; a plain dt.date fails there and the
# thread's history becomes unreadable (HTTP 400 in Studio). Seen on langgraph 1.2.19 and 1.2.22.
# Real fix: upstream, the JSON-friendly reader should give an ISO string like it does for datetime.
# tests/test_trip_workflow_state.py fails if a stored model carries a date this does not cover.
StateDate = Annotated[dt.date, BeforeValidator(_date_from_parts)]


def _canonical(value: object) -> object:
    """One spelling per value, so equal content always hashes the same."""
    if isinstance(value, Decimal):
        return format(value.normalize(), "f")  # 253.990 and 253.99 -> "253.99"
    if isinstance(value, dt.datetime):
        return value.astimezone(dt.UTC).isoformat()
    if isinstance(value, (dt.date, dt.time)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _canonical(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    return value


def content_hash(model: BaseModel, exclude: set[str] | None = None) -> str:
    """SHA-256 of a model's content in canonical form. `exclude` drops volatile top-level fields."""
    body = _canonical(model.model_dump(mode="python", exclude=exclude))
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# ------------------------------------------------------------------- money
class Money(BaseModel):
    """Amount + currency travel together. Decimal, never float."""

    model_config = ConfigDict(frozen=True)

    amount: Decimal
    currency: str = Field(pattern=r"^[A-Z]{3}$")

    def __str__(self) -> str:
        return f"{self.amount} {self.currency}"


# ----------------------------------------------------------------- workday
# Read-only copies of Workday-owned data. In the POC these come from seed data; in production
# from Workday APIs. Field choice follows what Workday travel policy groups can match on
# (users, departments, legal entities, cost centres, offices, job titles, countries, worker types).
TenantId = Annotated[str, StringConstraints(min_length=1, pattern=r"^[a-z0-9_]+$")]
# Workday tenant types. A sandbox is a copy of production used for testing.
TenantKind = Literal["production", "sandbox", "sandbox_preview", "implementation"]


class Tenant(BaseModel):
    """One Workday tenant: the isolation boundary. A customer has several (production, sandbox, ...),
    so this is not the customer. Everything the agent reads or stores belongs to exactly one tenant."""

    model_config = ConfigDict(frozen=True)

    tenant_id: TenantId
    customer: str
    kind: TenantKind

    @property
    def vendor_mode(self) -> Literal["live", "test"]:
        """Only a production tenant may book for real; every other kind uses the vendor's test mode."""
        return "live" if self.kind == "production" else "test"


WorkerType = Literal["employee", "contingent_worker"]


class Worker(BaseModel):
    model_config = ConfigDict(frozen=True)

    tenant_id: TenantId
    worker_id: str
    name: str
    email: str
    worker_type: WorkerType = "employee"
    job_title: str
    manager_id: str | None = None  # default approver ("Employee's manager")
    supervisory_org: str  # who they report into (people hierarchy); Workday "department"
    cost_center_id: str  # where their spend lands by default (money hierarchy)
    company: str  # legal entity
    office: str
    country: str = Field(pattern=r"^[A-Z]{2}$")  # ISO 3166-1 alpha-2; domestic vs international
    home_airport: str | None = Field(default=None, pattern=r"^[A-Z]{3}$")


class CostCenter(BaseModel):
    model_config = ConfigDict(frozen=True)

    tenant_id: TenantId
    cost_center_id: str
    name: str
    manager_id: str  # approves spend against this cost center


class InsufficientBudget(Exception):
    """A reservation would take the budget below zero."""


class StaleBudget(Exception):
    """The budget changed since it was read; re-read and try again."""


class Budget(BaseModel):
    """A cost center's travel budget for one fiscal period.

    reserved  = set aside for a booking that is approved or in flight, not yet confirmed
    committed = confirmed bookings and spend authorizations, not yet expensed
    spent     = expensed

    version increases on every change. A writer states the version it read; a mismatch means
    someone else got there first (the same If-Match idea as WOC, applied to money).
    """

    model_config = ConfigDict(frozen=True)

    tenant_id: TenantId
    cost_center_id: str
    period_start: dt.date
    period_end: dt.date
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    amount: Decimal = Field(ge=0)
    reserved: Decimal = Field(default=Decimal("0"), ge=0)
    committed: Decimal = Field(default=Decimal("0"), ge=0)
    spent: Decimal = Field(default=Decimal("0"), ge=0)
    version: int = Field(default=1, ge=1)

    @property
    def period_id(self) -> str:
        return f"{self.cost_center_id}:{self.period_start.isoformat()}"

    @property
    def available(self) -> Money:
        return Money(amount=self.amount - self.reserved - self.committed - self.spent, currency=self.currency)

    def covers(self, day: dt.date) -> bool:
        return self.period_start <= day <= self.period_end

    def reserve(self, amount: Money, expected_version: int) -> "Budget":
        """Set money aside BEFORE the vendor is called. Returns the new budget.

        In production this is one conditional UPDATE ... WHERE version = :expected AND available >= :amount.
        """
        if expected_version != self.version:
            raise StaleBudget(f"budget is at version {self.version}, caller read {expected_version}")
        if amount.currency != self.currency:
            raise ValueError(f"reservation in {amount.currency} against a {self.currency} budget")  # SHORTCUT: no FX
        if amount.amount <= 0:
            raise ValueError("a reservation must be more than zero")
        if amount.amount > self.available.amount:
            raise InsufficientBudget(f"{amount} requested, {self.available} available")
        return self.model_copy(update={"reserved": self.reserved + amount.amount, "version": self.version + 1})

    def settle(self, amount: Money, outcome: Literal["confirmed", "released"]) -> "Budget":
        """Finish a reservation: confirmed moves it to committed, released gives it back."""
        if amount.currency != self.currency or amount.amount > self.reserved:
            raise ValueError("settlement does not match a reservation on this budget")
        update = {"reserved": self.reserved - amount.amount, "version": self.version + 1}
        if outcome == "confirmed":
            update["committed"] = self.committed + amount.amount
        return self.model_copy(update=update)


class Worktags(BaseModel):
    """Workday's accounting dimensions on a transaction. Cost center is the one we enforce."""

    model_config = ConfigDict(frozen=True)

    cost_center_id: str
    project: str | None = None


# Workday's two agent execution modes. delegate: the agent acts on behalf of a signed-in user, and
# may do only what that user may do AND its skills allow. ambient: the agent acts as itself on a
# trigger or schedule, with its own narrow permissions.
AgentMode = Literal["delegate", "ambient"]


class AgentIdentity(BaseModel):
    """The agent's own account in one tenant: Workday's Agent System User (ASU).

    Workday creates one per execution mode when the agent is registered in a tenant's Agent System
    of Record, each with its own OAuth client. It is never a shared service account, so every action
    can be traced to the agent and, in delegate mode, to the user it acted for.
    SHORTCUT: no credentials here; in production the identity is an OAuth client held by Workday.
    """

    model_config = ConfigDict(frozen=True)

    tenant_id: TenantId
    agent_id: str  # the ASU's id; what Actor.actor_id holds when kind == "agent"
    name: str
    mode: AgentMode


ActorKind = Literal["worker", "agent", "system"]


class Actor(BaseModel):
    """Who did something. Agents are first-class actors (Workday registers them in the Agent
    System of Record) and always act on behalf of a worker."""

    model_config = ConfigDict(frozen=True)

    kind: ActorKind
    actor_id: str  # Worker.worker_id, or the registered agent's id
    on_behalf_of: str | None = None  # Worker.worker_id when kind == "agent"

    @model_validator(mode="after")
    def _agent_has_principal(self) -> Self:
        if self.kind == "agent" and not self.on_behalf_of:
            raise ValueError("an agent must act on behalf of a worker")
        return self


class CallerContext(BaseModel):
    """The authenticated caller and their scope: tenant, signed-in traveler, and the trip this run is for.

    Built by the server from the login session and fixed for the whole run. It is LangGraph's run
    "context" (read-only facts), not the conversation, which accumulates in state. Nodes and tools
    receive it from the runtime; it is never a tool argument, so the model cannot choose a tenant
    or act as someone else.
    """

    model_config = ConfigDict(frozen=True)

    tenant_id: TenantId
    traveler_id: str  # Worker.worker_id of the signed-in user
    trip_id: str


class TravelerContext(BaseModel):
    """What an agent needs to know about the traveler to plan a trip. No documents, no contact details."""

    model_config = ConfigDict(frozen=True)

    name: str
    job_title: str
    office: str
    country: str
    home_airport: str | None
    cost_center_id: str
    policy_id: str
    policy_name: str
    policy_currency: str


# ---------------------------------------------------------------- traveler
# What booking needs beyond the HR record. Sensitive: keep out of graph state and the Store;
# pass ids and fetch at the point of use.
SeatPreference = Literal["aisle", "window", "middle", "none"]
TravelDocumentType = Literal["passport", "known_traveler_number", "redress_number", "national_id"]
LoyaltyKind = Literal["airline", "hotel", "car"]


class TravelDocument(BaseModel):
    model_config = ConfigDict(frozen=True)

    document_type: TravelDocumentType
    number: str
    issuing_country: str = Field(pattern=r"^[A-Z]{2}$")
    expires_on: dt.date | None = None


class LoyaltyProgram(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: LoyaltyKind
    supplier_code: str  # airline IATA code, hotel chain code, or car company code
    member_number: str


BedType = Literal["king", "queen", "double", "twin"]
HotelAmenity = Literal["breakfast", "fitness_center", "wifi", "parking", "pool", "airport_shuttle", "restaurant"]


class HotelPreferences(BaseModel):
    model_config = ConfigDict(frozen=True)

    bed_type: BedType | None = None
    amenities: tuple[HotelAmenity, ...] = ()  # wished for, not required
    preferred_chains: tuple[str, ...] = ()  # hotel chain codes


class TravelerPreferences(BaseModel):
    """Soft constraints: they affect ranking and fill in what a request leaves unsaid.
    They never change what policy allows."""

    model_config = ConfigDict(frozen=True)

    home_base: str | None = None  # city the traveler starts from, e.g. "Vancouver, BC"
    preferred_airports: tuple[AirportCode, ...] = ()  # near home base, most preferred first
    seat: SeatPreference = "none"
    extra_legroom: bool = False  # "if available": a wish, and policy decides whether a paid seat is allowed
    nonstop: Literal["prefer", "any"] = "any"
    preferred_airlines: tuple[str, ...] = ()  # IATA airline codes, most preferred first
    hotel: HotelPreferences = HotelPreferences()
    earliest_departure: dt.time | None = None
    latest_arrival: dt.time | None = None


class PaymentMethodRef(BaseModel):
    """A pointer to a payment method held elsewhere. Card numbers never enter this system."""

    model_config = ConfigDict(frozen=True)

    payment_method_id: str
    kind: Literal["corporate_card", "central_bill", "personal_card"]
    last4: str | None = Field(default=None, pattern=r"^\d{4}$")


class TravelerProfile(BaseModel):
    """Identity as it must appear on a ticket, plus preferences. One per Worker."""

    model_config = ConfigDict(frozen=True)

    worker_id: str
    legal_given_name: str  # must match the travel document
    legal_family_name: str
    born_on: dt.date
    email: str
    phone: str  # E.164
    documents: tuple[TravelDocument, ...] = ()
    loyalty_programs: tuple[LoyaltyProgram, ...] = ()
    preferences: TravelerPreferences = TravelerPreferences()
    default_payment: PaymentMethodRef | None = None

    def loyalty_for(self, kind: LoyaltyKind, supplier_code: str) -> LoyaltyProgram | None:
        """The membership to attach when booking with this supplier, if the traveler has one."""
        return next((p for p in self.loyalty_programs if p.kind == kind and p.supplier_code == supplier_code), None)


# ----------------------------------------------------------------- flights
# Workday's booking types. Travel policy sets approval actions for air, hotel, car and rail;
# payment methods and supplier tiers also cover black car (chauffeured ground transport).
BookingType = Literal["air", "hotel", "car", "rail", "black_car"]

# Duffel's cabin vocabulary doubles as ours; another vendor's adapter maps to these.
CabinClass = Literal["economy", "premium_economy", "business", "first"]
CABIN_RANK: dict[str, int] = {"economy": 0, "premium_economy": 1, "business": 2, "first": 3}


def parse_duration_hours(duration: str) -> Decimal:
    """ISO 8601 duration (e.g. PT5H2M, P1DT2H) -> hours. Rejects empty and unparseable values."""
    m = re.fullmatch(r"P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:\d+(?:\.\d+)?S)?)?", duration)
    if not m or not any(m.groups()):
        raise ValueError(f"unparseable duration {duration!r}")
    days, hours, minutes = (int(g or 0) for g in m.groups())
    return Decimal(days * 24 * 60 + hours * 60 + minutes) / 60


class Baggage(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: Literal["checked", "carry_on"]
    quantity: int = Field(ge=0)


class HoldTerms(BaseModel):
    """What the vendor offers if we hold instead of paying now (Duffel: payment_requirements).

    Three cases, and the approval window depends on which one applies:
      requires_instant_payment            cannot be held; the window is the offer's own expiry
      held, price_guarantee_expires_at    seat AND price are safe until the earlier deadline
      held, no price guarantee            the seat is safe until payment_required_by; the price is not
    """

    model_config = ConfigDict(frozen=True)

    requires_instant_payment: bool
    price_guarantee_expires_at: AwareDatetime | None = None
    payment_required_by: AwareDatetime | None = None

    @property
    def holdable(self) -> bool:
        return not self.requires_instant_payment and self.payment_required_by is not None


class FlightSegment(BaseModel):
    """One takeoff and landing. A nonstop leg has one segment."""

    model_config = ConfigDict(frozen=True)

    origin: str
    destination: str
    marketing_carrier: str  # IATA airline code on the ticket
    operating_carrier: str | None = None  # who actually flies it, if different
    flight_number: str
    depart: str
    arrive: str
    cabin: CabinClass
    aircraft: str | None = None
    seat: str | None = None  # e.g. "14C", once assigned
    baggage: tuple[Baggage, ...] = ()  # included allowance; part of what the approver approves


class FlightLeg(BaseModel):
    """One direction of travel (a Duffel "slice"): outbound or return."""

    model_config = ConfigDict(frozen=True)

    origin: str
    destination: str
    origin_country: str | None = None  # ISO alpha-2, when the vendor provides it
    destination_country: str | None = None
    flight: str  # first segment's flight number
    depart: str  # local wall-clock time at the origin airport
    arrive: str | None = None  # local wall-clock time at the destination airport
    stops: int = Field(ge=0)
    cabin: CabinClass  # the HIGHEST cabin on any segment: that is what policy must judge
    cabin_confirmed: bool = True  # False when the vendor did not state the cabin sold on every segment
    fare_brand: str | None = None  # e.g. "Basic"; policy can restrict by fare name
    duration: str  # ISO 8601, e.g. PT5H2M
    segments: tuple[FlightSegment, ...] = ()

    @field_validator("duration")
    @classmethod
    def _duration_parses(cls, v: str) -> str:
        parse_duration_hours(v)  # fail at the adapter boundary, not inside the policy check
        return v

    @field_validator("depart", "arrive")
    @classmethod
    def _local_time_parses(cls, v: str | None) -> str | None:
        if v is not None:
            dt.datetime.fromisoformat(v)  # policy reads the date out of this; reject garbage here
        return v

    @property
    def duration_hours(self) -> Decimal:
        return parse_duration_hours(self.duration)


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
    refundable: bool | None = None  # before departure; None = vendor did not say
    changeable: bool | None = None
    refund_penalty: Money | None = None  # fee to refund before departure, when the vendor states one
    change_penalty: Money | None = None
    hold_terms: HoldTerms | None = None  # None = vendor did not say; treat as pay-now
    expires_at: AwareDatetime  # how long this quote can be turned into an order

    @property
    def content_hash(self) -> str:
        """What an approval pins: flights, segments, cabins, fare brand, baggage, refund and change
        terms, price and currency. Excludes the time-limited wrapper (offer_id, expires_at,
        hold_terms): a vendor re-quote of the same thing at the same price must still match."""
        return content_hash(self, exclude={"offer_id", "expires_at", "hold_terms"})

    @property
    def total(self) -> Money:
        return Money(amount=self.price, currency=self.currency)

    @property
    def is_international(self) -> bool | None:
        """None when the vendor gave no country codes."""
        countries = {c for leg in self.legs for c in (leg.origin_country, leg.destination_country)}
        return None if None in countries else len(countries) > 1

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


class AirlineCredit(BaseModel):
    """Value left on an unused or cancelled ticket, usable on a later booking with that airline."""

    model_config = ConfigDict(frozen=True)

    credit_id: str
    worker_id: str
    airline: str  # IATA airline code
    amount: Money
    expires_on: dt.date
    source_booking_id: str | None = None


# ----------------------------------------------------------------- lodging
class HotelOffer(BaseModel):
    """One priced room for a stay. Frozen snapshot, like FlightOffer."""

    model_config = ConfigDict(frozen=True)

    offer_id: str
    vendor: str
    hotel_id: str
    hotel_name: str
    chain_code: str | None = None
    city: str
    country: str = Field(pattern=r"^[A-Z]{2}$")
    address: str | None = None
    star_rating: Decimal | None = Field(default=None, ge=0, le=5)
    check_in: dt.date
    check_out: dt.date
    room_type: str
    bed_type: BedType | None = None
    amenities: tuple[HotelAmenity, ...] = ()
    nightly_rate: Money  # before taxes and fees
    total: Money  # all nights, taxes and fees included
    free_cancellation_until: AwareDatetime | None = None
    expires_at: AwareDatetime

    @model_validator(mode="after")
    def _stay_is_positive(self) -> Self:
        if self.check_out <= self.check_in:
            raise ValueError("check-out must be after check-in")
        return self

    @property
    def nights(self) -> int:
        return (self.check_out - self.check_in).days


# --------------------------------------------------------------------- car
# Categories follow Workday's car policy list.
CarCategory = Literal["mini", "economy", "compact", "mid_size", "standard", "full_size", "premium", "suv", "van"]
CarEngineType = Literal["petrol", "diesel", "hybrid", "electric"]


class CarOffer(BaseModel):
    model_config = ConfigDict(frozen=True)

    offer_id: str
    vendor: str
    supplier: str  # rental company
    category: CarCategory
    engine_type: CarEngineType | None = None
    pickup_location: str
    dropoff_location: str
    pickup_at: dt.datetime
    dropoff_at: dt.datetime
    daily_rate: Money  # before taxes and fees
    total: Money
    free_cancellation_until: AwareDatetime | None = None
    expires_at: AwareDatetime

    @model_validator(mode="after")
    def _rental_is_positive(self) -> Self:
        if self.dropoff_at <= self.pickup_at:
            raise ValueError("drop-off must be after pick-up")
        return self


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
    date: StateDate
    return_date: StateDate | None = None  # None = an explicit one-way (finalize enforces "explicit")
    max_price: Decimal | None = Field(default=None, gt=0)  # cap on the itinerary total
    currency: str = Field(default="USD", pattern=r"^[A-Z]{3}$")
    nonstop: NonstopPreference = "any"
    cabin: CabinClass = "economy"  # the traveler's ASK; policy decides what is allowed

    # No "not in the past" rule here: that is true only at intake time (trip.finalize checks it).
    # A stored request must still load after its departure date has passed.

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.origin == self.destination:
            raise ValueError("origin and destination are the same")
        if self.return_date and self.return_date < self.date:
            raise ValueError("return date is before the departure date")
        return self


class HotelRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    city: str
    check_in: dt.date
    check_out: dt.date
    near: str | None = None  # address or landmark, e.g. the office or venue
    max_nightly_rate: Money | None = None

    @model_validator(mode="after")
    def _stay_is_positive(self) -> Self:
        if self.check_out <= self.check_in:
            raise ValueError("check-out must be after check-in")
        return self


class CarRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    pickup_location: str
    dropoff_location: str | None = None  # None = return to the pickup location
    pickup_at: dt.datetime
    dropoff_at: dt.datetime
    category: CarCategory | None = None


class TripPlanDraft(BaseModel):
    """LLM-facing, trip level: what the traveler said about the whole trip. Every field optional.

    "I need to book a trip to Las Vegas October 12-15" fills destination_city and both dates and
    nothing else; code fills the rest from the traveler's profile or asks.
    """

    destination_city: str | None = Field(default=None, description="City the traveler is going to")
    origin_city: str | None = Field(default=None, description="Only if the traveler said where they leave from")
    start_date: dt.date | None = Field(default=None, description="First day of the trip")
    end_date: dt.date | None = Field(default=None, description="Last day of the trip, only if stated")
    one_way: bool | None = Field(default=None, description="True only if the traveler explicitly said one-way")
    include_hotel: bool | None = Field(default=None, description="False only if the traveler said no hotel")
    include_car: bool | None = Field(default=None, description="True only if the traveler asked for a rental car")
    business_purpose: str | None = Field(default=None, description="Why they are travelling, only if stated")
    max_price: Decimal | None = Field(default=None, description="Budget for the whole trip, only if stated")
    currency: str | None = Field(default=None, description="ISO 4217 currency of max_price")
    nonstop: NonstopPreference | None = Field(default=None, description="require = hard filter, prefer = ranking only")
    cabin: CabinClass | None = Field(default=None, description="Cabin the traveler asked for")


class TripPlanRequest(BaseModel):
    """Code-facing, trip level: destination and dates, with airports already resolved
    (from what the traveler said, else from their profile). The traveler confirms this before any search.

    The flight and hotel requests are derived from it, so the two can never disagree on dates.
    When this is wired in, TripRequest becomes the per-route flight request it already is in practice.
    """

    model_config = ConfigDict(frozen=True)

    destination_city: str
    origin_airports: tuple[AirportCode, ...] = Field(min_length=1)  # most preferred first
    destination_airports: tuple[AirportCode, ...] = Field(min_length=1)
    start_date: dt.date
    end_date: dt.date | None = None  # None = an explicit one-way
    include_hotel: bool = True
    include_car: bool = False
    business_purpose: str | None = None
    max_price: Decimal | None = Field(default=None, gt=0)  # whole trip
    currency: str = Field(default="USD", pattern=r"^[A-Z]{3}$")
    nonstop: NonstopPreference = "any"
    cabin: CabinClass = "economy"

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.end_date and self.end_date < self.start_date:
            raise ValueError("end date is before the start date")
        if set(self.origin_airports) & set(self.destination_airports):
            raise ValueError("an airport is both an origin and a destination")
        return self

    @property
    def nights(self) -> int:
        return (self.end_date - self.start_date).days if self.end_date else 0

    def flight_requests(self) -> tuple[TripRequest, ...]:
        """One flight request per origin-destination pair, most preferred first."""
        # SHORTCUT: max_price is passed through as the flight cap. Real fix: split the trip budget
        # between flight and hotel.
        return tuple(
            TripRequest(
                origin=o,
                destination=d,
                date=self.start_date,
                return_date=self.end_date,
                max_price=self.max_price,
                currency=self.currency,
                nonstop=self.nonstop,
                cabin=self.cabin,
            )
            for o in self.origin_airports
            for d in self.destination_airports
        )

    def hotel_request(self) -> "HotelRequest | None":
        """None for a day trip, a one-way, or when the traveler said no hotel."""
        if not self.include_hotel or self.nights == 0:
            return None
        return HotelRequest(city=self.destination_city, check_in=self.start_date, check_out=self.end_date)


TripStatus = Literal["draft", "awaiting_approval", "approved", "booked", "in_progress", "completed", "cancelled"]


class Trip(BaseModel):
    """Aggregate root: the unit a traveler, an approver and Workday Expenses all refer to.

    SHORTCUT: one flight request per trip (a round trip or a one-way). Real fix for multi-city:
    a tuple of flight requests.
    """

    model_config = ConfigDict(frozen=True)

    tenant_id: TenantId
    trip_id: str
    traveler_id: str  # Worker.worker_id
    booked_by: Actor  # the traveler, a travel arranger, or the agent on their behalf
    name: str  # Workday trip cards are named by destination, e.g. "Toronto"
    business_purpose: str
    plan: TripPlanRequest | None = None  # trip-level request the flight and hotel requests derive from
    request: TripRequest
    hotel_request: HotelRequest | None = None
    car_request: CarRequest | None = None
    worktags: Worktags
    status: TripStatus = "draft"
    itinerary_id: str | None = None


# --------------------------------------------------------------- itinerary
_BOOKING_TYPE_OF: dict[type, str] = {FlightOffer: "air", HotelOffer: "hotel", CarOffer: "car"}


class ItineraryItem(BaseModel):
    """One bookable thing on a trip. `offer.offer_id` identifies what was quoted."""

    model_config = ConfigDict(frozen=True)

    item_id: str
    booking_type: BookingType
    offer: FlightOffer | HotelOffer | CarOffer
    personal: bool = False  # e.g. an extra hotel night for personal reasons: not charged to the company
    booking_id: str | None = None  # set once committed

    @model_validator(mode="after")
    def _type_matches_offer(self) -> Self:
        if self.booking_type != _BOOKING_TYPE_OF[type(self.offer)]:
            raise ValueError(f"{type(self.offer).__name__} cannot be a {self.booking_type!r} item")
        return self

    @property
    def total(self) -> Money:
        return self.offer.total


class Itinerary(BaseModel):
    """Everything on a trip at one version. A change produces version + 1, never an edit in place,
    so an approval always points at exactly what was approved."""

    model_config = ConfigDict(frozen=True)

    itinerary_id: str
    trip_id: str
    version: int = Field(default=1, ge=1)
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    items: tuple[ItineraryItem, ...]

    @model_validator(mode="after")
    def _one_currency(self) -> Self:
        # SHORTCUT: no FX, so every item must already be in the itinerary currency.
        other = {i.total.currency for i in self.items} - {self.currency}
        if other:
            raise ValueError(f"items in {sorted(other)} on a {self.currency} itinerary")
        return self

    @property
    def business_total(self) -> Money:
        """What the company pays: personal items excluded."""
        return Money(
            amount=sum((i.total.amount for i in self.items if not i.personal), Decimal("0")), currency=self.currency
        )

    @property
    def personal_total(self) -> Money:
        return Money(
            amount=sum((i.total.amount for i in self.items if i.personal), Decimal("0")), currency=self.currency
        )


ItineraryChangeKind = Literal["add_item", "remove_item", "replace_item", "cancel_trip"]
ItineraryChangeStatus = Literal["proposed", "awaiting_approval", "applied", "rejected", "failed"]


class ItineraryChange(BaseModel):
    """A requested change after booking (add a stop, extend, move the return, add a car).

    One traveler message can produce several changes; they are applied together as one new version.
    """

    model_config = ConfigDict(frozen=True)

    change_id: str
    itinerary_id: str
    from_version: int = Field(ge=1)  # optimistic concurrency: applies only if this is still current
    kind: ItineraryChangeKind
    remove_item_id: str | None = None
    add_item: ItineraryItem | None = None
    reason: str
    requested_by: Actor
    price_difference: Money | None = None  # positive = costs more
    penalty: Money | None = None  # vendor change or cancellation fee
    status: ItineraryChangeStatus = "proposed"

    @model_validator(mode="after")
    def _shape_matches_kind(self) -> Self:
        needs_add = self.kind in ("add_item", "replace_item")
        needs_remove = self.kind in ("remove_item", "replace_item")
        if needs_add != (self.add_item is not None) or needs_remove != (self.remove_item_id is not None):
            raise ValueError(f"{self.kind} has the wrong combination of add_item / remove_item_id")
        return self


# ------------------------------------------------------------------ policy
# Shape follows Workday Travel Booking "Set Up Travel Policy" (Maintain Travel Program > Policy):
# policy groups with members and inheritance, per-booking-type approval actions, and flight rules
# split by domestic / international. effective_from is ours (Workday's page shows no effective dating).
# Workday's six approval actions, least to most restrictive.
#   none         no approval
#   passive      no approval; approver is notified
#   soft         proceeds automatically; approver can reject
#   hard         approver must approve or reject
#   pre_booking  not booked until approved; request and approval each lapse after 24h
#   block        cannot be booked
ApprovalAction = Literal["none", "passive", "soft", "hard", "pre_booking", "block"]
ApproverType = Literal["manager", "designated"]
FareBenchmark = Literal["lowest_fare", "median_fare", "lowest_logical_fare"]
TicketFlexibility = Literal["any", "full_only", "partial_only"]


class ApprovalRule(BaseModel):
    model_config = ConfigDict(frozen=True)

    booking_type: BookingType = "air"
    in_policy: ApprovalAction = "none"
    out_of_policy: ApprovalAction = "hard"


class CabinByDuration(BaseModel):
    """Highest cabin allowed once a leg is at least min_hours long."""

    model_config = ConfigDict(frozen=True)

    min_hours: Decimal = Field(ge=0)
    cabin: CabinClass


class DynamicBudget(BaseModel):
    """Workday "Dynamic Flight Budget": cap relative to what the market offers for this search."""

    model_config = ConfigDict(frozen=True)

    benchmark: FareBenchmark
    percent_over: Decimal = Field(ge=0)  # e.g. 20 = up to 20% above the benchmark


class PriceCapByDuration(BaseModel):
    model_config = ConfigDict(frozen=True)

    min_hours: Decimal = Field(ge=0)
    max_price: Decimal = Field(gt=0)  # in the policy group's currency


class FlightRules(BaseModel):
    """Flight rules for one scope (domestic or international)."""

    model_config = ConfigDict(frozen=True)

    allow_basic_economy: bool = True
    highest_cabin: CabinClass = "economy"
    highest_cabin_by_duration: tuple[CabinByDuration, ...] = ()
    max_price: Decimal | None = Field(default=None, gt=0)  # per booking, policy group currency
    max_price_by_duration: tuple[PriceCapByDuration, ...] = ()
    dynamic_budget: DynamicBudget | None = None
    booking_window_days: int | None = Field(default=None, ge=0)  # booked later than this = out of policy
    refundable: TicketFlexibility = "any"
    changeable: TicketFlexibility = "any"
    out_of_policy_action: ApprovalAction | None = None  # None = use the group's air rule


class CityRateCap(BaseModel):
    model_config = ConfigDict(frozen=True)

    city: str
    max_nightly_rate: Decimal = Field(gt=0)


class HotelRules(BaseModel):
    """Ours: Workday's public policy page documents approval actions for hotels but no rate rules."""

    model_config = ConfigDict(frozen=True)

    max_nightly_rate: Decimal | None = Field(default=None, gt=0)  # policy group currency, before tax
    max_nightly_rate_by_city: tuple[CityRateCap, ...] = ()  # high-cost cities override the default
    max_star_rating: Decimal | None = Field(default=None, ge=0, le=5)
    out_of_policy_action: ApprovalAction | None = None


class CarRules(BaseModel):
    """Follows Workday's car policy: blocked categories and engine types, and a daily price cap."""

    model_config = ConfigDict(frozen=True)

    categories_not_allowed: tuple[CarCategory, ...] = ()
    engine_types_not_allowed: tuple[CarEngineType, ...] = ()
    max_daily_price: Decimal | None = Field(default=None, gt=0)  # excluding taxes and fees
    out_of_policy_action: ApprovalAction | None = None


class SupplierRule(BaseModel):
    """Preferred suppliers rank first; restricted suppliers are out of policy."""

    model_config = ConfigDict(frozen=True)

    booking_type: BookingType
    supplier_code: str
    status: Literal["preferred", "restricted"]


class PolicyMembers(BaseModel):
    """Who a policy group applies to. A worker matches if ANY list matches."""

    model_config = ConfigDict(frozen=True)

    worker_ids: tuple[str, ...] = ()
    supervisory_orgs: tuple[str, ...] = ()
    companies: tuple[str, ...] = ()
    cost_center_ids: tuple[str, ...] = ()
    offices: tuple[str, ...] = ()
    job_titles: tuple[str, ...] = ()
    countries: tuple[str, ...] = ()
    worker_types: tuple[WorkerType, ...] = ()

    def matches(self, w: Worker) -> bool:
        return (
            w.worker_id in self.worker_ids
            or w.supervisory_org in self.supervisory_orgs
            or w.company in self.companies
            or w.cost_center_id in self.cost_center_ids
            or w.office in self.offices
            or w.job_title in self.job_titles
            or w.country in self.countries
            or w.worker_type in self.worker_types
        )


class TravelPolicyGroup(BaseModel):
    """One Workday travel policy group. DEFAULT applies to anyone not in another group."""

    model_config = ConfigDict(frozen=True)

    tenant_id: TenantId
    policy_id: str
    name: str
    parent_id: str | None = None  # group it inherits from
    effective_from: dt.date
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    members: PolicyMembers = PolicyMembers()  # empty on DEFAULT
    approver_type: ApproverType = "manager"
    designated_approver_ids: tuple[str, ...] = ()
    approvals: tuple[ApprovalRule, ...] = ()  # at most one per booking type
    air_domestic: FlightRules = FlightRules()
    air_international: FlightRules = FlightRules()
    hotel: HotelRules = HotelRules()
    car: CarRules = CarRules()
    suppliers: tuple[SupplierRule, ...] = ()
    allow_booker_override: bool = False  # Workday: human travel bookers may override a blocked booking

    @model_validator(mode="after")
    def _well_formed(self) -> Self:
        if self.approver_type == "designated" and not self.designated_approver_ids:
            raise ValueError("designated approver type needs at least one approver")
        types = [r.booking_type for r in self.approvals]
        if len(types) != len(set(types)):
            raise ValueError("more than one approval rule for the same booking type")
        return self

    def approval_rule(self, booking_type: BookingType) -> ApprovalRule:
        """The group's rule for a booking type; the default (none / hard) when it sets none."""
        default = ApprovalRule(booking_type=booking_type)
        return next((r for r in self.approvals if r.booking_type == booking_type), default)

    @property
    def rules_hash(self) -> str:
        return content_hash(self)


class PolicyVerdict(BaseModel):
    """Code's ruling on one offer: in or out, why, and what approval that triggers."""

    model_config = ConfigDict(frozen=True)

    offer_id: str
    policy_id: str
    # Replay inputs: which version of the rules ran, and on what date. With the stored offer,
    # policy.evaluate must reproduce this verdict exactly.
    policy_effective_from: StateDate
    rules_hash: str
    evaluated_on: StateDate
    in_policy: bool
    reasons: tuple[str, ...] = ()
    action: ApprovalAction

    @property
    def bookable(self) -> bool:
        """False when policy blocks the booking outright; the commit gate must refuse it."""
        return self.action != "block"

    @property
    def required_approval(self) -> Literal["hard", "pre_booking", "block"]:
        """Design rule: EVERY booking is approved by a human before it is made.

        Workday's lighter actions (none, passive, soft) let a booking proceed without one. This
        product overlays its own rule on top, so they are all raised to "hard". `action` keeps
        what Workday's policy said, for the audit trail.
        """
        return self.action if self.action in ("pre_booking", "block") else "hard"


PolicyExceptionStatus = Literal["requested", "approved", "denied"]


class PolicyException(BaseModel):
    """A traveler's request to book something out of policy, with their justification."""

    model_config = ConfigDict(frozen=True)

    exception_id: str
    trip_id: str
    verdict: PolicyVerdict  # what was out of policy and why
    justification: str
    requested_by: Actor
    status: PolicyExceptionStatus = "requested"


# --------------------------------------------------------------------- WOC
class VendorHold(BaseModel):
    """A hold order actually placed with the vendor, with the deadlines the vendor gave back."""

    model_config = ConfigDict(frozen=True)

    order_id: str
    payment_required_by: AwareDatetime  # the seat is released after this
    price_guarantee_expires_at: AwareDatetime | None = None  # None = seat held, price not guaranteed


class ApprovalSnapshot(BaseModel):
    """WOC: exactly what the human is asked to approve. Like an ETag that also expires.

    The window comes from the vendor, never from us:
      no hold                 until the offer's own expiry (minutes); pay-now
      hold + price guarantee  until the earlier of the guarantee and the payment deadline
      hold, no guarantee      until the payment deadline; the price may move, so the commit must
                              re-read the order's price and it must still equal the approved total
    In every case the approved amount and currency are sent to the vendor with the payment, and the
    vendor rejects a mismatch (Duffel: price_changed). That vendor-side check is the real If-Match;
    our hash comparison only decides whether to try.

    snapshot_id doubles as the idempotency key for the booking commit.
    """

    model_config = ConfigDict(frozen=True)

    tenant_id: TenantId
    snapshot_id: str
    trip_id: str
    offer_id: str
    offer_hash: str  # FlightOffer.content_hash; commit is an If-Match on this
    total: Money
    verdict: PolicyVerdict
    expires_at: AwareDatetime  # the offer's own expiry
    hold: VendorHold | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.verdict.offer_id != self.offer_id:
            raise ValueError("verdict is for a different offer")
        return self

    @property
    def price_guaranteed_until(self) -> dt.datetime | None:
        """None when nothing guarantees the price beyond the live offer itself."""
        return self.hold.price_guarantee_expires_at if self.hold else None

    @property
    def window_closes_at(self) -> dt.datetime:
        """Commit fails at or after this even if the hash matches."""
        if self.hold is None:
            return self.expires_at
        if self.hold.price_guarantee_expires_at is None:
            return self.hold.payment_required_by
        return min(self.hold.payment_required_by, self.hold.price_guarantee_expires_at)

    def must_reprice_at(self, now: dt.datetime) -> bool:
        """True when the vendor does not guarantee the approved price at `now`, so the commit must
        re-read the current price and refuse if it differs from `total`."""
        guaranteed = self.price_guaranteed_until
        return self.hold is not None and (guaranteed is None or now >= guaranteed)


class ApprovalDecision(BaseModel):
    """An approver's answer. It names the content it approves (offer_hash), not just the request."""

    model_config = ConfigDict(frozen=True)

    tenant_id: TenantId  # the approver's tenant, from their session
    snapshot_id: str
    offer_hash: str  # must equal ApprovalSnapshot.offer_hash
    approver_id: str  # Worker.worker_id, taken from the authenticated session, never from a payload
    approved: bool
    comment: str | None = None
    decided_at: AwareDatetime


# consumed = an approved request that a booking has used. Single use: the database enforces it
# with a conditional update (approved -> consumed) in the booking transaction.
ApprovalRequestStatus = Literal["pending", "approved", "rejected", "expired", "cancelled", "consumed"]


class ApprovalRequest(BaseModel):
    """An approval routed to people (in production, a Workday business process step)."""

    model_config = ConfigDict(frozen=True)

    tenant_id: TenantId
    request_id: str
    snapshot_id: str  # ApprovalSnapshot being approved
    traveler_id: str  # who the trip is for; may not approve their own trip
    action: Literal["hard", "pre_booking"]  # PolicyVerdict.required_approval; never a lighter action
    approver_ids: tuple[str, ...] = Field(min_length=1)
    requested_at: AwareDatetime
    respond_by: AwareDatetime  # no later than the snapshot's window
    status: ApprovalRequestStatus = "pending"
    consumed_by_booking_id: str | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.respond_by <= self.requested_at:
            raise ValueError("respond_by must be after requested_at")
        if self.traveler_id in self.approver_ids:
            raise ValueError("the traveler cannot approve their own trip")
        if (self.status == "consumed") != (self.consumed_by_booking_id is not None):
            raise ValueError("consumed status and consumed_by_booking_id go together")
        return self

    def _binding_problems(self, decision: ApprovalDecision, snapshot: ApprovalSnapshot) -> list[str]:
        problems = []
        # Checked first and worded the same either way: an id from another tenant must not match.
        if snapshot.tenant_id != self.tenant_id or decision.tenant_id != self.tenant_id:
            problems.append("request, snapshot and decision are not in the same tenant")
        if snapshot.snapshot_id != self.snapshot_id or decision.snapshot_id != self.snapshot_id:
            problems.append("decision is for a different snapshot")
        if decision.offer_hash != snapshot.offer_hash:
            problems.append("decision approves different content than the snapshot holds")
        if decision.approver_id not in self.approver_ids:
            problems.append("approver is not on this request")
        return problems

    def problems_with(self, decision: ApprovalDecision, snapshot: ApprovalSnapshot) -> tuple[str, ...]:
        """Step 1, when an answer arrives: why this decision (approve OR reject) cannot be
        recorded against this request; empty when it can. Pure, so it is testable and replayable."""
        problems = self._binding_problems(decision, snapshot)
        if self.status != "pending":
            problems.append(f"request is {self.status}, not pending")
        if decision.decided_at < self.requested_at:
            problems.append("decision predates the request")
        if decision.decided_at > self.respond_by:
            problems.append("decision arrived after respond_by")
        if decision.decided_at > snapshot.window_closes_at:
            problems.append("decision arrived after the offer window closed")
        return tuple(problems)

    def commit_problems(
        self,
        decision: ApprovalDecision,
        snapshot: ApprovalSnapshot,
        now: dt.datetime,
        verdict_now: PolicyVerdict,
        current_total: Money | None = None,
    ) -> tuple[str, ...]:
        """Step 2, at booking time: why a booking is NOT authorized right now; empty when it is.

        Different question from problems_with. It needs a positive decision, a request that is
        approved and not yet used, the window still open at `now` (server time, not decision time),
        and policy re-run on the commit date:
          verdict_now    policy.evaluate on the same offer with today's date and today's rules.
                         Reasons the approver already saw are an approved exception; any NEW reason,
                         or a block, voids the approval.
          current_total  the vendor's price right now. Required when the hold no longer guarantees
                         the price (snapshot.must_reprice_at); it must equal the approved total.
        """
        problems = self._binding_problems(decision, snapshot)
        if not decision.approved:
            problems.append("the decision was a rejection")
        if self.status != "approved":
            problems.append(f"request is {self.status}, not approved")
        if now >= snapshot.window_closes_at:
            problems.append("the offer window has closed")
        if verdict_now.offer_id != snapshot.offer_id:
            problems.append("policy was re-checked on a different offer")
        elif not verdict_now.bookable:
            problems.append("policy now blocks this booking")
        else:
            new_reasons = [r for r in verdict_now.reasons if r not in snapshot.verdict.reasons]
            if new_reasons:
                problems.append("policy changed since approval: " + "; ".join(new_reasons))
        if snapshot.must_reprice_at(now):
            if current_total is None:
                problems.append("price is not guaranteed; the current price must be re-read")
            elif current_total != snapshot.total:
                problems.append(f"price changed: approved {snapshot.total}, now {current_total}")
        return tuple(problems)


# The commit state machine. A Booking row is written as "committing" BEFORE the vendor is called,
# so a crash or timeout always leaves evidence of the attempt.
#   committing  attempt recorded, vendor call about to be made or in flight
#   unknown     the call was made and we do not know the outcome (timeout, dropped connection).
#               Never retried blind: a reconcile job looks the order up at the vendor by our
#               idempotency key and moves it to confirmed or failed
#   held        the vendor holds the seat; payment not yet made
#   confirmed   paid and ticketed
#   failed      the vendor definitively refused, or reconcile proved no order exists
#   cancelled   a confirmed or held booking was undone
BookingStatus = Literal["committing", "unknown", "held", "confirmed", "failed", "cancelled"]

BOOKING_TRANSITIONS: dict[str, frozenset[str]] = {
    "committing": frozenset({"held", "confirmed", "failed", "unknown"}),
    "unknown": frozenset({"held", "confirmed", "failed"}),
    "held": frozenset({"committing", "cancelled", "failed"}),  # committing again = paying for the hold
    "confirmed": frozenset({"cancelled"}),
    "failed": frozenset(),
    "cancelled": frozenset(),
}
_NO_ORDER_YET = frozenset({"committing", "unknown", "failed"})


class Booking(BaseModel):
    """One attempt to turn an approved snapshot into a vendor order, and its outcome.
    Workday's counterpart is the Travel Booking Record."""

    model_config = ConfigDict(frozen=True)

    tenant_id: TenantId
    booking_id: str
    trip_id: str
    booking_type: BookingType = "air"
    vendor: str
    vendor_order_id: str | None = None  # None until the vendor has made (or we have found) an order
    record_locator: str | None = None  # airline PNR
    offer: FlightOffer | HotelOffer | CarOffer  # the snapshot that was booked
    total: Money
    idempotency_key: str  # ApprovalSnapshot.snapshot_id; unique in the database, sent to the vendor as our reference
    status: BookingStatus
    booked_at: AwareDatetime  # when the attempt was recorded

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.booking_type != _BOOKING_TYPE_OF[type(self.offer)]:
            raise ValueError(f"{type(self.offer).__name__} cannot be a {self.booking_type!r} booking")
        if self.total != self.offer.total:
            raise ValueError("booking total differs from the offer that was booked")
        if self.vendor_order_id is None and self.status not in _NO_ORDER_YET:
            raise ValueError(f"a {self.status} booking needs a vendor_order_id")
        return self

    def transition(self, to: BookingStatus, **changes: object) -> "Booking":
        """The only way to change status. Refuses moves the state machine does not allow."""
        if to not in BOOKING_TRANSITIONS[self.status]:
            raise ValueError(f"a {self.status} booking cannot become {to}")
        return Booking.model_validate(self.model_dump() | changes | {"status": to})


class Cancellation(BaseModel):
    """The undo for a Booking: what came back and what it cost."""

    model_config = ConfigDict(frozen=True)

    tenant_id: TenantId
    cancellation_id: str
    booking_id: str
    requested_by: Actor
    vendor_reference: str | None = None  # the vendor's cancellation or refund id
    refund: Money
    penalty: Money | None = None
    airline_credit_id: str | None = None  # when value comes back as credit instead of money
    cancelled_at: AwareDatetime

    @model_validator(mode="after")
    def _non_negative(self) -> Self:
        if self.refund.amount < 0 or (self.penalty and self.penalty.amount < 0):
            raise ValueError("refund and penalty cannot be negative")
        return self


# reserved  -> set aside against the budget BEFORE the vendor is called (no booking yet)
# committed -> the booking was confirmed
# released  -> the booking definitively failed, or a cancellation settled
# expensed  -> the expense report took its place
SpendCommitmentStatus = Literal["reserved", "committed", "released", "expensed"]


class SpendCommitment(BaseModel):
    """Budget set aside for one approved snapshot, so two trips cannot both spend the same money
    and Finance sees future spend immediately."""

    model_config = ConfigDict(frozen=True)

    tenant_id: TenantId
    commitment_id: str
    cost_center_id: str
    budget_period_id: str  # Budget.period_id
    trip_id: str
    approval_snapshot_id: str  # one reservation per approved snapshot
    booking_id: str | None = None  # set once an attempt exists
    amount: Money
    status: SpendCommitmentStatus = "reserved"
    expires_at: AwareDatetime | None = None  # a reservation lapses with the approval window
    created_at: AwareDatetime

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.status in ("committed", "expensed") and self.booking_id is None:
            raise ValueError(f"a {self.status} commitment needs a booking_id")
        if self.amount.amount <= 0:
            raise ValueError("a commitment must be more than zero")
        return self


# ---------------------------------------------------------------- expenses
# What an approved trip becomes in Workday Expenses. We write these through Workday; we do not own them.
# Workday's statuses. There is no "denied": a denial or a cancellation both end as Canceled (their spelling).
SpendAuthorizationStatus = Literal["draft", "in_progress", "approved", "canceled", "closed"]
# Workday's statuses. "Approved" means awaiting settlement; payment is tracked by settlement, not by a status here.
ExpenseReportStatus = Literal["draft", "in_progress", "approved", "canceled"]


class SpendAuthorizationLine(BaseModel):
    model_config = ConfigDict(frozen=True)

    expense_item: str  # e.g. "Airfare"
    amount: Money
    memo: str | None = None


class SpendAuthorization(BaseModel):
    """Workday's pre-trip approval of estimated spend; approving it commits budget."""

    model_config = ConfigDict(frozen=True)

    spend_authorization_id: str
    worker_id: str
    company: str
    trip_id: str
    start_date: dt.date
    end_date: dt.date
    description: str
    business_purpose: str
    worktags: Worktags
    lines: tuple[SpendAuthorizationLine, ...]
    status: SpendAuthorizationStatus = "draft"


ReceiptSource = Literal["vendor", "card_feed", "upload", "email"]


class Receipt(BaseModel):
    model_config = ConfigDict(frozen=True)

    receipt_id: str
    worker_id: str
    source: ReceiptSource
    merchant: str
    date: dt.date
    amount: Money
    booking_id: str | None = None
    image_ref: str | None = None  # pointer to the stored image, never the image itself


class CardTransaction(BaseModel):
    """A corporate card feed entry; Workday builds trips and expense lines from these."""

    model_config = ConfigDict(frozen=True)

    transaction_id: str
    worker_id: str
    merchant: str
    merchant_category_code: str = Field(pattern=r"^\d{4}$")
    posted_on: dt.date
    amount: Money
    booking_id: str | None = None  # matched Booking, if any


class ExpenseLine(BaseModel):
    model_config = ConfigDict(frozen=True)

    expense_item: str
    date: dt.date
    merchant: str
    amount: Money
    worktags: Worktags
    booking_id: str | None = None  # the Booking this line came from
    receipt_id: str | None = None
    card_transaction_id: str | None = None


class ExpenseReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    expense_report_id: str
    worker_id: str
    trip_id: str
    spend_authorization_id: str | None = None
    lines: tuple[ExpenseLine, ...]
    status: ExpenseReportStatus = "draft"


# ------------------------------------------------------------------- audit
AuditEventType = Literal[
    "trip_created",
    "request_captured",
    "clarification_requested",
    "offers_searched",
    "offers_presented",
    "policy_evaluated",
    "exception_requested",
    "approval_requested",
    "approval_decided",
    "booking_committed",
    "booking_failed",
    "itinerary_changed",
    "booking_cancelled",
    "expense_report_drafted",
]


class AuditEvent(BaseModel):
    """Append-only record of who did what. Agent and human actions land in the same trail."""

    model_config = ConfigDict(frozen=True)

    tenant_id: TenantId
    event_id: str
    occurred_at: AwareDatetime
    actor: Actor
    trip_id: str
    event_type: AuditEventType
    subject_id: str | None = None  # the snapshot, booking, change or report the event is about
    detail: tuple[tuple[str, str], ...] = ()  # (name, value) pairs; a tuple keeps the record immutable
