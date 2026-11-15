"""Domain models: every Pydantic model that crosses a module boundary lives here.

No framework imports (LangChain, LangGraph, httpx): this file is the shared vocabulary
for adapters, policy, the graph and, later, the API contract.

Sections (one per bounded context; split into files when one grows too large):
  bases       Fact, BusinessObject, AgentSchema
  money       Money
  workday     Tenant, Worker, CostCenter, Budget, Worktags, AgentIdentity, Actor, CallerContext,
              TravelerContext  (Workday is system of record)
  traveler    TravelerProfile, TravelDocument, LoyaltyProgram, TravelerPreferences, HotelPreferences, PaymentMethodRef
  flights     FlightSegment, FlightLeg, FlightOffer, SearchResult, AirlineCredit (vendor adapters normalize to these);
              agent-facing views: MonetaryAmount, FlightOptionLeg, FlightOption, FlightSearchResult
  lodging     HotelOffer
  car         CarOffer
  trip        TripDraft, TripRequest (flight level); TripPlanDraft, TripPlanRequest (trip level);
              HotelRequest, CarRequest, Trip (aggregate root)
  itinerary   ItineraryItem, Itinerary, ItineraryChange
  policy      TravelPolicyGroup + rules, PolicyVerdict, RuledOffers, PolicyException  (shape follows Workday "Set Up Travel Policy")
  WOC         VendorHold, ApprovalSnapshot, ApprovalRequest, ApprovalDecision, Booking (commit state machine),
              Cancellation, SpendCommitment
  expenses    SpendAuthorization, Receipt, CardTransaction, ExpenseLine, ExpenseReport
  audit       AuditEvent

Bases: every model inherits from one of three. BusinessObject is a record owned by a tenant (carries
tenant_id); Fact is anything else immutable (offers, verdicts, money, rules); AgentSchema is what a
language model reads or writes (every field described). All three are frozen and hold only immutable
members (tuples, never dicts or lists): a change is a new version (model_copy(update=...)), which is
what WOC snapshots rely on.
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
import zoneinfo
from collections.abc import Sequence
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
TenantId = Annotated[str, StringConstraints(min_length=1, pattern=r"^[a-z0-9_]+$")]


def _date_from_parts(value: object) -> object:
    """[2026, 12, 8] -> date(2026, 12, 8). Anything else is left for Pydantic to validate."""
    if isinstance(value, (list, tuple)) and len(value) == 3 and all(type(part) is int for part in value):
        try:
            return dt.date(*value)
        except (ValueError, OverflowError):  # not a date: let Pydantic refuse it as it would any other value
            return value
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


def fingerprint_of(model: BaseModel, exclude: set[str] | None = None) -> str:
    """What identifies a piece of content: equal content gives an equal fingerprint, any change gives
    a different one. SHA-256 of the model in canonical form. `exclude` drops volatile top-level fields."""
    body = _canonical(model.model_dump(mode="python", exclude=exclude))
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


# ------------------------------------------------------------------- bases
# Every model in this file inherits from exactly one of these three. They hold configuration and
# common fields only; the one exception is Fact.fingerprint. tests/test_domain_bases.py checks the rules below.
class Fact(BaseModel):
    """Something that was true when it was made and never changes: an offer, a verdict, an amount,
    a rule. Frozen; a change is a new Fact (model_copy(update=...)).

    A Fact has no identity apart from its content, so its fingerprint is its identity: what an
    approval pins, what a re-quote is compared against (like an ETag). Derived, never stored on the
    Fact itself. The one piece of behaviour on a base. A model overrides it to leave out fields
    that do not change what the thing is (FlightOffer leaves out its time-limited wrapper)."""

    model_config = ConfigDict(frozen=True)

    @property
    def fingerprint(self) -> str:
        return fingerprint_of(self)


class BusinessObject(BaseModel):
    """A record that belongs to one Workday tenant (Workday's term for a stored kind of thing:
    Worker, Expense Report). Frozen like a Fact, and always carries the tenant it belongs to.
    Any model with a tenant_id must be one of these.
    SHORTCUT: no entry moment / entered-by yet; add them here, once, when records are first stored."""

    model_config = ConfigDict(frozen=True)

    tenant_id: TenantId


class AgentSchema(BaseModel):
    """What a language model reads or writes: structured output, tool arguments, tool results.
    The model sees the field names and descriptions, so every field must have a description.
    Never carries identity (tenant and traveler come from CallerContext), and what a model writes
    is a draft that code checks before use."""

    model_config = ConfigDict(frozen=True)

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: object) -> None:
        super().__pydantic_init_subclass__(**kwargs)
        missing = [name for name, field in cls.model_fields.items() if not field.description]
        if missing:
            raise TypeError(f"{cls.__name__}: fields a model reads need a description: {', '.join(missing)}")


# ------------------------------------------------------------------- money
class Money(Fact):
    """Amount + currency travel together. Decimal, never float."""

    amount: Decimal
    currency: str = Field(pattern=r"^[A-Z]{3}$")

    def __str__(self) -> str:
        return f"{self.amount} {self.currency}"


# ----------------------------------------------------------------- workday
# Read-only copies of Workday-owned data. In the POC these come from seed data; in production
# from Workday APIs. Field choice follows what Workday travel policy groups can match on
# (users, departments, legal entities, cost centres, offices, job titles, countries, worker types).
# Workday tenant types. A sandbox is a copy of production used for testing.
TenantKind = Literal["production", "sandbox", "sandbox_preview", "implementation"]


class Tenant(BusinessObject):
    """One Workday tenant: the isolation boundary. A customer has several (production, sandbox, ...),
    so this is not the customer. Everything the agent reads or stores belongs to exactly one tenant."""

    customer: str
    kind: TenantKind

    @property
    def vendor_mode(self) -> Literal["live", "test"]:
        """Only a production tenant may book for real; every other kind uses the vendor's test mode."""
        return "live" if self.kind == "production" else "test"


WorkerType = Literal["employee", "contingent_worker"]


class Worker(BusinessObject):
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
    time_zone: str  # IANA name of their location's time zone, e.g. America/Vancouver (Workday: Location "Time Zone")
    home_airport: str | None = Field(default=None, pattern=r"^[A-Z]{3}$")

    @field_validator("time_zone")
    @classmethod
    def _time_zone_exists(cls, v: str) -> str:
        try:
            zoneinfo.ZoneInfo(v)
        except (zoneinfo.ZoneInfoNotFoundError, ValueError) as e:
            raise ValueError(f"{v!r} is not an IANA time zone name") from e
        return v

    def local_date(self, now: dt.datetime) -> dt.date:
        """Today's date where this worker is. "Today" for a traveler is theirs, not the server's:
        intake ("not in the past") and policy (days booked ahead) both count from it."""
        if now.tzinfo is None:
            raise ValueError("now must be timezone-aware")
        return now.astimezone(zoneinfo.ZoneInfo(self.time_zone)).date()


class CostCenter(BusinessObject):
    cost_center_id: str
    name: str
    manager_id: str  # approves spend against this cost center


class InsufficientBudget(Exception):
    """A reservation would take the budget below zero."""


class StaleBudget(Exception):
    """The budget changed since it was read; re-read and try again."""


class Budget(BusinessObject):
    """A cost center's travel budget for one fiscal period.

    reserved  = set aside for a booking that is approved or in flight, not yet confirmed
    committed = confirmed bookings and spend authorizations, not yet expensed
    spent     = expensed

    version increases on every change. A writer states the version it read; a mismatch means
    someone else got there first (the same If-Match idea as WOC, applied to money).
    """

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


class Worktags(Fact):
    """Workday's accounting dimensions on a transaction. Cost center is the one we enforce."""

    cost_center_id: str
    project: str | None = None


# Workday's two agent execution modes. delegate: the agent acts on behalf of a signed-in user, and
# may do only what that user may do AND its skills allow. ambient: the agent acts as itself on a
# trigger or schedule, with its own narrow permissions.
AgentMode = Literal["delegate", "ambient"]


class AgentIdentity(BusinessObject):
    """The agent's own account in one tenant: Workday's Agent System User (ASU).

    Workday creates one per execution mode when the agent is registered in a tenant's Agent System
    of Record, each with its own OAuth client. It is never a shared service account, so every action
    can be traced to the agent and, in delegate mode, to the user it acted for.
    SHORTCUT: no credentials here; in production the identity is an OAuth client held by Workday.
    """

    agent_id: str  # the ASU's id; what Actor.actor_id holds when kind == "agent"
    name: str
    mode: AgentMode


ActorKind = Literal["worker", "agent", "system"]


class Actor(Fact):
    """Who did something. Agents are first-class actors (Workday registers them in the Agent
    System of Record) and always act on behalf of a worker."""

    kind: ActorKind
    actor_id: str  # Worker.worker_id, or the registered agent's id
    on_behalf_of: str | None = None  # Worker.worker_id when kind == "agent"

    @model_validator(mode="after")
    def _agent_has_principal(self) -> Self:
        if self.kind == "agent" and not self.on_behalf_of:
            raise ValueError("an agent must act on behalf of a worker")
        return self


class CallerContext(Fact):
    """The authenticated caller and their scope: tenant, signed-in user, and the trip this run is for.

    Built by the server from the login session and fixed for the whole run. It is LangGraph's run
    "context" (read-only facts), not the conversation, which accumulates in state. Nodes and tools
    receive it from the runtime; it is never a tool argument, so the model cannot choose a tenant
    or act as someone else.
    """

    tenant_id: TenantId
    # Worker.worker_id of the signed-in user. Usually the traveler; an approver answering a request
    # is signed in as themselves. Who a trip is for is the trip's own fact, not the caller's.
    user_id: str
    trip_id: str


class CallerIdentity(Fact):
    """Who a verified sign-in token says the caller is: a worker in a tenant. A claim about a
    session, checked by the server (server_auth.py), not a stored record. The server builds the
    run's CallerContext from it; nothing a client sends can change it."""

    tenant_id: TenantId
    worker_id: str


class TravelerContext(AgentSchema):
    """What an agent needs to know about the traveler to plan a trip. No documents, no contact details.
    A view for the model, built from the Worker record and the policy group that applies today."""

    name: str = Field(description="The traveler's full name")
    job_title: str = Field(description="Their job title")
    office: str = Field(description="The office they are based at")
    country: str = Field(description="Country they work in, ISO alpha-2, e.g. CA")
    time_zone: str = Field(description="IANA time zone where the traveler is based, e.g. America/Vancouver")
    today: dt.date = Field(
        description="Today's date in the traveler's time zone. Use it to resolve dates the traveler gives without a year, or says relatively (tomorrow, next month)."
    )
    home_airport: str | None = Field(description="IATA code of the airport they usually fly from; null if not on file")
    cost_center_id: str = Field(description="Cost center their travel is charged to")
    policy_id: str = Field(description="Id of the travel policy group that applies to them today")
    policy_name: str = Field(description="Name of that travel policy group")
    policy_currency: str = Field(description="ISO 4217 currency the policy's price caps are stated in")

    @classmethod
    def from_worker(cls, worker: Worker, group: "TravelPolicyGroup", today: dt.date) -> Self:
        return cls(
            name=worker.name,
            job_title=worker.job_title,
            office=worker.office,
            country=worker.country,
            time_zone=worker.time_zone,
            today=today,
            home_airport=worker.home_airport,
            cost_center_id=worker.cost_center_id,
            policy_id=group.policy_id,
            policy_name=group.name,
            policy_currency=group.currency,
        )


# ---------------------------------------------------------------- traveler
# What booking needs beyond the HR record. Sensitive: keep out of graph state and the Store;
# pass ids and fetch at the point of use.
SeatPreference = Literal["aisle", "window", "middle", "none"]
TravelDocumentType = Literal["passport", "known_traveler_number", "redress_number", "national_id"]
LoyaltyKind = Literal["airline", "hotel", "car"]


class TravelDocument(Fact):
    document_type: TravelDocumentType
    number: str
    issuing_country: str = Field(pattern=r"^[A-Z]{2}$")
    expires_on: dt.date | None = None


class LoyaltyProgram(Fact):
    kind: LoyaltyKind
    supplier_code: str  # airline IATA code, hotel chain code, or car company code
    member_number: str


BedType = Literal["king", "queen", "double", "twin"]
HotelAmenity = Literal["breakfast", "fitness_center", "wifi", "parking", "pool", "airport_shuttle", "restaurant"]


class HotelPreferences(Fact):
    bed_type: BedType | None = None
    amenities: tuple[HotelAmenity, ...] = ()  # wished for, not required
    preferred_chains: tuple[str, ...] = ()  # hotel chain codes


class TravelerPreferences(Fact):
    """Soft constraints: they affect ranking and fill in what a request leaves unsaid.
    They never change what policy allows."""

    home_base: str | None = None  # city the traveler starts from, e.g. "Vancouver, BC"
    preferred_airports: tuple[AirportCode, ...] = ()  # near home base, most preferred first
    seat: SeatPreference = "none"
    extra_legroom: bool = False  # "if available": a wish, and policy decides whether a paid seat is allowed
    nonstop: Literal["prefer", "any"] = "any"
    preferred_airlines: tuple[str, ...] = ()  # IATA airline codes, most preferred first
    hotel: HotelPreferences = HotelPreferences()
    earliest_departure: dt.time | None = None
    latest_arrival: dt.time | None = None


class PaymentMethodRef(Fact):
    """A pointer to a payment method held elsewhere. Card numbers never enter this system."""

    payment_method_id: str
    kind: Literal["corporate_card", "central_bill", "personal_card"]
    last4: str | None = Field(default=None, pattern=r"^\d{4}$")


class TravelerProfile(Fact):
    """Identity as it must appear on a ticket, plus preferences. One per Worker."""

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


def parse_duration_minutes(duration: str) -> int:
    """ISO 8601 duration (e.g. PT5H2M, P1DT2H) -> whole minutes. Rejects empty and unparseable values."""
    m = re.fullmatch(r"P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:\d+(?:\.\d+)?S)?)?", duration)
    if not m or not any(m.groups()):
        raise ValueError(f"unparseable duration {duration!r}")
    days, hours, minutes = (int(g or 0) for g in m.groups())
    return days * 24 * 60 + hours * 60 + minutes


def parse_duration_hours(duration: str) -> Decimal:
    """ISO 8601 duration -> hours. Not always exact (PT5H2M is 5.0333...): use minutes to compare."""
    return Decimal(parse_duration_minutes(duration)) / 60


class Baggage(Fact):
    kind: Literal["checked", "carry_on"]
    quantity: int = Field(ge=0)


class HoldTerms(Fact):
    """What the vendor offers if we hold instead of paying now (Duffel: payment_requirements).

    Three cases, and the approval window depends on which one applies:
      requires_instant_payment            cannot be held; the window is the offer's own expiry
      held, price_guarantee_expires_at    seat AND price are safe until the earlier deadline
      held, no price guarantee            the seat is safe until payment_required_by; the price is not
    """

    requires_instant_payment: bool
    price_guarantee_expires_at: AwareDatetime | None = None
    payment_required_by: AwareDatetime | None = None

    @property
    def holdable(self) -> bool:
        return not self.requires_instant_payment and self.payment_required_by is not None


class FlightSegment(Fact):
    """One takeoff and landing. A nonstop leg has one segment."""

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


class FlightLeg(Fact):
    """One direction of travel (a Duffel "slice"): outbound or return."""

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

    @property
    def duration_minutes(self) -> int:
        return parse_duration_minutes(self.duration)

    @property
    def carriers(self) -> tuple[str, ...]:
        """Every airline code on the leg, sorted: the marketing and operating carrier of each segment.
        More than one means a mixed-airline leg."""
        codes = {c for seg in self.segments for c in (seg.marketing_carrier, seg.operating_carrier) if c}
        return tuple(sorted(codes or {self.flight[:2]}))  # no segments: the flight number's airline prefix


class FlightOffer(Fact):
    """One priced offer, normalized across vendors. Frozen: an offer is a snapshot (WOC).

    price is the total for the whole itinerary (both legs on a round trip).
    """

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

    @field_validator("refund_penalty", "change_penalty")
    @classmethod
    def _fee_is_not_negative(cls, fee: Money | None) -> Money | None:
        if fee is not None and fee.amount < 0:
            raise ValueError(f"a fee cannot be negative: {fee}")
        return fee

    @property
    def fingerprint(self) -> str:
        """What an approval pins: flights, segments, cabins, fare brand, baggage, refund and change
        terms, price and currency. Excludes the time-limited wrapper (offer_id, expires_at,
        hold_terms): a vendor re-quote of the same thing at the same price must still match."""
        return fingerprint_of(self, exclude={"offer_id", "expires_at", "hold_terms"})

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


class SearchResult(Fact):
    """What a flight vendor search returns: offers plus what was left out and why, so "no flights"
    is never silent."""

    offers: tuple[FlightOffer, ...] = ()
    skipped_other_currency: int = 0  # priced in a currency we cannot compare (no FX yet)
    skipped_over_cap: int = 0
    skipped_malformed: int = 0  # the vendor sent something we could not normalize

class MonetaryAmount(AgentSchema):
    """An amount of money with its currency, as a language model reads it. Built from a Money."""

    amount: Decimal = Field(ge=0, description="The amount, as a decimal number in `currency`. Never negative.")
    currency: str = Field(description="ISO 4217 currency code of `amount`, e.g. USD.")

    @classmethod
    def from_money(cls, money: Money) -> Self:
        return cls(amount=money.amount, currency=money.currency)


class FlightOptionLeg(AgentSchema):
    """One direction of travel on a flight option, summarized for a language model. Built from a FlightLeg."""

    origin: str = Field(description="IATA code of the airport this direction departs from, e.g. YVR.")
    destination: str = Field(description="IATA code of the airport this direction arrives at, e.g. YYZ.")
    depart: str = Field(description="Departure, local time at the origin airport, ISO 8601 with no timezone.")
    arrive: str | None = Field(
        description="Arrival, local time at the destination airport, ISO 8601 with no timezone; null if the vendor did not say."
    )
    stops: int = Field(ge=0, description="Number of connections; 0 means nonstop.")
    duration: str = Field(description="Total travel time including connections, ISO 8601 duration, e.g. PT5H2M.")
    cabin: CabinClass = Field(
        description="The highest cabin on any flight in this direction. A trip with one business flight and one economy flight shows business."
    )
    cabin_confirmed: bool = Field(
        description="False when the vendor did not state the cabin, so `cabin` is the cabin that was asked for, not a confirmed fact."
    )
    carriers: tuple[str, ...] = Field(
        description="IATA airline codes of every airline that sells or operates a flight in this direction, e.g. AC, LH. More than one means a mixed-airline trip."
    )

    @classmethod
    def from_leg(cls, leg: FlightLeg) -> Self:
        return cls(
            origin=leg.origin,
            destination=leg.destination,
            depart=leg.depart,
            arrive=leg.arrive,
            stops=leg.stops,
            duration=leg.duration,
            cabin=leg.cabin,
            cabin_confirmed=leg.cabin_confirmed,
            carriers=leg.carriers,
        )

class FlightOption(AgentSchema):
    """One bookable flight offer with the travel policy's ruling on it, summarized for a language
    model. Built from a FlightOffer and its PolicyVerdict. The model explains it and hands back only
    `offer_id`; nothing else here is ever used to book."""

    offer_id: str = Field(min_length=1, description="Identifies this option. Pass it back unchanged to refer to the option.")
    airline: str = Field(description="Name of the airline that sells the ticket.")
    price: MonetaryAmount = Field(description="Total price of the whole trip, all directions and taxes included.")
    outbound: FlightOptionLeg = Field(description="The flight out.")
    inbound: FlightOptionLeg | None = Field(description="The return flight; null on a one-way trip.")
    refundable: bool | None = Field(
        description="True if the ticket can be refunded before departure, possibly for a fee (see refund_fee); null if the vendor did not say."
    )
    changeable: bool | None = Field(
        description="True if the ticket can be changed before departure, possibly for a fee (see change_fee); null if the vendor did not say."
    )
    refund_fee: MonetaryAmount | None = Field(
        description="Fee to refund before departure. Null means the vendor did not state a fee, not that it is free; an amount of 0 means free."
    )
    change_fee: MonetaryAmount | None = Field(
        description="Fee to change before departure. Null means the vendor did not state a fee, not that it is free; an amount of 0 means free."
    )
    in_policy: bool = Field(
        description="True if the option is within the traveler's travel policy. False does not mean it cannot be booked: it can, with the reasons shown to the approver."
    )
    reasons: tuple[str, ...] = Field(default=(), description="Why the option is out of policy; empty when in_policy is true.")

    @classmethod
    def from_offer(cls, offer: FlightOffer, verdict: "PolicyVerdict") -> Self:
        """Raises ValueError for a verdict on a different offer, or one that policy blocks: a blocked
        offer is never an option."""
        if verdict.offer_id != offer.offer_id:
            raise ValueError(f"verdict is for offer {verdict.offer_id}, not {offer.offer_id}")
        if not verdict.bookable:
            raise ValueError(f"offer {offer.offer_id} is blocked by policy and cannot be shown as an option")
        return cls(
            offer_id=offer.offer_id,
            airline=offer.airline,
            price=MonetaryAmount.from_money(offer.total),
            outbound=FlightOptionLeg.from_leg(offer.outbound),
            inbound=FlightOptionLeg.from_leg(offer.inbound) if offer.inbound is not None else None,
            refundable=offer.refundable,
            changeable=offer.changeable,
            refund_fee=MonetaryAmount.from_money(offer.refund_penalty) if offer.refund_penalty is not None else None,
            change_fee=MonetaryAmount.from_money(offer.change_penalty) if offer.change_penalty is not None else None,
            in_policy=verdict.in_policy,
            reasons=verdict.reasons,
        )


FlightSearchStatus = Literal["ok", "needs_input", "no_results", "blocked_by_policy", "unavailable"]


class FlightSearchResult(AgentSchema):
    """What a flight search tells a language model: a status that says what to do next, and the
    options, problems or note that go with it. The status and the other fields cannot disagree."""

    status: FlightSearchStatus = Field(
        description=(
            "What happened and what to do next. "
            "ok: present the options. "
            "needs_input: ask the traveler for what `problems` lists, then search again; do not guess. "
            "no_results: nothing matched; tell the traveler why (`note`) and suggest changing the request. "
            "blocked_by_policy: flights exist but the traveler's travel policy forbids all of them; changing "
            "dates will not help, so suggest a travel admin or a policy exception. "
            "unavailable: the search itself failed; follow `note`."
        )
    )
    # 5 = flight_search.SHOW; a result is cut to that many before it is built (a test keeps the two equal).
    options: tuple[FlightOption, ...] = Field(
        default=(),
        max_length=5,
        description="Bookable options: those within travel policy first; inside each group nonstop first when the traveler prefers nonstop, then cheapest. Filled only when status is ok.",
    )
    problems: tuple[str, ...] = Field(
        default=(), description="What is missing or wrong in the request. Filled only when status is needs_input."
    )
    note: str | None = Field(
        default=None,
        description="What was left out of the results and why, or why there are none. Always present unless status is ok or needs_input.",
    )

    @classmethod
    def from_run(cls, run: "FlightSearchRun") -> Self:
        """The model-facing view of a search: options in place of offers and verdicts."""
        return cls(
            status=run.status,
            options=tuple(FlightOption.from_offer(offer, verdict) for offer, verdict in run.shown),
            problems=run.problems,
            note=run.note,
        )

    @model_validator(mode="after")
    def _fields_agree_with_status(self) -> Self:
        if self.status == "ok":
            agrees = bool(self.options) and not self.problems
        elif self.status == "needs_input":
            agrees = bool(self.problems) and not self.options
        else:
            agrees = bool(self.note) and not self.options and not self.problems
        if not agrees:
            raise ValueError(
                f"status {self.status!r} does not fit: {len(self.options)} options, {len(self.problems)} problems, "
                f"note {'present' if self.note else 'missing'}"
            )
        return self


class AirlineCredit(Fact):
    """Value left on an unused or cancelled ticket, usable on a later booking with that airline."""

    credit_id: str
    worker_id: str
    airline: str  # IATA airline code
    amount: Money
    expires_on: dt.date
    source_booking_id: str | None = None


# ----------------------------------------------------------------- lodging
class HotelOffer(Fact):
    """One priced room for a stay. Frozen snapshot, like FlightOffer."""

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


class CarOffer(Fact):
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


class TripDraft(AgentSchema):
    """LLM-facing: every field optional, so the model can say "not stated" instead of guessing.

    An unknown field is refused, not dropped: a model that sends `passengers: 3` must be told the
    search cannot do that, or it will report a one-person price as a price for three."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    origin: str | None = Field(default=None, description="IATA airport code, e.g. YVR")
    destination: str | None = Field(default=None, description="IATA airport code, e.g. YYZ")
    # StateDate, not dt.date: the graph keeps the draft in its state (the verifier needs what the
    # model wrote), and a plain date there makes a thread unreadable in Studio. See StateDate.
    date: StateDate | None = Field(default=None, description="Outbound departure date")
    return_date: StateDate | None = Field(default=None, description="Return date, only if stated")
    one_way: bool | None = Field(default=None, description="True only if the traveler explicitly said one-way")
    max_price: Decimal | None = Field(default=None, description="Cap on the whole trip, only if stated")
    currency: str | None = Field(default=None, description="ISO 4217 currency of max_price; ignored when there is no max_price")
    nonstop: NonstopPreference | None = Field(default=None, description="require = hard filter, prefer = ranking only")
    cabin: CabinClass | None = Field(default=None, description="Cabin the traveler asked for")


class TripRequest(Fact):
    """Code-facing: complete and validated. Nothing downstream runs on a draft."""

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


class HotelRequest(Fact):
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


class CarRequest(Fact):
    pickup_location: str
    dropoff_location: str | None = None  # None = return to the pickup location
    pickup_at: dt.datetime
    dropoff_at: dt.datetime
    category: CarCategory | None = None


class TripPlanDraft(AgentSchema):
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


class TripPlanRequest(Fact):
    """Code-facing, trip level: destination and dates, with airports already resolved
    (from what the traveler said, else from their profile). The traveler confirms this before any search.

    The flight and hotel requests are derived from it, so the two can never disagree on dates.
    When this is wired in, TripRequest becomes the per-route flight request it already is in practice.
    """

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


class Trip(BusinessObject):
    """Aggregate root: the unit a traveler, an approver and Workday Expenses all refer to.

    SHORTCUT: one flight request per trip (a round trip or a one-way). Real fix for multi-city:
    a tuple of flight requests.
    """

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


class ItineraryItem(Fact):
    """One bookable thing on a trip. `offer.offer_id` identifies what was quoted."""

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


class Itinerary(Fact):
    """Everything on a trip at one version. A change produces version + 1, never an edit in place,
    so an approval always points at exactly what was approved."""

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


class ItineraryChange(Fact):
    """A requested change after booking (add a stop, extend, move the return, add a car).

    One traveler message can produce several changes; they are applied together as one new version.
    """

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
# Workday splits flight rules in two: a flight inside one country, and one between two.
FlightScope = Literal["domestic", "international"]
# What a traveler can expect of a booking, in this product's terms: every booking is approved by a
# person (PolicyVerdict.required_approval), so Workday's six actions come down to these two.
ApprovalOutcome = Literal["needs_approval", "blocked"]


class ApprovalRule(Fact):
    booking_type: BookingType = "air"
    in_policy: ApprovalAction = "none"
    out_of_policy: ApprovalAction = "hard"


class CabinByDuration(Fact):
    """Highest cabin allowed once a leg is at least min_hours long."""

    min_hours: Decimal = Field(ge=0)
    cabin: CabinClass


class DynamicBudget(Fact):
    """Workday "Dynamic Flight Budget": cap relative to what the market offers for this search."""

    benchmark: FareBenchmark
    percent_over: Decimal = Field(ge=0)  # e.g. 20 = up to 20% above the benchmark


class PriceCapByDuration(Fact):
    min_hours: Decimal = Field(ge=0)
    max_price: Decimal = Field(gt=0)  # in the policy group's currency


class FlightRules(Fact):
    """Flight rules for one scope (domestic or international)."""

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

    @model_validator(mode="after")
    def _one_step_per_length(self) -> Self:
        """Two steps at the same length have no single answer; refuse them instead of picking one."""
        for name in ("highest_cabin_by_duration", "max_price_by_duration"):
            lengths = [step.min_hours for step in getattr(self, name)]
            if len(lengths) != len(set(lengths)):
                raise ValueError(f"{name} has two steps with the same min_hours")
        return self


class CityRateCap(Fact):
    city: str
    max_nightly_rate: Decimal = Field(gt=0)


class HotelRules(Fact):
    """Ours: Workday's public policy page documents approval actions for hotels but no rate rules."""

    max_nightly_rate: Decimal | None = Field(default=None, gt=0)  # policy group currency, before tax
    max_nightly_rate_by_city: tuple[CityRateCap, ...] = ()  # high-cost cities override the default
    max_star_rating: Decimal | None = Field(default=None, ge=0, le=5)
    out_of_policy_action: ApprovalAction | None = None


class CarRules(Fact):
    """Follows Workday's car policy: blocked categories and engine types, and a daily price cap."""

    categories_not_allowed: tuple[CarCategory, ...] = ()
    engine_types_not_allowed: tuple[CarEngineType, ...] = ()
    max_daily_price: Decimal | None = Field(default=None, gt=0)  # excluding taxes and fees
    out_of_policy_action: ApprovalAction | None = None


class SupplierRule(Fact):
    """Preferred suppliers rank first; restricted suppliers are out of policy."""

    booking_type: BookingType
    supplier_code: str
    status: Literal["preferred", "restricted"]


class PolicyMembers(Fact):
    """Who a policy group applies to. A worker matches if ANY list matches."""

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


class TravelPolicyGroup(BusinessObject):
    """One Workday travel policy group. DEFAULT applies to anyone not in another group."""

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

    def flight_rules(self, scope: FlightScope) -> FlightRules:
        return self.air_international if scope == "international" else self.air_domestic

    def approval_action(self, scope: FlightScope, in_policy: bool) -> ApprovalAction:
        """Workday's action for a flight in this scope that is within the rules, or outside them.
        Outside, the scope's own action wins over the group's air rule. Written once, here:
        policy.evaluate rules with it and TravelPolicySummary states it."""
        air = self.approval_rule("air")
        if in_policy:
            return air.in_policy
        return self.flight_rules(scope).out_of_policy_action or air.out_of_policy

    @property
    def restricted_airlines(self) -> tuple[str, ...]:
        """IATA codes of the airlines this group restricts, sorted. A flight sold or operated by
        one is out of policy."""
        return tuple(sorted({r.supplier_code for r in self.suppliers if r.booking_type == "air" and r.status == "restricted"}))

    @property
    def rules_fingerprint(self) -> str:
        return fingerprint_of(self)


# --- the policy as a language model reads it (travel_get_policy) ---
# The model receives the JSON values of these and the tool's description, not the field
# descriptions below. So the names are written to be read on their own, and the rules for reading
# them are in the tool description (travel_tools.py); a test checks the two against each other.
def _bands[T](base: T, steps: Sequence[tuple[Decimal, T]]) -> list[tuple[Decimal, Decimal | None, T]]:
    """A base value and "from N hours" steps, as ranges that cover every length once:
    (from_hours inclusive, up_to_hours exclusive or None for no upper end, value).
    A reader looks a length up; it does not have to pick the step that applies."""
    starts: list[tuple[Decimal, T]] = [(Decimal(0), base)]
    for min_hours, value in sorted(steps, key=lambda step: step[0]):
        if min_hours == starts[-1][0]:  # a step at 0 hours replaces the base; no zero-width band
            starts[-1] = (min_hours, value)
        else:
            starts.append((min_hours, value))
    ends = [start for start, _ in starts[1:]] + [None]
    return [(start, end, value) for (start, value), end in zip(starts, ends)]


def _approval_outcome(action: ApprovalAction) -> ApprovalOutcome:
    return "blocked" if action == "block" else "needs_approval"  # the same test as PolicyVerdict.bookable


class CabinBand(AgentSchema):
    """The highest cabin allowed on a leg whose travel time falls in this range."""

    from_hours: Decimal = Field(ge=0, description="Shortest travel time of a leg in this band, in hours, inclusive.")
    up_to_hours: Decimal | None = Field(description="Travel time at which the next band starts, in hours, exclusive; null on the last band.")
    highest_cabin: CabinClass = Field(description="Highest cabin allowed on a leg in this band.")


class PriceLimitBand(AgentSchema):
    """The price limit of a trip whose longest leg falls in this range."""

    from_hours: Decimal = Field(ge=0, description="Shortest travel time of the trip's longest leg in this band, in hours, inclusive.")
    up_to_hours: Decimal | None = Field(description="Travel time at which the next band starts, in hours, exclusive; null on the last band.")
    max_price: MonetaryAmount | None = Field(description="Highest total price of the whole trip allowed in this band; null means no limit.")


class FlightPolicyRules(AgentSchema):
    """The flight rules of one scope (domestic or international) that policy.evaluate enforces,
    for a language model. Built from a TravelPolicyGroup. Rules nothing checks are left out."""

    highest_cabin_by_leg_hours: tuple[CabinBand, ...] = Field(
        min_length=1, description="Highest cabin allowed, by the travel time of each leg (each direction is judged on its own)."
    )
    max_price_by_longest_leg_hours: tuple[PriceLimitBand, ...] = Field(
        min_length=1, description="Limit on the total price of the whole trip, by the travel time of its longest leg."
    )
    required_days_ahead: int | None = Field(
        description="Fewest calendar days between the day of booking and the outbound departure date; null if the policy sets none."
    )
    basic_economy_allowed: bool = Field(description="False when a basic economy fare is outside policy.")
    must_be_refundable: bool = Field(description="True when a ticket that is not known to be refundable is outside policy.")
    must_be_changeable: bool = Field(description="True when a ticket that is not known to be changeable is outside policy.")
    when_within_rules: ApprovalOutcome = Field(
        description="What happens to a flight within these rules. needs_approval: booked once a person approves. blocked: cannot be booked."
    )
    when_outside_rules: ApprovalOutcome = Field(
        description="What happens to a flight outside these rules. needs_approval: booked if the approver agrees, with the reasons shown to them. blocked: cannot be booked."
    )

    @classmethod
    def from_group(cls, group: "TravelPolicyGroup", scope: FlightScope) -> Self:
        rules = group.flight_rules(scope)
        cabins = _bands(rules.highest_cabin, [(step.min_hours, step.cabin) for step in rules.highest_cabin_by_duration])
        limits = _bands(rules.max_price, [(step.min_hours, step.max_price) for step in rules.max_price_by_duration])
        return cls(
            highest_cabin_by_leg_hours=tuple(
                CabinBand(from_hours=start, up_to_hours=end, highest_cabin=cabin) for start, end, cabin in cabins
            ),
            max_price_by_longest_leg_hours=tuple(
                PriceLimitBand(
                    from_hours=start,
                    up_to_hours=end,
                    max_price=MonetaryAmount(amount=limit, currency=group.currency) if limit is not None else None,
                )
                for start, end, limit in limits
            ),
            required_days_ahead=rules.booking_window_days,
            basic_economy_allowed=rules.allow_basic_economy,
            # SHORTCUT: full_only and partial_only read the same, as in policy.evaluate.
            must_be_refundable=rules.refundable != "any",
            must_be_changeable=rules.changeable != "any",
            when_within_rules=_approval_outcome(group.approval_action(scope, in_policy=True)),
            when_outside_rules=_approval_outcome(group.approval_action(scope, in_policy=False)),
        )


class TravelPolicySummary(AgentSchema):
    """A traveler's travel policy as a language model reads it: which policy, which version, and
    the flight rules code enforces. A view built from a TravelPolicyGroup; it states the rules and
    rules on nothing (policy.evaluate does that, for each offer). No members, approvers or tenant."""

    policy_id: str = Field(description="Id of the travel policy group.")
    policy_name: str = Field(description="Name of the travel policy group.")
    effective_from: dt.date = Field(description="Date this version of the policy took effect.")
    as_of: dt.date = Field(
        description="The traveler's date these rules were read for. They apply to a booking made on this date; a later version may differ."
    )
    currency: str = Field(description="ISO 4217 currency every price limit is in.")
    domestic: FlightPolicyRules = Field(description="Rules for a flight that stays inside one country.")
    international: FlightPolicyRules = Field(description="Rules for a flight between two countries.")
    restricted_airlines: tuple[str, ...] = Field(
        description="IATA codes of restricted airlines, sorted. A flight sold or operated by one is outside policy."
    )

    @classmethod
    def from_group(cls, group: "TravelPolicyGroup", as_of: dt.date) -> Self:
        return cls(
            policy_id=group.policy_id,
            policy_name=group.name,
            effective_from=group.effective_from,
            as_of=as_of,
            currency=group.currency,
            domestic=FlightPolicyRules.from_group(group, "domestic"),
            international=FlightPolicyRules.from_group(group, "international"),
            restricted_airlines=group.restricted_airlines,
        )


class PolicyVerdict(Fact):
    """Code's ruling on one offer: in or out, why, and what approval that triggers."""

    offer_id: str
    policy_id: str
    # Replay inputs: which version of the rules ran, and on what date. With the stored offer,
    # policy.evaluate must reproduce this verdict exactly.
    policy_effective_from: StateDate
    rules_fingerprint: str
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


class RuledOffers(Fact):
    """The policy check's result for a pool of offers: what may be shown, and how many were dropped
    and why, so the caller can tell "blocked by policy" from "nothing left"."""

    shown: tuple[tuple[FlightOffer, PolicyVerdict], ...] = ()
    expired: int = Field(default=0, ge=0)  # already past expires_at when checked
    blocked: int = Field(default=0, ge=0)  # policy forbids booking them at all


class FlightSearchRun(Fact):
    """Everything one flight search did: what was asked, what was understood, which policy ruled,
    and the offers shown with the verdict on each. The agent tool answers from a projection of
    this (FlightSearchResult.from_run); the verifier checks this, so it checks the run the tool
    answered from and not a copy of it."""

    draft: TripDraft  # what the model wrote, kept even when rejected (a guessed year stays on record)
    request: TripRequest | None = None  # None: the draft was incomplete or invalid (see problems)
    problems: tuple[str, ...] = ()
    shown: tuple[tuple[FlightOffer, PolicyVerdict], ...] = ()
    status: FlightSearchStatus
    note: str | None = None
    # Which policy ruled, and on what date: the traveler's date when the search ran.
    policy_id: str
    policy_effective_from: dt.date
    rules_fingerprint: str
    evaluated_on: dt.date

    @model_validator(mode="after")
    def _parts_agree_with_status(self) -> Self:
        """A run is stored and replayed, so one that contradicts itself must not load."""
        if self.status == "needs_input":
            agrees = self.request is None and bool(self.problems) and not self.shown
        elif self.status == "ok":
            agrees = self.request is not None and bool(self.shown) and not self.problems
        else:
            agrees = self.request is not None and not self.shown and not self.problems and bool(self.note)
        if not agrees:
            raise ValueError(f"status {self.status!r} does not fit a run with request={self.request is not None}, {len(self.shown)} shown, {len(self.problems)} problems")
        return self


# ------------------------------------------------------------ verification
# A verifier checks a finished run and decides nothing. What a judge model reads is an AgentSchema
# built from internal models, like any other model-facing view; what it answers is a Judgment.
Speaker = Literal["traveler", "assistant"]


class ConversationTurn(AgentSchema):
    """One turn of the conversation, as a judge reads it."""

    speaker: Speaker = Field(description="Who said it: the traveler, or the assistant asking a clarifying question.")
    text: str = Field(description="What was said.")


class IntakeEvidence(AgentSchema):
    """What a judge sees to say what the traveler stated. Nothing here comes from the model that
    extracted the request, so the answers are independent of it."""

    conversation: tuple[ConversationTurn, ...] = Field(description="The conversation in order. Judge only what the traveler said; the assistant's turns are context.")
    today: dt.date = Field(description="Today's date where the traveler is.")
    today_weekday: str = Field(description="The day of the week of `today`, e.g. Saturday.")


class IntakeCandidates(AgentSchema):
    """The conversation plus the values the request holds, for a judge to confirm or reject. These
    answers check a candidate; they are not independent of the extraction."""

    conversation: tuple[ConversationTurn, ...] = Field(description="The conversation in order. Judge only what the traveler said; the assistant's turns are context.")
    today: dt.date = Field(description="Today's date where the traveler is.")
    today_weekday: str = Field(description="The day of the week of `today`, e.g. Saturday.")
    departure_candidate: dt.date = Field(description="The departure date the request holds.")
    return_candidate: dt.date | None = Field(description="The return date the request holds; null on a one-way trip.")
    price_limit_candidate: Decimal | None = Field(description="The price limit the request holds; null if it has none.")
    currency_candidate: str | None = Field(description="ISO 4217 currency of the price limit; null if there is no limit.")
    origin_city: str | None = Field(description="City of the airport the request departs from; null if not on file.")
    destination_city: str | None = Field(description="City of the airport the request arrives at; null if not on file.")

    @classmethod
    def from_run(
        cls, conversation: tuple[ConversationTurn, ...], today: dt.date, request: TripRequest, cities: dict[str, str]
    ) -> Self:
        return cls(
            conversation=conversation,
            today=today,
            today_weekday=today.strftime("%A"),
            departure_candidate=request.date,
            return_candidate=request.return_date,
            price_limit_candidate=request.max_price,
            currency_candidate=request.currency if request.max_price is not None else None,
            origin_city=cities.get(request.origin),
            destination_city=cities.get(request.destination),
        )


def _step_that_applies[T](base: T, steps: Sequence[tuple[Decimal, T]], minutes: int) -> T:
    """The value of the step with the largest threshold not above `minutes`, else `base`.
    Written here on its own, not shared with policy.py, on purpose: the cross-check is a second
    reading of the rule, so a slip in policy.py's step selection shows up as a disagreement."""
    reached = [(threshold, value) for threshold, value in steps if threshold <= minutes]
    return max(reached, key=lambda step: step[0])[1] if reached else base


class LegFacts(AgentSchema):
    """One direction of travel, as the facts the cabin rule is checked against."""

    route: str = Field(description="Origin and destination airports, e.g. YVR-YYZ.")
    minutes: int = Field(description="Total travel time of this leg in whole minutes, connections included.")
    cabin: CabinClass = Field(description="The highest cabin flown on this leg.")
    cabin_allowed: CabinClass = Field(description="The highest cabin the policy allows on a leg of this length.")

    @classmethod
    def from_leg(cls, leg: FlightLeg, rules: "FlightRules") -> Self:
        # Thresholds are compared in minutes: a leg's length in minutes is exact, in hours it is not.
        steps = [(step.min_hours * 60, step.cabin) for step in rules.highest_cabin_by_duration]
        return cls(
            route=f"{leg.origin}-{leg.destination}",
            minutes=leg.duration_minutes,
            cabin=leg.cabin,
            cabin_allowed=_step_that_applies(rules.highest_cabin, steps, leg.duration_minutes),
        )


class PolicyFacts(AgentSchema):
    """One offer and the policy limits that apply to it, as exact facts for a judge. Code works out
    which limit applies (the step for a leg's length) and does the arithmetic (days ahead); the
    judge compares each fact with its limit. Nothing is rounded: rounding would move an offer
    across a threshold.

    Measured live on 2026-11-14 (jev-1.13.0): the judge is reliable comparing a fact with a limit,
    to the cent and the day, and unreliable when it must first pick the step that applies. So the
    step is resolved here."""

    price: Decimal = Field(description="Total price of the trip, exactly as quoted.")
    currency: str = Field(description="ISO 4217 currency of `price`.")
    policy_currency: str = Field(description="ISO 4217 currency the policy's price cap is stated in.")
    price_cap: Decimal | None = Field(description="The most the policy allows for this trip, in the policy currency; null if it sets no cap.")
    days_ahead: int = Field(description="Whole days between the booking date and the outbound departure date.")
    required_days_ahead: int | None = Field(description="Fewest days ahead the policy allows a booking; null if it sets none.")
    legs: tuple[LegFacts, ...] = Field(description="Each direction of travel: the outbound first, then the return if there is one.")

    @classmethod
    def from_offer(cls, offer: FlightOffer, group: "TravelPolicyGroup", booked_on: dt.date) -> Self:
        """Only the rule scope that applies to this offer (domestic or international) is used.
        Like policy.evaluate, a route of unknown country is read by the domestic rules."""
        rules = group.air_international if offer.is_international else group.air_domestic
        longest = max(leg.duration_minutes for leg in offer.legs)  # the cap goes by the longest leg
        caps = [(step.min_hours * 60, step.max_price) for step in rules.max_price_by_duration]
        return cls(
            price=offer.price,
            currency=offer.currency,
            policy_currency=group.currency,
            price_cap=_step_that_applies(rules.max_price, caps, longest),
            days_ahead=(dt.date.fromisoformat(offer.outbound.depart[:10]) - booked_on).days,
            required_days_ahead=rules.booking_window_days,
            legs=tuple(LegFacts.from_leg(leg, rules) for leg in offer.legs),
        )


class Judgment(Fact):
    """One answer from a judge model: a probability for each possible answer. A yes/no question
    has the options "true" and "false"."""

    question_id: str
    subject: str  # what was judged: an offer id, or "request"
    probabilities: tuple[tuple[str, float], ...]
    model: str  # the model that answered; thresholds are only valid for the model they were set on

    def probability(self, option: str) -> float:
        return dict(self.probabilities)[option]

    @property
    def top(self) -> tuple[str, float]:
        return max(self.probabilities, key=lambda pair: pair[1])


CheckOutcome = Literal["passed", "failed", "uncertain", "not_run", "skipped"]


class CheckResult(Fact):
    """What one check found about one subject. Only "passed" is a pass: a judge unsure of its
    answer, a check that could not run and one that was skipped each say so."""

    check: str
    subject: str  # an offer id, "request", or "run"
    outcome: CheckOutcome
    detail: str | None = None  # what was expected and what was seen; why it did not run


class VerificationReport(BusinessObject):
    """A verifier's record of one run: every check it was expected to make, what each found, and
    the evidence it judged, so the report can be replayed and labelled later without anything else.
    It records; it gates nothing."""

    report_id: str
    trip_id: str
    verified_at: AwareDatetime
    run: FlightSearchRun
    conversation: tuple[ConversationTurn, ...]
    today: dt.date  # the traveler's date the conversation was read against
    expected: tuple[tuple[str, str], ...]  # (check, subject) for every check this run calls for
    results: tuple[CheckResult, ...]
    judgments: tuple[Judgment, ...] = ()
    judge_model: str | None = None  # None: no judge was available
    catalogue_version: str  # version of the questions asked; a reworded question needs new thresholds
    bands: tuple[float, float]  # (no at or below, yes at or above) used to read each probability

    @property
    def clean(self) -> bool:
        """True only when every expected check ran exactly once and passed. A check that never ran
        is missing from `results`, so it cannot be mistaken for a pass.

        Clean means no expected check found a problem. It does not mean the answer was a good one:
        a run that ended in no_results has few checks, and nothing here asks whether there really
        were no flights."""
        made = [(r.check, r.subject) for r in self.results]
        return sorted(made) == sorted(self.expected) and all(r.outcome == "passed" for r in self.results)


PolicyExceptionStatus = Literal["requested", "approved", "denied"]


class PolicyException(Fact):
    """A traveler's request to book something out of policy, with their justification."""

    exception_id: str
    trip_id: str
    verdict: PolicyVerdict  # what was out of policy and why
    justification: str
    requested_by: Actor
    status: PolicyExceptionStatus = "requested"


# --------------------------------------------------------------------- WOC
class VendorHold(Fact):
    """A hold order actually placed with the vendor, with the deadlines the vendor gave back."""

    order_id: str
    payment_required_by: AwareDatetime  # the seat is released after this
    price_guarantee_expires_at: AwareDatetime | None = None  # None = seat held, price not guaranteed


class ApprovalSnapshot(BusinessObject):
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

    snapshot_id: str
    trip_id: str
    offer_id: str
    offer_fingerprint: str  # FlightOffer.fingerprint; commit is an If-Match on this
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


class ApprovalDecision(BusinessObject):
    """An approver's answer. It names the content it approves (offer_fingerprint), not just the request."""

    # tenant_id (inherited): the approver's tenant, from their session
    snapshot_id: str
    offer_fingerprint: str  # must equal ApprovalSnapshot.offer_fingerprint
    approver_id: str  # Worker.worker_id, taken from the authenticated session, never from a payload
    approved: bool
    comment: str | None = None
    decided_at: AwareDatetime


# consumed = an approved request that a booking has used. Single use: the database enforces it
# with a conditional update (approved -> consumed) in the booking transaction.
ApprovalRequestStatus = Literal["pending", "approved", "rejected", "expired", "cancelled", "consumed"]

# Every way an approval request may change status; anything else is refused. One table, used by
# ApprovalRequest, by the in-memory store, and written again as SQL in the database's own trigger
# (db/migrations/0001_records.sql); a test holds the two together for every pair of statuses.
APPROVAL_TRANSITIONS: dict[str, frozenset[str]] = {
    "pending": frozenset({"approved", "rejected", "expired", "cancelled"}),
    "approved": frozenset({"expired", "cancelled", "consumed"}),  # given, then not used in time, withdrawn, or used
    "rejected": frozenset(),
    "expired": frozenset(),
    "cancelled": frozenset(),
    "consumed": frozenset(),
}


class ApprovalRequest(BusinessObject):
    """An approval routed to people (in production, a Workday business process step)."""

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
        if decision.offer_fingerprint != snapshot.offer_fingerprint:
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
        problems += self.lateness(decision.decided_at, snapshot)
        return tuple(problems)

    def lateness(self, at: dt.datetime, snapshot: ApprovalSnapshot) -> list[str]:
        """Why an answer given at `at` is too late; empty when it is in time. A deadline is closed
        at the instant itself, as the commit gate reads it (`now >= window_closes_at`): an answer
        on the deadline would approve something that can no longer be booked."""
        late = []
        if at >= self.respond_by:
            late.append("decision arrived after respond_by")
        if at >= snapshot.window_closes_at:
            late.append("decision arrived after the offer window closed")
        return late

    def _become(self, status: ApprovalRequestStatus, **changes: object) -> "ApprovalRequest":
        if status not in APPROVAL_TRANSITIONS[self.status]:
            raise ValueError(f"a {self.status} approval request cannot become {status}")
        return ApprovalRequest.model_validate(self.model_dump() | changes | {"status": status})

    def decided_by(self, decision: ApprovalDecision, snapshot: ApprovalSnapshot) -> "ApprovalRequest":
        """The only way a pending request becomes approved or rejected. Refuses a decision that
        problems_with objects to."""
        problems = self.problems_with(decision, snapshot)
        if problems:
            raise ValueError("decision cannot be recorded: " + "; ".join(problems))
        return self._become("approved" if decision.approved else "rejected")

    def expired(self) -> "ApprovalRequest":
        """Nobody answered in time, or an approval was not used before its window closed."""
        return self._become("expired")

    def cancelled(self) -> "ApprovalRequest":
        """The traveler moved on (a new request) before the approval was used."""
        return self._become("cancelled")

    def consumed(self, booking_id: str) -> "ApprovalRequest":
        """A booking used this approval. Once."""
        return self._become("consumed", consumed_by_booking_id=booking_id)

    @property
    def open(self) -> bool:
        """Still waiting for an answer, or approved and not yet used by a booking."""
        return self.status in ("pending", "approved")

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


# --- the store of record (records.py) ---
class ApprovalRecord(BusinessObject):
    """An approval as the store of record holds it: what was approved (the snapshot), who was
    asked and where it stands (the request), the flights themselves (the offer: the snapshot
    carries only its id and fingerprint), and the answer once there is one. The store is the
    authority: a decision is checked against this, not against a thread's state, and the booking
    will read this."""

    snapshot: ApprovalSnapshot
    request: ApprovalRequest
    offer: FlightOffer
    decision: ApprovalDecision | None = None

    @model_validator(mode="after")
    def _one_approval(self) -> Self:
        parts = [self.snapshot, self.request, *([self.decision] if self.decision else [])]
        if any(part.tenant_id != self.tenant_id for part in parts):
            raise ValueError("the record, its snapshot, request and decision must be one tenant's")
        if self.request.snapshot_id != self.snapshot.snapshot_id or (self.decision and self.decision.snapshot_id != self.snapshot.snapshot_id):
            raise ValueError("the request and the decision must be for this snapshot")
        # The fingerprint leaves out the offer's id and expiry on purpose, so each is compared.
        if (self.offer.offer_id, self.offer.fingerprint, self.offer.total, self.offer.expires_at) != (
            self.snapshot.offer_id,
            self.snapshot.offer_fingerprint,
            self.snapshot.total,
            self.snapshot.expires_at,
        ):
            raise ValueError("the offer is not the one the snapshot pins")
        if self.snapshot.verdict.required_approval != self.request.action:
            raise ValueError("the request does not ask for the approval the verdict requires")
        if self.request.respond_by > self.snapshot.window_closes_at:
            raise ValueError("the request allows an answer after the offer's window has closed")
        if self.request.status in ("approved", "rejected", "consumed") and self.decision is None:
            raise ValueError(f"a {self.request.status} approval needs its decision")
        if self.request.status == "pending" and self.decision is not None:
            raise ValueError("a pending approval has no decision")
        if self.decision is not None:
            if self.decision.offer_fingerprint != self.snapshot.offer_fingerprint or self.decision.approver_id not in self.request.approver_ids:
                raise ValueError("the decision is not an approver's answer to this snapshot")
            # A decision stays on the record after a later cancel or expiry, so it is compared
            # with the status only while the status is the decision's own.
            if self.request.status in ("approved", "consumed") and not self.decision.approved:
                raise ValueError(f"a {self.request.status} approval was not approved by its decision")
            if self.request.status == "rejected" and self.decision.approved:
                raise ValueError("a rejected approval was approved by its decision")
        return self

    @property
    def snapshot_id(self) -> str:
        return self.snapshot.snapshot_id


class TripRecord(BusinessObject):
    """Who a trip belongs to, as the store of record holds it. Written once, when the trip is
    opened: the service decides who may read, message or answer a trip from this, not from the
    thread's state.
    SHORTCUT: no name, purpose or status yet (see Trip); and the participants are fixed when the
    trip is opened. Real fix: with the booking build, and approvals routed by a business process."""

    trip_id: str = Field(min_length=1)
    owner_id: str = Field(min_length=1)  # the traveler
    participants: tuple[str, ...]  # the owner, and who could approve their trip when it was opened
    created_at: AwareDatetime

    @model_validator(mode="after")
    def _owner_takes_part(self) -> Self:
        if self.owner_id not in self.participants:
            raise ValueError("a trip's owner is one of its participants")
        return self


class TripView(Fact):
    """A trip as a participant's screen shows it (trip_service.py). What was said and what is on
    offer come from the thread; whose trip it is and where its approval stands come from the
    store of record, so they are right even when the thread's last run failed."""

    trip_id: str
    owner_id: str
    participants: tuple[str, ...]
    created_at: AwareDatetime  # when the trip was opened (from its record)
    names: dict[str, str] = Field(default_factory=dict)  # display name for every worker id this view carries
    messages: tuple[ConversationTurn, ...] = ()
    options: tuple[FlightOption, ...] = ()  # the offers on show, each with the policy's ruling
    # What the trip is waiting for, and the id of that pause: an answer must name the pause it
    # answers, so one meant for an earlier pause cannot be taken for the current one.
    waiting_for: Literal["pick", "approval"] | None = None
    pause_id: str | None = None
    approval: ApprovalRecord | None = None  # the trip's latest approval, if it has had one
    busy: bool = False  # a run is in progress on this trip right now; look again in a moment
    failed: bool = False  # the last run stopped part-way; the traveler's next message starts afresh


class Viewer(Fact):
    """The signed-in worker, as a client shows them (GET /me)."""

    worker_id: str
    name: str


class Refusal(Fact):
    """The body of every error response from the web API: what the caller may be told."""

    detail: str


class TripList(Fact):
    """The caller's trips, and the approvals waiting for them (GET /trips)."""

    trips: tuple[TripRecord, ...]
    waiting_for_my_approval: tuple[ApprovalRecord, ...]
    names: dict[str, str] = Field(default_factory=dict)  # display name for every worker id carried


# --- what a paused run shows a client, and what the client sends back ---
# The graph pauses twice (trip_workflow.py): for the traveler to pick an offer, and for an approver
# to answer. A prompt is what the pause shows. An answer comes from a UI, so it is untrusted input:
# strict fields, validated where it is read, and it never carries who is answering (that is the
# signed-in user of the session the answer arrives in).
class OfferSelectionPrompt(Fact):
    kind: Literal["select_offer"] = "select_offer"
    offer_ids: tuple[str, ...] = Field(min_length=1)  # the offers on show; the answer must be one of them


class OfferSelection(Fact):
    """The traveler's pick."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    offer_id: str | None = Field(max_length=200)  # None = none of these


class ApprovalPrompt(Fact):
    """What an approver is shown: the request, exactly what they are asked to approve, and the offer."""

    kind: Literal["approve_trip"] = "approve_trip"
    request: ApprovalRequest
    snapshot: ApprovalSnapshot
    offer: FlightOffer


class ApprovalAnswer(Fact):
    """An approver's answer as their client sends it. It names what was on their screen: which
    snapshot, and the fingerprint of its content. Both are needed. The fingerprint leaves out the
    offer's id and expiry, so the same flights at the same price searched again have the same
    fingerprint: without the snapshot id, a late answer to a cancelled request would fit its
    replacement. Code adds who answered and when, and that makes an ApprovalDecision."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    snapshot_id: str = Field(max_length=200)
    offer_fingerprint: str = Field(max_length=200)
    approved: bool
    comment: str | None = Field(default=None, max_length=500)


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


class Booking(BusinessObject):
    """One attempt to turn an approved snapshot into a vendor order, and its outcome.
    Workday's counterpart is the Travel Booking Record."""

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


class Cancellation(BusinessObject):
    """The undo for a Booking: what came back and what it cost."""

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


class SpendCommitment(BusinessObject):
    """Budget set aside for one approved snapshot, so two trips cannot both spend the same money
    and Finance sees future spend immediately."""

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


class SpendAuthorizationLine(Fact):
    expense_item: str  # e.g. "Airfare"
    amount: Money
    memo: str | None = None


class SpendAuthorization(Fact):
    """Workday's pre-trip approval of estimated spend; approving it commits budget."""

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


class Receipt(Fact):
    receipt_id: str
    worker_id: str
    source: ReceiptSource
    merchant: str
    date: dt.date
    amount: Money
    booking_id: str | None = None
    image_ref: str | None = None  # pointer to the stored image, never the image itself


class CardTransaction(Fact):
    """A corporate card feed entry; Workday builds trips and expense lines from these."""

    transaction_id: str
    worker_id: str
    merchant: str
    merchant_category_code: str = Field(pattern=r"^\d{4}$")
    posted_on: dt.date
    amount: Money
    booking_id: str | None = None  # matched Booking, if any


class ExpenseLine(Fact):
    expense_item: str
    date: dt.date
    merchant: str
    amount: Money
    worktags: Worktags
    booking_id: str | None = None  # the Booking this line came from
    receipt_id: str | None = None
    card_transaction_id: str | None = None


class ExpenseReport(Fact):
    expense_report_id: str
    worker_id: str
    trip_id: str
    spend_authorization_id: str | None = None
    lines: tuple[ExpenseLine, ...]
    status: ExpenseReportStatus = "draft"


# ------------------------------------------------------------------- audit
AuditEventType = Literal[
    "trip_created",
    "message_refused",  # a message on a trip's thread from someone who is not its traveler
    "request_captured",
    "clarification_requested",
    "offers_searched",
    "offers_presented",
    "policy_evaluated",
    "exception_requested",
    "offer_selected",  # the traveler picked one of the offers on show
    "offer_selection_refused",  # a pick that could not be accepted: who tried, and why
    "approval_requested",
    "approval_not_requested",  # a picked offer that could not be sent for approval, and why
    "approval_decided",
    "approval_decision_refused",  # an answer that could not be recorded: who tried, and why
    "approval_expired",
    "approval_cancelled",
    "booking_committed",
    "booking_failed",
    "itinerary_changed",
    "booking_cancelled",
    "expense_report_drafted",
    "run_verified",  # the verifier looked at a finished run; subject_id is the report
]


class AuditEvent(BusinessObject):
    """Append-only record of who did what. Agent and human actions land in the same trail."""

    event_id: str
    occurred_at: AwareDatetime
    actor: Actor
    trip_id: str
    event_type: AuditEventType
    subject_id: str | None = None  # the snapshot, booking, change or report the event is about
    detail: tuple[tuple[str, str], ...] = ()  # (name, value) pairs; a tuple keeps the record immutable
