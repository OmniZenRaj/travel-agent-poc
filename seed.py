"""Seed data for Workday-owned objects (workers, cost centers, budgets, travel policy).

SHORTCUT: everything here is invented and lives in code. Real fix: read from Workday
(workers and organizations from HCM, budgets from Financials, policy from Maintain Travel Program).
"""

import datetime as dt
from decimal import Decimal

from domain_models import (
    AgentIdentity,
    ApprovalRule,
    Budget,
    CabinByDuration,
    CostCenter,
    FlightRules,
    PolicyMembers,
    PriceCapByDuration,
    Tenant,
    TravelPolicyGroup,
    Worker,
)

# Two customers, so tenant isolation has something to be tested against. Both are sandbox tenants:
# the POC books against Duffel test mode, which is what a non-production tenant is allowed to do.
EXAMPLE = "examplecorp_sbx"  # the tenant every sample run uses
GLOBEX = "globex_sbx"  # a second customer; its people and policy must never reach EXAMPLE's

TENANTS: dict[str, Tenant] = {
    t.tenant_id: t
    for t in (
        Tenant(tenant_id=EXAMPLE, customer="Example Corp", kind="sandbox"),
        Tenant(tenant_id=GLOBEX, customer="Globex", kind="sandbox"),
    )
}

# The Travel Agent's own accounts: one per execution mode, registered separately in each tenant.
AGENTS: tuple[AgentIdentity, ...] = tuple(
    AgentIdentity(tenant_id=t, agent_id=f"asu_travel_agent_{mode}_{t}", name="Travel Agent", mode=mode)
    for t in (EXAMPLE, GLOBEX)
    for mode in ("delegate", "ambient")
)

WORKERS: dict[str, Worker] = {
    w.worker_id: w
    for w in (
        Worker(
            tenant_id=EXAMPLE,
            worker_id="W-1000",
            name="Priya Nair",
            email="priya.nair@example.com",
            job_title="Engineering Manager",
            supervisory_org="Platform Engineering",
            cost_center_id="CC-4100",
            company="Example Corp Canada",
            office="Vancouver",
            time_zone="America/Vancouver",
            country="CA",
            home_airport="YVR",
        ),
        Worker(
            tenant_id=EXAMPLE,
            worker_id="W-1001",
            name="Sam Okafor",
            email="sam.okafor@example.com",
            job_title="Software Engineer",
            manager_id="W-1000",
            supervisory_org="Platform Engineering",
            cost_center_id="CC-4100",
            company="Example Corp Canada",
            office="Vancouver",
            time_zone="America/Vancouver",
            country="CA",
            home_airport="YVR",
        ),
        Worker(
            tenant_id=EXAMPLE,
            worker_id="W-2001",
            name="Dana Whitfield",
            email="dana.whitfield@example.com",
            job_title="Vice President",
            supervisory_org="Sales",
            cost_center_id="CC-5200",
            company="Example Corp Canada",
            office="Toronto",
            time_zone="America/Toronto",
            country="CA",
            home_airport="YYZ",
        ),
        Worker(
            tenant_id=GLOBEX,
            worker_id="G-7001",
            name="Lena Marsh",
            email="lena.marsh@globex.example",
            job_title="Software Engineer",
            supervisory_org="Engineering",
            cost_center_id="GX-100",
            company="Globex Inc",
            office="Seattle",
            time_zone="America/Los_Angeles",
            country="US",
            home_airport="SEA",
        ),
    )
}

COST_CENTERS: dict[str, CostCenter] = {
    c.cost_center_id: c
    for c in (
        CostCenter(tenant_id=EXAMPLE, cost_center_id="CC-4100", name="Platform Engineering", manager_id="W-1000"),
        CostCenter(tenant_id=EXAMPLE, cost_center_id="CC-5200", name="Sales", manager_id="W-2001"),
        CostCenter(tenant_id=GLOBEX, cost_center_id="GX-100", name="Engineering", manager_id="G-7001"),
    )
}

BUDGETS: dict[str, Budget] = {
    b.cost_center_id: b
    for b in (
        Budget(
            tenant_id=EXAMPLE,
            cost_center_id="CC-4100",
            period_start=dt.date(2026, 1, 1),
            period_end=dt.date(2026, 12, 31),
            currency="USD",
            amount=Decimal("30000"),
            committed=Decimal("4200"),
            spent=Decimal("21500"),
        ),
        Budget(
            tenant_id=EXAMPLE,
            cost_center_id="CC-5200",
            period_start=dt.date(2026, 1, 1),
            period_end=dt.date(2026, 12, 31),
            currency="USD",
            amount=Decimal("120000"),
            committed=Decimal("9000"),
            spent=Decimal("70000"),
        ),
        Budget(
            tenant_id=GLOBEX,
            cost_center_id="GX-100",
            period_start=dt.date(2026, 1, 1),
            period_end=dt.date(2026, 12, 31),
            currency="USD",
            amount=Decimal("50000"),
        ),
    )
}

# SHORTCUT: parent_id is recorded but inheritance is not resolved; each group is fully specified.
POLICY_GROUPS: list[TravelPolicyGroup] = [
    TravelPolicyGroup(
        tenant_id=EXAMPLE,
        policy_id="DEFAULT",
        name="Default",
        effective_from=dt.date(2026, 1, 1),
        currency="USD",
        approvals=(ApprovalRule(booking_type="air", in_policy="passive", out_of_policy="hard"),),
        air_domestic=FlightRules(highest_cabin="economy", max_price=Decimal("500"), booking_window_days=3),
        air_international=FlightRules(
            highest_cabin="economy",
            highest_cabin_by_duration=(CabinByDuration(min_hours=Decimal("6"), cabin="premium_economy"),),
            max_price=Decimal("1200"),
            max_price_by_duration=(PriceCapByDuration(min_hours=Decimal("6"), max_price=Decimal("2500")),),
            booking_window_days=7,
        ),
    ),
    TravelPolicyGroup(
        tenant_id=EXAMPLE,
        policy_id="EXEC",
        name="Executives",
        parent_id="DEFAULT",
        effective_from=dt.date(2026, 1, 1),
        currency="USD",
        members=PolicyMembers(job_titles=("Vice President",)),
        approvals=(ApprovalRule(booking_type="air", in_policy="none", out_of_policy="soft"),),
        air_domestic=FlightRules(
            highest_cabin="premium_economy",
            highest_cabin_by_duration=(CabinByDuration(min_hours=Decimal("4"), cabin="business"),),
            max_price=Decimal("2500"),
        ),
        air_international=FlightRules(highest_cabin="business", max_price=Decimal("8000")),
    ),
    # Globex is deliberately more generous to engineers: if tenant filtering ever broke, Example Corp's
    # Software Engineer (same job title) would pick up business class and the tests would catch it.
    TravelPolicyGroup(
        tenant_id=GLOBEX,
        policy_id="DEFAULT",
        name="Default",
        effective_from=dt.date(2026, 1, 1),
        currency="USD",
        air_domestic=FlightRules(highest_cabin="economy", max_price=Decimal("300")),
        air_international=FlightRules(highest_cabin="economy", max_price=Decimal("900")),
    ),
    TravelPolicyGroup(
        tenant_id=GLOBEX,
        policy_id="ENG",
        name="Engineering",
        parent_id="DEFAULT",
        effective_from=dt.date(2026, 1, 1),
        currency="USD",
        members=PolicyMembers(job_titles=("Software Engineer",)),
        air_domestic=FlightRules(highest_cabin="business", max_price=Decimal("4000")),
        air_international=FlightRules(highest_cabin="business", max_price=Decimal("9000")),
    ),
]


# City served by each airport the seed data uses. Lets code say "Toronto" for YYZ, so a judge
# compares the traveler's words with a name instead of recalling what an airport code means.
# SHORTCUT: three airports. Real fix: airport reference data.
AIRPORT_CITIES: dict[str, str] = {"YVR": "Vancouver", "YYZ": "Toronto", "SEA": "Seattle"}


def worker_in(tenant_id: str, worker_id: str) -> Worker:
    """A worker, looked up inside one tenant. Stands in for a tenant-scoped Workday API call.

    A worker in another tenant is reported exactly like one that does not exist, so the answer
    never reveals what another tenant holds.
    SHORTCUT: WORKERS is keyed by worker_id alone, so ids must be unique across the seed tenants.
    Real fix: the store is keyed by (tenant_id, worker_id); two tenants may reuse an id.
    """
    worker = WORKERS.get(worker_id)
    if worker is None or worker.tenant_id != tenant_id:
        raise LookupError(f"no worker {worker_id} in tenant {tenant_id}")
    return worker



def agent_in(tenant_id: str, mode: str) -> AgentIdentity:
    """The Travel Agent's identity for one execution mode in one tenant. An agent that is not
    registered in a tenant has no identity there and cannot act in it."""
    for agent in AGENTS:
        if agent.tenant_id == tenant_id and agent.mode == mode:
            return agent
    raise LookupError(f"no {mode} travel agent registered in tenant {tenant_id}")
