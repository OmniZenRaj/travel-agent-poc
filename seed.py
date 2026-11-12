"""Seed data for Workday-owned objects (workers, cost centers, budgets, travel policy).

SHORTCUT: everything here is invented and lives in code. Real fix: read from Workday
(workers and organizations from HCM, budgets from Financials, policy from Maintain Travel Program).
"""

import datetime as dt
from decimal import Decimal

from domain_models import (
    ApprovalRule,
    Budget,
    CabinByDuration,
    CostCenter,
    FlightRules,
    PolicyMembers,
    PriceCapByDuration,
    TravelPolicyGroup,
    Worker,
)

WORKERS: dict[str, Worker] = {
    w.worker_id: w
    for w in (
        Worker(
            worker_id="W-1000",
            name="Priya Nair",
            email="priya.nair@example.com",
            job_title="Engineering Manager",
            supervisory_org="Platform Engineering",
            cost_center_id="CC-4100",
            company="Example Corp Canada",
            office="Vancouver",
            country="CA",
            home_airport="YVR",
        ),
        Worker(
            worker_id="W-1001",
            name="Sam Okafor",
            email="sam.okafor@example.com",
            job_title="Software Engineer",
            manager_id="W-1000",
            supervisory_org="Platform Engineering",
            cost_center_id="CC-4100",
            company="Example Corp Canada",
            office="Vancouver",
            country="CA",
            home_airport="YVR",
        ),
        Worker(
            worker_id="W-2001",
            name="Dana Whitfield",
            email="dana.whitfield@example.com",
            job_title="Vice President",
            supervisory_org="Sales",
            cost_center_id="CC-5200",
            company="Example Corp Canada",
            office="Toronto",
            country="CA",
            home_airport="YYZ",
        ),
    )
}

COST_CENTERS: dict[str, CostCenter] = {
    c.cost_center_id: c
    for c in (
        CostCenter(cost_center_id="CC-4100", name="Platform Engineering", manager_id="W-1000"),
        CostCenter(cost_center_id="CC-5200", name="Sales", manager_id="W-2001"),
    )
}

BUDGETS: dict[str, Budget] = {
    b.cost_center_id: b
    for b in (
        Budget(
            cost_center_id="CC-4100",
            period_start=dt.date(2026, 1, 1),
            period_end=dt.date(2026, 12, 31),
            currency="USD",
            amount=Decimal("30000"),
            committed=Decimal("4200"),
            spent=Decimal("21500"),
        ),
        Budget(
            cost_center_id="CC-5200",
            period_start=dt.date(2026, 1, 1),
            period_end=dt.date(2026, 12, 31),
            currency="USD",
            amount=Decimal("120000"),
            committed=Decimal("9000"),
            spent=Decimal("70000"),
        ),
    )
}

# SHORTCUT: parent_id is recorded but inheritance is not resolved; each group is fully specified.
POLICY_GROUPS: list[TravelPolicyGroup] = [
    TravelPolicyGroup(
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
]
