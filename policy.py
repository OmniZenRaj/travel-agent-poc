"""Policy as config, checked by code: pick a worker's policy group, then rule on an offer."""

import datetime as dt
from decimal import Decimal

from domain_models import (
    CABIN_RANK,
    CabinClass,
    FlightLeg,
    FlightOffer,
    FlightRules,
    PolicyVerdict,
    TravelPolicyGroup,
    Worker,
)

DEFAULT_POLICY_ID = "DEFAULT"


def policy_for(worker: Worker, on: dt.date, groups: list[TravelPolicyGroup]) -> TravelPolicyGroup:
    """The worker's policy group as of `on`: first matching non-default group, else DEFAULT.

    Tenancy: only groups in the worker's own tenant are considered, whatever `groups` holds.
    Effective dating: for each policy_id only the latest version already in effect counts.
    """
    current: dict[str, TravelPolicyGroup] = {}
    for g in sorted(groups, key=lambda g: g.effective_from):
        if g.tenant_id == worker.tenant_id and g.effective_from <= on:
            current[g.policy_id] = g
    if DEFAULT_POLICY_ID not in current:
        raise LookupError(f"tenant {worker.tenant_id} has no {DEFAULT_POLICY_ID} travel policy in effect on {on}")
    for g in current.values():
        if g.policy_id != DEFAULT_POLICY_ID and g.members.matches(worker):
            return g
    return current[DEFAULT_POLICY_ID]


def policy_that_ruled(verdict: PolicyVerdict, tenant_id: str, groups: list[TravelPolicyGroup]) -> TravelPolicyGroup | None:
    """The exact version of the policy a verdict was made under, or None when it is no longer on
    file. What follows from a verdict (who approves it) goes by the version that ruled, not by
    whichever version is in effect when the question is asked."""
    for g in groups:
        if (g.tenant_id, g.policy_id, g.effective_from, g.rules_fingerprint) == (
            tenant_id,
            verdict.policy_id,
            verdict.policy_effective_from,
            verdict.rules_fingerprint,
        ):
            return g
    return None


def _highest_cabin(rules: FlightRules, leg: FlightLeg) -> CabinClass:
    allowed = rules.highest_cabin
    for step in sorted(rules.highest_cabin_by_duration, key=lambda s: s.min_hours):
        if leg.duration_hours >= step.min_hours:
            allowed = step.cabin
    return allowed


def _max_price(rules: FlightRules, longest_leg_hours: Decimal) -> Decimal | None:
    cap = rules.max_price
    for step in sorted(rules.max_price_by_duration, key=lambda s: s.min_hours):
        if longest_leg_hours >= step.min_hours:
            cap = step.max_price
    return cap


def evaluate(offer: FlightOffer, group: TravelPolicyGroup, booked_on: dt.date) -> PolicyVerdict:
    """Rule on one flight offer. Returns every reason it is out of policy, not just the first."""
    reasons: list[str] = []
    # SHORTCUT: when the vendor gives no country codes we cannot tell domestic from international.
    # We judge by the domestic rules but never pass it silently: it goes out of policy for a human
    # to look at. Real fix: resolve airport -> country from reference data.
    international = offer.is_international
    scope = "international" if international else "domestic"
    rules = group.flight_rules(scope)
    if international is None:
        reasons.append("route country unknown: cannot tell domestic from international")

    # A rule that depends on a fact the vendor did not give is never passed on a guess:
    # the offer goes out of policy with the missing fact named, for a human to judge.
    restricted = set(group.restricted_airlines)
    for leg in offer.legs:
        route = f"{leg.origin}-{leg.destination}"
        allowed = _highest_cabin(rules, leg)
        if CABIN_RANK[leg.cabin] > CABIN_RANK[allowed]:
            reasons.append(f"{route}: {leg.cabin} above allowed {allowed}")
        if not leg.cabin_confirmed:
            reasons.append(f"{route}: vendor did not confirm the cabin")
        if not rules.allow_basic_economy:
            if leg.fare_brand is None:
                reasons.append(f"{route}: fare brand unknown, cannot rule out basic economy")
            elif "basic" in leg.fare_brand.lower():
                reasons.append(f"{route}: basic economy fare not allowed")
        for carrier in sorted(set(leg.carriers) & restricted):
            reasons.append(f"{route}: {carrier} is a restricted supplier")

    cap = _max_price(rules, max(leg.duration_hours for leg in offer.legs))
    # SHORTCUT: no FX; a fare in another currency is always flagged, never converted or waved through.
    if offer.currency != group.currency:
        reasons.append(f"fare in {offer.currency}, policy in {group.currency}")
    elif cap is not None and offer.price > cap:
        reasons.append(f"{offer.price} over the {cap} {group.currency} cap")

    if rules.booking_window_days is not None:
        days_out = (dt.date.fromisoformat(offer.outbound.depart[:10]) - booked_on).days
        if days_out < rules.booking_window_days:
            reasons.append(f"booked {days_out} days out; policy requires {rules.booking_window_days}")

    # SHORTCUT: vendors report allowed / not allowed, so "partial_only" is not distinguished from "full_only".
    if rules.refundable != "any" and offer.refundable is not True:
        reasons.append("fare is not refundable")
    if rules.changeable != "any" and offer.changeable is not True:
        reasons.append("fare is not changeable")

    # SHORTCUT: rules.dynamic_budget is not evaluated; it needs the whole result set
    # (lowest / median / lowest logical fare). Real fix: compute benchmarks in the planner.
    # SHORTCUT: "preferred" suppliers are not used; they are a ranking input, not a policy rule.

    return PolicyVerdict(
        offer_id=offer.offer_id,
        policy_id=group.policy_id,
        policy_effective_from=group.effective_from,
        rules_fingerprint=group.rules_fingerprint,
        evaluated_on=booked_on,
        in_policy=not reasons,
        reasons=tuple(reasons),
        action=group.approval_action(scope, in_policy=not reasons),
    )
