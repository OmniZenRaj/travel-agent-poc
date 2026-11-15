import datetime as dt
from decimal import Decimal

import pytest
from pydantic import ValidationError

from domain_models import (
    Actor,
    ApprovalDecision,
    ApprovalRequest,
    ApprovalRule,
    ApprovalSnapshot,
    AuditEvent,
    Booking,
    Budget,
    Cancellation,
    FlightLeg,
    InsufficientBudget,
    Money,
    PolicyVerdict,
    SpendCommitment,
    StaleBudget,
    TravelPolicyGroup,
    TripRequest,
    VendorHold,
    parse_duration_hours,
)
from seed import POLICY_GROUPS
from tests.conftest import NOW, make_hotel, make_leg, make_offer

T = "examplecorp_sbx"  # the tenant every builder below uses

USD = lambda a: Money(amount=Decimal(a), currency="USD")  # noqa: E731


def verdict_for(offer_id="off_1"):
    return PolicyVerdict(
        offer_id=offer_id,
        policy_id="DEFAULT",
        policy_effective_from=dt.date(2026, 1, 1),
        rules_fingerprint="h",
        evaluated_on=NOW.date(),
        in_policy=True,
        action="hard",
    )


def snapshot_for(offer, **kw):
    base = dict(tenant_id=T) | kw
    return ApprovalSnapshot(
        snapshot_id="snap_1",
        trip_id="t1",
        offer_id=offer.offer_id,
        offer_fingerprint=offer.fingerprint,
        total=offer.total,
        verdict=verdict_for(offer.offer_id),
        expires_at=offer.expires_at,
        **base,
    )


def request_for(**kw):
    base = dict(
        tenant_id=T,
        request_id="r1",
        snapshot_id="snap_1",
        traveler_id="W-1001",
        action="hard",
        approver_ids=("W-1000",),
        requested_at=NOW,
        respond_by=NOW + dt.timedelta(minutes=20),
    )
    return ApprovalRequest(**(base | kw))


def decision_for(offer, **kw):
    base = dict(
        tenant_id=T,
        snapshot_id="snap_1",
        offer_fingerprint=offer.fingerprint,
        approver_id="W-1000",
        approved=True,
        decided_at=NOW + dt.timedelta(minutes=5),
    )
    return ApprovalDecision(**(base | kw))


# ---- offer hash (F18)
def test_hash_ignores_decimal_spelling_id_and_expiry():
    a = make_offer(price="253.99", offer_id="off_a")
    b = make_offer(price="253.990", offer_id="off_b", expires_at=NOW + dt.timedelta(hours=2))
    assert a.fingerprint == b.fingerprint


@pytest.mark.parametrize(
    "change",
    [
        dict(price="254.00"),
        dict(currency="CAD"),
        dict(outbound=make_leg(cabin="business")),
        dict(inbound=make_leg("YYZ", "YVR")),
        dict(refundable=True),
    ],
)
def test_hash_changes_when_what_was_approved_changes(change):
    assert make_offer().fingerprint != make_offer(**change).fingerprint


# ---- durations (F19)
@pytest.mark.parametrize(
    "text,hours", [("PT5H2M", Decimal(302) / 60), ("P1DT2H", Decimal(26)), ("PT45M", Decimal("0.75"))]
)
def test_duration_parses(text, hours):
    assert parse_duration_hours(text) == hours


@pytest.mark.parametrize("bad", ["P", "PT", "", "5h", "PT5.5H"])
def test_bad_duration_is_rejected_when_the_leg_is_built(bad):
    with pytest.raises(ValidationError):
        make_leg(duration=bad)


# ---- time (F17)
def test_offer_expiry_must_be_timezone_aware():
    with pytest.raises(ValidationError):
        make_offer(expires_at=dt.datetime(2026, 11, 11, 18, 0))
    with pytest.raises(ValidationError):
        make_offer(expires_at="garbage")


def test_decision_time_must_be_timezone_aware(offer):
    with pytest.raises(ValidationError):
        decision_for(offer, decided_at=dt.datetime(2026, 11, 11, 18, 5))


# ---- approval binding (F3)
def test_good_decision_has_no_problems(offer):
    assert request_for().problems_with(decision_for(offer), snapshot_for(offer)) == ()


@pytest.mark.parametrize(
    "decision_change,expected",
    [
        (dict(approver_id="W-ANYONE"), "approver is not on this request"),
        (dict(offer_fingerprint="something else"), "decision approves different content than the snapshot holds"),
        (dict(snapshot_id="snap_other"), "decision is for a different snapshot"),
        (dict(decided_at=NOW + dt.timedelta(minutes=25)), "decision arrived after respond_by"),
    ],
)
def test_bad_decisions_are_named(offer, decision_change, expected):
    assert expected in request_for().problems_with(decision_for(offer, **decision_change), snapshot_for(offer))


def test_decision_after_the_window_closes_is_refused(offer):
    late = request_for(respond_by=NOW + dt.timedelta(hours=24))
    problems = late.problems_with(decision_for(offer, decided_at=NOW + dt.timedelta(minutes=31)), snapshot_for(offer))
    assert problems == ("decision arrived after the offer window closed",)


def hold(pay_hours=48, guarantee_hours=24):
    return VendorHold(
        order_id="ord_hold",
        payment_required_by=NOW + dt.timedelta(hours=pay_hours),
        price_guarantee_expires_at=NOW + dt.timedelta(hours=guarantee_hours) if guarantee_hours else None,
    )


def test_a_hold_extends_the_window(offer):
    held = snapshot_for(offer, hold=hold(pay_hours=3, guarantee_hours=3))
    late = request_for(respond_by=NOW + dt.timedelta(hours=2))
    assert late.problems_with(decision_for(offer, decided_at=NOW + dt.timedelta(hours=1)), held) == ()


def test_used_or_closed_request_refuses_a_decision(offer):
    used = request_for(status="consumed", consumed_by_booking_id="b1")
    assert "request is consumed, not pending" in used.problems_with(decision_for(offer), snapshot_for(offer))


def test_request_invariants():
    with pytest.raises(ValidationError, match="own trip"):
        request_for(approver_ids=("W-1001",))
    with pytest.raises(ValidationError, match="respond_by"):
        request_for(respond_by=NOW - dt.timedelta(minutes=1))
    with pytest.raises(ValidationError, match="consumed"):
        request_for(status="consumed")


def test_snapshot_invariants(offer):
    with pytest.raises(ValidationError, match="different offer"):
        ApprovalSnapshot(
            tenant_id=T,
            snapshot_id="s",
            trip_id="t",
            offer_id="off_1",
            offer_fingerprint="h",
            total=USD("300"),
            verdict=verdict_for("off_OTHER"),
            expires_at=NOW,
        )


def test_window_comes_from_the_vendor(offer):
    no_hold = snapshot_for(offer)
    assert no_hold.window_closes_at == offer.expires_at  # the offer's own expiry
    guaranteed = snapshot_for(offer, hold=hold(pay_hours=48, guarantee_hours=24))
    assert guaranteed.window_closes_at == NOW + dt.timedelta(hours=24)  # the earlier deadline
    seat_only = snapshot_for(offer, hold=hold(pay_hours=30, guarantee_hours=None))
    assert seat_only.window_closes_at == NOW + dt.timedelta(hours=30)
    assert [s.must_reprice_at(NOW) for s in (no_hold, guaranteed, seat_only)] == [False, False, True]


# ---- booking and cancellation states (F23)
def booking(offer, **kw):
    base = dict(
        tenant_id=T,
        booking_id="b1",
        trip_id="t1",
        booking_type="air",
        vendor="duffel",
        vendor_order_id="ord_1",
        offer=offer,
        total=offer.total,
        idempotency_key="snap_1",
        status="confirmed",
        booked_at=NOW,
    )
    return Booking(**(base | kw))


def test_booking_invariants(offer):
    booking(offer)
    booking(offer, status="failed", vendor_order_id=None)
    with pytest.raises(ValidationError, match="cannot be a 'air' booking"):
        booking(make_hotel(), total=USD("920"))
    with pytest.raises(ValidationError, match="total differs"):
        booking(offer, total=Money(amount=Decimal("300"), currency="EUR"))
    with pytest.raises(ValidationError, match="needs a vendor_order_id"):
        booking(offer, vendor_order_id=None)


def test_cancellation_cannot_refund_a_negative_amount():
    with pytest.raises(ValidationError, match="negative"):
        Cancellation(
            tenant_id=T,
            cancellation_id="c1",
            booking_id="b1",
            requested_by=Actor(kind="worker", actor_id="W-1001"),
            refund=USD("-5"),
            cancelled_at=NOW,
        )


# ---- immutability (F24)
def test_policy_groups_and_audit_events_are_immutable_and_hashable():
    group = POLICY_GROUPS[0]
    hash(group)
    assert isinstance(group.approvals, tuple)
    event = AuditEvent(
        tenant_id=T,
        event_id="e1",
        occurred_at=NOW,
        actor=Actor(kind="agent", actor_id="travel-agent", on_behalf_of="W-1001"),
        trip_id="t1",
        event_type="policy_evaluated",
        detail=(("policy_id", "DEFAULT"),),
    )
    hash(event)


def test_one_approval_rule_per_booking_type():
    with pytest.raises(ValidationError, match="same booking type"):
        TravelPolicyGroup(
            tenant_id=T,
            policy_id="X",
            name="x",
            effective_from=dt.date(2026, 1, 1),
            currency="USD",
            approvals=(ApprovalRule(booking_type="air"), ApprovalRule(booking_type="air", in_policy="hard")),
        )
    assert POLICY_GROUPS[0].approval_rule("hotel") == ApprovalRule(booking_type="hotel")


# ---- persistence (F22e)
def test_stored_request_with_a_past_date_still_loads():
    stored = {"origin": "YVR", "destination": "YYZ", "date": "2020-01-05", "return_date": "2020-01-08"}
    assert TripRequest.model_validate(stored).date == dt.date(2020, 1, 5)


def test_leg_is_a_flightleg():  # keeps the import honest
    assert isinstance(make_leg(), FlightLeg)


# ---- decision acceptance vs commit authorization (peer review H3)
def test_decision_before_the_request_is_refused(offer):
    early = decision_for(offer, decided_at=NOW - dt.timedelta(minutes=1))
    assert "decision predates the request" in request_for().problems_with(early, snapshot_for(offer))


def test_a_rejection_can_be_recorded_but_never_authorizes_a_booking(offer):
    rejection = decision_for(offer, approved=False)
    assert request_for().problems_with(rejection, snapshot_for(offer)) == ()
    approved = request_for(status="approved")
    problems = approved.commit_problems(rejection, snapshot_for(offer), NOW, verdict_for())
    assert "the decision was a rejection" in problems


def test_commit_is_authorized_only_while_approved_unused_and_inside_the_window(offer):
    snap, decision, ok = snapshot_for(offer), decision_for(offer), verdict_for()
    approved = request_for(status="approved")
    assert approved.commit_problems(decision, snap, NOW + dt.timedelta(minutes=10), ok) == ()
    assert request_for().commit_problems(decision, snap, NOW, ok) == ("request is pending, not approved",)
    used = request_for(status="consumed", consumed_by_booking_id="b1")
    assert used.commit_problems(decision, snap, NOW, ok) == ("request is consumed, not approved",)
    assert approved.commit_problems(decision, snap, snap.window_closes_at, ok) == ("the offer window has closed",)


def test_policy_is_rerun_at_commit_and_only_new_reasons_void_the_approval(offer):
    seen = verdict_for().model_copy(update={"in_policy": False, "reasons": ("900 over the 500 USD cap",)})
    snap = snapshot_for(offer).model_copy(update={"verdict": seen})
    approved, decision = request_for(status="approved"), decision_for(offer)
    assert approved.commit_problems(decision, snap, NOW, seen) == ()  # the approver saw this reason
    worse = seen.model_copy(update={"reasons": (*seen.reasons, "booked 2 days out; policy requires 3")})
    assert approved.commit_problems(decision, snap, NOW, worse) == (
        "policy changed since approval: booked 2 days out; policy requires 3",
    )
    blocked = seen.model_copy(update={"action": "block"})
    assert approved.commit_problems(decision, snap, NOW, blocked) == ("policy now blocks this booking",)


def test_unguaranteed_price_must_be_reread_and_must_match(offer):
    snap = snapshot_for(offer, hold=hold(pay_hours=30, guarantee_hours=None))
    approved = request_for(status="approved", respond_by=NOW + dt.timedelta(hours=20))
    decision, ok = decision_for(offer), verdict_for()
    assert approved.commit_problems(decision, snap, NOW, ok) == (
        "price is not guaranteed; the current price must be re-read",
    )
    assert approved.commit_problems(decision, snap, NOW, ok, current_total=offer.total) == ()
    assert approved.commit_problems(decision, snap, NOW, ok, current_total=USD("310")) == (
        "price changed: approved 300.00 USD, now 310 USD",
    )


@pytest.mark.parametrize(
    "workday_action,needed",
    [
        ("none", "hard"),
        ("passive", "hard"),
        ("soft", "hard"),
        ("hard", "hard"),
        ("pre_booking", "pre_booking"),
        ("block", "block"),
    ],
)
def test_every_booking_needs_a_human(workday_action, needed):
    assert verdict_for().model_copy(update={"action": workday_action}).required_approval == needed


def test_an_approval_request_is_never_for_a_lighter_action():
    with pytest.raises(ValidationError):
        request_for(action="passive")


# ---- commit state machine (peer review H2)
def test_booking_state_machine(offer):
    attempt = booking(offer, status="committing", vendor_order_id=None)
    unknown = attempt.transition("unknown")  # timeout: outcome not known, never retried blind
    confirmed = unknown.transition("confirmed", vendor_order_id="ord_1", record_locator="ABC123")
    assert (confirmed.status, confirmed.vendor_order_id) == ("confirmed", "ord_1")
    assert unknown.transition("failed").status == "failed"
    dead_ends = [
        (confirmed, "committing"),
        (attempt.transition("failed"), "confirmed"),
        (confirmed.transition("cancelled"), "confirmed"),
    ]
    for start, bad in dead_ends:
        with pytest.raises(ValueError, match="cannot become"):
            start.transition(bad)
    with pytest.raises(ValidationError, match="needs a vendor_order_id"):
        attempt.transition("confirmed")


def test_hold_then_pay(offer):
    held = booking(offer, status="committing", vendor_order_id=None).transition("held", vendor_order_id="ord_1")
    assert held.transition("committing").transition("confirmed").status == "confirmed"


# ---- budget reservation (peer review H4)
def budget():
    return Budget(
        tenant_id=T,
        cost_center_id="CC-1",
        period_start=dt.date(2026, 1, 1),
        period_end=dt.date(2026, 12, 31),
        currency="USD",
        amount=Decimal("1000"),
        committed=Decimal("300"),
        spent=Decimal("200"),
    )


def test_two_trips_cannot_both_spend_the_same_money():
    read_by_both = budget()  # 500 available, version 1
    after_first = read_by_both.reserve(USD("400"), expected_version=read_by_both.version)
    assert (after_first.available, after_first.version) == (USD("100"), 2)
    with pytest.raises(StaleBudget):  # the second trip still holds version 1
        after_first.reserve(USD("400"), expected_version=read_by_both.version)
    with pytest.raises(InsufficientBudget):  # and after re-reading, the money is not there
        after_first.reserve(USD("400"), expected_version=after_first.version)


def test_reservation_settles_one_way_or_the_other():
    reserved = budget().reserve(USD("400"), expected_version=1)
    confirmed = reserved.settle(USD("400"), "confirmed")
    assert (confirmed.reserved, confirmed.committed, confirmed.available) == (Decimal("0"), Decimal("700"), USD("100"))
    released = reserved.settle(USD("400"), "released")
    assert (released.reserved, released.committed, released.available) == (Decimal("0"), Decimal("300"), USD("500"))
    assert budget().covers(dt.date(2026, 11, 17)) and not budget().covers(dt.date(2027, 1, 2))


def test_commitment_starts_reserved_without_a_booking():
    base = dict(
        tenant_id=T,
        commitment_id="c1",
        cost_center_id="CC-1",
        budget_period_id="CC-1:2026-01-01",
        trip_id="t1",
        approval_snapshot_id="snap_1",
        amount=USD("400"),
        created_at=NOW,
    )
    assert SpendCommitment(**base).status == "reserved"
    with pytest.raises(ValidationError, match="needs a booking_id"):
        SpendCommitment(**base, status="committed")


def test_garbage_departure_time_is_rejected_when_the_leg_is_built():
    with pytest.raises(ValidationError):
        make_leg(depart="tomorrow morning")


def test_leg_carriers_are_every_airline_on_the_leg():
    from domain_models import FlightSegment

    def seg(marketing, operating=None):
        return FlightSegment(
            origin="YVR", destination="YYZ", marketing_carrier=marketing, operating_carrier=operating,
            flight_number="100", depart="2026-11-17T08:00:00", arrive="2026-11-17T15:00:00", cabin="economy",
        )

    assert make_leg(segments=(seg("AC"), seg("LH", operating="CL"))).carriers == ("AC", "CL", "LH")
    assert make_leg().carriers == ("AC",)  # no segments: the flight number's airline prefix


# ---------------------------------------------------------- agent-facing views
def test_monetary_amount_is_money_as_a_model_reads_it():
    from domain_models import MonetaryAmount, Money

    shown = MonetaryAmount.from_money(make_offer().total)
    assert (shown.amount, shown.currency) == (Decimal("300.00"), "USD")
    assert shown.model_dump(mode="json") == {"amount": "300.00", "currency": "USD"}  # a string, never a float
    assert MonetaryAmount.from_money(Money(amount=Decimal("0"), currency="CAD")).amount == 0  # free is allowed
    with pytest.raises(ValidationError):
        MonetaryAmount(amount=Decimal("-1"), currency="USD")


def test_flight_option_leg_carries_every_field_of_the_leg():
    from domain_models import FlightOptionLeg

    leg = make_leg(arrive="2026-11-17T15:02:00", cabin="business", cabin_confirmed=False)
    shown = FlightOptionLeg.from_leg(leg)
    assert shown.model_dump() == dict(
        origin="YVR",
        destination="YYZ",
        depart="2026-11-17T08:00:00",
        arrive="2026-11-17T15:02:00",
        stops=0,
        duration="PT5H2M",
        cabin="business",
        cabin_confirmed=False,
        carriers=("AC",),
    )
    # Nothing on the view that is not on the leg: every field name must exist on FlightLeg.
    assert all(hasattr(leg, name) for name in FlightOptionLeg.model_fields)


# FlightOption: one offer plus its ruling.
def _ruling(offer, **change):
    """A verdict for the offer from the real policy check, optionally altered."""
    from policy import evaluate, policy_for
    from seed import POLICY_GROUPS, WORKERS

    on = dt.date(2026, 11, 3)
    verdict = evaluate(offer, policy_for(WORKERS["W-1001"], on, POLICY_GROUPS), booked_on=on)
    return verdict.model_copy(update=change) if change else verdict


def test_flight_option_is_the_offer_plus_its_ruling():
    from domain_models import FlightOption, Money

    offer = make_offer(
        inbound=make_leg(origin="YYZ", destination="YVR"),
        refundable=True,
        changeable=None,
        refund_penalty=Money(amount=Decimal("40.00"), currency="CAD"),
    )
    verdict = _ruling(offer)
    option = FlightOption.from_offer(offer, verdict)

    assert option.offer_id == offer.offer_id and option.airline == "Air Canada"
    assert (option.price.amount, option.price.currency) == (Decimal("300.00"), "USD")
    assert (option.outbound.origin, option.inbound.origin) == ("YVR", "YYZ")
    assert (option.refundable, option.changeable) == (True, None)
    assert (option.refund_fee.amount, option.refund_fee.currency) == (Decimal("40.00"), "CAD")  # its own currency
    assert option.change_fee is None  # not stated is not free
    assert (option.in_policy, option.reasons) == (verdict.in_policy, verdict.reasons)


def test_flight_option_for_a_one_way_has_no_inbound():
    from domain_models import FlightOption

    offer = make_offer()
    assert FlightOption.from_offer(offer, _ruling(offer)).inbound is None


def test_an_out_of_policy_but_bookable_offer_is_still_an_option():
    from domain_models import FlightOption

    offer = make_offer()
    option = FlightOption.from_offer(offer, _ruling(offer, in_policy=False, reasons=("over the cap",), action="hard"))
    assert (option.in_policy, option.reasons) == (False, ("over the cap",))


def test_flight_option_refuses_a_verdict_for_another_offer_or_a_blocked_one():
    from domain_models import FlightOption

    offer = make_offer()
    with pytest.raises(ValueError, match="verdict is for offer other"):
        FlightOption.from_offer(offer, _ruling(offer, offer_id="other"))
    with pytest.raises(ValueError, match="blocked by policy"):
        FlightOption.from_offer(offer, _ruling(offer, action="block"))


# FlightSearchResult: the status and the other fields cannot disagree.
def _option():
    from domain_models import FlightOption

    offer = make_offer()
    return FlightOption.from_offer(offer, _ruling(offer))


def test_flight_search_result_accepts_each_consistent_state():
    from domain_models import FlightSearchResult

    assert FlightSearchResult(status="ok", options=(_option(),), note="2 offers were over your cap").options
    assert FlightSearchResult(status="needs_input", problems=("return date",)).problems
    for status in ("no_results", "blocked_by_policy", "unavailable"):
        assert FlightSearchResult(status=status, note="why").note == "why"


@pytest.mark.parametrize(
    "fields",
    [
        dict(status="ok"),  # nothing to present
        dict(status="ok", problems=("return date",)),
        dict(status="needs_input"),  # nothing to ask
        dict(status="no_results"),  # no reason given
        dict(status="blocked_by_policy"),
        dict(status="unavailable"),
        dict(status="unavailable", note="down", problems=("origin",)),
        dict(status="made_up", note="x"),
    ],
    ids=lambda f: "-".join(f),
)
def test_flight_search_result_refuses_a_contradiction(fields):
    from domain_models import FlightSearchResult

    with pytest.raises(ValidationError):
        FlightSearchResult(**fields)


def test_flight_search_result_refuses_options_with_a_non_ok_status_and_more_than_five():
    from domain_models import FlightSearchResult

    with pytest.raises(ValidationError):
        FlightSearchResult(status="needs_input", problems=("return date",), options=(_option(),))
    with pytest.raises(ValidationError):
        FlightSearchResult(status="no_results", note="none", options=(_option(),))
    with pytest.raises(ValidationError):
        FlightSearchResult(status="ok", options=(_option(),) * 6)


# Worker: "today" is where the worker is.
def test_a_workers_local_date_follows_their_time_zone():
    from seed import WORKERS

    sam = WORKERS["W-1001"]  # America/Vancouver
    instant = dt.datetime(2026, 11, 15, 6, 30, tzinfo=dt.UTC)
    assert sam.local_date(instant) == dt.date(2026, 11, 14)
    assert sam.model_copy(update={"time_zone": "Australia/Sydney"}).local_date(instant) == dt.date(2026, 11, 15)
    with pytest.raises(ValueError, match="timezone-aware"):
        sam.local_date(dt.datetime(2026, 11, 15, 6, 30))


def test_a_worker_needs_a_real_time_zone():
    from domain_models import Worker
    from seed import WORKERS

    data = WORKERS["W-1001"].model_dump()
    with pytest.raises(ValidationError, match="not an IANA time zone name"):
        Worker.model_validate({**data, "time_zone": "Pacific Time"})
    with pytest.raises(ValidationError):
        Worker.model_validate({k: v for k, v in data.items() if k != "time_zone"})


@pytest.mark.parametrize("field", ["refund_penalty", "change_penalty"])
def test_an_offer_cannot_carry_a_negative_fee(field):
    """A negative fee would otherwise fail later, when the offer is turned into an option for the model."""
    with pytest.raises(ValidationError, match="fee cannot be negative"):
        make_offer(**{field: Money(amount=Decimal("-5.00"), currency="USD")})
    assert make_offer(**{field: Money(amount=Decimal("0"), currency="USD")})  # free is allowed
