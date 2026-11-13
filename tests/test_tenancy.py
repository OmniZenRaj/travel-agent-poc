"""Tenant isolation: one Workday tenant never sees or acts on another's data."""

import datetime as dt

import pytest
from pydantic import ValidationError

from audit import audit_event, delegate_actor
from domain_models import Tenant, TravelPolicyGroup
from policy import policy_for
from seed import AGENTS, EXAMPLE, GLOBEX, POLICY_GROUPS, WORKERS, agent_in, worker_in
from tests.conftest import NOW
from tests.test_domain_models import decision_for, request_for, snapshot_for, verdict_for

ON = dt.date(2026, 11, 11)


def test_only_a_production_tenant_books_for_real():
    modes = {kind: Tenant(tenant_id="t", customer="c", kind=kind).vendor_mode
             for kind in ("production", "sandbox", "sandbox_preview", "implementation")}
    assert modes == {"production": "live", "sandbox": "test", "sandbox_preview": "test", "implementation": "test"}


def test_tenant_id_is_required_and_well_formed():
    with pytest.raises(ValidationError):
        Tenant(tenant_id="", customer="c", kind="sandbox")
    with pytest.raises(ValidationError):
        Tenant(tenant_id="Has Spaces", customer="c", kind="sandbox")
    with pytest.raises(ValidationError, match="tenant_id"):
        TravelPolicyGroup(policy_id="DEFAULT", name="d", effective_from=ON, currency="USD")


def test_a_worker_in_another_tenant_looks_exactly_like_no_worker():
    assert worker_in(EXAMPLE, "W-1001").name == "Sam Okafor"
    with pytest.raises(LookupError) as other_tenant:
        worker_in(GLOBEX, "W-1001")  # exists, but in Example Corp
    with pytest.raises(LookupError) as missing:
        worker_in(GLOBEX, "W-0000")  # does not exist anywhere
    # Same wording apart from the id asked for: the answer does not reveal that W-1001 exists.
    assert str(other_tenant.value).replace("W-1001", "X") == str(missing.value).replace("W-0000", "X")


def test_policy_never_comes_from_another_tenant():
    # Both are Software Engineers. Globex's ENG group matches that title and allows business class;
    # Example Corp has no such group. All groups are passed in together, as a careless caller would.
    sam, lena = WORKERS["W-1001"], WORKERS["G-7001"]
    assert sam.job_title == lena.job_title
    sam_policy, lena_policy = policy_for(sam, ON, POLICY_GROUPS), policy_for(lena, ON, POLICY_GROUPS)
    assert (sam_policy.tenant_id, sam_policy.policy_id, sam_policy.air_domestic.highest_cabin) == (
        EXAMPLE, "DEFAULT", "economy")
    assert (lena_policy.tenant_id, lena_policy.policy_id, lena_policy.air_domestic.highest_cabin) == (
        GLOBEX, "ENG", "business")


def test_a_tenant_with_no_default_policy_fails_loudly():
    only_globex = [g for g in POLICY_GROUPS if g.tenant_id == GLOBEX]
    with pytest.raises(LookupError, match="examplecorp_sbx has no DEFAULT"):
        policy_for(WORKERS["W-1001"], ON, only_globex)  # never falls back to another tenant's DEFAULT


def test_an_approval_from_another_tenant_cannot_be_recorded_or_committed(offer):
    request, snapshot = request_for(), snapshot_for(offer)
    foreign_decision = decision_for(offer, tenant_id=GLOBEX)  # right ids and hash, wrong tenant
    assert "not in the same tenant" in " ".join(request.problems_with(foreign_decision, snapshot))

    foreign_snapshot = snapshot_for(offer, tenant_id=GLOBEX)
    approved = request_for(status="approved")
    problems = approved.commit_problems(
        decision_for(offer), foreign_snapshot, now=NOW + dt.timedelta(minutes=5), verdict_now=verdict_for()
    )
    assert "not in the same tenant" in " ".join(problems)

    # Same tenant throughout: no tenancy problem.
    assert not request.problems_with(decision_for(offer), snapshot)


# ---- agent identity (Workday Agent System User)
def test_the_agent_has_its_own_identity_per_tenant_and_per_mode():
    ids = {(a.tenant_id, a.mode): a.agent_id for a in AGENTS}
    assert set(ids) == {(t, m) for t in (EXAMPLE, GLOBEX) for m in ("delegate", "ambient")}
    assert len(set(ids.values())) == 4  # never one shared account
    assert agent_in(EXAMPLE, "delegate").tenant_id == EXAMPLE
    with pytest.raises(LookupError, match="no delegate travel agent registered"):
        agent_in("unregistered_tenant", "delegate")


def test_delegate_actor_is_the_agent_on_behalf_of_the_traveler():
    actor = delegate_actor(EXAMPLE, "W-1001")
    assert (actor.kind, actor.actor_id, actor.on_behalf_of) == ("agent", agent_in(EXAMPLE, "delegate").agent_id, "W-1001")


def test_an_agent_cannot_act_for_a_worker_in_another_tenant():
    # Globex's agent asked to act for Example Corp's Sam, and the reverse.
    with pytest.raises(LookupError) as crossed:
        delegate_actor(GLOBEX, "W-1001")
    with pytest.raises(LookupError):
        delegate_actor(EXAMPLE, "G-7001")
    # Refused the same way as a worker that does not exist: nothing leaks about the other tenant.
    with pytest.raises(LookupError) as missing:
        delegate_actor(GLOBEX, "W-0000")
    assert str(crossed.value).replace("W-1001", "X") == str(missing.value).replace("W-0000", "X")
    # A tenant where the agent is not registered: no identity, so no action at all.
    with pytest.raises(LookupError, match="registered"):
        delegate_actor("unregistered_tenant", "W-1001")


def test_audit_event_records_by_and_on_behalf_of_in_the_tenant():
    actor = delegate_actor(EXAMPLE, "W-1001")
    event = audit_event(EXAMPLE, actor, "trip_1", "policy_evaluated", "DEFAULT", now=NOW, ruled=20, shown=None)
    assert (event.tenant_id, event.trip_id, event.subject_id, event.occurred_at) == (EXAMPLE, "trip_1", "DEFAULT", NOW)
    assert (event.actor.actor_id, event.actor.on_behalf_of) == (actor.actor_id, "W-1001")
    assert event.detail == (("ruled", "20"),)  # values stored as text, None left out
    hash(event)  # immutable
