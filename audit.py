"""Who is acting, and the record of what they did.

Delegate mode: the agent acts on behalf of the signed-in user. Every decision step in the graph
writes an AuditEvent with actor = the agent's own identity (By) and on_behalf_of = the traveler.
"""

import datetime as dt
import uuid

from domain_models import Actor, AuditEvent, AuditEventType
from seed import agent_in, worker_in


def delegate_actor(tenant_id: str, traveler_id: str) -> Actor:
    """The agent acting for one traveler, both resolved inside the same tenant.

    Raises LookupError when the agent is not registered in the tenant, or the traveler is not a
    worker in it. A traveler in another tenant is refused exactly like one that does not exist.
    """
    agent = agent_in(tenant_id, "delegate")
    traveler = worker_in(tenant_id, traveler_id)
    return Actor(kind="agent", actor_id=agent.agent_id, on_behalf_of=traveler.worker_id)


def audit_event(
    tenant_id: str,
    actor: Actor,
    trip_id: str,
    event_type: AuditEventType,
    subject_id: str | None = None,
    *,
    now: dt.datetime | None = None,
    **detail: object,
) -> AuditEvent:
    """One append-only record. detail values are stored as text; None values are left out."""
    return AuditEvent(
        tenant_id=tenant_id,
        event_id=f"evt_{uuid.uuid4().hex}",
        occurred_at=now or dt.datetime.now(dt.UTC),
        actor=actor,
        trip_id=trip_id,
        event_type=event_type,
        subject_id=subject_id,
        detail=tuple((name, str(value)) for name, value in detail.items() if value is not None),
    )
