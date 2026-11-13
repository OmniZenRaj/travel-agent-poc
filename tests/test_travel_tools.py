"""Tools are tested in two layers: the core function, and the contract the model sees."""

import datetime as dt

import pytest

from domain_models import SessionContext
from travel_tools import TOOLS, travel_get_traveler_context, traveler_context

ON = dt.date(2026, 11, 12)


def _ctx(tenant_id: str, traveler_id: str) -> SessionContext:
    return SessionContext(tenant_id=tenant_id, traveler_id=traveler_id, trip_id="trip_test")


# ----------------------------------------------------------- core function
def test_traveler_context_is_for_the_signed_in_traveler():
    result = traveler_context(_ctx("examplecorp_sbx", "W-1001"), today=ON)
    assert (result.name, result.home_airport, result.policy_id) == ("Sam Okafor", "YVR", "DEFAULT")


def test_traveler_context_does_not_cross_tenants():
    with pytest.raises(LookupError):
        traveler_context(_ctx("globex_sbx", "W-1001"), today=ON)


# ------------------------------------------------------------ tool contract
@pytest.mark.parametrize("t", TOOLS, ids=lambda t: t.name)
def test_every_tool_follows_the_conventions(t):
    assert t.name.startswith("travel_")
    assert len(t.description) >= 200, "say what it does, when to use it and when not to"
    # Identity comes from the session: the model must not be able to supply it.
    model_args = set(t.tool_call_schema.model_json_schema().get("properties", {}))
    assert not model_args & {"tenant_id", "traveler_id", "worker_id", "runtime"}


def test_traveler_context_tool_takes_no_arguments_from_the_model():
    assert travel_get_traveler_context.tool_call_schema.model_json_schema().get("properties", {}) == {}
