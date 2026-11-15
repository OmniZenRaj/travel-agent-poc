"""Every domain model sits on one of the three bases, and the bases' rules hold."""

import inspect

import pytest
from pydantic import BaseModel

import domain_models
from domain_models import AgentSchema, BusinessObject, CallerContext, CallerIdentity, Fact

BASES = (Fact, BusinessObject, AgentSchema)
MODELS = [
    cls
    for _, cls in inspect.getmembers(domain_models, inspect.isclass)
    if issubclass(cls, BaseModel) and cls.__module__ == domain_models.__name__ and cls not in BASES
]


def test_there_are_models_to_check():
    assert len(MODELS) > 50


@pytest.mark.parametrize("model", MODELS, ids=lambda m: m.__name__)
def test_model_has_exactly_one_base_and_is_frozen(model):
    assert sum(issubclass(model, base) for base in BASES) == 1
    assert model.model_config.get("frozen") is True


@pytest.mark.parametrize("model", MODELS, ids=lambda m: m.__name__)
def test_a_tenant_id_means_business_object(model):
    """Two exceptions, neither a stored record: CallerContext is a run's scope, and CallerIdentity
    is what a sign-in token claims."""
    if "tenant_id" in model.model_fields and model not in (CallerContext, CallerIdentity):
        assert issubclass(model, BusinessObject)


@pytest.mark.parametrize("model", MODELS, ids=lambda m: m.__name__)
def test_agent_schema_never_carries_identity(model):
    if issubclass(model, AgentSchema):
        assert not {"tenant_id", "traveler_id", "user_id", "worker_id"} & set(model.model_fields)


def test_agent_schema_rejects_a_field_without_a_description():
    with pytest.raises(TypeError, match="need a description: price"):

        class Bad(AgentSchema):
            price: int


def test_a_fact_is_identified_by_its_content():
    from decimal import Decimal

    from domain_models import Money

    assert Money(amount=Decimal("253.990"), currency="USD").fingerprint == Money(amount=Decimal("253.99"), currency="USD").fingerprint
    assert Money(amount=Decimal("253.99"), currency="USD").fingerprint != Money(amount=Decimal("253.99"), currency="CAD").fingerprint
    assert "fingerprint" not in Money(amount=Decimal("1"), currency="USD").model_dump()
