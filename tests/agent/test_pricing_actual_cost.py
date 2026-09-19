"""Invariant tests: provider-reported actual cost supersedes the estimate.

OpenRouter returns the true charge inline as usage.cost, and provider_generation_api was a
declared-but-never-produced cost source, so actual_cost_usd was 0.0 on every row in state.db.
"""
from decimal import Decimal

import pytest

from agent.usage_pricing import actual_cost_from_usage


def test_actual_cost_is_read_from_provider_reported_usage():
    """Proven red on base: the function did not exist and actual_cost_usd was never set."""
    result = actual_cost_from_usage(
        {"prompt_tokens": 10, "completion_tokens": 4, "cost": 0.00014}
    )
    assert result is not None
    assert result.status == "actual"
    assert result.source == "provider_generation_api"
    assert result.amount_usd == pytest.approx(Decimal("0.00014"))


def test_absent_cost_leaves_the_estimate_in_place():
    """None means 'no reported cost', so the caller keeps its estimate rather than zeroing."""
    assert actual_cost_from_usage({"prompt_tokens": 10}) is None
    assert actual_cost_from_usage(None) is None
    assert actual_cost_from_usage({}) is None


def test_unusable_values_are_ignored_without_raising():
    """Accounting must never break a turn."""
    assert actual_cost_from_usage({"cost": "not-a-number"}) is None
    assert actual_cost_from_usage({"cost": -1}) is None
    assert actual_cost_from_usage({"cost": None}) is None


def test_attribute_usage_objects_are_supported():
    """The payload arrives as dict or object depending on the wire; both must work."""

    class Usage:
        cost = 0.5

    result = actual_cost_from_usage(Usage())
    assert result is not None and result.status == "actual"
