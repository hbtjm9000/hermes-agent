"""Invariant tests: endpoint-inferred pricing has a sanity bound.

An endpoint publishing a per-million value in the shape this module reads as per-token
produced rates inflated by exactly 1e6 (Hugging Face's router reported $74,249/M for a model
whose real rate is $0.07/M). Recording nothing is honest; recording that is not.
"""
from decimal import Decimal

import pytest

from agent.usage_pricing import _MAX_PLAUSIBLE_COST_PER_MILLION, _pricing_entry_from_metadata


def _metadata(per_token_prompt):
    return {"vendor/model-x": {"pricing": {"prompt": per_token_prompt}}}


def test_implausible_per_million_rate_is_rejected_not_recorded():
    """Proven red on base: the entry was returned carrying the inflated rate."""
    entry = _pricing_entry_from_metadata(
        _metadata(74249.0), "vendor/model-x", source_url="u", pricing_version="v"
    )
    assert entry is None, "an implausible rate must be rejected, not recorded"


def test_plausible_per_token_rate_still_resolves_correctly():
    """Pins the guard's own failure mode: over-rejection would unprice every real model."""
    entry = _pricing_entry_from_metadata(
        _metadata(0.00000014), "vendor/model-x", source_url="u", pricing_version="v"
    )
    assert entry is not None, "a legitimate per-token rate must not be rejected"
    rate = entry.input_cost_per_million
    assert rate is not None
    assert rate == pytest.approx(Decimal("0.14"), abs=Decimal("0.001"))
    assert rate < _MAX_PLAUSIBLE_COST_PER_MILLION


def test_ceiling_clears_every_real_model_rate():
    """A low ceiling would silently unprice legitimate models; keep real headroom."""
    assert _MAX_PLAUSIBLE_COST_PER_MILLION >= Decimal("1000")
