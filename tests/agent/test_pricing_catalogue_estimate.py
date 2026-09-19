"""Invariant tests: catalogue estimate is tried before endpoint inference.

Non-OpenRouter routes had no catalogue-based estimate, so endpoint inference was the first
fallback and could reach state.db with a mispriced value. The catalogue is one consistent
per-token schema and cannot produce the units/shape error inference can.
"""
from unittest.mock import patch

from agent.usage_pricing import _openrouter_catalogue_lookup, resolve_billing_route


def _route(model, base_url="https://example.invalid/v1"):
    return resolve_billing_route(model, base_url=base_url)


def test_bare_model_name_resolves_against_a_vendor_prefixed_key():
    """A direct route resolves against the catalogue without knowing the vendor prefix."""
    catalogue = {"google/gemini-3.7-flash": {"pricing": {"prompt": 0.0000001}}}
    with patch("agent.usage_pricing.fetch_model_metadata", return_value=catalogue):
        entry = _openrouter_catalogue_lookup(_route("gemini-3.7-flash"))
    assert entry is not None, "catalogue key must match on bare model name"
    assert entry.pricing_version == "openrouter-models-api-estimate"


def test_catalogue_miss_returns_none_so_inference_still_runs():
    """A miss must not block the fallback chain — local and preview models are absent."""
    with patch("agent.usage_pricing.fetch_model_metadata", return_value={"x/y": {}}):
        assert _openrouter_catalogue_lookup(_route("no-such-model-at-all")) is None


def test_catalogue_lookup_is_scoped_to_the_requested_model():
    """Every catalogue key must not match every model — the match is model-specific."""
    catalogue = {
        "vendor/alpha": {"pricing": {"prompt": 0.000001}},
        "vendor/beta": {"pricing": {"prompt": 0.000002}},
    }
    with patch("agent.usage_pricing.fetch_model_metadata", return_value=catalogue):
        alpha = _openrouter_catalogue_lookup(_route("alpha"))
        beta = _openrouter_catalogue_lookup(_route("beta"))
    assert alpha is not None and beta is not None
    assert alpha.input_cost_per_million != beta.input_cost_per_million
