"""Offline unit tests for upgraded WP5 capability matrix probes and registry parameter rules.

Verifies without real network I/O:
1. ``normalize_request_kwargs`` enforces ``ParameterRulesV1.forbidden_parameters`` and
   ``ProviderFeaturesV1.supports_seed`` (omits ``seed`` for Gemini/Anthropic/Azure, preserves for Groq/OpenAI).
2. ``run_provider_capability_matrix`` verifies all 9 checks in dry-run mode:
   sync_text (with strict usage assertion), async_text (with strict usage assertion),
   streaming, async_streaming, json_object, confirmation_contract (Member B schema + hook),
   tools (WP7 dotted name + live excluded tool stripping), seed_parameter, and cheap_first_routing.
3. Missing provider usage fails sync_text/async_text when ``supports_provider_usage=True``.
4. Latency statistics explicitly record attempted, succeeded, failed, and error diagnostics.
5. ``run_cross_provider_failover_probe`` proves DEGRADED cross-provider failover with exact
   2-attempt / 2-ledger-event reconciliation.
6. ``run_direct_httpx_transport_probe`` and ``render_capability_matrix_markdown`` emit clean reports.
"""

from __future__ import annotations

import pytest

import scripts.probe_providers as pp
from llm_gateway.adapters.base import RawAdapterResponse
from llm_gateway.adapters.fake import FakeLLMAdapter, ScriptedResponse
from llm_gateway.constants import ProviderId
from llm_gateway.contracts import (
    GenerationConfigV1,
    LLMRequestV1,
    MessageV1,
    PolicyContextV1,
    RequestMode,
    RequestRole,
    RouteV1,
    RoutingMode,
    RoutingPolicyV1,
)
from llm_gateway.engine import create_engine
from llm_gateway.engine.projection import normalize_request_kwargs
from llm_gateway.registry import get_provider_registry

pytestmark = pytest.mark.backend_unit


def _make_seed_request(provider_id: str, model_id: str) -> LLMRequestV1:
    return LLMRequestV1(
        request_id=f"seed-test-{provider_id}",
        policy_tag="conversation.summary",
        messages=[MessageV1(role=RequestRole.USER, content="Hello")],
        generation=GenerationConfigV1(temperature=0.2, max_output_tokens=64, seed=42),
        routing_policy=RoutingPolicyV1(
            mode=RoutingMode.BASELINE,
            baseline_route=RouteV1(provider_id=provider_id, model_id=model_id),
            allowed_provider_ids=[provider_id],
        ),
        policy_context=PolicyContextV1(
            contains_itinerary_state=False,
            request_mode=RequestMode.SINGLE_DOMAIN,
        ),
    )


@pytest.mark.parametrize(
    ("provider_id", "model_id", "expect_seed"),
    [
        (ProviderId.GROQ.value, "openai/gpt-oss-120b", True),
        (ProviderId.OPENAI.value, "gpt-6.1-terra", True),
        (ProviderId.GEMINI.value, "gemini-3.5-flash-lite", False),
        (ProviderId.ANTHROPIC.value, "claude-sonnet-5-5", False),
        (ProviderId.AZURE_OPENAI.value, "gpt-6.1-terra", False),
    ],
)
def test_projection_enforces_registry_seed_and_forbidden_parameters(
    provider_id: str, model_id: str, expect_seed: bool
):
    registry = get_provider_registry()
    req = _make_seed_request(provider_id, model_id)
    route = req.routing_policy.baseline_route
    kwargs, _, _ = normalize_request_kwargs(req, route, {"removed_params": []}, registry)
    assert ("seed" in kwargs) is expect_seed
    if expect_seed:
        assert kwargs["seed"] == 42


@pytest.mark.parametrize(
    ("provider_id", "baseline_model", "cheap_model", "expect_seed"),
    [
        (ProviderId.GROQ.value, "openai/gpt-oss-120b", "openai/gpt-oss-20b", True),
        (ProviderId.GEMINI.value, "gemini-3.5-flash-lite", "gemini-3.1-flash-lite", False),
    ],
)
def test_upgraded_capability_matrix_dry_run_passes_all_12_checks(
    provider_id: str, baseline_model: str, cheap_model: str, expect_seed: bool
):
    entry = pp.run_provider_capability_matrix(
        provider_id,
        baseline_model,
        cheap_model_id=cheap_model,
        dry_run=True,
        latency_runs=3,
        per_request_budget_usd=0.01,
        remaining_budget_usd=0.05,
        max_tokens=128,
        deadline_ms=10000,
    )
    assert entry["overall_status"] == "passed"
    expected_keys = {
        "sync_text",
        "async_text",
        "streaming",
        "async_streaming",
        "json_object",
        "confirmation_contract",
        "tools",
        "tool_auto_and_outage",
        "prompt_embedded_tools",
        "seed_parameter",
        "cheap_first_routing",
        "fail_closed_routing",
    }
    assert set(entry["capabilities"].keys()) == expected_keys
    for key, val in entry["capabilities"].items():
        assert val["status"] == "passed", f"{provider_id} capability '{key}' failed: {val}"

    assert entry["capabilities"]["sync_text"]["usage_reported"] is True
    assert entry["capabilities"]["async_text"]["usage_reported"] is True
    assert entry["capabilities"]["confirmation_contract"]["validation_gates"] == {
        "json_parse": "passed",
        "json_schema": "passed",
        "semantic": "passed",
    }
    assert entry["capabilities"]["tools"]["excluded_tool_stripped"] is True
    assert "admin.delete_all" not in entry["capabilities"]["tools"]["projected_source_tools"]
    assert entry["capabilities"]["tool_auto_and_outage"]["outage_projected_count"] == 0
    assert entry["capabilities"]["prompt_embedded_tools"]["chosen_tool"] == "tmdb.movie.search"
    assert entry["capabilities"]["fail_closed_routing"]["selected_leg"] == "baseline"
    assert entry["capabilities"]["fail_closed_routing"]["selected_model"] == baseline_model
    assert entry["capabilities"]["seed_parameter"]["registry_supports_seed"] is expect_seed
    assert entry["latency_baseline"]["attempted"] == 3
    assert entry["latency_baseline"]["succeeded"] == 3
    assert entry["latency_baseline"]["failed"] == 0
    assert entry["latency_cheap"]["attempted"] == 3
    assert entry["latency_cheap"]["succeeded"] == 3
    assert entry["latency_cheap"]["failed"] == 0


def test_sync_and_async_probes_fail_when_provider_omits_reported_usage(monkeypatch):
    class _UnreportedUsageAdapter(FakeLLMAdapter):
        def execute(self, request, route, normalized_kwargs):
            return RawAdapterResponse(
                text="GATEWAY_SYNC_OK",
                prompt_tokens=None,
                completion_tokens=None,
                total_tokens=None,
                is_usage_reported=False,
                http_status=200,
                model=route.model_id,
            )

        async def execute_async(self, request, route, normalized_kwargs):
            return self.execute(request, route, normalized_kwargs)

    def _fake_engine_no_usage(provider_id: str, scripted: ScriptedResponse):
        eng = create_engine()
        eng.register_adapter(provider_id, _UnreportedUsageAdapter())
        return eng

    monkeypatch.setattr(pp, "_make_dry_run_engine", _fake_engine_no_usage)

    entry = pp.run_provider_capability_matrix(
        ProviderId.GROQ.value,
        "openai/gpt-oss-120b",
        cheap_model_id="openai/gpt-oss-20b",
        dry_run=True,
        latency_runs=1,
        per_request_budget_usd=0.01,
        remaining_budget_usd=0.05,
        max_tokens=128,
        deadline_ms=10000,
    )
    assert entry["capabilities"]["sync_text"]["status"] == "failed"
    assert entry["capabilities"]["sync_text"]["error"] == "usage_not_reported"
    assert entry["capabilities"]["async_text"]["status"] == "failed"
    assert entry["capabilities"]["async_text"]["error"] == "usage_not_reported"
    assert entry["overall_status"] == "partial_or_failed"


def test_latency_stats_surfaces_partial_failures():
    stats = pp._latency_stats([120.0, 200.0, 310.0], attempted=5, errors=["run_2:timeout", "run_5:rate_limited"])
    assert stats["attempted"] == 5
    assert stats["succeeded"] == 3
    assert stats["failed"] == 2
    assert stats["count"] == 3.0
    assert stats["errors"] == ["run_2:timeout", "run_5:rate_limited"]


def test_cross_provider_failover_and_direct_httpx_probes_dry_run_and_markdown():
    failover = pp.run_cross_provider_failover_probe(
        ProviderId.GROQ.value,
        ProviderId.GEMINI.value,
        "gemini-3.5-flash-lite",
        dry_run=True,
        budget_usd=0.01,
        max_tokens=64,
        deadline_ms=10000,
    )
    assert failover["status"] == "passed"
    assert failover["result_status"] == "degraded"
    assert failover["selected_provider"] == ProviderId.GEMINI.value
    assert failover["selected_leg"] == "fallback"
    assert failover["degradation_reason"] == "fallback_route_used"
    assert failover["attempts"] == 2
    assert failover["ledger_events"] == 2
    assert failover["exactly_once_reconciled"] is True

    httpx_res = pp.run_direct_httpx_transport_probe(
        ProviderId.GROQ.value,
        "openai/gpt-oss-120b",
        dry_run=True,
        budget_usd=0.01,
        max_tokens=64,
        deadline_ms=10000,
    )
    assert httpx_res["status"] == "passed"
    assert httpx_res["usage_reported"] is True

    groq_entry = pp.run_provider_capability_matrix(
        ProviderId.GROQ.value,
        "openai/gpt-oss-120b",
        cheap_model_id="openai/gpt-oss-20b",
        dry_run=True,
        latency_runs=2,
        per_request_budget_usd=0.01,
        remaining_budget_usd=0.05,
        max_tokens=128,
        deadline_ms=10000,
    )
    report = {
        "metadata": {
            "generated_at_utc": "2026-12-26T00:00:00Z",
            "git_commit": "0000000",
            "pricing_snapshot_id": "default-pricing-v1",
            "mode": "dry_run",
            "latency_runs": 2,
            "per_request_budget_usd": 0.01,
            "total_budget_usd": 0.05,
            "actual_total_spend_usd": 0.001,
            "budget_invariant_passed": True,
            "live_providers_passed": 0,
        },
        "providers": [groq_entry],
        "cross_provider_failover": failover,
        "direct_httpx_transport": httpx_res,
    }
    md = pp.render_capability_matrix_markdown(report)
    assert "Stream (Async)" in md
    assert "Confirmation Contract" in md
    assert "Tools (Forced)" in md
    assert "Tools (Auto + Outage)" in md
    assert "Prompt-Embedded Tools" in md
    assert "Fail-Closed" in md
    assert "Seed Rule" in md
    assert "Cross-Provider Failover & Secondary Transport Adapter Verification" in md
    assert "Direct HTTPX Adapter (No SDK)" in md
    assert "Succeeded / Attempted" in md


def test_async_adapters_rebind_clients_across_sequential_event_loops():
    """Verify async client caches reuse within a loop and never reuse a closed-loop client."""
    import asyncio
    from llm_gateway.adapters.anthropic import AnthropicAdapter
    from llm_gateway.adapters.openai_base import OpenAIBaseAdapter
    from llm_gateway.adapters.openai_compat import OpenAICompatibleAdapter

    compat = OpenAICompatibleAdapter(provider_id=ProviderId.GROQ.value, api_key="test-key")
    base = OpenAIBaseAdapter(provider_id=ProviderId.OPENAI_BASE.value, api_key="test-key")
    anth = AnthropicAdapter(provider_id=ProviderId.ANTHROPIC.value, api_key="test-key")

    async def _fetch_twice():
        c1 = compat._get_async_client(is_azure=False, timeout_seconds=10.0)
        c2 = compat._get_async_client(is_azure=False, timeout_seconds=10.0)
        b1 = base._get_async_client(10.0)
        b2 = base._get_async_client(10.0)
        a1 = anth._get_async_client(10.0)
        a2 = anth._get_async_client(10.0)
        assert c1 is c2
        assert b1 is b2
        assert a1 is a2
        return c1, b1, a1

    c_loop1, b_loop1, a_loop1 = asyncio.run(_fetch_twice())
    c_loop2, b_loop2, a_loop2 = asyncio.run(_fetch_twice())

    assert c_loop2 is not c_loop1
    assert b_loop2 is not b_loop1
    assert a_loop2 is not a_loop1

