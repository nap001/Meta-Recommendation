"""Unit tests for OpenAI and Azure OpenAI integration in LLM Gateway (WP5)."""

from __future__ import annotations

import pytest

from llm_gateway import (
    BudgetConfigV1,
    GenerationConfigV1,
    LLMRequestV1,
    MessageV1,
    PolicyContextV1,
    PolicyLeg,
    RequestMode,
    RequestRole,
    ResponseContractV1,
    ResponseKind,
    ResultStatus,
    RouteV1,
    RoutingMode,
    RoutingPolicyV1,
    get_gateway_engine,
    get_provider_registry,
    invoke_llm,
)
from llm_gateway.adapters.fake import FakeLLMAdapter, ScriptedResponse
from llm_gateway.adapters.openai_compat import OpenAICompatibleAdapter
from llm_gateway.errors import ProviderError

pytestmark = pytest.mark.backend_unit


def test_openai_and_azure_provider_registrations():
    registry = get_provider_registry()

    openai_prov = registry.get_provider("openai")
    assert openai_prov is not None
    assert openai_prov.enabled is True
    openai_models = {m.model_id for m in openai_prov.models}
    assert {"gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna", "gpt-5.4-mini"}.issubset(openai_models)
    for deprecated in ("gpt-6", "gpt-6-mini", "gpt-4o", "gpt-4o-mini", "gpt-4.1", "gpt-4.1-mini", "gpt-5", "gpt-5-mini", "gpt-5-nano", "gpt-5.4-nano", "o3", "o3-mini"):
        assert deprecated not in openai_models

    azure_prov = registry.get_provider("azure_openai")
    assert azure_prov is not None
    assert azure_prov.enabled is True
    azure_models = {m.model_id for m in azure_prov.models}
    assert {"gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna", "gpt-5.4-mini"}.issubset(azure_models)
    for deprecated in ("gpt-6", "gpt-6-mini", "gpt-4o", "gpt-4o-mini", "gpt-4.1", "gpt-4.1-mini", "gpt-5", "gpt-5-mini", "o3", "o3-mini"):
        assert deprecated not in azure_models

    groq_prov = registry.get_provider("groq")
    assert groq_prov is not None
    groq_models = {m.model_id for m in groq_prov.models}
    assert {"openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b", "allam-2-7b"}.issubset(groq_models)
    for deprecated in ("llama-3.1-8b-instant", "llama-3.3-70b-versatile", "qwen/qwen3-32b", "qwen/qwen3.6-27b", "groq/compound", "groq/compound-mini"):
        assert deprecated not in groq_models

    pricing = registry.get_pricing_snapshot("default-pricing-v1")
    # Verify pricing calculation for OpenAI and Azure OpenAI
    cost_openai = pricing.calculate_cost_usd("openai", "gpt-6-luna", 1000, 500)
    cost_azure = pricing.calculate_cost_usd("azure_openai", "gpt-6-luna", 1000, 500)
    assert cost_openai > 0.0
    assert cost_azure > 0.0


def test_openai_to_azure_fallback_ladder():
    engine = get_gateway_engine()

    fake_openai = FakeLLMAdapter()
    fake_azure = FakeLLMAdapter()

    # Simulate OpenAI 500 failure
    fake_openai.enqueue_response(
        ScriptedResponse(error_to_raise=ProviderError("outage", "OpenAI 500 outage"))
    )
    # Simulate Azure OpenAI success
    fake_azure.enqueue_response(
        ScriptedResponse(text="Azure fallback response", prompt_tokens=25, completion_tokens=10)
    )

    engine.register_adapter("openai", fake_openai)
    engine.register_adapter("azure_openai", fake_azure)

    req = LLMRequestV1(
        request_id="req-fallback-test",
        policy_tag="conversation.summary",
        messages=[MessageV1(role=RequestRole.USER, content="Hello")],
        generation=GenerationConfigV1(temperature=0.7, max_output_tokens=50),
        response_contract=ResponseContractV1(kind=ResponseKind.TEXT),
        routing_policy=RoutingPolicyV1(
            mode=RoutingMode.BASELINE,
            baseline_route=RouteV1(provider_id="openai", model_id="gpt-6-luna", policy_leg=PolicyLeg.BASELINE),
            fallback_routes=[
                RouteV1(provider_id="azure_openai", model_id="gpt-6-luna", policy_leg=PolicyLeg.FALLBACK)
            ],
        ),
        budget=BudgetConfigV1(deadline_ms=5000, max_physical_attempts=3, max_cost_usd=0.50),
        policy_context=PolicyContextV1(contains_itinerary_state=False, request_mode=RequestMode.SINGLE_DOMAIN),
    )

    result = invoke_llm(req)

    assert result.status in (ResultStatus.SUCCEEDED, ResultStatus.DEGRADED)
    assert result.selected_route.provider_id == "azure_openai"
    assert result.selected_route.policy_leg == PolicyLeg.FALLBACK
    assert len(result.attempts) == 2
    assert result.attempts[0].provider_id == "openai"
    assert result.attempts[1].provider_id == "azure_openai"
    assert result.output.text == "Azure fallback response"


def test_gemini_provider_registration_config_scoping_and_list_error_parsing(monkeypatch):
    from llm_gateway.adapters.base import extract_provider_error_metadata
    from llm_gateway.constants import DEFAULT_GEMINI_BASE_URL, ProviderId
    from llm_gateway.engine.factories import create_engine

    registry = get_provider_registry()
    gemini_prov = registry.get_provider(ProviderId.GEMINI.value)
    assert gemini_prov is not None
    assert gemini_prov.enabled is True
    assert gemini_prov.adapter_kind == "openai_compatible"

    gemini_models = {m.model_id for m in gemini_prov.models}
    assert {
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
    }.issubset(gemini_models)
    for retired in ("gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-1.5-pro", "gemini-1.5-flash"):
        assert retired not in gemini_models

    pricing = registry.get_pricing_snapshot("default-pricing-v1")
    assert pricing.calculate_cost_usd("gemini", "gemini-3.5-flash-lite", 1000, 500) > 0.0
    assert pricing.calculate_cost_usd("gemini", "gemini-3.1-flash-lite", 1000, 500) > 0.0
    assert (
        pricing.calculate_cost_usd("gemini", "gemini-3.1-flash-lite", 1000, 500)
        < pricing.calculate_cost_usd("gemini", "gemini-3.5-flash-lite", 1000, 500)
    )

    # Strict env scoping: GEMINI_API_KEY must not leak OPENAI_API_KEY or GROQ_API_KEY
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-should-not-leak")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-groq-should-not-leak")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_BASE_URL", raising=False)

    adapter = OpenAICompatibleAdapter(provider_id=ProviderId.GEMINI.value)
    key_missing, base_url = adapter._resolve_config(is_azure=False)
    assert key_missing == ""
    assert base_url == DEFAULT_GEMINI_BASE_URL

    monkeypatch.setenv("GEMINI_API_KEY", "gem-test-key")
    key_present, base_url2 = adapter._resolve_config(is_azure=False)
    assert key_present == "gem-test-key"
    assert base_url2 == DEFAULT_GEMINI_BASE_URL

    # Gemini OpenAI-compat endpoint wraps errors in a JSON list: [{"error": {...}}]
    param, code, err_type, msg = extract_provider_error_metadata(
        error_data=[{"error": {"code": 400, "param": "response_format", "message": "Invalid response_format"}}]
    )
    assert param == "response_format"
    assert code == "400"
    assert "invalid response_format" in msg

    # Engine registers the Gemini adapter by default
    engine = create_engine()
    assert ProviderId.GEMINI.value in engine._adapters
