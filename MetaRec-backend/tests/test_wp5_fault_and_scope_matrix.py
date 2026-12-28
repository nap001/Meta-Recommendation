"""Consolidated WP5 S2 deterministic fault-injection, WP7 tool-scope, and safety-context matrix.

Covers all required fault classes and invariants without real network I/O or wall-clock sleeps:
  1. Adapter exception & HTTP fault classification (connection reset, 429 + Retry-After,
     5xx, 401/403, 400 mentioning "500", unsupported_tools, unsupported_response_format).
  2. Engine sync + async fault recovery and termination invariants via FakeClock + FakeLLMAdapter:
     - timeout, connection reset, 429 + Retry-After (within & exceeding deadline), 5xx fallback,
     - unsupported_parameter (temperature, max_tokens), unsupported_response_format,
     - unsupported_tools (route fallback without dropping WP7 tools),
     - auth_failed / provider_4xx taxonomy preservation,
     - missing usage (is_usage_reported=False, zero cost, exactly one ledger event),
     - malformed JSON, schema-valid but semantically invalid JSON, invalid tool calls,
     - provider outage -> circuit breaker OPEN (5 failures) -> fast-fail -> half-open recovery (>30s),
     - strict budget bounds (max_physical_attempts, max_total_tokens, max_cost_usd, deadline_ms).
  3. WP7 Tool-Scope invariant corpus across normal, stale-health, and outage fixtures
     for both native SDK tools and prompt-embedded shapes (JSON available_tools + ReAct [可用工具]).
  4. Authoritative summary_safety_context.v1 wiring across conversation_context -> service ->
     summarize_conversation (single-domain cheap route, cross-domain/itinerary fail-closed, kill switch).
"""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import httpx
import pytest
from openai import BadRequestError, RateLimitError

import business_repositories
import llm_usage
from conftest import make_service
from conversation_context import compute_summary_update
from llm_gateway import kill_switch, legacy_shim
from llm_gateway.adapters.anthropic import AnthropicAdapter
from llm_gateway.adapters.base import parse_retry_after_seconds
from llm_gateway.adapters.fake import FakeLLMAdapter, ScriptedResponse
from llm_gateway.adapters.legacy_client import LegacyClientAdapter
from llm_gateway.adapters.openai_base import OpenAIBaseAdapter
from llm_gateway.adapters.openai_compat import OpenAICompatibleAdapter
from llm_gateway.constants import (
    DegradationReason,
    GatewayErrorCode,
    ProviderId,
    SemanticValidatorId,
)
from llm_gateway.contracts import (
    AttemptKind,
    AttemptOutcome,
    BudgetConfigV1,
    GenerationConfigV1,
    LLMRequestV1,
    LLMResultV1,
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
    ScopedToolCatalogV1,
    ToolSpecV1,
    ValidationGateStatus,
)
from llm_gateway.engine import FakeClock, create_engine
from llm_gateway.engine.projection import normalize_request_kwargs
from llm_gateway.errors import CompatibilityError, ProviderError, TransportError
from llm_gateway.registry import ProviderRegistry
from llm_gateway.safety_context import SUMMARY_SAFETY_PRODUCER_ID, build_summary_safety_context
from llm_gateway.validation import (
    CONFIRMATION_PAYLOAD_SCHEMA_ID,
    ConfirmationNormalizationContext,
    create_wp5_external_validation_hook,
    register_wp5_semantic_validators,
    resolve_response_schema,
)
from llm_gateway.validators import ValidatorRegistry

pytestmark = pytest.mark.backend_unit


# ── Helpers ──────────────────────────────────────────────────────────────────


def _make_engine(
    *,
    clock: Optional[FakeClock] = None,
    jitter_sec: float = 0.05,
):
    clk = clock or FakeClock()
    engine = create_engine(clock=clk, jitter_fn=lambda _attempt: jitter_sec)
    adapter = FakeLLMAdapter()
    engine.register_adapter(ProviderId.FAKE.value, adapter)
    return engine, adapter, clk


def _make_request(
    *,
    request_id: str = "fault-req-1",
    policy_tag: str = "test.fault_matrix",
    messages: Optional[List[MessageV1]] = None,
    response_contract: Optional[ResponseContractV1] = None,
    routing_policy: Optional[RoutingPolicyV1] = None,
    budget: Optional[BudgetConfigV1] = None,
    tools: Optional[ScopedToolCatalogV1] = None,
    tool_choice: Optional[Any] = None,
    policy_context: Optional[PolicyContextV1] = None,
    temperature: Optional[float] = 0.3,
    max_output_tokens: int = 256,
) -> LLMRequestV1:
    return LLMRequestV1(
        request_id=request_id,
        policy_tag=policy_tag,
        messages=messages or [MessageV1(role=RequestRole.USER, content="Test prompt")],
        generation=GenerationConfigV1(temperature=temperature, max_output_tokens=max_output_tokens),
        response_contract=response_contract or ResponseContractV1(kind=ResponseKind.TEXT),
        routing_policy=routing_policy
        or RoutingPolicyV1(
            mode=RoutingMode.BASELINE,
            baseline_route=RouteV1(provider_id=ProviderId.FAKE.value, model_id="fake-fast"),
            fallback_routes=[RouteV1(provider_id=ProviderId.FAKE.value, model_id="fake-strong")],
        ),
        budget=budget or BudgetConfigV1(deadline_ms=10_000, max_physical_attempts=6, max_cost_usd=1.0),
        tools=tools,
        tool_choice=tool_choice,
        policy_context=policy_context
        or PolicyContextV1(
            contains_itinerary_state=False,
            request_mode=RequestMode.SINGLE_DOMAIN,
        ),
    )


def _assert_budget_invariants(request: LLMRequestV1, result: LLMResultV1) -> None:
    """Every gateway call must return a valid LLMResultV1 within its configured budgets."""
    assert isinstance(result, LLMResultV1)
    assert len(result.attempts) <= request.budget.max_physical_attempts
    # Note: cost/token budgets gate *starting* another attempt; a single attempt may report tokens
    # once it returns, so checking attempts before the last attempt respects the pre-attempt gate.
    if len(result.attempts) > 1:
        prior_cost = sum(a.cost_usd for a in result.attempts[:-1])
        assert prior_cost < request.budget.max_cost_usd
        if request.budget.max_total_tokens is not None:
            prior_tokens = sum(a.total_tokens for a in result.attempts[:-1] if a.total_tokens is not None)
            assert prior_tokens < request.budget.max_total_tokens


def _make_catalog(
    *,
    catalog_id: str,
    health_snapshot_id: str,
    tool_names: List[str],
    excluded: List[str],
) -> ScopedToolCatalogV1:
    return ScopedToolCatalogV1(
        catalog_id=catalog_id,
        health_snapshot_id=health_snapshot_id,
        tools=[
            ToolSpecV1(
                name=name,
                description=f"Tool {name}",
                parameters={"type": "object", "properties": {"query": {"type": "string"}}},
            )
            for name in tool_names
        ],
        excluded=excluded,
    )


# ── 1. Adapter Fault Classification & Retry-After Parsing ────────────────────


def test_parse_retry_after_seconds_handles_numeric_http_date_and_invalid():
    assert parse_retry_after_seconds({"Retry-After": "2.5"}) == pytest.approx(2.5)
    assert parse_retry_after_seconds(httpx.Headers({"retry-after": "0"})) == 0.0
    assert parse_retry_after_seconds({"Retry-After": "-1"}) is None
    assert parse_retry_after_seconds({"Retry-After": "not-a-date"}) is None
    assert parse_retry_after_seconds(None) is None

    future_dt = datetime.now(timezone.utc) + timedelta(seconds=12)
    parsed = parse_retry_after_seconds({"Retry-After": format_datetime(future_dt)})
    assert parsed is not None and 8.0 <= parsed <= 15.0


@pytest.mark.parametrize(
    "exc",
    [
        httpx.ReadError("Connection reset by peer"),
        httpx.RemoteProtocolError("Server disconnected without sending a response"),
        ConnectionResetError("WinError 10054"),
    ],
    ids=["httpx-read-error", "remote-protocol-error", "os-connection-reset"],
)
def test_all_adapters_classify_connection_reset_as_retryable_connect_error(exc):
    for adapter in (
        OpenAICompatibleAdapter(provider_id=ProviderId.GROQ.value),
        OpenAIBaseAdapter(provider_id=ProviderId.OPENAI.value),
        AnthropicAdapter(),
    ):
        mapped = adapter._handle_exception(exc)
        assert isinstance(mapped, TransportError)
        assert mapped.code == GatewayErrorCode.CONNECT_ERROR.value
        assert mapped.retryable is True


def test_adapters_extract_retry_after_on_429():
    headers = httpx.Headers({"Retry-After": "3.5"})
    req = httpx.Request("POST", "https://api.example.invalid/v1/chat/completions")
    resp_429 = httpx.Response(429, request=req, headers=headers, json={"error": {"message": "slow down"}})

    # OpenAIBaseAdapter
    base_err = OpenAIBaseAdapter()._handle_exception(
        httpx.HTTPStatusError("429", request=req, response=resp_429)
    )
    assert isinstance(base_err, TransportError)
    assert base_err.code == GatewayErrorCode.RATE_LIMITED.value
    assert base_err.retry_after_seconds == pytest.approx(3.5)

    # AnthropicAdapter
    anth_err = AnthropicAdapter()._handle_exception(
        httpx.HTTPStatusError("429", request=req, response=resp_429)
    )
    assert isinstance(anth_err, TransportError)
    assert anth_err.code == GatewayErrorCode.RATE_LIMITED.value
    assert anth_err.retry_after_seconds == pytest.approx(3.5)

    # OpenAICompatibleAdapter (OpenAI SDK RateLimitError)
    sdk_429 = RateLimitError("rate limited", response=resp_429, body={"error": {"message": "slow down"}})
    compat_err = OpenAICompatibleAdapter(provider_id=ProviderId.GROQ.value)._handle_exception(sdk_429)
    assert isinstance(compat_err, TransportError)
    assert compat_err.code == GatewayErrorCode.RATE_LIMITED.value
    assert compat_err.retry_after_seconds == pytest.approx(3.5)

    # LegacyClientAdapter
    legacy_err = LegacyClientAdapter(client=None, wire_request={})._translate(sdk_429)
    assert isinstance(legacy_err, TransportError)
    assert legacy_err.code == GatewayErrorCode.RATE_LIMITED.value
    assert legacy_err.retry_after_seconds == pytest.approx(3.5)


def test_openai_compat_status_400_mentioning_500_is_not_misclassified_as_5xx():
    req = httpx.Request("POST", "https://api.example.invalid/v1/chat/completions")
    body = {"error": {"message": "Prompt exceeds 500 token hard limit for model gpt-5000"}}
    resp_400 = httpx.Response(400, request=req, json=body)
    exc = BadRequestError(body["error"]["message"], response=resp_400, body=body)

    mapped = OpenAICompatibleAdapter(provider_id=ProviderId.GROQ.value)._handle_exception(exc)
    assert isinstance(mapped, ProviderError)
    assert mapped.code == GatewayErrorCode.PROVIDER_4XX.value
    assert mapped.retryable is False


def test_all_adapters_classify_unsupported_tools_error():
    req = httpx.Request("POST", "https://api.example.invalid/v1/chat/completions")
    body = {"error": {"message": "This model does not support tool calling."}}
    resp_400 = httpx.Response(400, request=req, json=body)
    sdk_exc = BadRequestError(body["error"]["message"], response=resp_400, body=body)

    compat_err = OpenAICompatibleAdapter(provider_id=ProviderId.GROQ.value)._handle_exception(sdk_exc)
    assert isinstance(compat_err, CompatibilityError)
    assert compat_err.code == GatewayErrorCode.UNSUPPORTED_TOOLS.value

    base_err = OpenAIBaseAdapter()._handle_http_error(400, body)
    assert isinstance(base_err, CompatibilityError)
    assert base_err.code == GatewayErrorCode.UNSUPPORTED_TOOLS.value

    anth_err = AnthropicAdapter()._handle_http_error(400, body)
    assert isinstance(anth_err, CompatibilityError)
    assert anth_err.code == GatewayErrorCode.UNSUPPORTED_TOOLS.value


# ── 2. Gateway Engine Fault-Injection Matrix (Sync & Async, 0ms via FakeClock) ─


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize(
    ("injected_error", "expected_code"),
    [
        (TransportError(GatewayErrorCode.TIMEOUT.value, "request timed out"), GatewayErrorCode.TIMEOUT.value),
        (TransportError(GatewayErrorCode.CONNECT_ERROR.value, "connection reset by peer"), GatewayErrorCode.CONNECT_ERROR.value),
        (TransportError(GatewayErrorCode.PROVIDER_5XX.value, "503 unavailable"), GatewayErrorCode.PROVIDER_5XX.value),
    ],
    ids=["timeout", "connection-reset", "provider-5xx"],
)
async def test_transient_transport_fault_recovers_on_retry(mode, injected_error, expected_code):
    engine, adapter, clock = _make_engine(jitter_sec=0.1)
    adapter.enqueue_response(ScriptedResponse(error_to_raise=injected_error, prompt_tokens=None, completion_tokens=None))
    adapter.enqueue_response(ScriptedResponse(text="recovered ok", prompt_tokens=10, completion_tokens=5))
    req = _make_request()

    res = engine.invoke_llm(req) if mode == "sync" else await engine.invoke_llm_async(req)

    _assert_budget_invariants(req, res)
    assert res.status == ResultStatus.SUCCEEDED
    assert res.output is not None and res.output.text == "recovered ok"
    assert [a.attempt_kind for a in res.attempts] == [AttemptKind.INITIAL, AttemptKind.TRANSPORT_RETRY]
    assert res.attempts[0].outcome == AttemptOutcome.TRANSPORT_ERROR
    assert res.attempts[0].error_code == expected_code
    assert clock.sleep_history == [pytest.approx(0.1)]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_429_retry_after_honored_and_deadline_enforced(mode):
    # Case A: Retry-After (2.0s) fits inside deadline (10.0s) -> sleeps 2.0s on FakeClock and succeeds
    engine, adapter, clock = _make_engine(jitter_sec=0.05)
    adapter.enqueue_response(
        ScriptedResponse(
            error_to_raise=TransportError(
                GatewayErrorCode.RATE_LIMITED.value,
                "429 rate limited",
                retry_after_seconds=2.0,
                http_status=429,
            ),
            prompt_tokens=None,
            completion_tokens=None,
        )
    )
    adapter.enqueue_response(ScriptedResponse(text="after backoff", prompt_tokens=8, completion_tokens=4))
    req = _make_request(budget=BudgetConfigV1(deadline_ms=10_000, max_physical_attempts=4, max_cost_usd=1.0))

    res = engine.invoke_llm(req) if mode == "sync" else await engine.invoke_llm_async(req)
    _assert_budget_invariants(req, res)
    assert res.status == ResultStatus.SUCCEEDED
    assert clock.sleep_history == [pytest.approx(2.0)]

    # Case B: Retry-After (15.0s) exceeds deadline (5.0s) -> terminates cleanly with DEADLINE_EXHAUSTED
    engine2, adapter2, _ = _make_engine(jitter_sec=0.05)
    adapter2.enqueue_response(
        ScriptedResponse(
            error_to_raise=TransportError(
                GatewayErrorCode.RATE_LIMITED.value,
                "429 long retry-after",
                retry_after_seconds=15.0,
                http_status=429,
            ),
            prompt_tokens=None,
            completion_tokens=None,
        )
    )
    req2 = _make_request(budget=BudgetConfigV1(deadline_ms=5_000, max_physical_attempts=4, max_cost_usd=1.0))
    res2 = engine2.invoke_llm(req2) if mode == "sync" else await engine2.invoke_llm_async(req2)
    _assert_budget_invariants(req2, res2)
    assert res2.status == ResultStatus.FAILED
    assert res2.error is not None and res2.error.code == GatewayErrorCode.DEADLINE_EXHAUSTED.value
    assert len(res2.attempts) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_5xx_exhausting_primary_route_falls_back_to_secondary(mode):
    engine, adapter, _ = _make_engine(jitter_sec=0.02)
    err_503 = TransportError(GatewayErrorCode.PROVIDER_5XX.value, "503 upstream down")
    # Default max_attempts_per_route == 2 -> 2 failures on fake-fast, then 1 success on fake-strong
    adapter.enqueue_response(ScriptedResponse(error_to_raise=err_503, prompt_tokens=None, completion_tokens=None))
    adapter.enqueue_response(ScriptedResponse(error_to_raise=err_503, prompt_tokens=None, completion_tokens=None))
    adapter.enqueue_response(ScriptedResponse(text="served by fallback", prompt_tokens=12, completion_tokens=6))
    req = _make_request()

    res = engine.invoke_llm(req) if mode == "sync" else await engine.invoke_llm_async(req)

    _assert_budget_invariants(req, res)
    assert res.status == ResultStatus.DEGRADED
    assert res.selected_route is not None and res.selected_route.model_id == "fake-strong"
    assert res.degradation is not None and res.degradation.reason_code == DegradationReason.FALLBACK_ROUTE_USED.value
    assert [a.attempt_kind for a in res.attempts] == [
        AttemptKind.INITIAL,
        AttemptKind.TRANSPORT_RETRY,
        AttemptKind.ROUTE_FALLBACK,
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_compatibility_adaptations_temperature_max_tokens_and_response_format(mode):
    engine, adapter, _ = _make_engine()
    adapter.enqueue_response(
        ScriptedResponse(
            error_to_raise=CompatibilityError(
                GatewayErrorCode.UNSUPPORTED_PARAMETER.value, "Unsupported parameter: 'temperature'"
            ),
            prompt_tokens=None,
            completion_tokens=None,
        )
    )
    adapter.enqueue_response(
        ScriptedResponse(
            error_to_raise=CompatibilityError(
                GatewayErrorCode.UNSUPPORTED_PARAMETER.value, "Unsupported parameter: 'max_tokens'"
            ),
            prompt_tokens=None,
            completion_tokens=None,
        )
    )
    adapter.enqueue_response(
        ScriptedResponse(
            error_to_raise=CompatibilityError(
                GatewayErrorCode.UNSUPPORTED_RESPONSE_FORMAT.value, "Unsupported response_format"
            ),
            prompt_tokens=None,
            completion_tokens=None,
        )
    )
    adapter.enqueue_response(ScriptedResponse(text='{"ok": true}', prompt_tokens=15, completion_tokens=5))
    req = _make_request(
        response_contract=ResponseContractV1(
            kind=ResponseKind.JSON,
            json_schema={"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]},
        ),
        budget=BudgetConfigV1(deadline_ms=10_000, max_physical_attempts=5, max_cost_usd=1.0),
    )

    res = engine.invoke_llm(req) if mode == "sync" else await engine.invoke_llm_async(req)

    _assert_budget_invariants(req, res)
    assert res.status == ResultStatus.SUCCEEDED
    assert res.output is not None and res.output.json_payload == {"ok": True}
    assert len(adapter.call_history) == 4
    first_kwargs = adapter.call_history[0]["kwargs"]
    final_kwargs = adapter.call_history[-1]["kwargs"]
    assert "temperature" in first_kwargs and "max_tokens" in first_kwargs and "response_format" in first_kwargs
    assert "temperature" not in final_kwargs
    assert "max_tokens" not in final_kwargs
    assert final_kwargs.get("extra_body", {}).get("max_completion_tokens") == 256
    assert "response_format" not in final_kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_unsupported_tools_falls_back_to_next_route_without_stripping_tools(mode):
    engine, adapter, _ = _make_engine()
    catalog = _make_catalog(
        catalog_id="cat-normal",
        health_snapshot_id="snap-1",
        tool_names=["tmdb.movie.search"],
        excluded=[],
    )
    adapter.enqueue_response(
        ScriptedResponse(
            error_to_raise=CompatibilityError(
                GatewayErrorCode.UNSUPPORTED_TOOLS.value, "Model does not support tool calling"
            ),
            prompt_tokens=None,
            completion_tokens=None,
        )
    )
    adapter.enqueue_response(
        ScriptedResponse(
            text="calling tool",
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "tmdb_movie_search", "arguments": '{"query": "Dune"}'},
                }
            ],
            prompt_tokens=20,
            completion_tokens=10,
        )
    )
    req = _make_request(
        response_contract=ResponseContractV1(kind=ResponseKind.TOOL_CALLS),
        tools=catalog,
        tool_choice="auto",
    )

    res = engine.invoke_llm(req) if mode == "sync" else await engine.invoke_llm_async(req)

    _assert_budget_invariants(req, res)
    assert res.status == ResultStatus.DEGRADED
    assert res.selected_route is not None and res.selected_route.model_id == "fake-strong"
    assert len(adapter.call_history) == 2
    # Primary failed on attempt 1 -> immediately jumped to fallback route with tools intact
    assert adapter.call_history[0]["route"].model_id == "fake-fast"
    assert adapter.call_history[1]["route"].model_id == "fake-strong"
    assert len(adapter.call_history[1]["kwargs"]["tools"]) == 1
    assert res.output is not None and res.output.tool_calls[0].name == "tmdb.movie.search"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize(
    "code",
    [GatewayErrorCode.AUTH_FAILED.value, GatewayErrorCode.PROVIDER_4XX.value],
)
async def test_provider_error_taxonomy_code_is_preserved(mode, code):
    engine, adapter, _ = _make_engine()
    adapter.enqueue_response(
        ScriptedResponse(
            error_to_raise=ProviderError(code, f"fatal {code}"),
            prompt_tokens=None,
            completion_tokens=None,
        )
    )
    req = _make_request(
        routing_policy=RoutingPolicyV1(
            mode=RoutingMode.BASELINE,
            baseline_route=RouteV1(provider_id=ProviderId.FAKE.value, model_id="fake-fast"),
            fallback_routes=[],
        )
    )

    res = engine.invoke_llm(req) if mode == "sync" else await engine.invoke_llm_async(req)

    _assert_budget_invariants(req, res)
    assert res.status == ResultStatus.FAILED
    assert res.error is not None and res.error.code == code
    assert res.attempts[0].error_code == code


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_missing_usage_records_zero_cost_and_single_unreported_ledger_event(mode):
    engine, adapter, _ = _make_engine()
    adapter.enqueue_response(
        ScriptedResponse(text="answer without usage", prompt_tokens=None, completion_tokens=None)
    )
    req = _make_request()

    ledger = llm_usage.UsageLedger()
    token = llm_usage.push_ledger(ledger)
    try:
        res = engine.invoke_llm(req) if mode == "sync" else await engine.invoke_llm_async(req)
    finally:
        llm_usage.reset_ledger(token)

    _assert_budget_invariants(req, res)
    assert res.status == ResultStatus.SUCCEEDED
    assert len(res.attempts) == 1
    assert res.attempts[0].is_usage_reported is False
    assert res.attempts[0].cost_usd == 0.0
    assert res.usage.total_tokens == 0
    assert res.usage.cost_usd == 0.0
    assert len(ledger.events) == 1
    assert ledger.events[0].attempt_id == res.attempts[0].attempt_id
    assert ledger.events[0].is_usage_reported is False
    assert ledger.events[0].total_tokens == 0
    assert ledger.events[0].cost_usd == 0.0


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_malformed_json_triggers_bounded_validation_repair_and_recovers(mode):
    engine, adapter, _ = _make_engine()
    entry = resolve_response_schema(CONFIRMATION_PAYLOAD_SCHEMA_ID)
    assert entry is not None
    reg = ValidatorRegistry()
    register_wp5_semantic_validators(reg)
    hook = create_wp5_external_validation_hook(
        registry=reg,
        confirmation_context=ConfirmationNormalizationContext(
            language="en",
            fallback_message="Please confirm.",
        ),
    )

    adapter.enqueue_response(ScriptedResponse(text="{not valid json", prompt_tokens=10, completion_tokens=5))
    adapter.enqueue_response(
        ScriptedResponse(text='{"message": "Confirmed your movie search!"}', prompt_tokens=12, completion_tokens=6)
    )
    req = _make_request(
        policy_tag="confirmation.payload",
        response_contract=ResponseContractV1(
            kind=ResponseKind.JSON,
            schema_id=CONFIRMATION_PAYLOAD_SCHEMA_ID,
            json_schema=entry.schema(),
            semantic_validator_id=entry.semantic_validator_id,
            validator_inputs={"allowed_preference_patch_keys": ["genres"]},
            allow_empty=False,
        ),
        budget=BudgetConfigV1(deadline_ms=10_000, max_physical_attempts=4, max_cost_usd=1.0, max_validation_retries=1),
    )

    res = (
        engine.invoke_llm(req, validator_hook=hook)
        if mode == "sync"
        else await engine.invoke_llm_async(req, validator_hook=hook)
    )

    _assert_budget_invariants(req, res)
    assert res.status == ResultStatus.SUCCEEDED
    assert res.output is not None and res.output.json_payload == {"message": "Confirmed your movie search!"}
    assert [a.attempt_kind for a in res.attempts] == [AttemptKind.INITIAL, AttemptKind.VALIDATION_RETRY]
    assert res.attempts[0].outcome == AttemptOutcome.VALIDATION_ERROR


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_schema_valid_but_semantically_wrong_json_escalates_from_cheap_to_baseline(mode, monkeypatch):
    monkeypatch.setenv("LLM_GATEWAY_ENROLLED_TAGS", "conversation.summary")
    controls = kill_switch.KillSwitchManager()
    monkeypatch.setattr(kill_switch, "_GLOBAL_KILL_SWITCH", controls)

    engine, adapter, clock = _make_engine()

    # Cheap route returns schema-valid JSON whose tool is NOT in allowed_tools (semantic violation);
    # engine must immediately escalate from cheap -> baseline without retrying on cheap.
    adapter.enqueue_response(
        ScriptedResponse(
            text='{"thought": "search", "tool": "forbidden.tool"}',
            prompt_tokens=10,
            completion_tokens=12,
        )
    )
    adapter.enqueue_response(
        ScriptedResponse(
            text='{"thought": "search", "tool": "tmdb.movie.search"}',
            prompt_tokens=15,
            completion_tokens=10,
        )
    )

    gather_schema = {
        "type": "object",
        "required": ["thought", "tool"],
        "properties": {
            "thought": {"type": "string"},
            "tool": {"type": "string"},
        },
        "additionalProperties": False,
    }
    req = _make_request(
        policy_tag="conversation.summary",
        response_contract=ResponseContractV1(
            kind=ResponseKind.JSON,
            schema_id="test.gather_semantic.v1",
            json_schema=gather_schema,
            semantic_validator_id=SemanticValidatorId.GATHER_ACTION.value,
            validator_inputs={"allowed_tools": ["tmdb.movie.search"]},
            allow_empty=False,
        ),
        routing_policy=RoutingPolicyV1(
            mode=RoutingMode.CHEAP_FIRST,
            cheap_route=RouteV1(provider_id=ProviderId.FAKE.value, model_id="fake-fast", policy_leg=PolicyLeg.CHEAP),
            baseline_route=RouteV1(provider_id=ProviderId.FAKE.value, model_id="fake-strong", policy_leg=PolicyLeg.BASELINE),
        ),
        policy_context=PolicyContextV1(
            **build_summary_safety_context(
                [{"role": "user", "metadata": {"domain": "movie"}}],
                now_utc=clock.time(),
            )
        ),
    )

    res = engine.invoke_llm(req) if mode == "sync" else await engine.invoke_llm_async(req)

    _assert_budget_invariants(req, res)
    assert res.status == ResultStatus.DEGRADED
    assert res.selected_route is not None and res.selected_route.model_id == "fake-strong"
    assert len(res.attempts) == 2
    assert res.attempts[0].policy_leg == PolicyLeg.CHEAP
    assert res.attempts[0].validation_summary is not None
    assert res.attempts[0].validation_summary.json_schema == ValidationGateStatus.PASSED
    assert res.attempts[0].validation_summary.semantic == ValidationGateStatus.FAILED
    assert res.attempts[1].policy_leg == PolicyLeg.BASELINE
    assert res.output is not None and res.output.json_payload["tool"] == "tmdb.movie.search"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_invalid_tool_call_outside_wp7_scope_is_rejected(mode):
    engine, adapter, _ = _make_engine()
    catalog = _make_catalog(
        catalog_id="cat-scoped",
        health_snapshot_id="snap-2",
        tool_names=["tmdb.movie.search", "google_places.nearby"],
        excluded=["google_places.nearby"],
    )
    # Provider hallucinates an excluded tool call (and second route also hallucinates)
    bad_call = [
        {
            "id": "call_bad",
            "type": "function",
            "function": {"name": "google_places.nearby", "arguments": '{"query": "ramen"}'},
        }
    ]
    adapter.enqueue_response(ScriptedResponse(text="", tool_calls=bad_call, prompt_tokens=10, completion_tokens=5))
    adapter.enqueue_response(ScriptedResponse(text="", tool_calls=bad_call, prompt_tokens=10, completion_tokens=5))

    req = _make_request(
        response_contract=ResponseContractV1(kind=ResponseKind.TOOL_CALLS),
        tools=catalog,
        budget=BudgetConfigV1(deadline_ms=10_000, max_physical_attempts=4, max_cost_usd=1.0, max_validation_retries=0),
    )

    res = engine.invoke_llm(req) if mode == "sync" else await engine.invoke_llm_async(req)

    _assert_budget_invariants(req, res)
    assert res.status == ResultStatus.FAILED
    assert res.output is None
    assert res.error is not None and res.error.code == GatewayErrorCode.VALIDATION_FAILED.value


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_provider_outage_trips_circuit_breaker_fast_fails_and_recovers_after_cooldown(mode):
    engine, adapter, clock = _make_engine(jitter_sec=0.01)
    engine.max_attempts_per_route = 1  # 1 failure per request on primary for crisp counting
    outage_err = TransportError(GatewayErrorCode.PROVIDER_5XX.value, "primary outage 503")

    # 5 consecutive failures on fake-fast trip the breaker OPEN (threshold=5); each falls back to fake-strong
    for idx in range(5):
        adapter.enqueue_response(ScriptedResponse(error_to_raise=outage_err, prompt_tokens=None, completion_tokens=None))
        adapter.enqueue_response(ScriptedResponse(text=f"fallback-{idx}", prompt_tokens=5, completion_tokens=3))
        req = _make_request(request_id=f"outage-{idx}")
        res = engine.invoke_llm(req) if mode == "sync" else await engine.invoke_llm_async(req)
        assert res.status == ResultStatus.DEGRADED
        assert [a.model_id for a in res.attempts] == ["fake-fast", "fake-strong"]

    assert engine.circuit_breaker.is_available(ProviderId.FAKE.value, "fake-fast") is False

    # 6th request while breaker is OPEN: primary is skipped completely (0 attempts on fake-fast)
    adapter.enqueue_response(ScriptedResponse(text="fast-failed-to-fallback", prompt_tokens=5, completion_tokens=3))
    req_open = _make_request(request_id="outage-open")
    res_open = engine.invoke_llm(req_open) if mode == "sync" else await engine.invoke_llm_async(req_open)
    assert res_open.status == ResultStatus.DEGRADED
    assert [a.model_id for a in res_open.attempts] == ["fake-strong"]

    # Advance virtual clock past 30s recovery window -> half-open probe on fake-fast succeeds and closes breaker
    clock.advance(31.0)
    assert engine.circuit_breaker.is_available(ProviderId.FAKE.value, "fake-fast") is True
    adapter.enqueue_response(ScriptedResponse(text="primary-recovered", prompt_tokens=5, completion_tokens=3))
    req_rec = _make_request(request_id="outage-recovered")
    res_rec = engine.invoke_llm(req_rec) if mode == "sync" else await engine.invoke_llm_async(req_rec)
    assert res_rec.status == ResultStatus.SUCCEEDED
    assert res_rec.selected_route is not None and res_rec.selected_route.model_id == "fake-fast"
    assert [a.model_id for a in res_rec.attempts] == ["fake-fast"]


def test_budget_limits_halt_execution_without_exceeding_caps():
    # 1. max_total_tokens exhausted after attempt 1 -> stops before attempt 2
    engine, adapter, _ = _make_engine(jitter_sec=0.01)
    adapter.enqueue_response(
        ScriptedResponse(text="{bad json", prompt_tokens=60, completion_tokens=50)
    )
    adapter.enqueue_response(
        ScriptedResponse(text='{"ok": true}', prompt_tokens=10, completion_tokens=10)
    )
    req_tok = _make_request(
        response_contract=ResponseContractV1(
            kind=ResponseKind.JSON,
            schema_id="test.budget.v1",
            json_schema={"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]},
        ),
        budget=BudgetConfigV1(
            deadline_ms=10_000,
            max_physical_attempts=4,
            max_total_tokens=100,
            max_cost_usd=1.0,
            max_validation_retries=2,
        ),
    )
    res_tok = engine.invoke_llm(req_tok)
    _assert_budget_invariants(req_tok, res_tok)
    assert res_tok.status == ResultStatus.FAILED
    assert res_tok.error is not None and res_tok.error.code == GatewayErrorCode.TOKEN_BUDGET_EXHAUSTED.value
    assert len(res_tok.attempts) == 1

    # 2. max_physical_attempts=1 halts immediately without retrying
    engine2, adapter2, _ = _make_engine(jitter_sec=0.01)
    adapter2.enqueue_response(
        ScriptedResponse(
            error_to_raise=TransportError(GatewayErrorCode.TIMEOUT.value, "timed out"),
            prompt_tokens=None,
            completion_tokens=None,
        )
    )
    req_att = _make_request(
        budget=BudgetConfigV1(deadline_ms=10_000, max_physical_attempts=1, max_cost_usd=1.0)
    )
    res_att = engine2.invoke_llm(req_att)
    _assert_budget_invariants(req_att, res_att)
    assert res_att.status == ResultStatus.FAILED
    assert len(res_att.attempts) == 1


# ── 3. WP7 Tool-Scope Invariant Corpus (Normal, Stale-Health, Outage) ────────


@pytest.mark.parametrize(
    ("fixture_name", "tool_names", "excluded", "expected_allowed"),
    [
        (
            "normal",
            ["tmdb.movie.search", "google_places.nearby", "book.search"],
            [],
            {"tmdb.movie.search", "google_places.nearby", "book.search"},
        ),
        (
            "stale_health_partial_exclusion",
            ["tmdb.movie.search", "google_places.nearby", "book.search"],
            ["google_places.nearby"],
            {"tmdb.movie.search", "book.search"},
        ),
        (
            "outage_all_tools_excluded",
            ["tmdb.movie.search", "google_places.nearby"],
            ["tmdb.movie.search", "google_places.nearby"],
            set(),
        ),
        (
            "outage_empty_catalog",
            [],
            ["tmdb.movie.search"],
            set(),
        ),
    ],
    ids=["normal", "stale-health", "outage-all-excluded", "outage-empty-catalog"],
)
def test_wp7_tool_scope_corpus_monotonic_and_zero_reintroduced_tools(
    fixture_name, tool_names, excluded, expected_allowed
):
    registry = ProviderRegistry()
    route = RouteV1(provider_id=ProviderId.FAKE.value, model_id="fake-fast")
    catalog = _make_catalog(
        catalog_id=f"cat-{fixture_name}",
        health_snapshot_id=f"snap-{fixture_name}",
        tool_names=tool_names,
        excluded=excluded,
    )

    json_prompt = json.dumps(
        {
            "task": "choose gather action",
            "available_tools": {
                "tmdb.movie.search": {"desc": "search movies"},
                "google_places.nearby": {"desc": "search places"},
                "book.search": {"desc": "search books"},
                "rogue.unlisted.tool": {"desc": "must never survive projection"},
            },
        }
    )
    react_prompt = "\n".join(
        [
            "System instruction",
            "[可用工具]",
            "1) tmdb.movie.search: Search movies",
            "2) google_places.nearby: Search places",
            "3) book.search: Search books",
            "4) rogue.unlisted.tool: Must be stripped even during total outage",
            "[约束]",
            "Only pick from allowed tools.",
        ]
    )

    req = _make_request(
        messages=[
            MessageV1(role=RequestRole.SYSTEM, content=react_prompt),
            MessageV1(role=RequestRole.USER, content=json_prompt),
        ],
        tools=catalog,
        tool_choice="auto",
    )

    kwargs, san_map, projection = normalize_request_kwargs(req, route, {"removed_params": []}, registry)

    assert projection is not None
    assert projection.catalog_id == catalog.catalog_id
    assert projection.health_snapshot_id == catalog.health_snapshot_id

    projected_source_names = {d.source_tool_name for d in projection.definitions}
    # Invariant: projection <= (catalog.tools - catalog.excluded), zero excluded or unlisted tools
    assert projected_source_names == expected_allowed
    assert projected_source_names.isdisjoint(set(excluded))
    assert "rogue.unlisted.tool" not in projected_source_names

    # Native SDK wire projection
    if expected_allowed:
        assert "tools" in kwargs and "tool_choice" in kwargs
        wire_names = {t["function"]["name"] for t in kwargs["tools"]}
        restored_names = {san_map.get(n, n) for n in wire_names}
        assert restored_names == expected_allowed
    else:
        # Total outage: providers reject `tools: []` and `tool_choice` without tools
        assert "tools" not in kwargs
        assert "tool_choice" not in kwargs

    # Prompt-embedded Shape 1: JSON "available_tools"
    projected_json = json.loads(kwargs["messages"][1]["content"])
    assert set(projected_json["available_tools"].keys()) == expected_allowed
    assert "rogue.unlisted.tool" not in projected_json["available_tools"]

    # Prompt-embedded Shape 2: ReAct [可用工具]
    projected_react = kwargs["messages"][0]["content"]
    assert "rogue.unlisted.tool" not in projected_react
    for ex_name in excluded:
        assert ex_name not in projected_react
    for allowed_name in expected_allowed:
        assert allowed_name in projected_react
    if not expected_allowed:
        for t in ("tmdb.movie.search", "google_places.nearby", "book.search", "rogue.unlisted.tool"):
            assert t not in projected_react


# ── 4. End-to-End Authoritative summary_safety_context.v1 Wiring ─────────────


def _fake_summary_sdk(reply_text: str):
    calls: List[Dict[str, Any]] = []

    async def create(**kwargs):
        calls.append(deepcopy(kwargs))
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=reply_text))],
            usage=SimpleNamespace(prompt_tokens=14, completion_tokens=6, total_tokens=20),
        )

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), calls


def _make_conversation_turns(domains: List[Optional[str]], *, itinerary_at: Optional[int] = None) -> Dict[str, Any]:
    messages = []
    for idx, dom in enumerate(domains):
        meta: Dict[str, Any] = {"message_id": f"m-{idx}", "branch_id": "main"}
        if dom is not None:
            meta["domain"] = dom
        if itinerary_at == idx:
            meta["graph"] = "itinerary_graph"
        messages.append(
            {
                "role": "user" if idx % 2 == 0 else "assistant",
                "content": f"turn {idx}",
                "metadata": meta,
            }
        )
    return {"active_branch_id": "main", "messages": messages, "metadata": {}}


@pytest.mark.asyncio
async def test_summary_safety_context_enables_cheap_route_for_single_domain_and_fails_closed_otherwise(
    monkeypatch,
):
    monkeypatch.setattr(legacy_shim, "_ENGINE", None)
    monkeypatch.setenv("LLM_SDK_MAX_RETRIES", "0")
    monkeypatch.setenv("LLM_CHEAP_MODEL", "fake-cheap-summary")
    monkeypatch.setenv("LLM_GATEWAY_ENROLLED_TAGS", "conversation.summary")
    controls = kill_switch.KillSwitchManager()
    monkeypatch.setattr(kill_switch, "_GLOBAL_KILL_SWITCH", controls)

    # 1. Eligible single-domain conversation -> cheap model selected
    conv_single = _make_conversation_turns(["movie", "movie", "movie", "movie", "movie", "movie"])
    upd_single = compute_summary_update(conv_single, active_branch_id="main", window_turns=2, trigger_min=2)
    assert upd_single is not None and upd_single.safety_context is not None
    assert upd_single.safety_context["producer_id"] == SUMMARY_SAFETY_PRODUCER_ID
    assert upd_single.safety_context["contains_itinerary_state"] is False
    assert upd_single.safety_context["request_mode"] == "single_domain"

    service, _ = make_service([])
    service.llm_model = "baseline-summary"
    service.async_client, calls_single = _fake_summary_sdk("Concise movie summary.")

    persisted: List[Any] = []

    async def fake_persist(*args, **kwargs):
        persisted.append((args, kwargs))
        return True

    async def fake_flush(*_args, **_kwargs):
        return None

    monkeypatch.setattr(
        business_repositories.conversation_repository,
        "update_conversation_context_summary",
        fake_persist,
    )
    monkeypatch.setattr(service, "_flush_usage_ledger", fake_flush)

    await service._apply_conversation_summary("u-1", "c-1", upd_single)
    assert len(calls_single) == 1
    assert calls_single[0]["model"] == "fake-cheap-summary"
    assert persisted[-1][0][2] == "Concise movie summary."
    assert persisted[-1][1]["contains_itinerary_state"] is False
    assert persisted[-1][1]["expected_branch_id"] == "main"
    assert persisted[-1][1]["expected_watermark_id"] is None

    # 2. Cross-domain rolled-out turns (movie + restaurant) -> request_mode="multi_domain" -> baseline model
    conv_multi = _make_conversation_turns(["movie", "movie", "restaurant", "restaurant", "movie", "movie"])
    upd_multi = compute_summary_update(conv_multi, active_branch_id="main", window_turns=2, trigger_min=2)
    assert upd_multi is not None and upd_multi.safety_context is not None
    assert upd_multi.safety_context["request_mode"] == "multi_domain"

    service.async_client, calls_multi = _fake_summary_sdk("Multi-domain summary.")
    await service._apply_conversation_summary("u-1", "c-2", upd_multi)
    assert calls_multi[0]["model"] == "baseline-summary"
    assert persisted[-1][1]["contains_itinerary_state"] is False

    # 3. Itinerary-tainted earlier turn BEFORE watermark -> fails closed to baseline
    conv_itin = _make_conversation_turns(["movie", "movie", "movie", "movie", "movie", "movie", "movie", "movie"], itinerary_at=0)
    conv_itin["metadata"] = {"context_summary": {"summary": "prior", "summarized_through_message_id": "m-1"}}
    upd_itin = compute_summary_update(conv_itin, active_branch_id="main", window_turns=2, trigger_min=2)
    assert upd_itin is not None and upd_itin.safety_context is not None
    assert upd_itin.safety_context["contains_itinerary_state"] is True
    assert upd_itin.safety_context["safety_class"] == "itinerary"

    service.async_client, calls_itin = _fake_summary_sdk("Itinerary-safe summary.")
    await service._apply_conversation_summary("u-1", "c-3", upd_itin)
    assert calls_itin[0]["model"] == "baseline-summary"
    assert persisted[-1][1]["contains_itinerary_state"] is True
    assert persisted[-1][1]["expected_watermark_id"] == "m-1"

    # 4. Kill switch engaged -> even eligible single-domain summary forces baseline model
    controls.enable("incident-drill")
    service.async_client, calls_ks = _fake_summary_sdk("Kill-switch baseline summary.")
    await service._apply_conversation_summary("u-1", "c-4", upd_single)
    assert calls_ks[0]["model"] == "baseline-summary"


# ── 5. Acceptance-Review Regressions (#1, #3, #4, #5) ───────────────────────


@pytest.mark.asyncio
async def test_validation_retry_bounds_aligned_0_to_50_schema_and_runtime():
    from pydantic import ValidationError

    # Schema accepts 0..50 and rejects <0 or >50
    assert BudgetConfigV1(max_validation_retries=0).max_validation_retries == 0
    assert BudgetConfigV1(max_validation_retries=50).max_validation_retries == 50
    with pytest.raises(ValidationError):
        BudgetConfigV1(max_validation_retries=-1)
    with pytest.raises(ValidationError):
        BudgetConfigV1(max_validation_retries=51)

    # Runtime override accepts 0..50 (hard outer max_physical_attempts still caps attempts)
    engine, adapter, _ = _make_engine()
    entry = resolve_response_schema(CONFIRMATION_PAYLOAD_SCHEMA_ID)
    assert entry is not None
    reg = ValidatorRegistry()
    register_wp5_semantic_validators(reg)
    hook = create_wp5_external_validation_hook(
        registry=reg,
        confirmation_context=ConfirmationNormalizationContext(language="en", fallback_message="Confirm?"),
    )
    req = _make_request(
        policy_tag="confirmation.payload",
        response_contract=ResponseContractV1(
            kind=ResponseKind.JSON,
            schema_id=CONFIRMATION_PAYLOAD_SCHEMA_ID,
            json_schema=entry.schema(),
            semantic_validator_id=entry.semantic_validator_id,
            validator_inputs={"allowed_preference_patch_keys": ["use_case"]},
            allow_empty=False,
        ),
        routing_policy=RoutingPolicyV1(
            mode=RoutingMode.BASELINE,
            baseline_route=RouteV1(provider_id=ProviderId.FAKE.value, model_id="fake-strong"),
            fallback_routes=[],
        ),
        budget=BudgetConfigV1(deadline_ms=10_000, max_physical_attempts=2, max_cost_usd=1.0),
    )

    # 50 validation retries allowed, but max_physical_attempts=2 remains the hard ceiling
    adapter.enqueue_response(ScriptedResponse(text="not json", prompt_tokens=5, completion_tokens=3))
    adapter.enqueue_response(ScriptedResponse(text="still not json", prompt_tokens=5, completion_tokens=3))
    res = engine.invoke_llm(req, validator_hook=hook, max_validation_retries=50)
    assert res.status == ResultStatus.FAILED
    assert len(res.attempts) == 2

    adapter.enqueue_response(ScriptedResponse(text='{"message": "ok"}', prompt_tokens=5, completion_tokens=3))
    res_async = await engine.invoke_llm_async(req, validator_hook=hook, max_validation_retries=50)
    assert res_async.status == ResultStatus.SUCCEEDED

    for bad_val in (-1, 51, True):
        with pytest.raises(ValueError, match="between 0 and 50"):
            engine.invoke_llm(req, max_validation_retries=bad_val)
        with pytest.raises(ValueError, match="between 0 and 50"):
            await engine.invoke_llm_async(req, max_validation_retries=bad_val)


@pytest.mark.asyncio
async def test_response_format_classification_avoids_false_positives_and_uses_structured_metadata():
    import llm_compat
    from llm_gateway.adapters.base import is_unsupported_response_format_error

    req_http = httpx.Request("POST", "https://api.example.invalid/v1/chat/completions")

    # 1. False-positive HTTP 400s that must NOT trigger UNSUPPORTED_RESPONSE_FORMAT or strip response_format
    non_rf_bodies = [
        {"error": {"message": "response_format was accepted, but messages must contain the word 'json'."}},
        {"error": {"message": "response_format was accepted; invalid model name."}},
        {"error": {"message": "Invalid temperature; response_format was accepted.", "param": "temperature"}},
        {
            "error": {
                "message": "'messages' must contain the word 'json' in some form, to use 'response_format' of type 'json_object'.",
                "param": "messages",
            }
        },
    ]
    for body in non_rf_bodies:
        resp_400 = httpx.Response(400, request=req_http, json=body)
        exc = BadRequestError(body["error"]["message"], response=resp_400, body=body)
        assert is_unsupported_response_format_error(exc) is False

        wire = {"model": "test-model", "messages": [], "response_format": {"type": "json_object"}}
        assert llm_compat._adapt_request_from_error(wire, exc) is None
        assert "response_format" in wire

        compat_mapped = OpenAICompatibleAdapter(provider_id=ProviderId.GROQ.value)._handle_exception(exc)
        assert getattr(compat_mapped, "code", None) != GatewayErrorCode.UNSUPPORTED_RESPONSE_FORMAT.value

        base_mapped = OpenAIBaseAdapter()._handle_http_error(400, body)
        assert getattr(base_mapped, "code", None) != GatewayErrorCode.UNSUPPORTED_RESPONSE_FORMAT.value

    # End-to-end legacy async call: HTTP 400 stating response_format was accepted does NOT retry
    accepted_body = {"error": {"message": "response_format was accepted, but prompt failed validation."}}
    accepted_exc = BadRequestError(
        accepted_body["error"]["message"],
        response=httpx.Response(400, request=req_http, json=accepted_body),
        body=accepted_body,
    )
    calls: List[Dict[str, Any]] = []

    async def failing_create(**kwargs):
        calls.append(deepcopy(kwargs))
        raise accepted_exc

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=failing_create)))
    with pytest.raises(BadRequestError):
        await llm_compat.create_chat_completion_async(
            fake_client,
            model="test-model",
            messages=[{"role": "user", "content": "hi"}],
            response_format={"type": "json_object"},
        )
    assert len(calls) == 1

    # 2. Genuine unsupported response_format errors (structured param/code and explicit rejection text)
    genuine_bodies = [
        {"error": {"message": "Invalid parameter value.", "param": "response_format"}},
        {"error": {"message": "Parameter 'response_format' is unsupported.", "code": "unsupported_parameter"}},
        {"error": {"message": "This model does not support response_format of type json_object."}},
        {"error": {"message": "Unrecognized request argument supplied: response_format"}},
    ]
    for body in genuine_bodies:
        resp_400 = httpx.Response(400, request=req_http, json=body)
        exc = BadRequestError(body["error"]["message"], response=resp_400, body=body)
        assert is_unsupported_response_format_error(exc) is True

        wire = {"model": "test-model", "messages": [], "response_format": {"type": "json_object"}}
        assert llm_compat._adapt_request_from_error(wire, exc) == "response_format"
        assert "response_format" not in wire

        compat_mapped = OpenAICompatibleAdapter(provider_id=ProviderId.GROQ.value)._handle_exception(exc)
        assert isinstance(compat_mapped, CompatibilityError)
        assert compat_mapped.code == GatewayErrorCode.UNSUPPORTED_RESPONSE_FORMAT.value

        base_mapped = OpenAIBaseAdapter()._handle_http_error(400, body)
        assert isinstance(base_mapped, CompatibilityError)
        assert base_mapped.code == GatewayErrorCode.UNSUPPORTED_RESPONSE_FORMAT.value


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_failed_attempt_reported_usage_enforces_token_budget_and_matches_ledger(mode):
    from llm_gateway.adapters.base import BaseLLMAdapter, RawAdapterResponse

    class _PartialUsageErrorAdapter(BaseLLMAdapter):
        """Simulates a failed attempt reporting prompt_tokens=75, completion_tokens=0 without total_tokens."""

        def __init__(self):
            self.calls = 0

        def _next(self) -> RawAdapterResponse:
            self.calls += 1
            if self.calls == 1:
                err = TransportError(GatewayErrorCode.PROVIDER_5XX.value, "500 after prompt ingest")
                setattr(err, "prompt_tokens", 75)
                setattr(err, "completion_tokens", 0)
                # Deliberately omit total_tokens to mirror partial provider error usage
                raise err
            return RawAdapterResponse(
                text="second attempt output",
                prompt_tokens=5,
                completion_tokens=2,
                total_tokens=7,
                is_usage_reported=True,
                http_status=200,
                model="fake-fast",
            )

        def execute(self, request, route, normalized_kwargs):
            return self._next()

        async def execute_async(self, request, route, normalized_kwargs):
            return self._next()

    # Case A: max_total_tokens=50 -> failed attempt consumes 75 -> blocks attempt 2; result & ledger both report 75
    clock = FakeClock()
    engine = create_engine(clock=clock, jitter_fn=lambda _: 0.01)
    partial_adapter = _PartialUsageErrorAdapter()
    engine.register_adapter(ProviderId.FAKE.value, partial_adapter)
    req_capped = _make_request(
        budget=BudgetConfigV1(deadline_ms=10_000, max_physical_attempts=3, max_total_tokens=50, max_cost_usd=1.0),
    )

    ledger_a = llm_usage.UsageLedger()
    tok_a = llm_usage.push_ledger(ledger_a)
    try:
        res_a = engine.invoke_llm(req_capped) if mode == "sync" else await engine.invoke_llm_async(req_capped)
    finally:
        llm_usage.reset_ledger(tok_a)

    assert partial_adapter.calls == 1
    assert len(res_a.attempts) == 1
    assert res_a.status == ResultStatus.FAILED
    assert res_a.error is not None and res_a.error.code == GatewayErrorCode.TOKEN_BUDGET_EXHAUSTED.value
    assert res_a.attempts[0].prompt_tokens == 75
    assert res_a.attempts[0].completion_tokens == 0
    assert res_a.attempts[0].total_tokens == 75
    assert res_a.usage.prompt_tokens == 75
    assert res_a.usage.completion_tokens == 0
    assert res_a.usage.total_tokens == 75
    assert sum(e.total_tokens for e in ledger_a.events) == 75

    # Case B: max_total_tokens=100 -> attempt 1 (75) fails, attempt 2 (7) succeeds -> cumulative 82 in result AND ledger
    clock2 = FakeClock()
    engine2 = create_engine(clock=clock2, jitter_fn=lambda _: 0.01)
    partial_adapter2 = _PartialUsageErrorAdapter()
    engine2.register_adapter(ProviderId.FAKE.value, partial_adapter2)
    req_room = _make_request(
        budget=BudgetConfigV1(deadline_ms=10_000, max_physical_attempts=3, max_total_tokens=100, max_cost_usd=1.0),
    )

    ledger_b = llm_usage.UsageLedger()
    tok_b = llm_usage.push_ledger(ledger_b)
    try:
        res_b = engine2.invoke_llm(req_room) if mode == "sync" else await engine2.invoke_llm_async(req_room)
    finally:
        llm_usage.reset_ledger(tok_b)

    assert partial_adapter2.calls == 2
    assert res_b.status == ResultStatus.SUCCEEDED
    assert res_b.usage.prompt_tokens == 80
    assert res_b.usage.completion_tokens == 2
    assert res_b.usage.total_tokens == 82
    assert sum(e.total_tokens for e in ledger_b.events) == 82


def test_safety_context_strict_validation_and_tag_producer_binding(monkeypatch):
    from pydantic import ValidationError

    from llm_gateway.engine.routing import determine_initial_route, is_policy_context_fresh_and_valid
    from llm_gateway.safety_context import CONFIRMATION_CONTEXT_PRODUCER_ID, build_confirmation_safety_context

    monkeypatch.setenv("LLM_GATEWAY_ENROLLED_TAGS", "conversation.summary,confirmation.payload")
    controls = kill_switch.KillSwitchManager()
    monkeypatch.setattr(kill_switch, "_GLOBAL_KILL_SWITCH", controls)
    now = 1_700_000_000.0

    # 1. PolicyContextV1 rejects non-bool contains_itinerary_state and non-finite / bool / string timestamps
    for bad_flag in ("false", "true", "0", 0, 1, None):
        with pytest.raises(ValidationError):
            PolicyContextV1(
                contains_itinerary_state=bad_flag,  # type: ignore[arg-type]
                request_mode=RequestMode.SINGLE_DOMAIN,
                producer_id=CONFIRMATION_CONTEXT_PRODUCER_ID,
                produced_at_utc=now,
            )

    for bad_ts in (float("nan"), float("inf"), float("-inf"), True, False, "1700000000"):
        with pytest.raises(ValidationError):
            PolicyContextV1(
                contains_itinerary_state=False,
                request_mode=RequestMode.SINGLE_DOMAIN,
                producer_id=CONFIRMATION_CONTEXT_PRODUCER_ID,
                produced_at_utc=bad_ts,  # type: ignore[arg-type]
            )

    # 2. legacy_shim._coerce_policy_context fails closed on malformed dicts AND bypassed model_construct objects
    for malformed in (
        {"contains_itinerary_state": "false", "request_mode": "single_domain", "producer_id": CONFIRMATION_CONTEXT_PRODUCER_ID, "produced_at_utc": now},
        {"contains_itinerary_state": False, "request_mode": "single_domain", "producer_id": CONFIRMATION_CONTEXT_PRODUCER_ID, "produced_at_utc": float("nan")},
        {"contains_itinerary_state": False, "request_mode": "single_domain", "producer_id": CONFIRMATION_CONTEXT_PRODUCER_ID, "produced_at_utc": float("inf")},
        PolicyContextV1.model_construct(
            contains_itinerary_state="false",
            request_mode=RequestMode.SINGLE_DOMAIN,
            safety_class="standard",
            producer_id=CONFIRMATION_CONTEXT_PRODUCER_ID,
            context_version="1.0.0",
            produced_at_utc=float("nan"),
        ),
    ):
        coerced = legacy_shim._coerce_policy_context(malformed)
        assert coerced.contains_itinerary_state is True
        assert coerced.safety_class == "unknown"
        assert coerced.producer_id == legacy_shim.LEGACY_PRODUCER_ID

    # 3. Routing fails closed on bypassed model_construct, unexpected/cross-site producers, bad version, contradictory class
    def _cheap_req(tag: str, ctx: PolicyContextV1) -> LLMRequestV1:
        return LLMRequestV1.model_construct(
            schema_version="llm-request.v1",
            request_id="req-ctx-hardening",
            policy_tag=tag,
            messages=[MessageV1(role=RequestRole.USER, content="hi")],
            generation=GenerationConfigV1(),
            response_contract=ResponseContractV1(),
            routing_policy=RoutingPolicyV1(
                mode=RoutingMode.CHEAP_FIRST,
                cheap_route=RouteV1(provider_id="fake_provider", model_id="fake-fast", policy_leg=PolicyLeg.CHEAP),
                baseline_route=RouteV1(provider_id="fake_provider", model_id="fake-strong", policy_leg=PolicyLeg.BASELINE),
            ),
            budget=BudgetConfigV1(),
            pricing_snapshot_id="pricing-snap-v1",
            tools=None,
            tool_choice=None,
            policy_context=ctx,
            trace_context=None,
            privacy=None,
        )

    bypassed_str_false = PolicyContextV1.model_construct(
        contains_itinerary_state="false",
        request_mode=RequestMode.SINGLE_DOMAIN,
        safety_class="standard",
        producer_id=CONFIRMATION_CONTEXT_PRODUCER_ID,
        context_version="1.0.0",
        produced_at_utc=now,
    )
    assert determine_initial_route(_cheap_req("confirmation.payload", bypassed_str_false), now_utc=now)[1] == PolicyLeg.BASELINE

    bypassed_nan = PolicyContextV1.model_construct(
        contains_itinerary_state=False,
        request_mode=RequestMode.SINGLE_DOMAIN,
        safety_class="standard",
        producer_id=CONFIRMATION_CONTEXT_PRODUCER_ID,
        context_version="1.0.0",
        produced_at_utc=float("nan"),
    )
    assert is_policy_context_fresh_and_valid(bypassed_nan, policy_tag="confirmation.payload", now_utc=now) is False
    assert determine_initial_route(_cheap_req("confirmation.payload", bypassed_nan), now_utc=now)[1] == PolicyLeg.BASELINE

    # Cross-site producer mismatch & placeholder producers must fail closed
    for bad_producer in (SUMMARY_SAFETY_PRODUCER_ID, "default_producer", "test_producer", "test", "rogue.v1"):
        ctx = PolicyContextV1(
            contains_itinerary_state=False,
            request_mode=RequestMode.SINGLE_DOMAIN,
            safety_class="standard",
            producer_id=bad_producer,
            context_version="1.0.0",
            produced_at_utc=now,
        )
        assert determine_initial_route(_cheap_req("confirmation.payload", ctx), now_utc=now)[1] == PolicyLeg.BASELINE

    # Summary tag must also reject confirmation producer
    conf_ctx = PolicyContextV1(**build_confirmation_safety_context({"mode": "single_domain", "domain": "movie"}, now_utc=now))
    assert determine_initial_route(_cheap_req("conversation.summary", conf_ctx), now_utc=now)[1] == PolicyLeg.BASELINE

    # Contradictory safety_class ("itinerary") or unregistered version ("v1") must fail closed
    contradictory = PolicyContextV1(
        contains_itinerary_state=False,
        request_mode=RequestMode.SINGLE_DOMAIN,
        safety_class="itinerary",
        producer_id=CONFIRMATION_CONTEXT_PRODUCER_ID,
        context_version="1.0.0",
        produced_at_utc=now,
    )
    assert determine_initial_route(_cheap_req("confirmation.payload", contradictory), now_utc=now)[1] == PolicyLeg.BASELINE

    bad_ver = PolicyContextV1(
        contains_itinerary_state=False,
        request_mode=RequestMode.SINGLE_DOMAIN,
        safety_class="standard",
        producer_id=CONFIRMATION_CONTEXT_PRODUCER_ID,
        context_version="v1",
        produced_at_utc=now,
    )
    assert determine_initial_route(_cheap_req("confirmation.payload", bad_ver), now_utc=now)[1] == PolicyLeg.BASELINE

    # Matching authoritative confirmation_context.v1 selects CHEAP
    assert determine_initial_route(_cheap_req("confirmation.payload", conf_ctx), now_utc=now)[1] == PolicyLeg.CHEAP


# ── 6. Billing / Quota Exhaustion HTTP 429 vs. Transient Rate Limit & Probe Diagnostics ──


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_http_429_insufficient_quota_fails_over_immediately_without_backoff_retry(mode):
    from openai import AsyncOpenAI, OpenAI

    quota_payload = {
        "error": {
            "message": "You have no credits remaining. Add credits to continue using the API.",
            "type": "insufficient_quota",
            "param": None,
            "code": "credit_balance_exhausted",
        }
    }
    openai_calls = 0

    def quota_handler(request: httpx.Request) -> httpx.Response:
        nonlocal openai_calls
        openai_calls += 1
        return httpx.Response(429, json=quota_payload, headers={"Retry-After": "10"})

    compat_adapter = OpenAICompatibleAdapter(provider_id=ProviderId.OPENAI.value, api_key="sk-test")
    if mode == "sync":
        mock_sdk = OpenAI(
            api_key="sk-test",
            max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(quota_handler)),
        )
        compat_adapter._get_sync_client = lambda is_azure=False, timeout_seconds=15.0: mock_sdk  # type: ignore[method-assign]
    else:
        mock_async_sdk = AsyncOpenAI(
            api_key="sk-test",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(quota_handler)),
        )
        compat_adapter._get_async_client = lambda is_azure=False, timeout_seconds=15.0: mock_async_sdk  # type: ignore[method-assign]

    fallback_adapter = FakeLLMAdapter()
    fallback_adapter.enqueue_response(
        ScriptedResponse(text="Recovered on Groq fallback.", prompt_tokens=10, completion_tokens=5)
    )

    clock = FakeClock()
    engine = create_engine(clock=clock, jitter_fn=lambda _: 1.0)
    engine.register_adapter(ProviderId.OPENAI.value, compat_adapter)
    engine.register_adapter(ProviderId.GROQ.value, fallback_adapter)

    req = _make_request(
        routing_policy=RoutingPolicyV1(
            mode=RoutingMode.BASELINE,
            baseline_route=RouteV1(provider_id=ProviderId.OPENAI.value, model_id="gpt-6-luna", policy_leg=PolicyLeg.BASELINE),
            fallback_routes=[
                RouteV1(provider_id=ProviderId.GROQ.value, model_id="openai/gpt-oss-120b", policy_leg=PolicyLeg.FALLBACK)
            ],
        ),
        budget=BudgetConfigV1(deadline_ms=10_000, max_physical_attempts=4, max_cost_usd=1.0),
    )

    res = engine.invoke_llm(req) if mode == "sync" else await engine.invoke_llm_async(req)

    # Non-retryable ProviderError: exactly 1 call to OpenAI, zero backoff sleep, immediate failover to Groq
    assert openai_calls == 1
    assert clock.sleep_history == []
    assert res.status in (ResultStatus.SUCCEEDED, ResultStatus.DEGRADED)
    assert res.selected_route is not None and res.selected_route.provider_id == ProviderId.GROQ.value
    assert len(res.attempts) == 2
    assert res.attempts[0].outcome == AttemptOutcome.PROVIDER_ERROR
    assert res.attempts[0].error_code == GatewayErrorCode.PROVIDER_4XX.value
    assert "credit_balance_exhausted" in (res.attempts[0].error_message or "")
    assert res.attempts[1].outcome == AttemptOutcome.SUCCESS


def test_http_429_transient_rate_limit_remains_retryable_in_compat_and_base_adapters():
    from openai import RateLimitError

    req_http = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")

    # 1. Transient RPM/TPM 429 -> still retryable TransportError(rate_limited)
    transient_body = {
        "error": {
            "message": "Rate limit reached for gpt-6-luna: limit 500 RPM.",
            "type": "rate_limit_error",
            "param": None,
            "code": "rate_limit_exceeded",
        }
    }
    resp_transient = httpx.Response(429, request=req_http, json=transient_body, headers={"Retry-After": "2"})
    exc_transient = RateLimitError(transient_body["error"]["message"], response=resp_transient, body=transient_body["error"])

    compat_transient = OpenAICompatibleAdapter(provider_id=ProviderId.OPENAI.value)._handle_exception(exc_transient)
    assert isinstance(compat_transient, TransportError)
    assert compat_transient.code == GatewayErrorCode.RATE_LIMITED.value
    assert compat_transient.retryable is True
    assert compat_transient.retry_after_seconds == 2.0

    base_transient = OpenAIBaseAdapter()._handle_http_error(429, transient_body, headers={"Retry-After": "2"})
    assert isinstance(base_transient, TransportError)
    assert base_transient.code == GatewayErrorCode.RATE_LIMITED.value
    assert base_transient.retryable is True

    # 2. Quota/credit exhaustion 429 -> non-retryable ProviderError(provider_4xx)
    quota_body = {
        "error": {
            "message": "You have no credits remaining.",
            "type": "insufficient_quota",
            "param": None,
            "code": "credit_balance_exhausted",
        }
    }
    resp_quota = httpx.Response(429, request=req_http, json=quota_body)
    exc_quota = RateLimitError(quota_body["error"]["message"], response=resp_quota, body=quota_body["error"])

    compat_quota = OpenAICompatibleAdapter(provider_id=ProviderId.OPENAI.value)._handle_exception(exc_quota)
    assert isinstance(compat_quota, ProviderError)
    assert compat_quota.code == GatewayErrorCode.PROVIDER_4XX.value
    assert compat_quota.retryable is False

    base_quota = OpenAIBaseAdapter()._handle_http_error(429, quota_body)
    assert isinstance(base_quota, ProviderError)
    assert base_quota.code == GatewayErrorCode.PROVIDER_4XX.value
    assert base_quota.retryable is False


def test_probe_providers_prints_last_attempt_error_on_attempt_budget_exhausted(monkeypatch, capsys):
    import sys
    import scripts.probe_providers as pp

    # Simulate a retryable 429 on attempt 1 with max_physical_attempts=1 -> attempt_budget_exhausted
    clock = FakeClock()
    engine = create_engine(clock=clock, jitter_fn=lambda _: 0.01)
    fake = FakeLLMAdapter()
    fake.enqueue_response(
        ScriptedResponse(
            error_to_raise=TransportError(
                GatewayErrorCode.RATE_LIMITED.value,
                "Rate limit reached: 500 RPM exceeded on upstream",
                retryable=True,
                http_status=429,
            )
        )
    )
    engine.register_adapter(ProviderId.OPENAI.value, fake)

    req = pp.build_probe_request(ProviderId.OPENAI.value, "gpt-6-luna", budget_usd=0.01, max_output_tokens=64)
    res = engine.invoke_llm(req)
    assert res.error is not None
    assert res.error.code == GatewayErrorCode.ATTEMPT_BUDGET_EXHAUSTED.value

    summary = pp._summarize_result(ProviderId.OPENAI.value, "gpt-6-luna", res)
    assert summary["error_code"] == GatewayErrorCode.ATTEMPT_BUDGET_EXHAUSTED.value
    assert summary["last_attempt_error_code"] == GatewayErrorCode.RATE_LIMITED.value
    assert "500 RPM exceeded" in summary["last_attempt_error_msg"]

    monkeypatch.setattr(pp, "check_provider_credentials", lambda _p: (True, "OPENAI_API_KEY"))
    monkeypatch.setattr(pp, "invoke_llm", engine.invoke_llm)
    fake.enqueue_response(
        ScriptedResponse(
            error_to_raise=TransportError(
                GatewayErrorCode.RATE_LIMITED.value,
                "Rate limit reached: 500 RPM exceeded on upstream",
                retryable=True,
                http_status=429,
            )
        )
    )
    monkeypatch.setattr(sys, "argv", ["probe_providers.py", "--provider", "openai", "--model", "gpt-6-luna"])
    rc = pp.main()
    captured = capsys.readouterr().out
    assert rc == 0
    assert "Error:  attempt_budget_exhausted: Max physical attempts (1) reached" in captured
    assert "Last Attempt (rate_limited):" in captured
    assert "500 RPM exceeded on upstream" in captured


# ── 7. Real OpenAI SDK Structured Metadata & Unrelated Param Regressions ────


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_real_openai_sdk_flat_body_response_format_param_triggers_single_compat_retry(mode):
    """Edge Case 1: Real OpenAI SDK unwraps body['error'] onto BadRequestError.body."""
    from openai import AsyncOpenAI, OpenAI

    seen_payloads: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen_payloads.append(body)
        if len(seen_payloads) == 1:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Invalid parameter value",
                        "type": "invalid_request_error",
                        "param": "response_format",
                        "code": "invalid_parameter",
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-rf-retry-ok",
                "object": "chat.completion",
                "created": 0,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": '{"ok": true}'},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17},
            },
        )

    adapter = OpenAICompatibleAdapter(provider_id=ProviderId.GROQ.value, api_key="gsk-test")
    if mode == "sync":
        sdk = OpenAI(
            api_key="gsk-test",
            base_url="https://example.test/v1",
            max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        )
        adapter._get_sync_client = lambda is_azure=False, timeout_seconds=15.0: sdk  # type: ignore[method-assign]
    else:
        sdk = AsyncOpenAI(
            api_key="gsk-test",
            base_url="https://example.test/v1",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        )
        adapter._get_async_client = lambda is_azure=False, timeout_seconds=15.0: sdk  # type: ignore[method-assign]

    clock = FakeClock()
    engine = create_engine(clock=clock, jitter_fn=lambda _: 0.01)
    engine.register_adapter(ProviderId.GROQ.value, adapter)

    req = _make_request(
        response_contract=ResponseContractV1(
            kind=ResponseKind.JSON,
            json_schema={"type": "object", "required": ["ok"], "properties": {"ok": {"type": "boolean"}}},
        ),
        routing_policy=RoutingPolicyV1(
            mode=RoutingMode.BASELINE,
            baseline_route=RouteV1(
                provider_id=ProviderId.GROQ.value,
                model_id="openai/gpt-oss-120b",
                policy_leg=PolicyLeg.BASELINE,
            ),
            fallback_routes=[],
        ),
        budget=BudgetConfigV1(deadline_ms=10_000, max_physical_attempts=3, max_cost_usd=1.0),
    )

    res = engine.invoke_llm(req) if mode == "sync" else await engine.invoke_llm_async(req)

    assert res.status == ResultStatus.SUCCEEDED
    assert res.output is not None and res.output.json_payload == {"ok": True}
    assert len(seen_payloads) == 2
    assert seen_payloads[0].get("response_format") == {"type": "json_object"}
    assert "response_format" not in seen_payloads[1]
    assert seen_payloads[1]["temperature"] == seen_payloads[0]["temperature"]
    assert seen_payloads[1]["messages"] == seen_payloads[0]["messages"]
    assert len(res.attempts) == 2
    assert res.attempts[0].outcome == AttemptOutcome.COMPATIBILITY_ERROR
    assert res.attempts[0].error_code == GatewayErrorCode.UNSUPPORTED_RESPONSE_FORMAT.value
    assert res.attempts[1].outcome == AttemptOutcome.SUCCESS
    assert res.attempts[1].attempt_kind == AttemptKind.COMPATIBILITY_RETRY


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_real_openai_sdk_unrelated_param_messages_never_strips_response_format_or_retries(mode):
    """Edge Case 2: param='messages' mentioning response_format must NOT trigger compat retry."""
    from openai import AsyncOpenAI, OpenAI

    seen_payloads: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content))
        return httpx.Response(
            400,
            json={
                "error": {
                    "message": "Invalid messages: response_format is not supported without the word 'json' in messages.",
                    "type": "invalid_request_error",
                    "param": "messages",
                    "code": "invalid_request_error",
                }
            },
        )

    adapter = OpenAICompatibleAdapter(provider_id=ProviderId.GROQ.value, api_key="gsk-test")
    if mode == "sync":
        sdk = OpenAI(
            api_key="gsk-test",
            base_url="https://example.test/v1",
            max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        )
        adapter._get_sync_client = lambda is_azure=False, timeout_seconds=15.0: sdk  # type: ignore[method-assign]
    else:
        sdk = AsyncOpenAI(
            api_key="gsk-test",
            base_url="https://example.test/v1",
            max_retries=0,
            http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        )
        adapter._get_async_client = lambda is_azure=False, timeout_seconds=15.0: sdk  # type: ignore[method-assign]

    clock = FakeClock()
    engine = create_engine(clock=clock, jitter_fn=lambda _: 0.01)
    engine.register_adapter(ProviderId.GROQ.value, adapter)

    req = _make_request(
        response_contract=ResponseContractV1(
            kind=ResponseKind.JSON,
            json_schema={"type": "object", "required": ["ok"], "properties": {"ok": {"type": "boolean"}}},
        ),
        routing_policy=RoutingPolicyV1(
            mode=RoutingMode.BASELINE,
            baseline_route=RouteV1(
                provider_id=ProviderId.GROQ.value,
                model_id="openai/gpt-oss-120b",
                policy_leg=PolicyLeg.BASELINE,
            ),
            fallback_routes=[],
        ),
        budget=BudgetConfigV1(deadline_ms=10_000, max_physical_attempts=3, max_cost_usd=1.0),
    )

    res = engine.invoke_llm(req) if mode == "sync" else await engine.invoke_llm_async(req)

    # Exactly 1 attempt: no stripping of response_format and no compatibility retry
    assert len(seen_payloads) == 1
    assert seen_payloads[0].get("response_format") == {"type": "json_object"}
    assert res.status == ResultStatus.FAILED
    assert len(res.attempts) == 1
    assert res.attempts[0].outcome == AttemptOutcome.PROVIDER_ERROR
    assert res.attempts[0].error_code == GatewayErrorCode.PROVIDER_4XX.value


def test_openai_base_adapter_handles_nested_response_format_and_unrelated_messages_param():
    base = OpenAIBaseAdapter()

    # 1. Nested body with param="response_format", code="invalid_parameter" -> UNSUPPORTED_RESPONSE_FORMAT
    rf_err = base._handle_http_error(
        400,
        {
            "error": {
                "message": "Invalid parameter value",
                "type": "invalid_request_error",
                "param": "response_format",
                "code": "invalid_parameter",
            }
        },
    )
    assert isinstance(rf_err, CompatibilityError)
    assert rf_err.code == GatewayErrorCode.UNSUPPORTED_RESPONSE_FORMAT.value

    # 2. Nested body with param="messages" mentioning response_format -> non-retryable INVALID_REQUEST
    msg_err = base._handle_http_error(
        400,
        {
            "error": {
                "message": "Invalid messages: response_format is not supported without json keyword.",
                "type": "invalid_request_error",
                "param": "messages",
                "code": "invalid_request_error",
            }
        },
    )
    assert isinstance(msg_err, ProviderError)
    assert msg_err.code == GatewayErrorCode.INVALID_REQUEST.value
    assert msg_err.retryable is False
