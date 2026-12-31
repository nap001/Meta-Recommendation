"""Parametrized cross-adapter contract & wire-parity test suite for WP5 LLM Gateway.

Exercises all three real provider adapters end-to-end through GatewayEngine:
- OpenAICompatibleAdapter (SDK-backed: Groq / Gemini / OpenAI / Azure OpenAI)
- OpenAIBaseAdapter (direct httpx transport, no OpenAI SDK)
- AnthropicAdapter (Anthropic Messages API over httpx)

Verifies identical enforcement across all adapters for:
1. WP7 dual-shape monotonic tool scoping (native tools=, JSON available_tools, ReAct [可用工具]),
   dotted-name sanitization & restoration, forced/auto/none tool_choice, and total-outage omission.
2. Validation repair prompt propagation on retry.
3. Forbidden-parameter and stripped-stop enforcement.
4. Sync & async SSE streaming deltas and structured HTTP 429 stream error mapping.
5. Multi-turn role="tool" message serialization.
"""
from __future__ import annotations

from copy import deepcopy
import json
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import httpx
import pytest

from llm_gateway import (
    AnthropicAdapter,
    BudgetConfigV1,
    GenerationConfigV1,
    LLMRequestV1,
    MessageV1,
    OpenAIBaseAdapter,
    OpenAICompatibleAdapter,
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
    create_engine,
)
from llm_gateway.constants import GatewayErrorCode, POLICY_TAG_CONFIRMATION_PAYLOAD, ProviderId
from llm_gateway.engine import RepairTemplateV1
from llm_gateway.engine.projection import normalize_request_kwargs
from llm_gateway.errors import TransportError
from llm_gateway.registry import ProviderRegistry
from llm_gateway.validation import (
    CONFIRMATION_PAYLOAD_SCHEMA_ID,
    ConfirmationNormalizationContext,
    create_wp5_external_validation_hook,
    register_wp5_semantic_validators,
    resolve_response_schema,
)
from llm_gateway.validators import ValidatorRegistry

pytestmark = [pytest.mark.backend_unit]


def _make_catalog(
    tool_names: List[str],
    excluded: List[str],
    catalog_id: str = "wp7-parity-cat",
    health_snapshot_id: str = "wp7-parity-snap",
) -> ScopedToolCatalogV1:
    return ScopedToolCatalogV1(
        catalog_id=catalog_id,
        health_snapshot_id=health_snapshot_id,
        tools=[
            ToolSpecV1(
                name=name,
                description=f"Tool {name}",
                parameters={
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            )
            for name in tool_names
        ],
        excluded=excluded,
    )


def _wire_harness(
    adapter_kind: str,
    responses: List[Dict[str, Any]],
) -> Tuple[str, str, Any, List[Dict[str, Any]]]:
    """Build a real adapter + mocked transport capturing exact serialized wire payloads."""
    captured: List[Dict[str, Any]] = []
    remaining = iter(responses)

    if adapter_kind == "openai_compat":
        provider_id = ProviderId.GROQ.value
        model_id = "openai/gpt-oss-120b"
        adapter = OpenAICompatibleAdapter(provider_id=provider_id, api_key="test-key")

        def _create(**kwargs):
            captured.append(deepcopy(kwargs))
            spec = next(remaining)
            tool_calls = None
            if spec.get("tool_calls"):
                tool_calls = [
                    SimpleNamespace(
                        id=tc["id"],
                        type="function",
                        function=SimpleNamespace(
                            name=tc["name"],
                            arguments=json.dumps(tc["arguments"]),
                        ),
                    )
                    for tc in spec["tool_calls"]
                ]
            return SimpleNamespace(
                id="chatcmpl-parity",
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=spec.get("text"),
                            tool_calls=tool_calls,
                        )
                    )
                ],
                usage=SimpleNamespace(prompt_tokens=20, completion_tokens=10, total_tokens=30),
            )

        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=_create))
        )
        adapter._get_sync_client = lambda **_kw: fake_client  # type: ignore[method-assign]
        return provider_id, model_id, adapter, captured

    if adapter_kind == "openai_base":
        provider_id = ProviderId.OPENAI.value
        model_id = "gpt-6.1-terra"

        def _handler(req: httpx.Request) -> httpx.Response:
            payload = json.loads(req.content.decode("utf-8"))
            captured.append(payload)
            spec = next(remaining)
            msg: Dict[str, Any] = {"role": "assistant", "content": spec.get("text")}
            if spec.get("tool_calls"):
                msg["tool_calls"] = [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc["arguments"]),
                        },
                    }
                    for tc in spec["tool_calls"]
                ]
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-httpx-parity",
                    "model": model_id,
                    "choices": [{"index": 0, "message": msg}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                },
            )

        http_client = httpx.Client(transport=httpx.MockTransport(_handler))
        adapter = OpenAIBaseAdapter(
            provider_id=provider_id,
            api_key="test-key",
            http_client=http_client,
        )
        return provider_id, model_id, adapter, captured

    if adapter_kind == "anthropic":
        provider_id = ProviderId.ANTHROPIC.value
        model_id = "claude-sonnet-5-5"

        def _handler(req: httpx.Request) -> httpx.Response:
            payload = json.loads(req.content.decode("utf-8"))
            captured.append(payload)
            spec = next(remaining)
            blocks: List[Dict[str, Any]] = []
            if spec.get("text"):
                blocks.append({"type": "text", "text": spec["text"]})
            for tc in spec.get("tool_calls") or []:
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc["id"],
                        "name": tc["name"],
                        "input": tc["arguments"],
                    }
                )
            return httpx.Response(
                200,
                json={
                    "id": "msg_parity",
                    "type": "message",
                    "role": "assistant",
                    "model": model_id,
                    "content": blocks,
                    "stop_reason": "tool_use" if spec.get("tool_calls") else "end_turn",
                    "usage": {"input_tokens": 20, "output_tokens": 10},
                },
            )

        http_client = httpx.Client(transport=httpx.MockTransport(_handler))
        adapter = AnthropicAdapter(api_key="test-key", http_client=http_client)
        return provider_id, model_id, adapter, captured

    raise AssertionError(f"Unknown adapter_kind: {adapter_kind}")


def _extract_wire_tool_names(adapter_kind: str, payload: Dict[str, Any]) -> List[str]:
    tools = payload.get("tools") or []
    if adapter_kind == "anthropic":
        return [t["name"] for t in tools]
    return [t["function"]["name"] for t in tools]


def _extract_wire_text_corpus(adapter_kind: str, payload: Dict[str, Any]) -> str:
    parts: List[str] = []
    if adapter_kind == "anthropic" and payload.get("system"):
        parts.append(str(payload["system"]))
    for m in payload.get("messages") or []:
        content = m.get("content")
        parts.append(content if isinstance(content, str) else json.dumps(content))
    return "\n".join(parts)


# ── 1. WP7 Dual-Shape Tool Scoping Across All 3 Real Adapters ───────────────


@pytest.mark.parametrize("adapter_kind", ["openai_compat", "openai_base", "anthropic"])
@pytest.mark.parametrize(
    ("fixture_name", "tool_names", "excluded", "expected_wire_names", "forced_choice"),
    [
        (
            "normal",
            ["tmdb.movie.search", "book.search", "admin.delete_all"],
            ["admin.delete_all"],
            {"tmdb_movie_search", "book_search"},
            "tmdb.movie.search",
        ),
        (
            "stale-health",
            ["tmdb.movie.search", "google_places.nearby", "book.search"],
            ["google_places.nearby", "book.search"],
            {"tmdb_movie_search"},
            "auto",
        ),
        (
            "outage-all-excluded",
            ["tmdb.movie.search", "book.search"],
            ["tmdb.movie.search", "book.search"],
            set(),
            "auto",
        ),
        (
            "outage-empty-catalog",
            [],
            ["tmdb.movie.search"],
            set(),
            "auto",
        ),
    ],
    ids=["normal", "stale-health", "outage-all-excluded", "outage-empty-catalog"],
)
def test_all_adapters_enforce_wp7_dual_shape_tool_scoping_and_restoration(
    adapter_kind,
    fixture_name,
    tool_names,
    excluded,
    expected_wire_names,
    forced_choice,
):
    if expected_wire_names:
        resp_spec = {
            "text": "",
            "tool_calls": [
                {"id": "call_1", "name": "tmdb_movie_search", "arguments": {"query": "Dune"}}
            ],
        }
        contract = ResponseContractV1(kind=ResponseKind.TOOL_CALLS, schema_id="parity.tools.v1")
    else:
        resp_spec = {"text": "No external tools available; answering directly."}
        contract = ResponseContractV1(kind=ResponseKind.TEXT, schema_id="parity.text.v1")

    provider_id, model_id, adapter, captured = _wire_harness(adapter_kind, [resp_spec])
    engine = create_engine()
    engine.register_adapter(provider_id, adapter)

    json_prompt = json.dumps(
        {
            "task": "choose gather action",
            "available_tools": {
                "tmdb.movie.search": {"desc": "search movies"},
                "google_places.nearby": {"desc": "search places"},
                "book.search": {"desc": "search books"},
                "admin.delete_all": {"desc": "excluded admin tool"},
                "rogue.unlisted.tool": {"desc": "unlisted rogue tool"},
            },
        }
    )
    react_prompt = "\n".join(
        [
            "Planner prompt",
            "[可用工具]",
            "1) tmdb.movie.search: Search movies",
            "2) google_places.nearby: Search places",
            "3) book.search: Search books",
            "4) admin.delete_all: Excluded admin tool",
            "5) rogue.unlisted.tool: Unlisted rogue tool",
            "[约束]",
            "Choose only allowed tools.",
        ]
    )

    req = LLMRequestV1(
        request_id=f"parity-{adapter_kind}-{fixture_name}",
        policy_tag="agent.plan",
        messages=[
            MessageV1(role=RequestRole.SYSTEM, content=react_prompt),
            MessageV1(role=RequestRole.USER, content=json_prompt),
        ],
        generation=GenerationConfigV1(temperature=0.2, max_output_tokens=200),
        response_contract=contract,
        routing_policy=RoutingPolicyV1(
            mode=RoutingMode.BASELINE,
            baseline_route=RouteV1(provider_id=provider_id, model_id=model_id, policy_leg=PolicyLeg.BASELINE),
        ),
        budget=BudgetConfigV1(deadline_ms=5000, max_physical_attempts=1, max_cost_usd=0.25),
        policy_context=PolicyContextV1(contains_itinerary_state=False, request_mode=RequestMode.SINGLE_DOMAIN),
        tools=_make_catalog(tool_names, excluded),
        tool_choice=forced_choice,
    )

    result = engine.invoke_llm(req)
    assert result.status == ResultStatus.SUCCEEDED, f"{adapter_kind}/{fixture_name}: {result.error}"
    assert len(captured) == 1
    wire = captured[0]

    # 1. Native tools wire payload check
    if expected_wire_names:
        wire_names = set(_extract_wire_tool_names(adapter_kind, wire))
        assert wire_names == expected_wire_names
        # Forced tool choice must carry sanitized wire name, never raw dotted name
        if forced_choice == "tmdb.movie.search":
            if adapter_kind == "anthropic":
                assert wire["tool_choice"] == {"type": "tool", "name": "tmdb_movie_search"}
            else:
                assert wire["tool_choice"] == {"type": "function", "function": {"name": "tmdb_movie_search"}}
        else:
            if adapter_kind == "anthropic":
                assert wire["tool_choice"] == {"type": "auto"}
            else:
                assert wire["tool_choice"] == "auto"
        # Dotted tool name must be restored on LLMResultV1 output
        assert result.output is not None
        assert [tc.name for tc in result.output.tool_calls] == ["tmdb.movie.search"]
    else:
        assert "tools" not in wire
        assert "tool_choice" not in wire

    # 2. Prompt-embedded JSON + ReAct stripping verified on outbound serialized payload
    wire_corpus = _extract_wire_text_corpus(adapter_kind, wire)
    assert "rogue.unlisted.tool" not in wire_corpus
    assert "admin.delete_all" not in wire_corpus
    for ex_name in excluded:
        assert ex_name not in wire_corpus


@pytest.mark.parametrize("adapter_kind", ["openai_compat", "openai_base", "anthropic"])
def test_all_adapters_handle_tool_choice_none_and_tool_role_history(adapter_kind):
    provider_id, model_id, adapter, captured = _wire_harness(
        adapter_kind,
        [{"text": "Final answer using tool output."}],
    )
    engine = create_engine()
    engine.register_adapter(provider_id, adapter)

    req = LLMRequestV1(
        request_id=f"parity-tool-role-{adapter_kind}",
        policy_tag="agent.plan",
        messages=[
            MessageV1(role=RequestRole.USER, content="What is the weather in Singapore?"),
            MessageV1(role=RequestRole.ASSISTANT, content="Calling weather tool."),
            MessageV1(role=RequestRole.TOOL, name="call_weather_1", content='{"temp_c": 31}'),
        ],
        generation=GenerationConfigV1(temperature=0.2, max_output_tokens=150),
        response_contract=ResponseContractV1(kind=ResponseKind.TEXT, schema_id="parity.text.v1"),
        routing_policy=RoutingPolicyV1(
            mode=RoutingMode.BASELINE,
            baseline_route=RouteV1(provider_id=provider_id, model_id=model_id, policy_leg=PolicyLeg.BASELINE),
        ),
        budget=BudgetConfigV1(deadline_ms=5000, max_physical_attempts=1, max_cost_usd=0.25),
        policy_context=PolicyContextV1(contains_itinerary_state=False, request_mode=RequestMode.SINGLE_DOMAIN),
        tools=_make_catalog(["weather.get_forecast"], excluded=[]),
        tool_choice="none",
    )

    result = engine.invoke_llm(req)
    assert result.status == ResultStatus.SUCCEEDED
    wire = captured[0]
    if adapter_kind == "anthropic":
        assert wire["tool_choice"] == {"type": "none"}
        # Anthropic converts role="tool" into a user message containing a tool_result block
        last_msg = wire["messages"][-1]
        assert last_msg["role"] == "user"
        assert any(
            isinstance(block, dict)
            and block.get("type") == "tool_result"
            and block.get("tool_use_id") == "call_weather_1"
            for block in last_msg["content"]
        )
    else:
        assert wire["tool_choice"] == "none"
        assert any(m.get("role") == "tool" and m.get("name") == "call_weather_1" for m in wire["messages"])


# ── 2. Validation Repair Prompt Propagation Across All 3 Real Adapters ──────


@pytest.mark.parametrize("adapter_kind", ["openai_compat", "openai_base", "anthropic"])
def test_all_adapters_forward_validation_repair_prompt_on_retry(adapter_kind):
    entry = resolve_response_schema(CONFIRMATION_PAYLOAD_SCHEMA_ID)
    assert entry is not None
    val_reg = ValidatorRegistry()
    register_wp5_semantic_validators(val_reg)
    hook = create_wp5_external_validation_hook(
        registry=val_reg,
        confirmation_context=ConfirmationNormalizationContext(
            language="en",
            fallback_message="Please confirm.",
        ),
    )
    repair_template = RepairTemplateV1(
        template_id="parity.confirmation_repair",
        version="v1",
        build_messages=lambda _req, safe_errors: [
            {
                "role": "user",
                "content": f"Repair JSON strictly using only allowed preference_patch keys: {'; '.join(safe_errors)}",
            }
        ],
    )

    provider_id, model_id, adapter, captured = _wire_harness(
        adapter_kind,
        [
            {"text": "{not valid json"},
            {"text": '{"message": "Ready to search sci-fi movies?"}'},
        ],
    )
    engine = create_engine()
    engine.register_adapter(provider_id, adapter)

    req = LLMRequestV1(
        request_id=f"parity-repair-{adapter_kind}",
        policy_tag=POLICY_TAG_CONFIRMATION_PAYLOAD,
        messages=[MessageV1(role=RequestRole.USER, content="Return confirmation JSON.")],
        generation=GenerationConfigV1(temperature=0.2, max_output_tokens=150),
        response_contract=ResponseContractV1(
            kind=entry.kind,
            schema_id=CONFIRMATION_PAYLOAD_SCHEMA_ID,
            json_schema=entry.schema(),
            semantic_validator_id=entry.semantic_validator_id,
            validator_inputs={"allowed_preference_patch_keys": ["genres"]},
            allow_empty=entry.allow_empty,
        ),
        routing_policy=RoutingPolicyV1(
            mode=RoutingMode.BASELINE,
            baseline_route=RouteV1(provider_id=provider_id, model_id=model_id, policy_leg=PolicyLeg.BASELINE),
        ),
        budget=BudgetConfigV1(
            deadline_ms=5000,
            max_physical_attempts=2,
            max_validation_retries=1,
            max_cost_usd=0.25,
        ),
        policy_context=PolicyContextV1(contains_itinerary_state=False, request_mode=RequestMode.SINGLE_DOMAIN),
    )

    result = engine.invoke_llm(req, validator_hook=hook, repair_template=repair_template)
    assert result.status == ResultStatus.SUCCEEDED, f"{adapter_kind}: {result.error}"
    assert result.output is not None and result.output.json_payload == {"message": "Ready to search sci-fi movies?"}
    assert len(captured) == 2

    first_corpus = _extract_wire_text_corpus(adapter_kind, captured[0])
    second_corpus = _extract_wire_text_corpus(adapter_kind, captured[1])
    assert "repair json strictly" not in first_corpus.lower()
    assert "repair json strictly" in second_corpus.lower()


# ── 3. Forbidden Parameters & Stripped Stop Enforcement ─────────────────────


def test_anthropic_payload_respects_stripped_stop_and_omits_seed():
    registry = ProviderRegistry()
    route = RouteV1(provider_id=ProviderId.ANTHROPIC.value, model_id="claude-sonnet-5-5", policy_leg=PolicyLeg.BASELINE)
    req = LLMRequestV1(
        request_id="parity-anthropic-stop",
        policy_tag="conversation.summary",
        messages=[MessageV1(role=RequestRole.USER, content="Hello")],
        generation=GenerationConfigV1(temperature=0.3, max_output_tokens=128, seed=42, stop=["END"]),
        response_contract=ResponseContractV1(kind=ResponseKind.TEXT, schema_id="parity.text.v1"),
        routing_policy=RoutingPolicyV1(mode=RoutingMode.BASELINE, baseline_route=route),
        budget=BudgetConfigV1(deadline_ms=5000, max_physical_attempts=1, max_cost_usd=0.25),
        policy_context=PolicyContextV1(contains_itinerary_state=False, request_mode=RequestMode.SINGLE_DOMAIN),
    )

    normalized, _, _ = normalize_request_kwargs(
        req, route, {"removed_params": ["stop"]}, registry
    )
    assert "stop" not in normalized
    assert "seed" not in normalized

    adapter = AnthropicAdapter(api_key="test-key")
    payload = adapter._format_anthropic_payload(req, route, normalized)
    assert "stop_sequences" not in payload
    assert "seed" not in payload


@pytest.mark.parametrize(
    ("provider_id", "model_id", "with_tools", "expect_reasoning_none"),
    [
        (ProviderId.OPENAI.value, "gpt-6.1-terra", True, True),
        (ProviderId.OPENAI_BASE.value, "gpt-6.1-terra", True, True),
        (ProviderId.AZURE_OPENAI.value, "gpt-6-luna", True, True),
        (ProviderId.OPENAI.value, "gpt-6.1-terra", False, False),
        (ProviderId.GROQ.value, "openai/gpt-oss-120b", True, False),
        (ProviderId.GEMINI.value, "gemini-3.5-flash-lite", True, False),
    ],
)
def test_openai_reasoning_models_set_reasoning_effort_none_when_tools_present(
    provider_id, model_id, with_tools, expect_reasoning_none
):
    registry = ProviderRegistry()
    route = RouteV1(provider_id=provider_id, model_id=model_id, policy_leg=PolicyLeg.BASELINE)
    req = LLMRequestV1(
        request_id=f"parity-reasoning-tools-{provider_id}-{with_tools}",
        policy_tag="agent.plan",
        messages=[MessageV1(role=RequestRole.USER, content="Find movies")],
        generation=GenerationConfigV1(temperature=0.2, max_output_tokens=128),
        response_contract=ResponseContractV1(
            kind=ResponseKind.TOOL_CALLS if with_tools else ResponseKind.TEXT,
            schema_id="parity.tools.v1",
        ),
        routing_policy=RoutingPolicyV1(mode=RoutingMode.BASELINE, baseline_route=route),
        budget=BudgetConfigV1(deadline_ms=5000, max_physical_attempts=1, max_cost_usd=0.25),
        policy_context=PolicyContextV1(contains_itinerary_state=False, request_mode=RequestMode.SINGLE_DOMAIN),
        tools=_make_catalog(["weather.get_forecast"], excluded=[]) if with_tools else None,
        tool_choice="auto" if with_tools else None,
    )

    normalized, _, _ = normalize_request_kwargs(req, route, {"removed_params": []}, registry)
    extra = normalized.get("extra_body") or {}
    if expect_reasoning_none:
        assert extra.get("reasoning_effort") == "none"
    else:
        assert "reasoning_effort" not in extra

    if provider_id == ProviderId.OPENAI_BASE.value:
        wire = OpenAIBaseAdapter(provider_id=provider_id, api_key="test-key")._format_payload(
            req, route, normalized
        )
        assert wire.get("reasoning_effort") == "none"
        assert "extra_body" not in wire


def test_prompt_embedded_json_mode_omits_native_tools_while_preserving_projection():
    registry = ProviderRegistry()
    route = RouteV1(provider_id=ProviderId.OPENAI.value, model_id="gpt-6.1-terra", policy_leg=PolicyLeg.BASELINE)
    req = LLMRequestV1(
        request_id="parity-prompt-embed-json",
        policy_tag="agent.plan",
        messages=[
            MessageV1(
                role=RequestRole.USER,
                content=json.dumps(
                    {
                        "instruction": "Pick tool as JSON",
                        "available_tools": {
                            "tmdb.movie.search": {"params": ["query"]},
                            "admin.delete_all": {"params": []},
                            "rogue.tool": {"params": []},
                        },
                    }
                ),
            )
        ],
        generation=GenerationConfigV1(temperature=0.2, max_output_tokens=256),
        response_contract=ResponseContractV1(
            kind=ResponseKind.JSON,
            schema_id="parity.prompt_embed.v1",
            json_schema={"type": "object", "required": ["tool"], "properties": {"tool": {"type": "string"}}},
        ),
        routing_policy=RoutingPolicyV1(mode=RoutingMode.BASELINE, baseline_route=route),
        budget=BudgetConfigV1(deadline_ms=5000, max_physical_attempts=1, max_cost_usd=0.25),
        policy_context=PolicyContextV1(contains_itinerary_state=False, request_mode=RequestMode.SINGLE_DOMAIN),
        tools=_make_catalog(["tmdb.movie.search", "admin.delete_all"], excluded=["admin.delete_all"]),
        tool_choice="none",
    )

    normalized, _, projection = normalize_request_kwargs(req, route, {"removed_params": []}, registry)
    assert projection is not None
    assert [d.source_tool_name for d in projection.definitions] == ["tmdb.movie.search"]
    assert "tools" not in normalized
    assert "tool_choice" not in normalized
    sent_avail = json.loads(normalized["messages"][0]["content"])["available_tools"]
    assert set(sent_avail.keys()) == {"tmdb.movie.search"}


# ── 4. Sync & Async Streaming + Structured HTTP 429 Error Mapping ───────────


def _make_streaming_adapter(adapter_kind: str, *, fail_429: bool = False):
    if adapter_kind == "openai_compat":
        provider_id = ProviderId.GROQ.value
        model_id = "openai/gpt-oss-120b"
        adapter = OpenAICompatibleAdapter(provider_id=provider_id, api_key="test-key")

        def _sync_create(**_kwargs):
            if fail_429:
                resp = httpx.Response(
                    429,
                    headers={"Retry-After": "3"},
                    request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"),
                    json={"error": {"message": "Rate limit reached", "type": "rate_limit_error"}},
                )
                raise httpx.HTTPStatusError("429 Too Many Requests", request=resp.request, response=resp)
            return iter([
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Hello "))]),
                SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="world"))]),
            ])

        async def _async_create(**_kwargs):
            if fail_429:
                resp = httpx.Response(
                    429,
                    headers={"Retry-After": "3"},
                    request=httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions"),
                    json={"error": {"message": "Rate limit reached", "type": "rate_limit_error"}},
                )
                raise httpx.HTTPStatusError("429 Too Many Requests", request=resp.request, response=resp)

            async def _gen():
                yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="Hello "))])
                yield SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="world"))])

            return _gen()

        adapter._get_sync_client = lambda **_kw: SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=_sync_create))
        )  # type: ignore[method-assign]
        adapter._get_async_client = lambda **_kw: SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=_async_create))
        )  # type: ignore[method-assign]
        return provider_id, model_id, adapter

    if adapter_kind == "openai_base":
        provider_id = ProviderId.OPENAI.value
        model_id = "gpt-6.1-terra"
        sse_body = (
            'data: {"choices":[{"delta":{"content":"Hello "}}]}\n\n'
            'data:{"choices":[{"delta":{"content":"world"}}]}\n\n'
            "data: [DONE]\n\n"
        ).encode("utf-8")

        def _handler(_req: httpx.Request) -> httpx.Response:
            if fail_429:
                return httpx.Response(
                    429,
                    headers={"Retry-After": "3"},
                    json={"error": {"message": "Rate limit exceeded", "type": "rate_limit_error"}},
                )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse_body)

        adapter = OpenAIBaseAdapter(
            provider_id=provider_id,
            api_key="test-key",
            http_client=httpx.Client(transport=httpx.MockTransport(_handler)),
            async_http_client=httpx.AsyncClient(transport=httpx.MockTransport(_handler)),
        )
        return provider_id, model_id, adapter

    if adapter_kind == "anthropic":
        provider_id = ProviderId.ANTHROPIC.value
        model_id = "claude-sonnet-5-5"
        sse_body = (
            'event: content_block_delta\n'
            'data: {"type":"content_block_delta","delta":{"type":"text_delta","text":"Hello "}}\n\n'
            'event: content_block_delta\n'
            'data:{"type":"content_block_delta","delta":{"type":"text_delta","text":"world"}}\n\n'
            'event: message_stop\n'
            'data: {"type":"message_stop"}\n\n'
        ).encode("utf-8")

        def _handler(_req: httpx.Request) -> httpx.Response:
            if fail_429:
                return httpx.Response(
                    429,
                    headers={"Retry-After": "3"},
                    json={"error": {"type": "rate_limit_error", "message": "Rate limit exceeded"}},
                )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse_body)

        adapter = AnthropicAdapter(
            api_key="test-key",
            http_client=httpx.Client(transport=httpx.MockTransport(_handler)),
            async_http_client=httpx.AsyncClient(transport=httpx.MockTransport(_handler)),
        )
        return provider_id, model_id, adapter

    raise AssertionError(f"Unknown adapter_kind: {adapter_kind}")


@pytest.mark.parametrize("adapter_kind", ["openai_compat", "openai_base", "anthropic"])
def test_all_adapters_sync_streaming_yields_deltas_and_maps_429(adapter_kind):
    provider_id, model_id, adapter = _make_streaming_adapter(adapter_kind, fail_429=False)
    engine = create_engine()
    engine.register_adapter(provider_id, adapter)
    req = LLMRequestV1(
        request_id=f"stream-sync-{adapter_kind}",
        policy_tag="conversation.summary",
        messages=[MessageV1(role=RequestRole.USER, content="Say hello world")],
        generation=GenerationConfigV1(temperature=0.2, max_output_tokens=64),
        response_contract=ResponseContractV1(kind=ResponseKind.TEXT, schema_id="parity.text.v1"),
        routing_policy=RoutingPolicyV1(
            mode=RoutingMode.BASELINE,
            baseline_route=RouteV1(provider_id=provider_id, model_id=model_id, policy_leg=PolicyLeg.BASELINE),
        ),
        budget=BudgetConfigV1(deadline_ms=5000, max_physical_attempts=1, max_cost_usd=0.25),
        policy_context=PolicyContextV1(contains_itinerary_state=False, request_mode=RequestMode.SINGLE_DOMAIN),
    )

    chunks = list(engine.invoke_llm_stream(req))
    assert "".join(chunks) == "Hello world"

    # Structured HTTP 429 on stream open maps to retryable TransportError(rate_limited, retry_after=3.0)
    _, _, err_adapter = _make_streaming_adapter(adapter_kind, fail_429=True)
    engine.register_adapter(provider_id, err_adapter)
    with pytest.raises(TransportError) as exc_info:
        list(engine.invoke_llm_stream(req))
    assert exc_info.value.code == GatewayErrorCode.RATE_LIMITED.value
    assert exc_info.value.retryable is True
    assert exc_info.value.retry_after_seconds == 3.0


@pytest.mark.asyncio
@pytest.mark.parametrize("adapter_kind", ["openai_compat", "openai_base", "anthropic"])
async def test_all_adapters_async_streaming_yields_deltas_and_maps_429(adapter_kind):
    provider_id, model_id, adapter = _make_streaming_adapter(adapter_kind, fail_429=False)
    engine = create_engine()
    engine.register_adapter(provider_id, adapter)
    req = LLMRequestV1(
        request_id=f"stream-async-{adapter_kind}",
        policy_tag="conversation.summary",
        messages=[MessageV1(role=RequestRole.USER, content="Say hello world")],
        generation=GenerationConfigV1(temperature=0.2, max_output_tokens=64),
        response_contract=ResponseContractV1(kind=ResponseKind.TEXT, schema_id="parity.text.v1"),
        routing_policy=RoutingPolicyV1(
            mode=RoutingMode.BASELINE,
            baseline_route=RouteV1(provider_id=provider_id, model_id=model_id, policy_leg=PolicyLeg.BASELINE),
        ),
        budget=BudgetConfigV1(deadline_ms=5000, max_physical_attempts=1, max_cost_usd=0.25),
        policy_context=PolicyContextV1(contains_itinerary_state=False, request_mode=RequestMode.SINGLE_DOMAIN),
    )

    chunks: List[str] = []
    async for ch in engine.invoke_llm_stream_async(req):
        chunks.append(ch)
    assert "".join(chunks) == "Hello world"

    _, _, err_adapter = _make_streaming_adapter(adapter_kind, fail_429=True)
    engine.register_adapter(provider_id, err_adapter)
    with pytest.raises(TransportError) as exc_info:
        async for _ in engine.invoke_llm_stream_async(req):
            pass
    assert exc_info.value.code == GatewayErrorCode.RATE_LIMITED.value
    assert exc_info.value.retryable is True
    assert exc_info.value.retry_after_seconds == 3.0
