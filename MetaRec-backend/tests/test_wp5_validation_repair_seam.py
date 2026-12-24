"""Tests for the opt-in versioned validation-repair template seam (#3a)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, Dict, List, Sequence

import pytest

import llm_usage
from llm_gateway.adapters.fake import FakeLLMAdapter, ScriptedResponse
from llm_gateway.adapters.legacy_client import (
    LEGACY_PROVIDER_ID,
    LegacyClientAdapter,
    LegacyClientDispatcher,
    bind_legacy_adapter,
)
from llm_gateway.constants import GatewayErrorCode, ProviderId, SemanticValidatorId
from llm_gateway.contracts import (
    AttemptKind,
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
)
from llm_gateway.engine import (
    RepairTemplateV1,
    create_engine,
    sanitize_validation_errors,
)
from llm_gateway.errors import ErrorClass
from llm_gateway.validation import CONFIRMATION_PAYLOAD_SCHEMA_ID, resolve_response_schema

pytestmark = pytest.mark.backend_unit

_VALID_CONFIRMATION = json.dumps({"message": "Looking for Italian food. Is that right?"})


def _sdk_reply(content: str, prompt_tokens: int = 10, completion_tokens: int = 5) -> SimpleNamespace:
    return SimpleNamespace(
        id="chatcmpl-repair",
        choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=None))],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


def _confirmation_contract() -> ResponseContractV1:
    entry = resolve_response_schema(CONFIRMATION_PAYLOAD_SCHEMA_ID)
    assert entry is not None
    return ResponseContractV1(
        kind=entry.kind,
        schema_id=CONFIRMATION_PAYLOAD_SCHEMA_ID,
        json_schema=entry.schema(),
        semantic_validator_id=entry.semantic_validator_id,
        validator_inputs={"allowed_preference_patch_keys": ["use_case"]},
        allow_empty=entry.allow_empty,
    )


def _make_confirmation_request(
    *,
    provider_id: str = LEGACY_PROVIDER_ID,
    baseline_model: str = "baseline-model",
    cheap_model: str | None = None,
    fallback_model: str | None = None,
    max_physical_attempts: int = 4,
    max_validation_retries: int = 1,
) -> LLMRequestV1:
    fallback_routes = (
        [RouteV1(provider_id=provider_id, model_id=fallback_model, policy_leg=PolicyLeg.FALLBACK)]
        if fallback_model
        else []
    )
    routing_policy = RoutingPolicyV1(
        mode=RoutingMode.CHEAP_FIRST if cheap_model else RoutingMode.BASELINE,
        baseline_route=RouteV1(provider_id=provider_id, model_id=baseline_model, policy_leg=PolicyLeg.BASELINE),
        cheap_route=(
            RouteV1(provider_id=provider_id, model_id=cheap_model, policy_leg=PolicyLeg.CHEAP)
            if cheap_model
            else None
        ),
        fallback_routes=fallback_routes,
        allowed_provider_ids=[provider_id],
    )
    return LLMRequestV1(
        request_id="req-repair-seam",
        policy_tag="confirmation.payload",
        messages=[MessageV1(role=RequestRole.USER, content="Confirm user preferences.")],
        generation=GenerationConfigV1(max_output_tokens=128),
        response_contract=_confirmation_contract(),
        routing_policy=routing_policy,
        budget=BudgetConfigV1(
            deadline_ms=10_000,
            max_physical_attempts=max_physical_attempts,
            max_output_tokens=128,
            max_cost_usd=1.0,
            max_validation_retries=max_validation_retries,
        ),
        policy_context=PolicyContextV1(
            contains_itinerary_state=False,
            request_mode=RequestMode.SINGLE_DOMAIN,
            producer_id="confirmation_context.v1",
        ),
    )


def _make_legacy_client(mode: str, replies: List[SimpleNamespace]):
    calls: List[Dict[str, Any]] = []
    queue = list(replies)

    if mode == "sync":
        def create(**kwargs: Any) -> Any:
            calls.append(dict(kwargs))
            return queue.pop(0)
    else:
        async def create(**kwargs: Any) -> Any:
            calls.append(dict(kwargs))
            return queue.pop(0)

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return client, calls


def _sample_template(*, policy_tag: str | None = "confirmation.payload") -> RepairTemplateV1:
    def builder(request: LLMRequestV1, safe_errors: Sequence[str]) -> List[Dict[str, str]]:
        return [
            {
                "role": "user",
                "content": f"[REPAIR v1 for {request.policy_tag}] Fix: {'; '.join(safe_errors)}. Use only provided facts.",
            }
        ]

    return RepairTemplateV1(
        template_id="confirmation.repair",
        version="v1",
        policy_tag=policy_tag,
        build_messages=builder,
    )


# ── 1. Default opt-in guarantee: legacy path reuses original prompt unchanged ─

@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_legacy_adapter_default_reuses_original_prompt_byte_identically(mode):
    engine = create_engine()
    engine.register_adapter(LEGACY_PROVIDER_ID, LegacyClientDispatcher())
    client, calls = _make_legacy_client(mode, [_sdk_reply("not json"), _sdk_reply(_VALID_CONFIRMATION)])
    wire = {"model": "baseline-model", "messages": [{"role": "user", "content": "Confirm user preferences."}]}
    req = _make_confirmation_request(provider_id=LEGACY_PROVIDER_ID, max_validation_retries=1)

    with bind_legacy_adapter(LegacyClientAdapter(client, wire)):
        res = engine.invoke_llm(req) if mode == "sync" else await engine.invoke_llm_async(req)

    assert res.status == ResultStatus.SUCCEEDED
    assert len(calls) == 2
    assert calls[0]["messages"] == calls[1]["messages"]
    assert res.attempts[0].repair_template_id is None
    assert res.attempts[1].attempt_kind == AttemptKind.VALIDATION_RETRY
    assert res.attempts[1].repair_template_id is None


# ── 2. Opt-in template on LegacyClientAdapter injects repair & cleans up ──────

@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_opt_in_repair_template_on_legacy_adapter_injects_and_preserves_wire(mode):
    engine = create_engine()
    engine.register_adapter(LEGACY_PROVIDER_ID, LegacyClientDispatcher())
    template = _sample_template()
    engine.register_repair_template(template)

    client, calls = _make_legacy_client(mode, [_sdk_reply("{bad json"), _sdk_reply(_VALID_CONFIRMATION)])
    original_messages = [{"role": "user", "content": "Confirm user preferences."}]
    wire = {"model": "baseline-model", "messages": list(original_messages)}
    req = _make_confirmation_request(provider_id=LEGACY_PROVIDER_ID, max_validation_retries=1)

    ledger = llm_usage.UsageLedger()
    token = llm_usage.push_ledger(ledger)
    try:
        with bind_legacy_adapter(LegacyClientAdapter(client, wire)):
            res = (
                engine.invoke_llm(req, repair_template="confirmation.repair@v1")
                if mode == "sync"
                else await engine.invoke_llm_async(req, repair_template="confirmation.repair@v1")
            )
    finally:
        llm_usage.reset_ledger(token)

    assert res.status == ResultStatus.SUCCEEDED
    assert len(calls) == 2
    assert calls[0]["messages"] == original_messages
    assert len(calls[1]["messages"]) == 2
    assert calls[1]["messages"][0] == original_messages[0]
    assert "[REPAIR v1 for confirmation.payload]" in calls[1]["messages"][1]["content"]
    # Original wire_request must not be permanently mutated.
    assert wire["messages"] == original_messages
    assert res.attempts[0].repair_template_id is None
    assert res.attempts[1].attempt_kind == AttemptKind.VALIDATION_RETRY
    assert res.attempts[1].repair_template_id == "confirmation.repair@v1"
    # Exactly-once ledger accounting preserved.
    assert len(ledger.events) == 2
    assert ledger.totals["total_tokens"] == 30


# ── 3. Escalation / fallback resets repair messages cleanly ───────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_route_fallback_after_failed_repair_starts_from_original_prompt(mode):
    engine = create_engine()
    engine.register_adapter(LEGACY_PROVIDER_ID, LegacyClientDispatcher())
    template = _sample_template()

    # Attempt 1 (baseline, initial): bad JSON -> triggers repair
    # Attempt 2 (baseline, VALIDATION_RETRY with template): still bad JSON -> exhausts validation retries
    # Attempt 3 (fallback route, ROUTE_FALLBACK): must receive clean original messages, no repair text
    client, calls = _make_legacy_client(
        mode,
        [_sdk_reply("not json 1"), _sdk_reply("not json 2"), _sdk_reply(_VALID_CONFIRMATION)],
    )
    original_messages = [{"role": "user", "content": "Confirm user preferences."}]
    wire = {"model": "baseline-model", "messages": list(original_messages)}
    req = _make_confirmation_request(
        provider_id=LEGACY_PROVIDER_ID,
        baseline_model="baseline-model",
        fallback_model="backup-model",
        max_physical_attempts=4,
        max_validation_retries=1,
    )

    with bind_legacy_adapter(LegacyClientAdapter(client, wire)):
        res = (
            engine.invoke_llm(req, repair_template=template)
            if mode == "sync"
            else await engine.invoke_llm_async(req, repair_template=template)
        )

    assert res.status == ResultStatus.DEGRADED
    assert len(calls) == 3
    assert calls[0]["model"] == "baseline-model" and calls[0]["messages"] == original_messages
    assert calls[1]["model"] == "baseline-model" and len(calls[1]["messages"]) == 2
    assert calls[2]["model"] == "backup-model" and calls[2]["messages"] == original_messages
    assert [a.repair_template_id for a in res.attempts] == [None, "confirmation.repair@v1", None]
    assert [a.attempt_kind for a in res.attempts] == [
        AttemptKind.INITIAL,
        AttemptKind.VALIDATION_RETRY,
        AttemptKind.ROUTE_FALLBACK,
    ]


# ── 4. Native adapter uses template instead of generic message ────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_opt_in_repair_template_on_native_adapter_replaces_generic_prompt(mode):
    engine = create_engine()
    adapter = FakeLLMAdapter()
    engine.register_adapter(ProviderId.FAKE.value, adapter)
    template = _sample_template()
    engine.register_repair_template(template)

    adapter.enqueue_response(ScriptedResponse(text="not json"))
    adapter.enqueue_response(ScriptedResponse(text=_VALID_CONFIRMATION))
    req = _make_confirmation_request(provider_id=ProviderId.FAKE.value, max_validation_retries=1)

    res = (
        engine.invoke_llm(req, repair_template="confirmation.repair@v1")
        if mode == "sync"
        else await engine.invoke_llm_async(req, repair_template="confirmation.repair@v1")
    )

    assert res.status == ResultStatus.SUCCEEDED
    assert len(adapter.call_history) == 2
    retry_messages = adapter.call_history[1]["kwargs"]["messages"]
    assert len(retry_messages) == 2
    assert "[REPAIR v1 for confirmation.payload]" in retry_messages[1]["content"]
    assert "failed contract validation" not in retry_messages[1]["content"]
    assert res.attempts[1].repair_template_id == "confirmation.repair@v1"


# ── 5. Preflight rejects unknown / mismatched / invalid repair_template ───────

@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize(
    "bad_template",
    [
        "unregistered.template@v1",
        _sample_template(policy_tag="conversation.summary"),  # wrong policy_tag
        12345,  # invalid type
    ],
)
async def test_invalid_repair_template_fails_preflight_with_zero_attempts(mode, bad_template):
    engine = create_engine()
    adapter = FakeLLMAdapter()
    engine.register_adapter(ProviderId.FAKE.value, adapter)
    adapter.enqueue_response(ScriptedResponse(text=_VALID_CONFIRMATION))
    req = _make_confirmation_request(provider_id=ProviderId.FAKE.value)

    ledger = llm_usage.UsageLedger()
    token = llm_usage.push_ledger(ledger)
    try:
        res = (
            engine.invoke_llm(req, repair_template=bad_template)  # type: ignore[arg-type]
            if mode == "sync"
            else await engine.invoke_llm_async(req, repair_template=bad_template)  # type: ignore[arg-type]
        )
    finally:
        llm_usage.reset_ledger(token)

    assert res.status == ResultStatus.FAILED
    assert len(res.attempts) == 0
    assert len(adapter.call_history) == 0
    assert len(ledger.events) == 0
    assert res.usage.cost_usd == 0.0
    assert res.error is not None
    assert res.error.code == GatewayErrorCode.INVALID_REQUEST.value
    assert res.error.error_class == ErrorClass.REQUEST.value


# ── 6. Crashing or malformed template builder falls back safely to original ───

@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("kind", ["raises", "empty", "bad_role"])
async def test_faulty_repair_template_builder_falls_back_to_original_prompt(mode, kind):
    engine = create_engine()
    engine.register_adapter(LEGACY_PROVIDER_ID, LegacyClientDispatcher())

    def builder(request: LLMRequestV1, safe_errors: Sequence[str]) -> Any:
        if kind == "raises":
            raise RuntimeError("template bug")
        if kind == "empty":
            return []
        return [{"role": "tool", "content": "invalid role"}]

    bad_tpl = RepairTemplateV1(template_id="broken.repair", version="v1", build_messages=builder)
    client, calls = _make_legacy_client(mode, [_sdk_reply("not json"), _sdk_reply(_VALID_CONFIRMATION)])
    original_messages = [{"role": "user", "content": "Confirm user preferences."}]
    wire = {"model": "baseline-model", "messages": list(original_messages)}
    req = _make_confirmation_request(provider_id=LEGACY_PROVIDER_ID, max_validation_retries=1)

    with bind_legacy_adapter(LegacyClientAdapter(client, wire)):
        res = (
            engine.invoke_llm(req, repair_template=bad_tpl)
            if mode == "sync"
            else await engine.invoke_llm_async(req, repair_template=bad_tpl)
        )

    assert res.status == ResultStatus.SUCCEEDED
    assert len(calls) == 2
    assert calls[0]["messages"] == original_messages
    assert calls[1]["messages"] == original_messages
    assert res.attempts[1].repair_template_id is None


# ── 7. Sanitization bounds error count, length, and control characters ────────

def test_sanitize_validation_errors_bounds_and_cleans_text():
    raw = [
        "  First\n\terror\x00with\tcontrols  ",
        "x" * 250,
        "",
        "   ",
        "Third error",
        "Fourth error should be dropped",
    ]
    cleaned = sanitize_validation_errors(raw, max_items=3, max_chars=40)
    assert len(cleaned) == 3
    assert cleaned[0] == "First error with controls"
    assert len(cleaned[1]) == 40 and cleaned[1].endswith("...")
    assert cleaned[2] == "Third error"
