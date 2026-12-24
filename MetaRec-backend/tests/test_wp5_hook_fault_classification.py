"""Tests for terminal ``internal:validator_error`` classification on unexpected validator hook faults."""

from __future__ import annotations

import asyncio
import warnings
from typing import Any

import pytest

import llm_usage
from llm_gateway.adapters.fake import FakeLLMAdapter, ScriptedResponse
from llm_gateway.constants import GatewayErrorCode, ProviderId, SemanticValidatorId
from llm_gateway.contracts import (
    AttemptOutcome,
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
from llm_gateway.engine import create_engine
from llm_gateway.errors import ErrorClass
from llm_gateway.validation import CONFIRMATION_PAYLOAD_SCHEMA_ID, resolve_response_schema

pytestmark = pytest.mark.backend_unit


def _make_request(
    *,
    max_physical_attempts: int = 4,
    max_validation_retries: int = 2,
    with_fallback: bool = True,
    registered_confirmation: bool = False,
) -> LLMRequestV1:
    if registered_confirmation:
        entry = resolve_response_schema(CONFIRMATION_PAYLOAD_SCHEMA_ID)
        assert entry is not None
        contract = ResponseContractV1(
            kind=entry.kind,
            schema_id=CONFIRMATION_PAYLOAD_SCHEMA_ID,
            json_schema=entry.schema(),
            semantic_validator_id=entry.semantic_validator_id,
            validator_inputs={"allowed_preference_patch_keys": ["use_case"]},
            allow_empty=entry.allow_empty,
        )
        policy_tag = "confirmation.payload"
        ctx = PolicyContextV1(
            contains_itinerary_state=False,
            request_mode=RequestMode.SINGLE_DOMAIN,
            producer_id="confirmation_context.v1",
        )
    else:
        contract = ResponseContractV1(
            kind=ResponseKind.JSON,
            schema_id="test.hook_fault.v1",
            json_schema={"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]},
            semantic_validator_id=SemanticValidatorId.NONE.value,
        )
        policy_tag = "test.hook_fault"
        ctx = PolicyContextV1(
            contains_itinerary_state=True,
            request_mode=RequestMode.MULTI_DOMAIN,
            producer_id="confirmation_context.v1",
        )

    fallback_routes = (
        [RouteV1(provider_id=ProviderId.FAKE.value, model_id="fake-backup", policy_leg=PolicyLeg.FALLBACK)]
        if with_fallback
        else []
    )
    return LLMRequestV1(
        request_id="req-hook-fault",
        policy_tag=policy_tag,
        messages=[MessageV1(role=RequestRole.USER, content="Return json")],
        generation=GenerationConfigV1(max_output_tokens=64),
        response_contract=contract,
        routing_policy=RoutingPolicyV1(
            mode=RoutingMode.BASELINE,
            baseline_route=RouteV1(provider_id=ProviderId.FAKE.value, model_id="fake-primary"),
            fallback_routes=fallback_routes,
            allowed_provider_ids=[ProviderId.FAKE.value],
        ),
        budget=BudgetConfigV1(
            deadline_ms=10_000,
            max_physical_attempts=max_physical_attempts,
            max_output_tokens=64,
            max_cost_usd=1.0,
            max_validation_retries=max_validation_retries,
        ),
        policy_context=ctx,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_hook_exception_is_terminal_sanitized_ledgered_and_preserves_breaker(mode):
    engine = create_engine()
    adapter = FakeLLMAdapter()
    engine.register_adapter(ProviderId.FAKE.value, adapter)
    adapter.enqueue_response(ScriptedResponse(text='{"ok": true}', prompt_tokens=11, completion_tokens=5))
    adapter.enqueue_response(ScriptedResponse(text='{"ok": true}', prompt_tokens=11, completion_tokens=5))

    def crashing_hook(request: Any, resp: Any, mapping: Any) -> Any:
        raise ValueError("secret-token=sk-live-DO-NOT-LEAK")

    req = _make_request(max_physical_attempts=4, max_validation_retries=3, with_fallback=True)
    ledger = llm_usage.UsageLedger()
    token = llm_usage.push_ledger(ledger)
    try:
        result = (
            engine.invoke_llm(req, validator_hook=crashing_hook)
            if mode == "sync"
            else await engine.invoke_llm_async(req, validator_hook=crashing_hook)
        )
    finally:
        llm_usage.reset_ledger(token)

    # Exactly one provider call: no repair retry, no fallback route escalation.
    assert result.status == ResultStatus.FAILED
    assert result.output is None
    assert result.selected_route is None
    assert len(result.attempts) == 1
    assert len(adapter.call_history) == 1

    attempt = result.attempts[0]
    assert attempt.outcome == AttemptOutcome.VALIDATION_ERROR
    assert attempt.contract_outcome == AttemptOutcome.RESPONSE_RETURNED
    assert attempt.error_code == GatewayErrorCode.VALIDATOR_ERROR.value
    assert attempt.total_tokens == 16

    assert result.error is not None
    assert result.error.code == GatewayErrorCode.VALIDATOR_ERROR.value
    assert result.error.error_class == ErrorClass.INTERNAL.value
    assert result.error.retryable is False
    assert result.error.last_attempt_id == attempt.attempt_id
    assert result.error.details.get("exception_type") == "ValueError"

    # Raw exception message / secrets must never leak into result or attempt records.
    assert "sk-live-DO-NOT-LEAK" not in result.error.message
    assert "sk-live-DO-NOT-LEAK" not in (attempt.error_message or "")
    assert all("sk-live-DO-NOT-LEAK" not in e for e in (attempt.validation_summary.errors if attempt.validation_summary else []))

    # Single attempt ledgered exactly once; healthy provider's circuit breaker untouched.
    assert len(ledger.events) == 1
    assert ledger.events[0].attempt_id == attempt.attempt_id
    assert ledger.events[0].total_tokens == 16
    assert engine.circuit_breaker._failures == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_hook_invalid_return_type_is_terminal_validator_error(mode):
    engine = create_engine()
    adapter = FakeLLMAdapter()
    engine.register_adapter(ProviderId.FAKE.value, adapter)
    adapter.enqueue_response(ScriptedResponse(text='{"ok": true}', prompt_tokens=10, completion_tokens=4))

    def bad_return_hook(request: Any, resp: Any, mapping: Any) -> Any:
        return 12345  # invalid type

    req = _make_request(max_physical_attempts=3, max_validation_retries=2)
    result = (
        engine.invoke_llm(req, validator_hook=bad_return_hook)
        if mode == "sync"
        else await engine.invoke_llm_async(req, validator_hook=bad_return_hook)
    )

    assert result.status == ResultStatus.FAILED
    assert len(result.attempts) == 1
    assert result.error is not None
    assert result.error.code == GatewayErrorCode.VALIDATOR_ERROR.value
    assert result.error.error_class == ErrorClass.INTERNAL.value
    assert result.error.details.get("exception_type") == "TypeError"


def test_async_hook_in_sync_invoke_closes_coroutine_and_fails_with_validator_error():
    engine = create_engine()
    adapter = FakeLLMAdapter()
    engine.register_adapter(ProviderId.FAKE.value, adapter)
    adapter.enqueue_response(ScriptedResponse(text='{"ok": true}'))

    async def async_hook(request: Any, resp: Any, mapping: Any) -> Any:
        return None

    req = _make_request(max_physical_attempts=2, max_validation_retries=1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        result = engine.invoke_llm(req, validator_hook=async_hook)

    assert result.status == ResultStatus.FAILED
    assert len(result.attempts) == 1
    assert result.error is not None
    assert result.error.code == GatewayErrorCode.VALIDATOR_ERROR.value
    assert result.error.error_class == ErrorClass.INTERNAL.value
    assert not [w for w in caught if "was never awaited" in str(w.message)]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_validator_error_not_masked_by_attempt_budget_of_one(mode):
    engine = create_engine()
    adapter = FakeLLMAdapter()
    engine.register_adapter(ProviderId.FAKE.value, adapter)
    adapter.enqueue_response(ScriptedResponse(text='{"ok": true}'))

    def crashing_hook(request: Any, resp: Any, mapping: Any) -> Any:
        raise RuntimeError("boom")

    req = _make_request(max_physical_attempts=1, max_validation_retries=0, with_fallback=False)
    result = (
        engine.invoke_llm(req, validator_hook=crashing_hook)
        if mode == "sync"
        else await engine.invoke_llm_async(req, validator_hook=crashing_hook)
    )

    assert result.status == ResultStatus.FAILED
    assert result.error is not None
    assert result.error.code == GatewayErrorCode.VALIDATOR_ERROR.value
    assert result.error.error_class == ErrorClass.INTERNAL.value


@pytest.mark.asyncio
async def test_cancelled_error_inside_async_hook_propagates_untouched():
    engine = create_engine()
    adapter = FakeLLMAdapter()
    engine.register_adapter(ProviderId.FAKE.value, adapter)
    adapter.enqueue_response(ScriptedResponse(text='{"ok": true}'))

    async def cancelling_hook(request: Any, resp: Any, mapping: Any) -> Any:
        raise asyncio.CancelledError()

    req = _make_request()
    with pytest.raises(asyncio.CancelledError):
        await engine.invoke_llm_async(req, validator_hook=cancelling_hook)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_registered_contract_hook_crash_classified_as_validator_error(mode, monkeypatch):
    engine = create_engine()
    adapter = FakeLLMAdapter()
    engine.register_adapter(ProviderId.FAKE.value, adapter)
    adapter.enqueue_response(ScriptedResponse(text='{"message": "Confirm?"}'))
    adapter.enqueue_response(ScriptedResponse(text='{"message": "Confirm?"}'))

    from llm_gateway.engine import validation_runner

    def exploding_registered_hook(*args: Any, **kwargs: Any) -> Any:
        raise KeyError("internal_key_secret")

    monkeypatch.setattr(validation_runner, "execute_registered_validation_hook", exploding_registered_hook)
    req = _make_request(max_physical_attempts=3, max_validation_retries=1, registered_confirmation=True)
    result = engine.invoke_llm(req) if mode == "sync" else await engine.invoke_llm_async(req)

    assert result.status == ResultStatus.FAILED
    assert len(result.attempts) == 1
    assert result.error is not None
    assert result.error.code == GatewayErrorCode.VALIDATOR_ERROR.value
    assert result.error.error_class == ErrorClass.INTERNAL.value
    assert "internal_key_secret" not in result.error.message
