"""Exercise confirmation enrollment through the real gateway with a fake SDK."""

import json
from copy import deepcopy
from types import SimpleNamespace

import httpx
import pytest
from openai import APITimeoutError, BadRequestError

import llm_service
import llm_usage
from llm_gateway import kill_switch, legacy_shim, validation
from llm_gateway.contracts import AttemptKind, PolicyLeg, ResultStatus, ValidationGateStatus
from llm_gateway.errors import ProviderError
from llm_gateway.safety_context import build_confirmation_safety_context
from llm_gateway.validation import hook as wp5_hook

pytestmark = [pytest.mark.backend_unit, pytest.mark.asyncio]

VALID = '{"message":"Confirm your product search?"}'


def sdk_reply(text, *, usage=(5, 2, 7)):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=(
            SimpleNamespace(prompt_tokens=usage[0], completion_tokens=usage[1], total_tokens=usage[2])
            if usage is not None
            else None
        ),
    )


def sdk_error():
    body = {"param": "response_format", "code": "invalid_parameter", "message": "Invalid parameter value."}
    req = httpx.Request("POST", "https://provider.invalid/v1/chat/completions")
    return BadRequestError(body["message"], response=httpx.Response(400, request=req), body=body)


def action(label, key="use_case", action_id=None):
    result = {"label": label, "value": label.lower(), "preference_patch": {key: label.lower()}}
    if action_id is not None:
        result["id"] = action_id
    return result


@pytest.fixture
def enrollment(monkeypatch):
    monkeypatch.setattr(legacy_shim, "_ENGINE", None)
    monkeypatch.setattr(kill_switch, "_GLOBAL_KILL_SWITCH", kill_switch.KillSwitchManager())
    monkeypatch.setenv("LLM_SDK_MAX_RETRIES", "0")
    monkeypatch.setenv("LLM_GATEWAY_ENROLLED_TAGS", "confirmation.payload")
    monkeypatch.setenv("LLM_MAX_FORMAT_RETRIES", "2")
    monkeypatch.setenv("LLM_TEXT_MAX_TOKENS", "1024")
    monkeypatch.delenv("LLM_CHEAP_MODEL", raising=False)
    engine = legacy_shim.get_legacy_shim_engine()
    real_invoke = engine.invoke_llm_async
    invocations = []
    calls = []
    active_ledger = llm_usage.UsageLedger()

    async def observe(request, **options):
        result = await real_invoke(request, **options)
        invocations.append((request, options, result))
        return result

    monkeypatch.setattr(engine, "invoke_llm_async", observe)

    async def run(outcomes, *, text_only=False, **kwargs):
        remaining = iter(outcomes)

        async def create(**wire):
            calls.append(deepcopy(wire))
            outcome = next(remaining)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        generate = (
            llm_service.generate_confirmation_message if text_only
            else llm_service.generate_confirmation_payload
        )
        token = llm_usage.push_ledger(active_ledger)
        try:
            return await generate(client, "Find a laptop", {}, domain="product", model="baseline", **kwargs)
        finally:
            llm_usage.reset_ledger(token)

    return SimpleNamespace(run=run, calls=calls, invocations=invocations, ledger=active_ledger)


def assert_gateway(enrollment, *, count, status, tokens):
    [(request, options, result)] = enrollment.invocations
    assert len(enrollment.calls) == len(result.attempts) == len(enrollment.ledger.events) == count
    assert result.status == status
    assert (result.output is None) == (status == ResultStatus.FAILED)
    assert result.usage.total_tokens == sum(event.total_tokens for event in enrollment.ledger.events) == tokens
    assert result.usage.cost_usd == pytest.approx(sum(event.cost_usd for event in enrollment.ledger.events))
    assert [event.attempt_id for event in enrollment.ledger.events] == [a.attempt_id for a in result.attempts]
    assert all(event.request_id == request.request_id for event in enrollment.ledger.events)
    return request, options, result


def fallback(language="en"):
    return {"message": llm_service._fallback_confirmation_message(
        llm_service._humanize_domain_label("product", language), "", language
    )}


async def test_registered_confirmation_releases_only_public_payload(enrollment):
    actions = [action("Work", action_id="work"), action("Study", action_id="study")]
    candidate = {"message": "Work or Study?", "quick_actions": actions, "extra": "discard me"}
    payload = await enrollment.run([sdk_reply(json.dumps(candidate))])
    assert payload == {"message": "Work or Study?", "quick_actions": actions}
    request, options, result = assert_gateway(enrollment, count=1, status=ResultStatus.SUCCEEDED, tokens=7)
    assert result.output.json_payload == payload
    contract = request.response_contract
    entry = validation.resolve_response_schema(validation.CONFIRMATION_PAYLOAD_SCHEMA_ID)
    assert request.policy_tag == "confirmation.payload"
    assert contract.schema_id == validation.CONFIRMATION_PAYLOAD_SCHEMA_ID
    assert contract.json_schema == entry.schema()
    assert contract.semantic_validator_id == "confirmation_payload.v1"
    assert contract.validator_inputs == {
        "allowed_preference_patch_keys": sorted(llm_service._allowed_quick_action_keys("product"))
    }
    assert not contract.allow_empty
    assert options["validator_hook"].__module__ == wp5_hook.__name__
    assert options["max_validation_retries"] == 2
    [wire] = enrollment.calls
    assert wire["messages"] == [{"role": "user", "content": llm_service._confirmation_generation_prompt(
        query="Find a laptop", domain="product", domain_label="product", prefs_text="",
        language="en", guide_missing_preferences=False,
    )}]
    assert wire["temperature"] == 0.8 and wire["max_tokens"] == 1024
    assert wire["response_format"] == {"type": "json_object"}


@pytest.mark.parametrize("language", ["en", "zh", "fr"])
async def test_normalizes_ids_labels_and_missing_message_in_existing_language(enrollment, language):
    labels = ("工作", "学习", "游戏") if language == "zh" else ("Straße", "Study", "Gaming")
    raw = [
        action(labels[0], action_id="x" * 90),
        action(labels[0].upper(), action_id="ignored-duplicate"),
        action(labels[1], action_id="x" * 90),
        action(labels[2]),
        action("Unknown", "unknown"),
    ]
    payload = await enrollment.run([sdk_reply(json.dumps({"quick_actions": raw}))], language=language)
    assert payload["message"].startswith(fallback(language)["message"])
    assert all(label in payload["message"] for label in labels)
    assert ("Would you prefer" in payload["message"]) == (language != "zh")
    assert [item["label"] for item in payload["quick_actions"]] == list(labels)
    ids = [item["id"] for item in payload["quick_actions"]]
    assert len(set(ids)) == 3 and max(map(len, ids)) <= 66
    assert ids[2].startswith("use_case_")
    assert_gateway(enrollment, count=1, status=ResultStatus.SUCCEEDED, tokens=7)


@pytest.mark.parametrize("actions", [
    [action("Study"), action("Portable", "category")],
    [action("Study"), action("Anywhere", "unknown")],
    [None, ["invalid"], {"label": "No patch"}, action("Any", action_id="no-meaning")],
], ids=["mixed-dimensions", "one-valid-choice", "malformed-actions"])
async def test_unsafe_action_sets_drop_without_losing_valid_message(enrollment, actions):
    payload = await enrollment.run([sdk_reply(json.dumps({"message": "Confirm?", "quick_actions": actions}))])
    assert payload == {"message": "Confirm?"}
    assert_gateway(enrollment, count=1, status=ResultStatus.SUCCEEDED, tokens=7)


@pytest.mark.parametrize("text", [VALID, f"```json\n{VALID}\n```"])
async def test_accepts_json_and_gateway_stripped_fences(enrollment, text):
    assert await enrollment.run([sdk_reply(text)]) == json.loads(VALID)
    assert_gateway(enrollment, count=1, status=ResultStatus.SUCCEEDED, tokens=7)


@pytest.mark.parametrize(
    ("text", "parse_status"),
    [(text, ValidationGateStatus.FAILED) for text in (
        "{", "plain text", "NaN", "Infinity", "-Infinity", '{"message":"ok","extra":[NaN]}',
    )] + [(text, ValidationGateStatus.PASSED) for text in ("[]", "null", '"text"', "1", "true")],
)
async def test_rejects_invalid_json_candidates_without_release(enrollment, text, parse_status):
    assert await enrollment.run([sdk_reply(text)], max_text_retries=0) == fallback()
    _, options, result = assert_gateway(enrollment, count=1, status=ResultStatus.FAILED, tokens=7)
    assert options["max_validation_retries"] == 0
    summary = result.attempts[0].validation_summary
    assert summary.json_parse == parse_status
    if parse_status == ValidationGateStatus.PASSED:
        assert summary.json_schema == ValidationGateStatus.FAILED


@pytest.mark.parametrize("defect", ["unreferenced", "duplicate-id", "duplicate-label", "mixed-dimensions"])
async def test_semantic_gate_blocks_invalid_canonical_payload(enrollment, monkeypatch, defect):
    # Inject a canonical-shaped candidate to isolate semantic validation from normalization repairs.
    actions = [action("Work", action_id="work"), action("Study", action_id="study")]
    message = "Work or Study?"
    if defect == "unreferenced":
        message = "Which choice?"
    elif defect == "duplicate-id":
        actions[1]["id"] = "work"
    elif defect == "duplicate-label":
        actions[1]["label"] = "wOrK"
    else:
        other = next(key for key in sorted(llm_service._allowed_quick_action_keys("product")) if key != "use_case")
        actions[1]["preference_patch"] = {other: "study"}
    monkeypatch.setattr(wp5_hook, "normalize_confirmation_payload",
                        lambda *args, **kwargs: {"message": message, "quick_actions": actions})
    assert await enrollment.run([sdk_reply(VALID)], max_text_retries=0) == fallback()
    _, _, result = assert_gateway(enrollment, count=1, status=ResultStatus.FAILED, tokens=7)
    summary = result.attempts[0].validation_summary
    assert summary.json_parse == summary.json_schema == ValidationGateStatus.PASSED
    assert summary.semantic == ValidationGateStatus.FAILED


async def test_unknown_schema_stops_before_provider(enrollment, monkeypatch):
    entry = validation.resolve_response_schema(validation.CONFIRMATION_PAYLOAD_SCHEMA_ID)
    monkeypatch.setattr(validation, "CONFIRMATION_PAYLOAD_SCHEMA_ID", "confirmation.unknown.v1")
    monkeypatch.setattr(validation, "resolve_response_schema", lambda _: entry)
    assert await enrollment.run([]) == fallback()
    _, _, result = assert_gateway(enrollment, count=0, status=ResultStatus.FAILED, tokens=0)
    assert result.selected_route is None
    assert result.error.code == "unknown_schema"
    assert result.error.error_class == "request" and not result.error.retryable


@pytest.mark.parametrize(
    ("outcomes", "retries", "kinds", "succeeds", "tokens"),
    [
        ([sdk_error, lambda: sdk_reply(VALID)], 0, ["initial", "compatibility_retry"], True, 7),
        ([lambda: sdk_reply("bad"), lambda: sdk_reply(VALID)], 1, ["initial", "validation_retry"], True, 14),
        ([lambda: sdk_reply("bad"), lambda: sdk_reply("still bad"), lambda: sdk_reply(VALID)], 2,
         ["initial", "validation_retry", "validation_retry"], True, 21),
        ([sdk_error, lambda: sdk_reply("bad"), lambda: sdk_reply(VALID)], 1,
         ["initial", "compatibility_retry", "validation_retry"], True, 14),
        ([sdk_error, lambda: sdk_reply("bad"), lambda: sdk_reply("still bad")], 50,
         ["initial", "compatibility_retry", "validation_retry"], False, 14),
    ],
    ids=["compatibility-only", "one-recovery", "two-recoveries", "combined", "budget-exhausted"],
)
async def test_gateway_owns_retry_order_and_preserves_prepared_prompt(
    enrollment, outcomes, retries, kinds, succeeds, tokens
):
    payload = await enrollment.run([outcome() for outcome in outcomes], max_text_retries=retries)
    assert payload == (json.loads(VALID) if succeeds else fallback())
    request, options, result = assert_gateway(
        enrollment, count=len(kinds), status=ResultStatus.SUCCEEDED if succeeds else ResultStatus.FAILED,
        tokens=tokens,
    )
    assert options["max_validation_retries"] == retries
    assert request.budget.max_physical_attempts == 3
    assert [attempt.attempt_kind.value for attempt in result.attempts] == kinds
    first = enrollment.calls[0]
    unchanged = {key: value for key, value in first.items() if key != "response_format"}
    for wire in enrollment.calls[1:]:
        assert wire == (unchanged if kinds[1] == "compatibility_retry" else first)
    if kinds[1] == "compatibility_retry":
        assert not result.attempts[0].is_usage_reported
        assert enrollment.ledger.events[0].total_tokens == 0
    if not succeeds:
        assert result.error.code == "attempt_budget_exhausted"


@pytest.mark.parametrize("reported", [False, True])
async def test_provider_failure_preserves_fallback_and_available_usage(enrollment, reported):
    error = ProviderError("provider_4xx", "fake provider failure", retryable=False)
    if reported:
        error.prompt_tokens = 75
    assert await enrollment.run([error], language="zh") == fallback("zh")
    _, _, result = assert_gateway(enrollment, count=1, status=ResultStatus.FAILED, tokens=75 if reported else 0)
    [event] = enrollment.ledger.events
    assert event.is_usage_reported is reported
    assert result.attempts[0].is_usage_reported is reported
    assert result.attempts[0].total_tokens == (75 if reported else None)


@pytest.mark.parametrize("token_cap", [50, 100])
async def test_failed_cheap_attempt_usage_gates_baseline_and_aggregates(enrollment, monkeypatch, token_cap):
    monkeypatch.setenv("LLM_CHEAP_MODEL", "cheap")
    make_request = legacy_shim.build_legacy_request

    def with_token_budget(*args, **kwargs):
        request = make_request(*args, **kwargs)
        budget = request.budget.model_copy(update={"max_total_tokens": token_cap})
        return request.model_copy(update={"budget": budget})

    monkeypatch.setattr(legacy_shim, "build_legacy_request", with_token_budget)
    failure = ProviderError("provider_4xx", "fake provider failure", retryable=False)
    failure.prompt_tokens = 75
    ctx = build_confirmation_safety_context({"mode": "single_domain", "domain": "product"})
    succeeds = token_cap == 100
    assert await enrollment.run(
        [failure, sdk_reply(VALID, usage=(5, 2, None))], policy_context=ctx
    ) == (json.loads(VALID) if succeeds else fallback())
    _, _, result = assert_gateway(
        enrollment, count=2 if succeeds else 1, status=ResultStatus.DEGRADED if succeeds else ResultStatus.FAILED,
        tokens=82 if succeeds else 75,
    )
    assert [wire["model"] for wire in enrollment.calls] == (["cheap", "baseline"] if succeeds else ["cheap"])
    if succeeds:
        assert result.selected_route.policy_leg == PolicyLeg.BASELINE
        assert result.attempts[1].total_tokens == 7
    else:
        assert result.error.code == "token_budget_exhausted"


async def test_unexpected_hook_exception_is_bounded_and_fails_closed(enrollment, monkeypatch):
    def factory(**kwargs):
        def throws(*args):
            raise RuntimeError("unexpected validation exception")
        return throws

    monkeypatch.setattr(validation, "create_wp5_external_validation_hook", factory)
    assert await enrollment.run([sdk_reply(VALID), sdk_reply(VALID)], max_text_retries=1) == fallback()
    _, _, result = assert_gateway(enrollment, count=1, status=ResultStatus.FAILED, tokens=7)
    assert result.error is not None
    assert result.error.code == "validator_error"
    assert result.error.error_class == "internal"
    assert result.error.retryable is False
    assert "unexpected validation exception" not in result.error.message


@pytest.mark.parametrize("scenario", [
    "missing", "eligible", "invalid", "wrong-producer", "unknown-version", "itinerary", "multi-domain",
    "cheap-disabled", "kill-switch",
])
async def test_routes_using_only_authoritative_context(enrollment, monkeypatch, scenario):
    if scenario != "cheap-disabled":
        monkeypatch.setenv("LLM_CHEAP_MODEL", "cheap")
    if scenario == "kill-switch":
        kill_switch.set_kill_switch(True)
    ctx = build_confirmation_safety_context({"mode": "single_domain", "domain": "product"})
    updates = {
        "invalid": {"contains_itinerary_state": "false"}, "wrong-producer": {"producer_id": "summary_safety_context.v1"},
        "unknown-version": {"context_version": "0.0.0"}, "itinerary": {"contains_itinerary_state": True},
        "multi-domain": {"request_mode": "multi_domain"},
    }
    options = {} if scenario == "missing" else {"policy_context": dict(ctx, **updates.get(scenario, {}))}
    assert await enrollment.run([sdk_reply(VALID)], **options) == json.loads(VALID)
    request, _, result = assert_gateway(enrollment, count=1, status=ResultStatus.SUCCEEDED, tokens=7)
    assert request.policy_tag == "confirmation.payload"
    assert result.selected_route.policy_leg == (PolicyLeg.CHEAP if scenario == "eligible" else PolicyLeg.BASELINE)
    assert enrollment.calls[0]["model"] == ("cheap" if scenario == "eligible" else "baseline")


async def test_text_wrapper_and_missing_usage_remain_compatible(enrollment):
    assert await enrollment.run([sdk_reply(VALID, usage=None)], text_only=True) == json.loads(VALID)["message"]
    _, _, result = assert_gateway(enrollment, count=1, status=ResultStatus.SUCCEEDED, tokens=0)
    assert not result.attempts[0].is_usage_reported
    assert not enrollment.ledger.events[0].is_usage_reported


async def test_missing_draft7_rejects_before_any_provider_call(enrollment, monkeypatch):
    monkeypatch.setattr(validation.preflight, "_DRAFT7_VALIDATOR_CLASS", None)
    assert await enrollment.run([]) == fallback()
    _, _, result = assert_gateway(enrollment, count=0, status=ResultStatus.FAILED, tokens=0)
    assert result.error.code == "invalid_request"
    assert result.error.details["preflight_issue_code"] == "validation_dependency_unavailable"


async def test_transport_recovery_does_not_consume_validation_allowance(enrollment, monkeypatch):
    monkeypatch.setenv("LLM_SDK_MAX_RETRIES", "1")
    engine = legacy_shim.get_legacy_shim_engine()
    monkeypatch.setattr(engine, "_jitter_fn", lambda _: 0.0)
    req = httpx.Request("POST", "https://provider.invalid/v1/chat/completions")
    timeout = APITimeoutError(request=req)
    assert await enrollment.run(
        [timeout, sdk_reply("bad"), sdk_reply(VALID)], max_text_retries=1
    ) == json.loads(VALID)
    _, _, result = assert_gateway(enrollment, count=3, status=ResultStatus.SUCCEEDED, tokens=14)
    assert [item.attempt_kind for item in result.attempts] == [
        AttemptKind.INITIAL, AttemptKind.TRANSPORT_RETRY, AttemptKind.VALIDATION_RETRY,
    ]
    assert not result.attempts[0].is_usage_reported
    assert enrollment.calls[0] == enrollment.calls[1] == enrollment.calls[2]
