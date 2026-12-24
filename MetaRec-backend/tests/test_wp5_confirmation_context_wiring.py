"""Tests for upstream confirmation_context.v1 safety-context wiring (#1)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

import llm_usage
from conftest import make_service
from llm_gateway import kill_switch, safety_context
from llm_gateway.constants import PRODUCER_ID_CONFIRMATION_CONTEXT
from llm_gateway.contracts import PolicyLeg, RequestMode

pytestmark = pytest.mark.backend_unit

_VALID_CONFIRMATION = json.dumps({"message": "Looking for a relaxing playlist. Is that correct?"})
_BAD_SEMANTIC_CONFIRMATION = json.dumps(
    {
        "message": "Pick an option.",
        "quick_actions": [
            {
                "id": "a1",
                "label": "A",
                "value": "a",
                "preference_patch": {"unknown_forbidden_key": "x"},
            }
        ],
    }
)


def _make_recording_client(replies: List[str]):
    calls: List[Dict[str, Any]] = []
    queue = list(replies)

    async def create(**kwargs: Any) -> Any:
        calls.append(dict(kwargs))
        content = queue.pop(0)
        return SimpleNamespace(
            id=f"chatcmpl-{len(calls)}",
            choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=None))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return client, calls


@pytest.fixture(autouse=True)
def _reset_gateway_controls():
    kill_switch.reset_kill_switch()
    kill_switch.reset_enrolled_tags()
    yield
    kill_switch.reset_kill_switch()
    kill_switch.reset_enrolled_tags()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "route, domain, itinerary_mode, expected_model, expected_leg",
    [
        ({"mode": "single_domain", "domain": "music"}, "music", False, "cheap-model", PolicyLeg.CHEAP.value),
        ({"mode": "multi_domain", "domain": "music"}, "music", False, "baseline-model", PolicyLeg.BASELINE.value),
        ({"mode": "domain_error", "domain": "music"}, "music", False, "baseline-model", PolicyLeg.BASELINE.value),
        ({"mode": "itinerary", "domain": "itinerary"}, "itinerary", False, "baseline-model", PolicyLeg.BASELINE.value),
        ({"mode": "single_domain", "domain": "music"}, "music", True, "baseline-model", PolicyLeg.BASELINE.value),
        ({"mode": "single_domain", "execution_domain": "itinerary"}, "music", False, "baseline-model", PolicyLeg.BASELINE.value),
        ({"mode": "single_domain", "domain": "music"}, "itinerary", False, "baseline-model", PolicyLeg.BASELINE.value),
        (None, "music", False, "baseline-model", PolicyLeg.BASELINE.value),
        ({"mode": "unexpected_mode", "domain": "music"}, "music", False, "baseline-model", PolicyLeg.BASELINE.value),
    ],
)
async def test_service_create_confirmation_payload_routes_by_authoritative_context(
    monkeypatch, route, domain, itinerary_mode, expected_model, expected_leg
):
    monkeypatch.setenv("LLM_CHEAP_MODEL", "cheap-model")
    service, _ = make_service([])
    client, calls = _make_recording_client([_VALID_CONFIRMATION])
    service.async_client = client
    service.llm_model = "baseline-model"

    ledger = llm_usage.UsageLedger()
    token = llm_usage.push_ledger(ledger)
    try:
        payload = await service._create_confirmation_payload(
            "Find relaxing music",
            {"mood": "relaxing"},
            user_id="user-1",
            domain=domain,
            route=route,
            itinerary_mode=itinerary_mode,
        )
    finally:
        llm_usage.reset_ledger(token)

    assert payload["needs_confirmation"] is True
    assert payload["message"] == "Looking for a relaxing playlist. Is that correct?"
    assert len(calls) == 1
    assert calls[0]["model"] == expected_model
    assert len(ledger.events) == 1
    assert ledger.events[0].policy_tag == "confirmation.payload"
    assert ledger.events[0].policy_leg == expected_leg


@pytest.mark.asyncio
async def test_service_confirmation_builder_exception_fails_closed_to_baseline(monkeypatch):
    monkeypatch.setenv("LLM_CHEAP_MODEL", "cheap-model")
    service, _ = make_service([])
    client, calls = _make_recording_client([_VALID_CONFIRMATION])
    service.async_client = client
    service.llm_model = "baseline-model"

    def exploding_builder(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        raise RuntimeError("context builder broken")

    monkeypatch.setattr(safety_context, "build_confirmation_safety_context", exploding_builder)

    ledger = llm_usage.UsageLedger()
    token = llm_usage.push_ledger(ledger)
    try:
        payload = await service._create_confirmation_payload(
            "Find relaxing music",
            {"mood": "relaxing"},
            user_id="user-1",
            domain="music",
            route={"mode": "single_domain", "domain": "music"},
        )
    finally:
        llm_usage.reset_ledger(token)

    assert payload["message"] == "Looking for a relaxing playlist. Is that correct?"
    assert len(calls) == 1
    assert calls[0]["model"] == "baseline-model"
    assert ledger.events[0].policy_leg == PolicyLeg.BASELINE.value


@pytest.mark.asyncio
async def test_service_confirmation_kill_switch_overrides_single_domain_to_baseline(monkeypatch):
    monkeypatch.setenv("LLM_CHEAP_MODEL", "cheap-model")
    kill_switch.set_kill_switch(True, reason="incident-rollback")
    service, _ = make_service([])
    client, calls = _make_recording_client([_VALID_CONFIRMATION])
    service.async_client = client
    service.llm_model = "baseline-model"

    await service._create_confirmation_payload(
        "Find relaxing music",
        {"mood": "relaxing"},
        user_id="user-1",
        domain="music",
        route={"mode": "single_domain", "domain": "music"},
    )

    assert len(calls) == 1
    assert calls[0]["model"] == "baseline-model"


@pytest.mark.asyncio
async def test_service_confirmation_cheap_failure_escalates_to_baseline(monkeypatch):
    monkeypatch.setenv("LLM_CHEAP_MODEL", "cheap-model")
    service, _ = make_service([])
    # Attempt 1 on cheap model returns invalid JSON; after validation retries exhaust on cheap
    # (or fail), gateway escalates to baseline-model.
    client, calls = _make_recording_client(["not valid json", _VALID_CONFIRMATION])
    service.async_client = client
    service.llm_model = "baseline-model"
    service.llm_max_format_retries = 0

    ledger = llm_usage.UsageLedger()
    token = llm_usage.push_ledger(ledger)
    try:
        payload = await service._create_confirmation_payload(
            "Find relaxing music",
            {"mood": "relaxing"},
            user_id="user-1",
            domain="music",
            route={"mode": "single_domain", "domain": "music"},
        )
    finally:
        llm_usage.reset_ledger(token)

    assert payload["message"] == "Looking for a relaxing playlist. Is that correct?"
    assert [c["model"] for c in calls] == ["cheap-model", "baseline-model"]
    assert [e.policy_leg for e in ledger.events] == [PolicyLeg.CHEAP.value, PolicyLeg.BASELINE.value]


@pytest.mark.asyncio
async def test_orchestrator_round1_and_refine_pass_route_into_confirmation(monkeypatch):
    monkeypatch.setenv("LLM_CHEAP_MODEL", "cheap-model")
    import business_repositories

    async def _no_persisted_conversation(*args: Any, **kwargs: Any) -> None:
        return None

    monkeypatch.setattr(
        business_repositories.conversation_repository,
        "get_full_conversation",
        _no_persisted_conversation,
    )

    recorded_events: List[Any] = []

    class _FakeUsageRepo:
        async def record_events(self, *, user_id=None, conversation_id=None, task_id=None, events=()):
            recorded_events.extend(events)

    monkeypatch.setattr(business_repositories, "usage_repository", _FakeUsageRepo())

    music_intent = json.dumps(
        {
            "intent": "query",
            "reply": "Got it!",
            "confidence": 0.95,
            "preferences": {"domain": "music", "mood": "relaxing"},
        }
    )
    reject_intent = json.dumps(
        {
            "intent": "confirmation_no",
            "reply": "Sure, updating!",
            "confidence": 0.95,
            "preferences": {"domain": "music", "mood": "upbeat"},
        }
    )
    confirm_round1 = json.dumps({"message": "Looking for relaxing music. Is that right?"})
    confirm_refine = json.dumps({"message": "Updated to upbeat music. Is that right?"})

    service, _ = make_service([])
    client, calls = _make_recording_client([music_intent, confirm_round1, reject_intent, confirm_refine])
    service.async_client = client
    service.llm_model = "baseline-model"

    captured_contexts: List[Dict[str, Any]] = []
    orig_create = service._create_confirmation_payload

    async def spy_create(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        captured_contexts.append({"route": kwargs.get("route"), "itinerary_mode": kwargs.get("itinerary_mode")})
        return await orig_create(*args, **kwargs)

    monkeypatch.setattr(service, "_create_confirmation_payload", spy_create)

    res1 = await service.handle_user_request_async(
        "Recommend a relaxing music playlist",
        user_id="user-orch-1",
        session_id="sess-orch-1",
        use_online_agent=False,
    )
    assert res1["type"] == "confirmation"

    res2 = await service.handle_user_request_async(
        "Actually make it upbeat instead",
        user_id="user-orch-1",
        session_id="sess-orch-1",
        use_online_agent=False,
        hitl_state=res1.get("hitl_state"),
    )
    assert res2["type"] == "confirmation"

    assert len(captured_contexts) == 2
    assert captured_contexts[0]["route"] is not None
    assert captured_contexts[0]["route"].get("mode") == RequestMode.SINGLE_DOMAIN.value
    assert captured_contexts[1]["route"] is not None
    assert captured_contexts[1]["route"].get("mode") == RequestMode.SINGLE_DOMAIN.value

    # Confirmation calls (calls 2 and 4) must both have been routed to cheap-model;
    # analyze_user_message calls (calls 1 and 3) remain on baseline-model.
    assert [c["model"] for c in calls] == ["baseline-model", "cheap-model", "baseline-model", "cheap-model"]

    confirm_events = [e for e in recorded_events if e.policy_tag == "confirmation.payload"]
    assert len(confirm_events) == 2
    assert all(e.policy_leg == PolicyLeg.CHEAP.value for e in confirm_events)


def test_build_confirmation_safety_context_checks_all_itinerary_domain_fields():
    ctx_exec = safety_context.build_confirmation_safety_context(
        {"mode": "single_domain", "domain": "restaurant", "execution_domain": "itinerary"},
        domain="restaurant",
    )
    assert ctx_exec["contains_itinerary_state"] is True
    assert ctx_exec["request_mode"] == "itinerary"
    assert ctx_exec["producer_id"] == PRODUCER_ID_CONFIRMATION_CONTEXT

    ctx_arg = safety_context.build_confirmation_safety_context(
        {"mode": "single_domain", "domain": "restaurant"},
        domain="itinerary",
    )
    assert ctx_arg["contains_itinerary_state"] is True
    assert ctx_arg["request_mode"] == "itinerary"
