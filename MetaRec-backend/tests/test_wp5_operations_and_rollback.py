"""Unit and acceptance tests for WP5 S2 W11-13 Operations, Kill Switch, and Rollback Demo."""

from __future__ import annotations

import os
import sys
import pytest

BACKEND_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BACKEND_ROOT not in sys.path:
    sys.path.insert(0, BACKEND_ROOT)

from llm_gateway import (
    BudgetConfigV1,
    FakeClock,
    FakeLLMAdapter,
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
    build_summary_safety_context,
    create_engine,
    disable_tag_enrollment,
    enable_tag_enrollment,
    get_kill_switch_reason,
    is_kill_switch_active,
    reset_enrolled_tags,
    reset_kill_switch,
    set_kill_switch,
)
from llm_gateway.adapters.fake import ScriptedResponse
from llm_gateway.constants import POLICY_TAG_CONVERSATION_SUMMARY
from llm_gateway.kill_switch import KillSwitchManager
from llm_usage import UsageLedger, push_ledger, reset_ledger
from scripts.demo_wp5_rollback import run_offline_rollback_demo

pytestmark = pytest.mark.backend_unit


def test_kill_switch_env_var_initialization_and_reset(monkeypatch):
    """LLM_GATEWAY_KILL_SWITCH and LLM_GATEWAY_KILL_SWITCH_REASON configure startup rollback cleanly."""
    monkeypatch.setenv("LLM_GATEWAY_KILL_SWITCH", "true")
    monkeypatch.setenv("LLM_GATEWAY_KILL_SWITCH_REASON", "INC-ENV-99: startup baseline freeze")

    mgr = KillSwitchManager()
    assert mgr.is_active() is True
    assert mgr.get_reason() == "INC-ENV-99: startup baseline freeze"

    # Global reset_kill_switch() picks up env state and resets cleanly when cleared
    try:
        reset_kill_switch()
        assert is_kill_switch_active() is True
        assert get_kill_switch_reason() == "INC-ENV-99: startup baseline freeze"

        monkeypatch.setenv("LLM_GATEWAY_KILL_SWITCH", "false")
        monkeypatch.delenv("LLM_GATEWAY_KILL_SWITCH_REASON", raising=False)
        reset_kill_switch()
        assert is_kill_switch_active() is False
        assert get_kill_switch_reason() is None
    finally:
        monkeypatch.delenv("LLM_GATEWAY_KILL_SWITCH", raising=False)
        monkeypatch.delenv("LLM_GATEWAY_KILL_SWITCH_REASON", raising=False)
        reset_kill_switch()


def test_offline_rollback_demo_passes_all_six_scenarios():
    """Reproducible rollback demo must pass all 6 scenarios with exact ledger reconciliation."""
    transcript = run_offline_rollback_demo(verbose=False)

    assert transcript["mode"] == "offline_deterministic"
    assert transcript["all_passed"] is True
    assert len(transcript["scenarios"]) == 6
    for sc in transcript["scenarios"]:
        assert sc["passed"] is True, f"Scenario failed: {sc}"

    audit = transcript["ledger_audit"]
    assert audit["ledger_events"] == audit["total_physical_attempts"]
    assert audit["ledger_events"] >= 15
    assert "cheap" in audit["totals_by_leg"]
    assert "baseline" in audit["totals_by_leg"]
    assert "fallback" in audit["totals_by_leg"]
    assert "fake_provider" in audit["totals_by_provider"]
    assert "backup_provider" in audit["totals_by_provider"]

    # Demo must always leave global kill switch & enrollment cleanly restored
    assert is_kill_switch_active() is False


@pytest.mark.asyncio
async def test_async_rollback_parity_across_tag_disenrollment_and_kill_switch():
    """Async invocation path enforces identical Level 1 and Level 3 rollback semantics as sync."""
    clock = FakeClock(initial_utc=1_760_000_000.0, initial_monotonic=500.0)
    engine = create_engine(clock=clock)
    adapter = FakeLLMAdapter()
    engine.register_adapter("fake_provider", adapter)

    def _req(req_id: str) -> LLMRequestV1:
        ctx = build_summary_safety_context(
            [{"role": "user", "content": "Sci-fi fan", "metadata": {"domain": "movie"}}],
            now_utc=clock.time(),
        )
        return LLMRequestV1(
            request_id=req_id,
            policy_tag=POLICY_TAG_CONVERSATION_SUMMARY,
            messages=[MessageV1(role=RequestRole.USER, content="Summarize")],
            generation=GenerationConfigV1(temperature=0.2, max_output_tokens=64),
            response_contract=ResponseContractV1(kind=ResponseKind.TEXT),
            routing_policy=RoutingPolicyV1(
                mode=RoutingMode.CHEAP_FIRST,
                cheap_route=RouteV1(provider_id="fake_provider", model_id="fake-fast", policy_leg=PolicyLeg.CHEAP),
                baseline_route=RouteV1(provider_id="fake_provider", model_id="fake-strong", policy_leg=PolicyLeg.BASELINE),
                allowed_provider_ids=["fake_provider"],
            ),
            budget=BudgetConfigV1(deadline_ms=5000, max_physical_attempts=2, max_cost_usd=0.05),
            policy_context=PolicyContextV1(**ctx),
        )

    ledger = UsageLedger()
    token = push_ledger(ledger)
    try:
        set_kill_switch(False)
        enable_tag_enrollment(POLICY_TAG_CONVERSATION_SUMMARY)

        # 1. Normal async cheap_first
        adapter.enqueue_response(ScriptedResponse(text="cheap async", prompt_tokens=20, completion_tokens=5))
        r1 = await engine.invoke_llm_async(_req("async-rb-1"))
        assert r1.status == ResultStatus.SUCCEEDED
        assert r1.selected_route is not None and r1.selected_route.policy_leg == PolicyLeg.CHEAP

        # 2. Level 1 async disenrollment
        disable_tag_enrollment(POLICY_TAG_CONVERSATION_SUMMARY)
        adapter.enqueue_response(ScriptedResponse(text="baseline disenrolled async", prompt_tokens=20, completion_tokens=5))
        r2 = await engine.invoke_llm_async(_req("async-rb-2"))
        assert r2.status == ResultStatus.SUCCEEDED
        assert r2.selected_route is not None and r2.selected_route.policy_leg == PolicyLeg.BASELINE

        # 3. Level 3 async kill switch (even after re-enrolling tag)
        enable_tag_enrollment(POLICY_TAG_CONVERSATION_SUMMARY)
        set_kill_switch(True, reason="async emergency rollback")
        adapter.enqueue_response(ScriptedResponse(text="baseline kill-switch async", prompt_tokens=20, completion_tokens=5))
        r3 = await engine.invoke_llm_async(_req("async-rb-3"))
        assert r3.status == ResultStatus.SUCCEEDED
        assert r3.selected_route is not None and r3.selected_route.policy_leg == PolicyLeg.BASELINE

        # 4. Recovery
        set_kill_switch(False)
        adapter.enqueue_response(ScriptedResponse(text="resumed cheap async", prompt_tokens=20, completion_tokens=5))
        r4 = await engine.invoke_llm_async(_req("async-rb-4"))
        assert r4.status == ResultStatus.SUCCEEDED
        assert r4.selected_route is not None and r4.selected_route.policy_leg == PolicyLeg.CHEAP

        assert len(ledger.events) == 4
        assert ledger.totals_by_leg()["cheap"]["attempts"] == 2
        assert ledger.totals_by_leg()["baseline"]["attempts"] == 2
    finally:
        reset_ledger(token)
        reset_kill_switch()
        reset_enrolled_tags()
