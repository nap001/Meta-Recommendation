"""Reproducible WP5 LLM Gateway Rollback & Operational Safety Demo (S2 W11-13).

Demonstrates all three WP5 rollback blast-radius levels plus automatic fail-closed
safety guards, WP7 monotonic tool scoping, structured validation preservation, and
exactly-once UsageLedger accounting:

  1. Normal enrolled cheap_first routing (conversation.summary & confirmation.payload)
  2. Automatic fail-closed baseline routing (itinerary turns & NEVER_CHEAP_ROUTE_TAGS)
  3. Level 1 Rollback — Per-tag disenrollment (conversation.summary -> baseline, confirmation stays cheap)
  4. Level 2 Rollback — Provider outage -> RouteCircuitBreaker OPEN -> zero-waste fallback -> half-open recovery
  5. Level 3 Rollback — Global kill switch -> all traffic forced to baseline while validation, WP7 tool
     scoping, and exactly-once accounting remain strictly active
  6. Controlled recovery + full UsageLedger reconciliation audit

Usage:
    # Offline deterministic demo (zero network calls, <1s, FakeClock + FakeLLMAdapter)
    python scripts/demo_wp5_rollback.py

    # Export structured demo transcript JSON
    python scripts/demo_wp5_rollback.py --output-json reports/wp5_rollback_demo_transcript.json

    # Optional capped live kill-switch demo against a configured cloud provider (groq or gemini)
    python scripts/demo_wp5_rollback.py --live --provider groq --budget-usd 0.01
    python scripts/demo_wp5_rollback.py --live --provider gemini --budget-usd 0.01
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import sys
from typing import Any, Dict, List, Optional

# Ensure MetaRec-backend root is on sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_ROOT = os.path.dirname(SCRIPT_DIR)
if BACKEND_ROOT not in sys.path:
    sys.path.insert(0, BACKEND_ROOT)

from dotenv import find_dotenv, load_dotenv

load_dotenv(os.path.join(BACKEND_ROOT, ".env"))
load_dotenv(find_dotenv())

from llm_gateway import (
    AdapterKind,
    AttemptKind,
    BudgetConfigV1,
    CredentialStatus,
    FakeClock,
    FakeLLMAdapter,
    GenerationConfigV1,
    LLMRequestV1,
    MessageV1,
    ModelLimitV1,
    ModelPriceV1,
    PolicyContextV1,
    PolicyLeg,
    ProviderCapabilityV1,
    ProviderId,
    ProviderRegistry,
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
    build_confirmation_safety_context,
    build_summary_safety_context,
    create_engine,
    disable_tag_enrollment,
    enable_tag_enrollment,
    get_enrolled_tags,
    get_kill_switch_reason,
    invoke_llm,
    is_kill_switch_active,
    reset_enrolled_tags,
    reset_kill_switch,
    set_kill_switch,
)
from llm_gateway.adapters.fake import ScriptedResponse
from llm_gateway.constants import (
    DEFAULT_PRICING_SNAPSHOT_ID,
    POLICY_TAG_CONFIRMATION_PAYLOAD,
    POLICY_TAG_CONVERSATION_SUMMARY,
    POLICY_TAG_GATHER_ACTION,
    POLICY_TAG_ITINERARY_REPAIR,
    SemanticValidatorId,
)
from llm_gateway.errors import TransportError
from llm_gateway.validation import CONFIRMATION_PAYLOAD_SCHEMA_ID, resolve_response_schema
from llm_usage import UsageLedger, push_ledger, reset_ledger


_SUMMARY_JSON_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "required": ["summary"],
    "properties": {"summary": {"type": "string", "minLength": 1}},
    "additionalProperties": False,
}


def _valid_confirmation_json(message: str) -> str:
    return json.dumps({
        "message": message,
        "quick_actions": [
            {"id": "work", "label": "Work", "value": "work", "preference_patch": {"use_case": "work"}},
            {"id": "gaming", "label": "Gaming", "value": "gaming", "preference_patch": {"use_case": "gaming"}},
        ],
    })

_LIVE_PROVIDER_MODELS: Dict[str, tuple[str, str]] = {
    ProviderId.GROQ.value: ("openai/gpt-oss-120b", "openai/gpt-oss-20b"),
    ProviderId.GEMINI.value: ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite"),
    ProviderId.OPENAI.value: ("gpt-6.1-terra", "gpt-6-luna"),
    ProviderId.ANTHROPIC.value: ("claude-sonnet-5-5", "claude-haiku-5-5"),
}


def _build_demo_registry() -> ProviderRegistry:
    registry = ProviderRegistry()
    backup_cap = ProviderCapabilityV1(
        provider_id="backup_provider",
        adapter_kind=AdapterKind.FAKE.value,
        enabled=True,
        credential_status=CredentialStatus.READY.value,
        models=[
            ModelLimitV1(model_id="backup-strong", context_window=128000, max_output_tokens=8192),
        ],
    )
    registry.register_provider(backup_cap)
    snap = registry.get_pricing_snapshot(DEFAULT_PRICING_SNAPSHOT_ID)
    snap.rates["backup_provider:backup-strong"] = ModelPriceV1(
        input_price_per_1m=1.50,
        output_price_per_1m=6.00,
    )
    return registry


def _make_summary_request(
    req_id: str,
    *,
    now_utc: float,
    provider_id: str = "fake_provider",
    baseline_model: str = "fake-strong",
    cheap_model: str = "fake-fast",
    itinerary: bool = False,
    fallback_routes: Optional[List[RouteV1]] = None,
    json_contract: bool = True,
    max_attempts: int = 3,
    max_cost_usd: float = 0.05,
) -> LLMRequestV1:
    if itinerary:
        turns = [
            {
                "role": "user",
                "content": "Plan a 2-day Kyoto itinerary with Arashiyama and Fushimi Inari.",
                "metadata": {"domain": "itinerary", "graph": "itinerary_graph", "itinerary": {"days": 2}},
            }
        ]
    else:
        turns = [
            {
                "role": "user",
                "content": "I enjoy classic sci-fi movies like Blade Runner and Arrival.",
                "metadata": {"domain": "movie"},
            }
        ]
    ctx = build_summary_safety_context(turns, now_utc=now_utc)
    contract = (
        ResponseContractV1(
            kind=ResponseKind.JSON,
            schema_id="demo.summary.v1",
            json_schema=_SUMMARY_JSON_SCHEMA,
        )
        if json_contract
        else ResponseContractV1(kind=ResponseKind.TEXT)
    )
    allowed = [provider_id]
    for fb in fallback_routes or []:
        if fb.provider_id not in allowed:
            allowed.append(fb.provider_id)
    return LLMRequestV1(
        request_id=req_id,
        policy_tag=POLICY_TAG_CONVERSATION_SUMMARY,
        messages=[
            MessageV1(
                role=RequestRole.USER,
                content=(
                    'Summarize the user preferences as JSON {"summary": "..."}'
                    if json_contract
                    else "Summarize in under 12 words: User enjoys classic sci-fi movies."
                ),
            )
        ],
        generation=GenerationConfigV1(temperature=0.2, max_output_tokens=256),
        response_contract=contract,
        routing_policy=RoutingPolicyV1(
            mode=RoutingMode.CHEAP_FIRST,
            cheap_route=RouteV1(provider_id=provider_id, model_id=cheap_model, policy_leg=PolicyLeg.CHEAP),
            baseline_route=RouteV1(provider_id=provider_id, model_id=baseline_model, policy_leg=PolicyLeg.BASELINE),
            fallback_routes=fallback_routes or [],
            allowed_provider_ids=allowed,
        ),
        budget=BudgetConfigV1(
            deadline_ms=15000,
            max_physical_attempts=max_attempts,
            max_output_tokens=256,
            max_cost_usd=max_cost_usd,
        ),
        pricing_snapshot_id=DEFAULT_PRICING_SNAPSHOT_ID,
        policy_context=PolicyContextV1(**ctx),
    )


def _make_confirmation_request(req_id: str, *, now_utc: float) -> LLMRequestV1:
    schema_entry = resolve_response_schema(CONFIRMATION_PAYLOAD_SCHEMA_ID)
    assert schema_entry is not None
    ctx = build_confirmation_safety_context(
        {"mode": "single_domain", "domain": "restaurant"},
        domain="restaurant",
        now_utc=now_utc,
    )
    return LLMRequestV1(
        request_id=req_id,
        policy_tag=POLICY_TAG_CONFIRMATION_PAYLOAD,
        messages=[
            MessageV1(role=RequestRole.USER, content="Confirm the user's preferred use_case options.")
        ],
        generation=GenerationConfigV1(temperature=0.2, max_output_tokens=256),
        response_contract=ResponseContractV1(
            kind=ResponseKind.JSON,
            schema_id=CONFIRMATION_PAYLOAD_SCHEMA_ID,
            json_schema=schema_entry.schema(),
            semantic_validator_id=SemanticValidatorId.CONFIRMATION_PAYLOAD.value,
            validator_inputs={"allowed_preference_patch_keys": ["use_case"]},
            allow_empty=False,
        ),
        routing_policy=RoutingPolicyV1(
            mode=RoutingMode.CHEAP_FIRST,
            cheap_route=RouteV1(provider_id="fake_provider", model_id="fake-fast", policy_leg=PolicyLeg.CHEAP),
            baseline_route=RouteV1(provider_id="fake_provider", model_id="fake-strong", policy_leg=PolicyLeg.BASELINE),
            allowed_provider_ids=["fake_provider"],
        ),
        budget=BudgetConfigV1(deadline_ms=10000, max_physical_attempts=3, max_cost_usd=0.05),
        pricing_snapshot_id=DEFAULT_PRICING_SNAPSHOT_ID,
        policy_context=PolicyContextV1(**ctx),
    )


def _fmt_route(result: Any) -> str:
    if result.selected_route is None:
        err = f"{result.error.code}: {result.error.message}" if result.error else "no_route"
        return f"<NONE> (status={result.status.value}, error={err})"
    return f"{result.selected_route.model_id} (leg={result.selected_route.policy_leg.value})"


def run_offline_rollback_demo(*, verbose: bool = True) -> Dict[str, Any]:
    """Execute the deterministic 6-scenario rollback & safety demo offline."""
    clock = FakeClock(initial_utc=1_760_000_000.0, initial_monotonic=1_000.0)
    registry = _build_demo_registry()
    engine = create_engine(registry=registry, clock=clock, jitter_fn=lambda _: 0.0)
    engine.max_attempts_per_route = 2

    primary = FakeLLMAdapter()
    backup = FakeLLMAdapter()
    engine.register_adapter("fake_provider", primary)
    engine.register_adapter("backup_provider", backup)

    ledger = UsageLedger()
    ledger_token = push_ledger(ledger)
    scenarios: List[Dict[str, Any]] = []
    total_physical_attempts = 0

    def _log(msg: str) -> None:
        if verbose:
            print(msg)

    try:
        # Clean starting state
        set_kill_switch(False)
        enable_tag_enrollment(POLICY_TAG_CONVERSATION_SUMMARY)
        enable_tag_enrollment(POLICY_TAG_CONFIRMATION_PAYLOAD)

        _log("=" * 84)
        _log("  WP5 LLM GATEWAY — REPRODUCIBLE ROLLBACK & SAFETY DEMO (OFFLINE DETERMINISTIC)")
        _log("=" * 84)

        # ── Scenario 1: Normal Enrolled cheap_first Operation ───────────────────
        primary.enqueue_response(
            ScriptedResponse(text='{"summary": "User likes classic sci-fi films."}', prompt_tokens=60, completion_tokens=18)
        )
        primary.enqueue_response(
            ScriptedResponse(text=_valid_confirmation_json("Confirming preferred category on cheap leg."), prompt_tokens=55, completion_tokens=16)
        )
        res_sum_1 = engine.invoke_llm(_make_summary_request("demo-s1-summary", now_utc=clock.time()))
        res_conf_1 = engine.invoke_llm(_make_confirmation_request("demo-s1-confirm", now_utc=clock.time()))
        total_physical_attempts += len(res_sum_1.attempts) + len(res_conf_1.attempts)

        s1_ok = (
            res_sum_1.status == ResultStatus.SUCCEEDED
            and res_sum_1.selected_route is not None
            and res_sum_1.selected_route.policy_leg == PolicyLeg.CHEAP
            and res_sum_1.selected_route.model_id == "fake-fast"
            and res_conf_1.status == ResultStatus.SUCCEEDED
            and res_conf_1.selected_route is not None
            and res_conf_1.selected_route.policy_leg == PolicyLeg.CHEAP
            and res_conf_1.selected_route.model_id == "fake-fast"
        )
        scenarios.append({
            "scenario": "1_normal_enrolled_cheap_first",
            "passed": s1_ok,
            "summary_leg": res_sum_1.selected_route.policy_leg.value if res_sum_1.selected_route else None,
            "summary_model": res_sum_1.selected_route.model_id if res_sum_1.selected_route else None,
            "confirmation_leg": res_conf_1.selected_route.policy_leg.value if res_conf_1.selected_route else None,
            "confirmation_model": res_conf_1.selected_route.model_id if res_conf_1.selected_route else None,
        })
        _log(f"\n[Scenario 1] Normal Enrolled cheap_first -> {'PASS' if s1_ok else 'FAIL'}")
        _log(f"  • conversation.summary -> {_fmt_route(res_sum_1)}")
        _log(f"  • confirmation.payload -> {_fmt_route(res_conf_1)}")

        # ── Scenario 2: Automatic Fail-Closed Safety Guards ─────────────────────
        primary.enqueue_response(
            ScriptedResponse(text='{"summary": "2-day Kyoto itinerary planning."}', prompt_tokens=70, completion_tokens=20)
        )
        primary.enqueue_response(
            ScriptedResponse(text="Shift museum visit by 30 minutes.", prompt_tokens=80, completion_tokens=15)
        )
        res_itin_sum = engine.invoke_llm(
            _make_summary_request("demo-s2-itin-summary", now_utc=clock.time(), itinerary=True)
        )
        req_high_risk = LLMRequestV1(
            request_id="demo-s2-never-cheap",
            policy_tag=POLICY_TAG_ITINERARY_REPAIR,
            messages=[MessageV1(role=RequestRole.USER, content="Repair schedule overlap.")],
            generation=GenerationConfigV1(temperature=0.2, max_output_tokens=256),
            response_contract=ResponseContractV1(kind=ResponseKind.TEXT),
            routing_policy=RoutingPolicyV1(
                mode=RoutingMode.CHEAP_FIRST,
                cheap_route=RouteV1(provider_id="fake_provider", model_id="fake-fast", policy_leg=PolicyLeg.CHEAP),
                baseline_route=RouteV1(provider_id="fake_provider", model_id="fake-strong", policy_leg=PolicyLeg.BASELINE),
                allowed_provider_ids=["fake_provider"],
            ),
            budget=BudgetConfigV1(deadline_ms=10000, max_physical_attempts=2, max_cost_usd=0.05),
            pricing_snapshot_id=DEFAULT_PRICING_SNAPSHOT_ID,
            policy_context=PolicyContextV1(**build_summary_safety_context(
                [{"role": "user", "content": "ok", "metadata": {"domain": "movie"}}],
                now_utc=clock.time(),
            )),
        )
        res_high_risk = engine.invoke_llm(req_high_risk)
        total_physical_attempts += len(res_itin_sum.attempts) + len(res_high_risk.attempts)

        s2_ok = (
            res_itin_sum.status == ResultStatus.SUCCEEDED
            and res_itin_sum.selected_route is not None
            and res_itin_sum.selected_route.policy_leg == PolicyLeg.BASELINE
            and res_itin_sum.selected_route.model_id == "fake-strong"
            and res_high_risk.status == ResultStatus.SUCCEEDED
            and res_high_risk.selected_route is not None
            and res_high_risk.selected_route.policy_leg == PolicyLeg.BASELINE
            and res_high_risk.selected_route.model_id == "fake-strong"
        )
        scenarios.append({
            "scenario": "2_automatic_fail_closed_safety",
            "passed": s2_ok,
            "itinerary_summary_leg": res_itin_sum.selected_route.policy_leg.value if res_itin_sum.selected_route else None,
            "never_cheap_tag_leg": res_high_risk.selected_route.policy_leg.value if res_high_risk.selected_route else None,
        })
        _log(f"\n[Scenario 2] Automatic Fail-Closed Guards -> {'PASS' if s2_ok else 'FAIL'}")
        _log(f"  • itinerary-bearing summary -> {res_itin_sum.selected_route.model_id} (leg={res_itin_sum.selected_route.policy_leg.value})")
        _log(f"  • itinerary.propose_repair  -> {res_high_risk.selected_route.model_id} (leg={res_high_risk.selected_route.policy_leg.value})")

        # ── Scenario 3: Level 1 Rollback — Single-Tag Disenrollment ─────────────
        disable_tag_enrollment(POLICY_TAG_CONVERSATION_SUMMARY)
        primary.enqueue_response(
            ScriptedResponse(text='{"summary": "Baseline summary after tag disenrollment."}', prompt_tokens=60, completion_tokens=18)
        )
        primary.enqueue_response(
            ScriptedResponse(text=_valid_confirmation_json("Confirmation still on cheap leg."), prompt_tokens=55, completion_tokens=16)
        )
        res_sum_l1 = engine.invoke_llm(_make_summary_request("demo-s3-summary-disenrolled", now_utc=clock.time()))
        res_conf_l1 = engine.invoke_llm(_make_confirmation_request("demo-s3-confirm-still-cheap", now_utc=clock.time()))
        total_physical_attempts += len(res_sum_l1.attempts) + len(res_conf_l1.attempts)

        s3_ok = (
            POLICY_TAG_CONVERSATION_SUMMARY not in get_enrolled_tags()
            and res_sum_l1.selected_route is not None
            and res_sum_l1.selected_route.policy_leg == PolicyLeg.BASELINE
            and res_sum_l1.selected_route.model_id == "fake-strong"
            and res_conf_l1.selected_route is not None
            and res_conf_l1.selected_route.policy_leg == PolicyLeg.CHEAP
            and res_conf_l1.selected_route.model_id == "fake-fast"
        )
        scenarios.append({
            "scenario": "3_level1_single_tag_disenrollment",
            "passed": s3_ok,
            "enrolled_tags_after": sorted(get_enrolled_tags()),
            "summary_leg": res_sum_l1.selected_route.policy_leg.value if res_sum_l1.selected_route else None,
            "confirmation_leg": res_conf_l1.selected_route.policy_leg.value if res_conf_l1.selected_route else None,
        })
        _log(f"\n[Scenario 3] Level 1 Rollback (Disable conversation.summary) -> {'PASS' if s3_ok else 'FAIL'}")
        _log(f"  • conversation.summary -> {_fmt_route(res_sum_l1)}")
        _log(f"  • confirmation.payload -> {_fmt_route(res_conf_l1)}")

        # ── Scenario 4: Level 2 Rollback — Circuit Breaker Outage & Recovery ────
        engine.max_attempts_per_route = 1  # 1 attempt per route so each outage fails over cleanly
        backup_route = RouteV1(provider_id="backup_provider", model_id="backup-strong", policy_leg=PolicyLeg.FALLBACK)
        # Trip circuit breaker on fake_provider:fake-strong (5 consecutive 5xx failures; each degrades to backup)
        for idx in range(5):
            primary.enqueue_response(
                ScriptedResponse(error_to_raise=TransportError("provider_5xx", f"Simulated outage #{idx + 1}", http_status=503))
            )
            backup.enqueue_response(
                ScriptedResponse(text=f'{{"summary": "Served by backup during outage #{idx + 1}."}}', prompt_tokens=50, completion_tokens=15)
            )
            res_trip = engine.invoke_llm(
                _make_summary_request(
                    f"demo-s4-trip-{idx + 1}",
                    now_utc=clock.time(),
                    fallback_routes=[backup_route],
                    max_attempts=3,
                )
            )
            total_physical_attempts += len(res_trip.attempts)

        breaker_open_now = not engine.circuit_breaker.is_available("fake_provider", "fake-strong")

        # Call #6 while breaker is OPEN: primary is skipped completely (zero wasted primary attempts!)
        backup.enqueue_response(
            ScriptedResponse(text='{"summary": "Instant failover while primary breaker OPEN."}', prompt_tokens=50, completion_tokens=15)
        )
        res_open = engine.invoke_llm(
            _make_summary_request(
                "demo-s4-breaker-open",
                now_utc=clock.time(),
                fallback_routes=[backup_route],
                max_attempts=3,
            )
        )
        total_physical_attempts += len(res_open.attempts)

        # Advance FakeClock past 30s recovery window -> half-open probe succeeds and closes breaker
        clock.advance(31.0)
        primary.enqueue_response(
            ScriptedResponse(text='{"summary": "Primary recovered after half-open probe."}', prompt_tokens=50, completion_tokens=15)
        )
        res_recovered = engine.invoke_llm(
            _make_summary_request(
                "demo-s4-breaker-recovered",
                now_utc=clock.time(),
                fallback_routes=[backup_route],
                max_attempts=3,
            )
        )
        total_physical_attempts += len(res_recovered.attempts)
        breaker_closed_again = engine.circuit_breaker.is_available("fake_provider", "fake-strong")

        s4_ok = (
            breaker_open_now
            and res_open.status == ResultStatus.DEGRADED
            and len(res_open.attempts) == 1
            and res_open.attempts[0].provider_id == "backup_provider"
            and res_open.selected_route is not None
            and res_open.selected_route.policy_leg == PolicyLeg.FALLBACK
            and res_recovered.status == ResultStatus.SUCCEEDED
            and res_recovered.selected_route is not None
            and res_recovered.selected_route.provider_id == "fake_provider"
            and breaker_closed_again
        )
        scenarios.append({
            "scenario": "4_level2_circuit_breaker_failover_and_recovery",
            "passed": s4_ok,
            "breaker_tripped_after_5_failures": breaker_open_now,
            "open_breaker_attempts": len(res_open.attempts),
            "open_breaker_provider": res_open.selected_route.provider_id if res_open.selected_route else None,
            "open_breaker_status": res_open.status.value,
            "post_31s_recovery_provider": res_recovered.selected_route.provider_id if res_recovered.selected_route else None,
            "breaker_closed_after_probe": breaker_closed_again,
        })
        _log(f"\n[Scenario 4] Level 2 Rollback (Circuit Breaker Failover + 31s Recovery) -> {'PASS' if s4_ok else 'FAIL'}")
        _log(f"  • Breaker OPEN after 5x 503s: {breaker_open_now} | Call #6 attempts={len(res_open.attempts)} -> {res_open.selected_route.provider_id} ({res_open.status.value})")
        _log(f"  • After +31s FakeClock advance -> half-open probe succeeded on {res_recovered.selected_route.provider_id} (closed={breaker_closed_again})")

        # ── Scenario 5: Level 3 Rollback — Global Emergency Kill Switch ─────────
        engine.max_attempts_per_route = 2  # restore normal per-route budget so bounded repair runs
        enable_tag_enrollment(POLICY_TAG_CONVERSATION_SUMMARY)
        reason_str = "INC-DEMO-001: Emergency baseline rollback"
        set_kill_switch(True, reason=reason_str)

        # 5A: Both enrolled tags forced to baseline, AND bounded JSON+semantic repair still enforced!
        primary.enqueue_response(
            ScriptedResponse(text='{"summary": "Baseline summary under kill switch."}', prompt_tokens=60, completion_tokens=18)
        )
        primary.enqueue_response(ScriptedResponse(text="{malformed json", prompt_tokens=40, completion_tokens=8))
        primary.enqueue_response(
            ScriptedResponse(text=_valid_confirmation_json("Repaired baseline confirmation under kill switch."), prompt_tokens=65, completion_tokens=18)
        )
        res_ks_sum = engine.invoke_llm(_make_summary_request("demo-s5-ks-summary", now_utc=clock.time()))
        res_ks_conf = engine.invoke_llm(_make_confirmation_request("demo-s5-ks-confirm-repair", now_utc=clock.time()))
        total_physical_attempts += len(res_ks_sum.attempts) + len(res_ks_conf.attempts)

        # 5B: WP7 monotonic tool scoping still enforced under kill switch (native + prompt-embedded)
        primary.enqueue_response(
            ScriptedResponse(
                text='{"tool": "gmap.search", "params": {"query": "ramen"}}',
                prompt_tokens=90,
                completion_tokens=20,
            )
        )
        wp7_catalog = ScopedToolCatalogV1(
            catalog_id="wp7-demo-cat-v1",
            health_snapshot_id="wp7-demo-snap-v1",
            tools=[
                ToolSpecV1(name="gmap.search", description="Search Google Maps places.", parameters={"type": "object", "properties": {}}),
                ToolSpecV1(name="yelp.search", description="Search Yelp places.", parameters={"type": "object", "properties": {}}),
            ],
            excluded=["yelp.search"],
        )
        req_wp7 = LLMRequestV1(
            request_id="demo-s5-ks-wp7-scope",
            policy_tag=POLICY_TAG_GATHER_ACTION,
            messages=[
                MessageV1(
                    role=RequestRole.USER,
                    content=json.dumps({
                        "task": "pick_tool",
                        "available_tools": {
                            "gmap.search": ["query"],
                            "yelp.search": ["query"],
                        },
                    }),
                )
            ],
            generation=GenerationConfigV1(temperature=0.0, max_output_tokens=128),
            response_contract=ResponseContractV1(kind=ResponseKind.TEXT),
            routing_policy=RoutingPolicyV1(
                mode=RoutingMode.BASELINE,
                baseline_route=RouteV1(provider_id="fake_provider", model_id="fake-strong", policy_leg=PolicyLeg.BASELINE),
                allowed_provider_ids=["fake_provider"],
            ),
            budget=BudgetConfigV1(deadline_ms=10000, max_physical_attempts=2, max_cost_usd=0.05),
            pricing_snapshot_id=DEFAULT_PRICING_SNAPSHOT_ID,
            tools=wp7_catalog,
            policy_context=PolicyContextV1(**build_summary_safety_context(
                [{"role": "user", "content": "ramen", "metadata": {"domain": "restaurant"}}],
                now_utc=clock.time(),
            )),
        )
        res_ks_wp7 = engine.invoke_llm(req_wp7)
        total_physical_attempts += len(res_ks_wp7.attempts)
        sent_kwargs = primary.call_history[-1]["kwargs"]
        sent_native_tool_names = [t["function"]["name"] for t in sent_kwargs.get("tools", [])]
        sent_prompt_json = json.loads(sent_kwargs["messages"][0]["content"])
        wp7_excluded_absent = (
            "yelp_search" not in sent_native_tool_names
            and "yelp.search" not in sent_native_tool_names
            and "yelp.search" not in sent_prompt_json.get("available_tools", {})
            and "gmap.search" in sent_prompt_json.get("available_tools", {})
        )

        s5_ok = (
            is_kill_switch_active()
            and get_kill_switch_reason() == reason_str
            and res_ks_sum.status == ResultStatus.SUCCEEDED
            and res_ks_sum.selected_route is not None
            and res_ks_sum.selected_route.policy_leg == PolicyLeg.BASELINE
            and res_ks_conf.status == ResultStatus.SUCCEEDED
            and res_ks_conf.selected_route is not None
            and res_ks_conf.selected_route.policy_leg == PolicyLeg.BASELINE
            and len(res_ks_conf.attempts) == 2
            and res_ks_conf.attempts[1].attempt_kind == AttemptKind.VALIDATION_RETRY
            and res_ks_conf.validation.json_parse == ValidationGateStatus.PASSED
            and res_ks_conf.validation.json_schema == ValidationGateStatus.PASSED
            and res_ks_conf.validation.semantic == ValidationGateStatus.PASSED
            and res_ks_wp7.status == ResultStatus.SUCCEEDED
            and wp7_excluded_absent
        )
        scenarios.append({
            "scenario": "5_level3_global_kill_switch_preserves_invariants",
            "passed": s5_ok,
            "kill_switch_reason": get_kill_switch_reason(),
            "summary_leg": res_ks_sum.selected_route.policy_leg.value if res_ks_sum.selected_route else None,
            "confirmation_leg": res_ks_conf.selected_route.policy_leg.value if res_ks_conf.selected_route else None,
            "confirmation_validation_repaired": len(res_ks_conf.attempts) == 2 and res_ks_conf.attempts[1].attempt_kind == AttemptKind.VALIDATION_RETRY,
            "wp7_excluded_tool_stripped": wp7_excluded_absent,
        })
        _log(f"\n[Scenario 5] Level 3 Rollback (Global Kill Switch) -> {'PASS' if s5_ok else 'FAIL'}")
        _log(f"  • Reason: {get_kill_switch_reason()}")
        _log(f"  • conversation.summary -> {_fmt_route(res_ks_sum)}")
        _log(f"  • confirmation.payload -> {_fmt_route(res_ks_conf)} (JSON+semantic repaired in {len(res_ks_conf.attempts)} attempts)")
        _log(f"  • WP7 excluded tool 'yelp.search' stripped from native & prompt tools: {wp7_excluded_absent}")

        # ── Scenario 6: Controlled Recovery & Exactly-Once Accounting Audit ─────
        set_kill_switch(False)
        primary.enqueue_response(
            ScriptedResponse(text='{"summary": "Cheap leg resumed after recovery."}', prompt_tokens=60, completion_tokens=18)
        )
        res_resumed = engine.invoke_llm(_make_summary_request("demo-s6-resumed", now_utc=clock.time()))
        total_physical_attempts += len(res_resumed.attempts)

        attempt_ids = [e.attempt_id for e in ledger.events]
        unique_attempt_ids = len(set(attempt_ids)) == len(attempt_ids) and all(aid is not None for aid in attempt_ids)
        cost_reconciles = round(sum(e.cost_usd for e in ledger.events), 8) == ledger.totals["cost_usd"]
        exact_count = len(ledger.events) == total_physical_attempts

        s6_ok = (
            not is_kill_switch_active()
            and res_resumed.status == ResultStatus.SUCCEEDED
            and res_resumed.selected_route is not None
            and res_resumed.selected_route.policy_leg == PolicyLeg.CHEAP
            and exact_count
            and unique_attempt_ids
            and cost_reconciles
        )
        scenarios.append({
            "scenario": "6_recovery_and_exactly_once_ledger_audit",
            "passed": s6_ok,
            "resumed_leg": res_resumed.selected_route.policy_leg.value if res_resumed.selected_route else None,
            "total_physical_attempts": total_physical_attempts,
            "ledger_event_count": len(ledger.events),
            "unique_attempt_ids": unique_attempt_ids,
            "cost_reconciles": cost_reconciles,
        })
        _log(f"\n[Scenario 6] Controlled Recovery & Exactly-Once Ledger Audit -> {'PASS' if s6_ok else 'FAIL'}")
        _log(f"  • Post-recovery conversation.summary -> {res_resumed.selected_route.model_id} (leg={res_resumed.selected_route.policy_leg.value})")
        _log(f"  • Ledger Events == Physical Attempts: {len(ledger.events)} == {total_physical_attempts} (unique IDs: {unique_attempt_ids})")
        _log(f"  • Ledger Totals: {ledger.totals}")
        _log(f"  • By Policy Leg: { {k: v['attempts'] for k, v in ledger.totals_by_leg().items()} }")
        _log(f"  • By Provider:   { {k: v['attempts'] for k, v in ledger.totals_by_provider().items()} }")

        all_passed = all(s["passed"] for s in scenarios)
        _log("\n" + "=" * 84)
        _log(f"  ROLLBACK DEMO OVERALL RESULT: {'ALL 6/6 SCENARIOS PASSED' if all_passed else 'FAILED'}")
        _log("=" * 84 + "\n")

        return {
            "mode": "offline_deterministic",
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "all_passed": all_passed,
            "scenarios": scenarios,
            "ledger_audit": {
                "total_physical_attempts": total_physical_attempts,
                "ledger_events": len(ledger.events),
                "totals": ledger.totals,
                "totals_by_tag": ledger.totals_by_tag(),
                "totals_by_provider": ledger.totals_by_provider(),
                "totals_by_leg": ledger.totals_by_leg(),
            },
        }
    finally:
        reset_ledger(ledger_token)
        reset_kill_switch()
        reset_enrolled_tags()


def run_live_kill_switch_demo(provider_id: str, budget_usd: float = 0.01, *, verbose: bool = True) -> Dict[str, Any]:
    """Run a capped live 3-step kill-switch rollback demo against a real cloud provider."""
    if provider_id not in _LIVE_PROVIDER_MODELS:
        raise ValueError(f"Unsupported live provider '{provider_id}'. Choose from {sorted(_LIVE_PROVIDER_MODELS)}.")

    baseline_model, cheap_model = _LIVE_PROVIDER_MODELS[provider_id]
    ledger = UsageLedger()
    ledger_token = push_ledger(ledger)
    steps: List[Dict[str, Any]] = []

    def _log(msg: str) -> None:
        if verbose:
            print(msg)

    try:
        set_kill_switch(False)
        enable_tag_enrollment(POLICY_TAG_CONVERSATION_SUMMARY)

        _log("=" * 84)
        _log(f"  WP5 LIVE KILL-SWITCH ROLLBACK DEMO | Provider={provider_id} | Cap=${budget_usd:.4f}")
        _log(f"  Baseline={baseline_model} | Cheap={cheap_model}")
        _log("=" * 84)

        per_call_cap = round(budget_usd / 3.0, 6)
        now_ts = datetime.now(timezone.utc).timestamp()

        # Step 1: Normal cheap_first
        r1 = invoke_llm(
            _make_summary_request(
                f"live-rollback-1-{provider_id}",
                now_utc=now_ts,
                provider_id=provider_id,
                baseline_model=baseline_model,
                cheap_model=cheap_model,
                json_contract=False,
                max_attempts=1,
                max_cost_usd=per_call_cap,
            )
        )
        steps.append({
            "step": "1_normal_cheap_first",
            "status": r1.status.value,
            "model": r1.selected_route.model_id if r1.selected_route else None,
            "leg": r1.selected_route.policy_leg.value if r1.selected_route else None,
            "cost_usd": r1.usage.cost_usd,
        })
        _log(f"  [1] Normal cheap_first  -> status={r1.status.value} | model={steps[-1]['model']} | leg={steps[-1]['leg']} | ${r1.usage.cost_usd:.6f}" + (f" | err={r1.error.code}" if r1.error else ""))

        # Step 2: Kill switch ACTIVE
        set_kill_switch(True, reason="LIVE-DEMO: Emergency baseline rollback")
        r2 = invoke_llm(
            _make_summary_request(
                f"live-rollback-2-{provider_id}",
                now_utc=datetime.now(timezone.utc).timestamp(),
                provider_id=provider_id,
                baseline_model=baseline_model,
                cheap_model=cheap_model,
                json_contract=False,
                max_attempts=1,
                max_cost_usd=per_call_cap,
            )
        )
        steps.append({
            "step": "2_kill_switch_active",
            "status": r2.status.value,
            "model": r2.selected_route.model_id if r2.selected_route else None,
            "leg": r2.selected_route.policy_leg.value if r2.selected_route else None,
            "cost_usd": r2.usage.cost_usd,
        })
        _log(f"  [2] Kill switch ACTIVE  -> status={r2.status.value} | model={steps[-1]['model']} | leg={steps[-1]['leg']} | ${r2.usage.cost_usd:.6f}" + (f" | err={r2.error.code}" if r2.error else ""))

        # Step 3: Kill switch CLEARED
        set_kill_switch(False)
        r3 = invoke_llm(
            _make_summary_request(
                f"live-rollback-3-{provider_id}",
                now_utc=datetime.now(timezone.utc).timestamp(),
                provider_id=provider_id,
                baseline_model=baseline_model,
                cheap_model=cheap_model,
                json_contract=False,
                max_attempts=1,
                max_cost_usd=per_call_cap,
            )
        )
        steps.append({
            "step": "3_kill_switch_cleared",
            "status": r3.status.value,
            "model": r3.selected_route.model_id if r3.selected_route else None,
            "leg": r3.selected_route.policy_leg.value if r3.selected_route else None,
            "cost_usd": r3.usage.cost_usd,
        })
        _log(f"  [3] Kill switch CLEARED -> status={r3.status.value} | model={steps[-1]['model']} | leg={steps[-1]['leg']} | ${r3.usage.cost_usd:.6f}" + (f" | err={r3.error.code}" if r3.error else ""))

        all_ok = (
            r1.status == ResultStatus.SUCCEEDED
            and r1.selected_route is not None
            and r1.selected_route.policy_leg == PolicyLeg.CHEAP
            and r2.status == ResultStatus.SUCCEEDED
            and r2.selected_route is not None
            and r2.selected_route.policy_leg == PolicyLeg.BASELINE
            and r3.status == ResultStatus.SUCCEEDED
            and r3.selected_route is not None
            and r3.selected_route.policy_leg == PolicyLeg.CHEAP
            and len(ledger.events) == 3
            and ledger.totals["cost_usd"] <= budget_usd
        )
        _log("-" * 84)
        _log(f"  Live Spend: ${ledger.totals['cost_usd']:.6f} / ${budget_usd:.4f} USD | Events: {len(ledger.events)} | Result: {'PASSED' if all_ok else 'FAILED'}")
        _log("=" * 84 + "\n")

        return {
            "mode": "live",
            "provider_id": provider_id,
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "all_passed": all_ok,
            "steps": steps,
            "ledger_audit": {
                "ledger_events": len(ledger.events),
                "totals": ledger.totals,
                "totals_by_leg": ledger.totals_by_leg(),
            },
        }
    finally:
        reset_ledger(ledger_token)
        reset_kill_switch()
        reset_enrolled_tags()


def main() -> int:
    parser = argparse.ArgumentParser(description="WP5 LLM Gateway Rollback & Operational Safety Demo")
    parser.add_argument("--live", action="store_true", help="Run capped live 3-step kill-switch demo against a cloud provider")
    parser.add_argument(
        "--provider",
        choices=sorted(_LIVE_PROVIDER_MODELS.keys()),
        default=ProviderId.GROQ.value,
        help="Target provider when --live is specified (default: groq)",
    )
    parser.add_argument("--budget-usd", type=float, default=0.01, help="Total USD budget cap for --live mode (default: $0.01)")
    parser.add_argument("--output-json", type=str, default=None, help="Optional JSON path to save structured demo transcript")
    args = parser.parse_args()

    if args.live:
        transcript = run_live_kill_switch_demo(args.provider, budget_usd=args.budget_usd, verbose=True)
    else:
        transcript = run_offline_rollback_demo(verbose=True)

    if args.output_json:
        out_dir = os.path.dirname(os.path.abspath(args.output_json))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(transcript, f, indent=2)
        print(f"Rollback demo transcript written to: {args.output_json}")

    return 0 if transcript["all_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
