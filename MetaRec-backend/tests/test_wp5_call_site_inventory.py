"""WP5 Call-Site Inventory Acceptance Tests (README.md#L384, #L388).

Verifies:
1. 100% AST discovery coverage: every backend function invoking the LLM SDK/compat/gateway
   outside llm_gateway/tests/scripts is registered in CALL_SITE_INVENTORY.
2. Every inventoried site has a unique stable policy_tag, valid risk_class ("low"|"high"),
   valid response_contract_id, and exact alignment with CALL_SITE_TAG_MAP,
   CHEAP_ROUTE_ELIGIBLE_TAGS, NEVER_CHEAP_ROUTE_TAGS, and TAG_EXPECTED_CONTEXT_PRODUCERS.
3. 100% of high-risk tags, unknown tags, and itinerary-bearing versions of low-risk tags
   route strictly to PolicyLeg.BASELINE.
4. 100% of inventoried call sites have a tested baseline/fallback recovery path through
   GatewayEngine with exact attempt and ledger accounting.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Dict, Set, Tuple

import pytest

import llm_usage
from llm_gateway import kill_switch
from llm_gateway.adapters.fake import FakeLLMAdapter, ScriptedResponse
from llm_gateway.constants import (
    CHEAP_ROUTE_ELIGIBLE_TAGS,
    GatewayErrorCode,
    NEVER_CHEAP_ROUTE_TAGS,
    ProviderId,
    TAG_EXPECTED_CONTEXT_PRODUCERS,
)
from llm_gateway.contracts import (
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
from llm_gateway.engine import FakeClock, create_engine
from llm_gateway.engine.routing import determine_initial_route
from llm_gateway.errors import TransportError
from llm_gateway.legacy_shim import LEGACY_SCHEMA_ID
from llm_gateway.safety_context import (
    CALL_SITE_INVENTORY,
    CALL_SITE_TAG_MAP,
    CallSiteInventoryEntry,
    build_confirmation_safety_context,
    build_summary_safety_context,
)
from llm_gateway.validation import (
    CONFIRMATION_PAYLOAD_SCHEMA_ID,
    ConfirmationNormalizationContext,
    create_wp5_external_validation_hook,
    register_wp5_semantic_validators,
    resolve_response_schema,
)
from llm_gateway.validators import ValidatorRegistry

pytestmark = pytest.mark.backend_unit

BACKEND_ROOT = Path(__file__).resolve().parent.parent
_IGNORED_DIRS = {"tests", "scripts", "llm_gateway", ".venv", "__pycache__"}
_IGNORED_FILES = {"llm_compat.py", "client.py"}
_LLM_CALL_NAMES = frozenset({
    "create_chat_completion",
    "create_chat_completion_async",
    "invoke_llm",
    "invoke_llm_async",
})


def _discover_production_llm_call_sites() -> Set[Tuple[str, str]]:
    """AST-scan MetaRec-backend production code for every innermost function invoking an LLM."""
    discovered: Set[Tuple[str, str]] = set()

    class _Visitor(ast.NodeVisitor):
        def __init__(self, rel_path: str) -> None:
            self.rel_path = rel_path
            self.fn_stack: list[str] = []

        def _visit_fn(self, node: ast.AST) -> None:
            self.fn_stack.append(node.name)  # type: ignore[attr-defined]
            self.generic_visit(node)
            self.fn_stack.pop()

        visit_FunctionDef = _visit_fn
        visit_AsyncFunctionDef = _visit_fn

        def visit_Call(self, node: ast.Call) -> None:
            if self.fn_stack:
                func = node.func
                call_name = getattr(func, "id", None) or getattr(func, "attr", None)
                is_direct_sdk = (
                    isinstance(func, ast.Attribute)
                    and func.attr == "create"
                    and isinstance(func.value, ast.Attribute)
                    and func.value.attr == "completions"
                )
                if call_name in _LLM_CALL_NAMES or is_direct_sdk:
                    discovered.add((self.rel_path, self.fn_stack[-1]))
            self.generic_visit(node)

    for py_path in BACKEND_ROOT.rglob("*.py"):
        rel = py_path.relative_to(BACKEND_ROOT)
        if any(part in _IGNORED_DIRS for part in rel.parts):
            continue
        if rel.as_posix() in _IGNORED_FILES:
            continue
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        _Visitor(rel.as_posix()).visit(tree)
    return discovered


def test_ast_discovers_100_percent_inventoried_production_call_sites():
    """Every production function making an LLM call must appear in CALL_SITE_INVENTORY."""
    discovered = _discover_production_llm_call_sites()
    assert discovered, "AST discovery should find production LLM call sites"

    registered: Set[Tuple[str, str]] = set()
    for entry in CALL_SITE_INVENTORY:
        registered.add((entry.module_path, entry.function_name))
        if entry.helper_function_name:
            registered.add((entry.module_path, entry.helper_function_name))

    uninventoried = discovered - registered
    assert not uninventoried, f"Uninventoried production LLM call sites detected: {sorted(uninventoried)}"

    # Also ensure every inventory entry still exists in its declared file
    for entry in CALL_SITE_INVENTORY:
        target = BACKEND_ROOT / entry.module_path
        assert target.exists(), f"Declared module missing: {entry.module_path}"
        tree = ast.parse(target.read_text(encoding="utf-8"))
        fn_names = {
            node.name
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        assert entry.function_name in fn_names, (
            f"Function {entry.function_name} missing from {entry.module_path}"
        )


def test_call_site_inventory_tags_risk_classes_and_contracts_are_complete():
    """Verify stable tags, risk classes, contract IDs, and routing-table alignment."""
    seen_tags: Dict[str, str] = {}
    for entry in CALL_SITE_INVENTORY:
        assert entry.policy_tag and "." in entry.policy_tag
        assert entry.policy_tag not in seen_tags, (
            f"Duplicate policy_tag {entry.policy_tag!r} for {entry.function_name} and {seen_tags[entry.policy_tag]}"
        )
        seen_tags[entry.policy_tag] = entry.function_name

        assert entry.risk_class in {"low", "high"}
        assert CALL_SITE_TAG_MAP.get(entry.function_name) == entry.policy_tag
        assert entry.response_contract_id

        if entry.response_contract_id != LEGACY_SCHEMA_ID:
            assert resolve_response_schema(entry.response_contract_id) is not None, (
                f"Enrolled schema {entry.response_contract_id!r} is not registered in validation registry"
            )

        if entry.risk_class == "low":
            assert entry.cheap_route_eligible is True
            assert entry.policy_tag in CHEAP_ROUTE_ELIGIBLE_TAGS
            assert entry.policy_tag not in NEVER_CHEAP_ROUTE_TAGS
            assert entry.expected_producer_id is not None
            assert TAG_EXPECTED_CONTEXT_PRODUCERS.get(entry.policy_tag) == entry.expected_producer_id
        else:
            assert entry.cheap_route_eligible is False
            assert entry.policy_tag in NEVER_CHEAP_ROUTE_TAGS
            assert entry.policy_tag not in CHEAP_ROUTE_ELIGIBLE_TAGS
            assert entry.expected_producer_id is None


def test_high_risk_unknown_and_itinerary_low_risk_sites_always_route_baseline(monkeypatch):
    """WP5 README#L388: High-risk, unknown, and itinerary-bearing low-risk tags take baseline 100% of the time."""
    monkeypatch.setenv("LLM_GATEWAY_ENROLLED_TAGS", "conversation.summary,confirmation.payload")
    controls = kill_switch.KillSwitchManager()
    monkeypatch.setattr(kill_switch, "_GLOBAL_KILL_SWITCH", controls)
    now = 1_700_000_000.0

    routing = RoutingPolicyV1(
        mode=RoutingMode.CHEAP_FIRST,
        cheap_route=RouteV1(provider_id=ProviderId.FAKE.value, model_id="fake-fast", policy_leg=PolicyLeg.CHEAP),
        baseline_route=RouteV1(provider_id=ProviderId.FAKE.value, model_id="fake-strong", policy_leg=PolicyLeg.BASELINE),
    )

    clean_summary_ctx = PolicyContextV1(
        **build_summary_safety_context([{"role": "user", "metadata": {"domain": "movie"}}], now_utc=now)
    )
    itinerary_summary_ctx = PolicyContextV1(
        **build_summary_safety_context([{"role": "user", "metadata": {"domain": "itinerary"}}], now_utc=now)
    )
    clean_conf_ctx = PolicyContextV1(
        **build_confirmation_safety_context({"mode": "single_domain", "domain": "movie"}, now_utc=now)
    )
    itinerary_conf_ctx = PolicyContextV1(
        **build_confirmation_safety_context({"mode": "itinerary", "domain": "itinerary"}, now_utc=now)
    )

    def _req(tag: str, ctx: PolicyContextV1) -> LLMRequestV1:
        return LLMRequestV1(
            request_id=f"inv-route-{tag}",
            policy_tag=tag,
            messages=[MessageV1(role=RequestRole.USER, content="hi")],
            routing_policy=routing,
            policy_context=ctx,
        )

    for entry in CALL_SITE_INVENTORY:
        if entry.risk_class == "high":
            # Must stay on BASELINE even when given fresh clean single-domain contexts
            for ctx in (clean_summary_ctx, clean_conf_ctx):
                route, leg = determine_initial_route(_req(entry.policy_tag, ctx), now_utc=now)
                assert leg == PolicyLeg.BASELINE and route.model_id == "fake-strong"
        else:
            # Low-risk sites: clean own producer -> CHEAP; itinerary-bearing -> BASELINE
            if entry.policy_tag == "conversation.summary":
                assert determine_initial_route(_req(entry.policy_tag, clean_summary_ctx), now_utc=now)[1] == PolicyLeg.CHEAP
                assert determine_initial_route(_req(entry.policy_tag, itinerary_summary_ctx), now_utc=now)[1] == PolicyLeg.BASELINE
            else:
                assert determine_initial_route(_req(entry.policy_tag, clean_conf_ctx), now_utc=now)[1] == PolicyLeg.CHEAP
                assert determine_initial_route(_req(entry.policy_tag, itinerary_conf_ctx), now_utc=now)[1] == PolicyLeg.BASELINE

    # Unknown / unregistered policy tags must always route to BASELINE
    for unknown_tag in ("unknown.unregistered_site", "legacy.unenrolled", "custom.experimental"):
        for ctx in (clean_summary_ctx, clean_conf_ctx):
            route, leg = determine_initial_route(_req(unknown_tag, ctx), now_utc=now)
            assert leg == PolicyLeg.BASELINE and route.model_id == "fake-strong"


@pytest.mark.parametrize("entry", CALL_SITE_INVENTORY, ids=lambda e: e.policy_tag)
def test_every_inventoried_call_site_has_tested_baseline_fallback(entry: CallSiteInventoryEntry, monkeypatch):
    """WP5 README#L384: 100% of inventoried production call sites recover cleanly via baseline/fallback."""
    monkeypatch.setenv("LLM_GATEWAY_ENROLLED_TAGS", "conversation.summary,confirmation.payload")
    controls = kill_switch.KillSwitchManager()
    monkeypatch.setattr(kill_switch, "_GLOBAL_KILL_SWITCH", controls)

    clock = FakeClock()
    engine = create_engine(clock=clock, jitter_fn=lambda _: 0.01)
    engine.max_attempts_per_route = 1
    adapter = FakeLLMAdapter()
    engine.register_adapter(ProviderId.FAKE.value, adapter)

    # Build contract + valid response + hook matching the site's declared contract
    hook = None
    if entry.response_contract_id == CONFIRMATION_PAYLOAD_SCHEMA_ID:
        schema_entry = resolve_response_schema(CONFIRMATION_PAYLOAD_SCHEMA_ID)
        assert schema_entry is not None
        contract = ResponseContractV1(
            kind=schema_entry.kind,
            schema_id=CONFIRMATION_PAYLOAD_SCHEMA_ID,
            json_schema=schema_entry.schema(),
            semantic_validator_id=schema_entry.semantic_validator_id,
            validator_inputs={"allowed_preference_patch_keys": ["use_case"]},
            allow_empty=schema_entry.allow_empty,
        )
        reg = ValidatorRegistry()
        register_wp5_semantic_validators(reg)
        hook = create_wp5_external_validation_hook(
            registry=reg,
            confirmation_context=ConfirmationNormalizationContext(language="en", fallback_message="Confirm?"),
        )
        valid_text = json.dumps({"message": "Confirm your single-domain request?"})
        ctx = PolicyContextV1(
            **build_confirmation_safety_context({"mode": "single_domain", "domain": "movie"}, now_utc=clock.time())
        )
        routing = RoutingPolicyV1(
            mode=RoutingMode.CHEAP_FIRST,
            cheap_route=RouteV1(provider_id=ProviderId.FAKE.value, model_id="fake-fast", policy_leg=PolicyLeg.CHEAP),
            baseline_route=RouteV1(provider_id=ProviderId.FAKE.value, model_id="fake-strong", policy_leg=PolicyLeg.BASELINE),
        )
        expected_fallback_leg = PolicyLeg.BASELINE
    elif entry.response_contract_id != LEGACY_SCHEMA_ID:
        schema_entry = resolve_response_schema(entry.response_contract_id)
        assert schema_entry is not None
        contract = ResponseContractV1(
            kind=schema_entry.kind,
            schema_id=entry.response_contract_id,
            json_schema=schema_entry.schema(),
            semantic_validator_id=schema_entry.semantic_validator_id,
            validator_inputs={},
            allow_empty=schema_entry.allow_empty,
        )
        hook = create_wp5_external_validation_hook(registry=ValidatorRegistry())
        valid_text = "Concise updated conversation summary."
        ctx = PolicyContextV1(
            **build_summary_safety_context([{"role": "user", "metadata": {"domain": "movie"}}], now_utc=clock.time())
        )
        routing = RoutingPolicyV1(
            mode=RoutingMode.CHEAP_FIRST,
            cheap_route=RouteV1(provider_id=ProviderId.FAKE.value, model_id="fake-fast", policy_leg=PolicyLeg.CHEAP),
            baseline_route=RouteV1(provider_id=ProviderId.FAKE.value, model_id="fake-strong", policy_leg=PolicyLeg.BASELINE),
        )
        expected_fallback_leg = PolicyLeg.BASELINE
    else:
        contract = ResponseContractV1(kind=ResponseKind.TEXT, schema_id=LEGACY_SCHEMA_ID, allow_empty=False)
        valid_text = f"Baseline fallback output for {entry.policy_tag}"
        ctx = PolicyContextV1(
            contains_itinerary_state=True,
            request_mode=RequestMode.MULTI_DOMAIN,
            safety_class="unknown",
            produced_at_utc=clock.time(),
        )
        routing = RoutingPolicyV1(
            mode=RoutingMode.BASELINE,
            baseline_route=RouteV1(provider_id=ProviderId.FAKE.value, model_id="fake-strong", policy_leg=PolicyLeg.BASELINE),
            fallback_routes=[RouteV1(provider_id=ProviderId.FAKE.value, model_id="fake-fast", policy_leg=PolicyLeg.FALLBACK)],
        )
        expected_fallback_leg = PolicyLeg.FALLBACK

    # Attempt 1 fails on primary with 503 -> Attempt 2 succeeds on fallback route
    adapter.enqueue_response(
        ScriptedResponse(
            error_to_raise=TransportError(GatewayErrorCode.PROVIDER_5XX.value, "primary unavailable"),
            prompt_tokens=None,
            completion_tokens=None,
        )
    )
    adapter.enqueue_response(ScriptedResponse(text=valid_text, prompt_tokens=15, completion_tokens=8))

    req = LLMRequestV1(
        request_id=f"inv-fb-{entry.policy_tag}",
        policy_tag=entry.policy_tag,
        messages=[MessageV1(role=RequestRole.USER, content="Test fallback")],
        generation=GenerationConfigV1(temperature=0.2, max_output_tokens=128),
        response_contract=contract,
        routing_policy=routing,
        budget=BudgetConfigV1(deadline_ms=10_000, max_physical_attempts=3, max_cost_usd=1.0),
        policy_context=ctx,
    )

    ledger = llm_usage.UsageLedger()
    tok = llm_usage.push_ledger(ledger)
    try:
        res = engine.invoke_llm(req, validator_hook=hook)
    finally:
        llm_usage.reset_ledger(tok)

    assert res.status == ResultStatus.DEGRADED
    assert res.output is not None
    assert res.selected_route is not None and res.selected_route.policy_leg == expected_fallback_leg
    assert len(res.attempts) == 2
    assert len(ledger.events) == 2
    assert sum(e.total_tokens for e in ledger.events) == res.usage.total_tokens == 23
