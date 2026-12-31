"""Unified Multi-Provider CLI Probe & Frozen Capability/Latency Matrix Runner for WP5 LLM Gateway.

Single unified provider probe entry point testing live or dry-run connectivity, full
12-check capability matrices (including fail-closed routing, auto/outage tool scoping,
and prompt-embedded tool projection), cross-provider failover, direct-HTTPX transport,
and latency distributions against Groq, Gemini, OpenAI, Azure OpenAI, and Anthropic
under strict per-request and cumulative spending caps.

Usage:
    # Single connectivity probe (quick mode)
    python scripts/probe_providers.py [--provider {all,groq,gemini,openai,azure_openai,anthropic}]
                                      [--dry-run] [--async]
                                      [--budget-usd 0.01] [--max-tokens 256] [--deadline-ms 15000]

    # Full S2 capability + latency matrix with frozen JSON & Markdown reports
    python scripts/probe_providers.py --capability-matrix
                                      [--provider {all,groq,gemini,openai,azure_openai,anthropic}]
                                      [--latency-runs 10]
                                      [--total-budget-usd 0.05]
                                      [--output-json reports/wp5_live_capability_latency_report.json]
                                      [--output-md reports/wp5_live_capability_latency_report.md]
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import math
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

# Ensure backend root is on sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_ROOT = os.path.dirname(SCRIPT_DIR)
if BACKEND_ROOT not in sys.path:
    sys.path.insert(0, BACKEND_ROOT)

from dotenv import find_dotenv, load_dotenv

# Load environment variables (prefers MetaRec-backend/.env when run from backend root)
load_dotenv(os.path.join(BACKEND_ROOT, ".env"))
load_dotenv(find_dotenv())

from llm_usage import UsageLedger, push_ledger, reset_ledger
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
    ScopedToolCatalogV1,
    ToolSpecV1,
    ValidationGateStatus,
    create_engine,
    get_gateway_engine,
    get_provider_registry,
    invoke_llm,
    invoke_llm_async,
    invoke_llm_stream,
    invoke_llm_stream_async,
)
from llm_gateway.adapters.fake import FakeLLMAdapter, ScriptedResponse
from llm_gateway.adapters.openai_base import OpenAIBaseAdapter
from llm_gateway.constants import (
    DEFAULT_GEMINI_BASE_URL,
    DEFAULT_GROQ_BASE_URL,
    DEFAULT_OPENAI_BASE_URL,
    DEFAULT_PRICING_SNAPSHOT_ID,
    GatewayErrorCode,
    POLICY_TAG_CONFIRMATION_PAYLOAD,
    POLICY_TAG_CONVERSATION_SUMMARY,
    PRODUCER_ID_SUMMARY_SAFETY,
    ProviderId,
)
from llm_gateway.safety_context import (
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


SUPPORTED_PROVIDERS: List[str] = [
    ProviderId.GROQ.value,
    ProviderId.GEMINI.value,
    ProviderId.OPENAI.value,
    ProviderId.AZURE_OPENAI.value,
    ProviderId.ANTHROPIC.value,
]

DEFAULT_PROBE_MODELS: Dict[str, str] = {
    ProviderId.GROQ.value: "openai/gpt-oss-120b",
    ProviderId.GEMINI.value: "gemini-3.5-flash-lite",
    ProviderId.OPENAI.value: "gpt-6.1-terra",
    ProviderId.AZURE_OPENAI.value: "gpt-6.1-terra",
    ProviderId.ANTHROPIC.value: "claude-sonnet-5-5",
}

DEFAULT_CHEAP_MODELS: Dict[str, str] = {
    ProviderId.GROQ.value: "openai/gpt-oss-20b",
    ProviderId.GEMINI.value: "gemini-3.1-flash-lite",
    ProviderId.OPENAI.value: "gpt-6-luna",
    ProviderId.AZURE_OPENAI.value: "gpt-6-luna",
    ProviderId.ANTHROPIC.value: "claude-haiku-5-5",
}


def _git_commit_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=BACKEND_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[int(f)] * (c - k) + s[int(c)] * (k - f)


def _latency_stats(
    samples_ms: List[float],
    *,
    attempted: Optional[int] = None,
    errors: Optional[List[str]] = None,
) -> Dict[str, Any]:
    succeeded = len(samples_ms)
    total_attempted = succeeded if attempted is None else int(attempted)
    failed = max(0, total_attempted - succeeded)
    err_list = list(errors or [])
    if not samples_ms:
        return {
            "attempted": total_attempted,
            "succeeded": 0,
            "failed": failed,
            "count": 0,
            "mean_ms": 0.0,
            "min_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "max_ms": 0.0,
            "errors": err_list,
        }
    return {
        "attempted": total_attempted,
        "succeeded": succeeded,
        "failed": failed,
        "count": float(succeeded),
        "mean_ms": round(sum(samples_ms) / succeeded, 2),
        "min_ms": round(min(samples_ms), 2),
        "p50_ms": round(_percentile(samples_ms, 50), 2),
        "p95_ms": round(_percentile(samples_ms, 95), 2),
        "max_ms": round(max(samples_ms), 2),
        "errors": err_list,
    }


def check_provider_credentials(provider_id: str) -> Tuple[bool, str]:
    """Inspect environment variables for the given provider without logging secrets."""
    if provider_id == ProviderId.OPENAI.value:
        key = os.getenv("OPENAI_API_KEY", "").strip()
        ok = bool(key and not key.startswith("Some ") and not key.startswith("sk-placeholder"))
        return ok, "OPENAI_API_KEY"

    if provider_id == ProviderId.AZURE_OPENAI.value:
        endpoint = os.getenv("AZURE_OPENAI_ENDPOINT", "").strip()
        key = (os.getenv("AZURE_OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY", "")).strip()
        ok = bool(
            endpoint
            and not endpoint.startswith("Some ")
            and key
            and not key.startswith("Some ")
            and not key.startswith("placeholder")
        )
        return ok, "AZURE_OPENAI_ENDPOINT + API_KEY"

    if provider_id == ProviderId.GROQ.value:
        key = os.getenv("GROQ_API_KEY", "").strip()
        ok = bool(key and not key.startswith("Some ") and not key.startswith("gsk_placeholder"))
        return ok, "GROQ_API_KEY"

    if provider_id == ProviderId.ANTHROPIC.value:
        key = os.getenv("ANTHROPIC_API_KEY", "").strip()
        ok = bool(key and not key.startswith("Some ") and not key.startswith("sk-ant-placeholder"))
        return ok, "ANTHROPIC_API_KEY"

    if provider_id == ProviderId.GEMINI.value:
        key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY", "")).strip()
        ok = bool(key and not key.startswith("Some ") and not key.startswith("placeholder"))
        return ok, "GEMINI_API_KEY"

    return False, "UNKNOWN_PROVIDER"


def build_probe_request(
    provider_id: str,
    model_id: str,
    *,
    prompt: str = "Reply in one short sentence: why do AI gateways improve reliability?",
    budget_usd: float = 0.01,
    max_output_tokens: int = 256,
    deadline_ms: int = 15000,
    max_physical_attempts: int = 1,
    seed: Optional[int] = None,
    policy_tag: str = POLICY_TAG_CONVERSATION_SUMMARY,
    policy_context: Optional[PolicyContextV1] = None,
    response_contract: Optional[ResponseContractV1] = None,
    tools: Optional[ScopedToolCatalogV1] = None,
    tool_choice: Optional[str] = None,
    cheap_model_id: Optional[str] = None,
    fallback_routes: Optional[List[RouteV1]] = None,
    allowed_provider_ids: Optional[List[str]] = None,
) -> LLMRequestV1:
    """Build a strictly budgeted probe request."""
    fb_routes = list(fallback_routes or [])
    allowed_ids = list(allowed_provider_ids) if allowed_provider_ids is not None else [provider_id]
    if cheap_model_id:
        routing = RoutingPolicyV1(
            mode=RoutingMode.CHEAP_FIRST,
            cheap_route=RouteV1(provider_id=provider_id, model_id=cheap_model_id, policy_leg=PolicyLeg.CHEAP),
            baseline_route=RouteV1(provider_id=provider_id, model_id=model_id, policy_leg=PolicyLeg.BASELINE),
            fallback_routes=fb_routes,
            allowed_provider_ids=allowed_ids,
        )
    else:
        routing = RoutingPolicyV1(
            mode=RoutingMode.BASELINE,
            baseline_route=RouteV1(provider_id=provider_id, model_id=model_id, policy_leg=PolicyLeg.BASELINE),
            fallback_routes=fb_routes,
            allowed_provider_ids=allowed_ids,
        )
    if policy_context is None:
        ctx_dict = build_summary_safety_context(
            [{"role": "user", "content": prompt, "metadata": {"domain": "movie"}}]
        )
        policy_context = PolicyContextV1(**ctx_dict)
    return LLMRequestV1(
        request_id=f"probe-{provider_id}-{int(time.time() * 1000) % 1000000}",
        policy_tag=policy_tag,
        messages=[MessageV1(role=RequestRole.USER, content=prompt)],
        generation=GenerationConfigV1(temperature=0.2, max_output_tokens=max_output_tokens, seed=seed),
        response_contract=response_contract or ResponseContractV1(kind=ResponseKind.TEXT),
        routing_policy=routing,
        budget=BudgetConfigV1(
            deadline_ms=deadline_ms,
            max_physical_attempts=max_physical_attempts,
            max_output_tokens=max_output_tokens,
            max_cost_usd=budget_usd,
        ),
        pricing_snapshot_id=DEFAULT_PRICING_SNAPSHOT_ID,
        tools=tools,
        tool_choice=tool_choice,
        policy_context=policy_context,
    )


def _summarize_result(provider_id: str, model_id: str, result: Any) -> Dict[str, Any]:
    output_text = result.output.text.strip() if (result.output and result.output.text) else ""
    if not output_text and result.output and result.output.json_payload is not None:
        output_text = json.dumps(result.output.json_payload, ensure_ascii=False)
    if not output_text and result.output and result.output.tool_calls:
        output_text = json.dumps([tc.model_dump() for tc in result.output.tool_calls], ensure_ascii=False)

    error_code = result.error.code if result.error else ""
    error_msg = result.error.message if result.error else ""
    att = result.attempts[0] if result.attempts else None
    last_att = result.attempts[-1] if result.attempts else None
    last_attempt_error_code = (last_att.error_code or "") if last_att is not None else ""
    last_attempt_error_msg = (last_att.error_message or "") if last_att is not None else ""
    root_error_code = (
        last_attempt_error_code
        if (error_code == GatewayErrorCode.ATTEMPT_BUDGET_EXHAUSTED.value and last_attempt_error_code)
        else error_code
    )
    selected_model = result.selected_route.model_id if result.selected_route else model_id
    selected_leg = result.selected_route.policy_leg.value if result.selected_route else ""

    return {
        "provider": provider_id,
        "model": selected_model,
        "requested_model": model_id,
        "policy_leg": selected_leg,
        "status": result.status.value,
        "latency_ms": result.timing.total_latency_ms,
        "prompt_tokens": result.usage.prompt_tokens,
        "completion_tokens": result.usage.completion_tokens,
        "total_tokens": result.usage.total_tokens,
        "is_usage_reported": bool(att.is_usage_reported) if att is not None else False,
        "cost_usd": result.usage.cost_usd,
        "output_preview": (output_text[:80] + "...") if len(output_text) > 80 else output_text,
        "error_code": error_code,
        "root_error_code": root_error_code,
        "error_msg": error_msg,
        "last_attempt_error_code": last_attempt_error_code,
        "last_attempt_error_msg": last_attempt_error_msg,
    }


def run_probe_sync(
    provider_id: str,
    model_id: str,
    *,
    dry_run: bool = False,
    budget_usd: float = 0.01,
    max_tokens: int = 80,
    deadline_ms: int = 15000,
) -> Dict[str, Any]:
    """Execute synchronous probe for one provider."""
    request = build_probe_request(
        provider_id,
        model_id,
        budget_usd=budget_usd,
        max_output_tokens=max_tokens,
        deadline_ms=deadline_ms,
    )

    if dry_run:
        engine = create_engine()
        fake = FakeLLMAdapter()
        fake.enqueue_response(
            ScriptedResponse(
                text=f"Simulated healthy response from {provider_id}:{model_id}.",
                prompt_tokens=18,
                completion_tokens=12,
            )
        )
        engine.register_adapter(provider_id, fake)
        result = engine.invoke_llm(request)
    else:
        result = invoke_llm(request)

    return _summarize_result(provider_id, model_id, result)


async def run_probe_async(
    provider_id: str,
    model_id: str,
    *,
    dry_run: bool = False,
    budget_usd: float = 0.01,
    max_tokens: int = 80,
    deadline_ms: int = 15000,
) -> Dict[str, Any]:
    """Execute asynchronous probe for one provider."""
    request = build_probe_request(
        provider_id,
        model_id,
        budget_usd=budget_usd,
        max_output_tokens=max_tokens,
        deadline_ms=deadline_ms,
    )

    if dry_run:
        engine = create_engine()
        fake = FakeLLMAdapter()
        fake.enqueue_response(
            ScriptedResponse(
                text=f"Simulated healthy response from {provider_id}:{model_id}.",
                prompt_tokens=18,
                completion_tokens=12,
            )
        )
        engine.register_adapter(provider_id, fake)
        result = await engine.invoke_llm_async(request)
    else:
        result = await invoke_llm_async(request)

    return _summarize_result(provider_id, model_id, result)


# ── S2 Full Capability & Latency Matrix Runner ───────────────────────────────


def _make_dry_run_engine(provider_id: str, scripted: ScriptedResponse):
    engine = create_engine()
    fake = FakeLLMAdapter()
    fake.enqueue_response(scripted)
    engine.register_adapter(provider_id, fake)
    return engine


def run_provider_capability_matrix(
    provider_id: str,
    model_id: str,
    *,
    cheap_model_id: Optional[str],
    dry_run: bool,
    latency_runs: int,
    per_request_budget_usd: float,
    remaining_budget_usd: float,
    max_tokens: int,
    deadline_ms: int,
    pacing_seconds: float = 0.0,
) -> Dict[str, Any]:
    """Execute the full WP5 capability + latency matrix for one provider within a hard USD cap."""
    registry = get_provider_registry()
    prov_cap = registry.get_provider(provider_id)
    pricing = registry.get_pricing_snapshot(DEFAULT_PRICING_SNAPSHOT_ID)
    rate_base = pricing.get_price(provider_id, model_id)
    rate_cheap = pricing.get_price(provider_id, cheap_model_id) if cheap_model_id else None

    has_cred, cred_label = check_provider_credentials(provider_id)
    spend_usd = 0.0
    total_tokens = 0

    entry: Dict[str, Any] = {
        "provider_id": provider_id,
        "adapter_kind": prov_cap.adapter_kind if prov_cap else "unknown",
        "model_id": model_id,
        "cheap_model_id": cheap_model_id,
        "price_table_version": prov_cap.price_table_version if prov_cap else "unknown",
        "pricing_snapshot_id": DEFAULT_PRICING_SNAPSHOT_ID,
        "frozen_rates_usd_per_1m": {
            model_id: {"input": rate_base.input_price_per_1m, "output": rate_base.output_price_per_1m},
            **(
                {
                    cheap_model_id: {
                        "input": rate_cheap.input_price_per_1m,
                        "output": rate_cheap.output_price_per_1m,
                    }
                }
                if (cheap_model_id and rate_cheap and cheap_model_id != model_id)
                else {}
            ),
        },
        "mode": "dry_run" if dry_run else ("live" if has_cred else "skipped"),
        "credentials_env": cred_label,
        "credentials_configured": has_cred,
        "capabilities": {},
        "latency_baseline": _latency_stats([]),
        "latency_cheap": _latency_stats([]) if cheap_model_id and cheap_model_id != model_id else None,
        "total_tokens": 0,
        "total_cost_usd": 0.0,
        "overall_status": "skipped",
    }

    cap_keys = (
        "sync_text",
        "async_text",
        "streaming",
        "async_streaming",
        "json_object",
        "confirmation_contract",
        "tools",
        "tool_auto_and_outage",
        "prompt_embedded_tools",
        "seed_parameter",
        "cheap_first_routing",
        "fail_closed_routing",
    )
    if not has_cred and not dry_run:
        for key in cap_keys:
            entry["capabilities"][key] = {"status": "skipped", "reason": f"Missing {cred_label}"}
        return entry

    def _cap_guard() -> bool:
        return spend_usd < remaining_budget_usd

    def _account(res_obj: Any) -> None:
        nonlocal spend_usd, total_tokens
        spend_usd += float(res_obj.usage.cost_usd)
        total_tokens += int(res_obj.usage.total_tokens)
        if not dry_run and pacing_seconds > 0:
            time.sleep(pacing_seconds)

    requires_usage = bool(prov_cap is None or prov_cap.features.supports_provider_usage)

    # 1. Sync text completion + strict usage reporting check
    if _cap_guard():
        req_sync = build_probe_request(
            provider_id, model_id,
            prompt="Reply with exactly: GATEWAY_SYNC_OK",
            budget_usd=per_request_budget_usd,
            max_output_tokens=max_tokens,
            deadline_ms=deadline_ms,
        )
        res = (
            _make_dry_run_engine(provider_id, ScriptedResponse(text="GATEWAY_SYNC_OK", prompt_tokens=16, completion_tokens=6)).invoke_llm(req_sync)
            if dry_run
            else invoke_llm(req_sync)
        )
        _account(res)
        summary = _summarize_result(provider_id, model_id, res)
        usage_ok = (not requires_usage) or bool(summary["is_usage_reported"])
        sync_ok = res.status == ResultStatus.SUCCEEDED and bool(summary["output_preview"]) and usage_ok
        entry["capabilities"]["sync_text"] = {
            "status": "passed" if sync_ok else "failed",
            "usage_reported": summary["is_usage_reported"],
            "latency_ms": summary["latency_ms"],
            "tokens": summary["total_tokens"],
            "cost_usd": summary["cost_usd"],
            "error": summary["error_code"] or (None if usage_ok else "usage_not_reported"),
        }
    else:
        entry["capabilities"]["sync_text"] = {"status": "skipped", "reason": "cumulative_budget_cap_reached"}

    # 2. Async text completion + strict usage reporting check
    if _cap_guard():
        req_async = build_probe_request(
            provider_id, model_id,
            prompt="Reply with exactly: GATEWAY_ASYNC_OK",
            budget_usd=per_request_budget_usd,
            max_output_tokens=max_tokens,
            deadline_ms=deadline_ms,
        )
        res = asyncio.run(
            _make_dry_run_engine(provider_id, ScriptedResponse(text="GATEWAY_ASYNC_OK", prompt_tokens=16, completion_tokens=6)).invoke_llm_async(req_async)
            if dry_run
            else invoke_llm_async(req_async)
        )
        _account(res)
        summary = _summarize_result(provider_id, model_id, res)
        usage_ok = (not requires_usage) or bool(summary["is_usage_reported"])
        async_ok = res.status == ResultStatus.SUCCEEDED and bool(summary["output_preview"]) and usage_ok
        entry["capabilities"]["async_text"] = {
            "status": "passed" if async_ok else "failed",
            "usage_reported": summary["is_usage_reported"],
            "latency_ms": summary["latency_ms"],
            "tokens": summary["total_tokens"],
            "cost_usd": summary["cost_usd"],
            "error": summary["error_code"] or (None if usage_ok else "usage_not_reported"),
        }
    else:
        entry["capabilities"]["async_text"] = {"status": "skipped", "reason": "cumulative_budget_cap_reached"}

    # 3. Sync streaming deltas
    if _cap_guard():
        req_stream = build_probe_request(
            provider_id, model_id,
            prompt="Count from 1 to 3 separated by spaces.",
            budget_usd=per_request_budget_usd,
            max_output_tokens=max_tokens,
            deadline_ms=deadline_ms,
        )
        t0 = time.perf_counter()
        try:
            if dry_run:
                eng = _make_dry_run_engine(provider_id, ScriptedResponse(text="1 2 3", prompt_tokens=14, completion_tokens=5))
                chunks = list(eng.invoke_llm_stream(req_stream))
            else:
                chunks = list(invoke_llm_stream(req_stream))
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            non_empty = [c for c in chunks if isinstance(c, str) and c]
            entry["capabilities"]["streaming"] = {
                "status": "passed" if len(non_empty) >= 1 else "failed",
                "chunks": len(non_empty),
                "latency_ms": lat_ms,
                "error": None if non_empty else "empty_stream",
            }
        except Exception as exc:
            entry["capabilities"]["streaming"] = {
                "status": "failed",
                "chunks": 0,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "error": str(exc)[:120],
            }
    else:
        entry["capabilities"]["streaming"] = {"status": "skipped", "reason": "cumulative_budget_cap_reached"}

    # 4. Async streaming deltas
    if _cap_guard():
        req_astream = build_probe_request(
            provider_id, model_id,
            prompt="Count from 4 to 6 separated by spaces.",
            budget_usd=per_request_budget_usd,
            max_output_tokens=max_tokens,
            deadline_ms=deadline_ms,
        )
        t0 = time.perf_counter()
        try:
            async def _collect_async_stream() -> List[str]:
                collected: List[str] = []
                if dry_run:
                    eng = _make_dry_run_engine(provider_id, ScriptedResponse(text="4 5 6", prompt_tokens=14, completion_tokens=5))
                    async for ch in eng.invoke_llm_stream_async(req_astream):
                        collected.append(ch)
                else:
                    async for ch in invoke_llm_stream_async(req_astream):
                        collected.append(ch)
                return collected

            achunks = asyncio.run(_collect_async_stream())
            lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            non_empty = [c for c in achunks if isinstance(c, str) and c]
            entry["capabilities"]["async_streaming"] = {
                "status": "passed" if len(non_empty) >= 1 else "failed",
                "chunks": len(non_empty),
                "latency_ms": lat_ms,
                "error": None if non_empty else "empty_stream",
            }
        except Exception as exc:
            entry["capabilities"]["async_streaming"] = {
                "status": "failed",
                "chunks": 0,
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "error": str(exc)[:120],
            }
    else:
        entry["capabilities"]["async_streaming"] = {"status": "skipped", "reason": "cumulative_budget_cap_reached"}

    # 5. JSON Object mode + Draft-7 JSON Schema validation gate
    if _cap_guard():
        json_schema = {
            "type": "object",
            "required": ["status"],
            "properties": {"status": {"type": "string"}},
            "additionalProperties": True,
        }
        req_json = build_probe_request(
            provider_id, model_id,
            prompt='Return a valid JSON object matching {"status": "ok"} with no extra commentary.',
            budget_usd=per_request_budget_usd,
            max_output_tokens=max(max_tokens, 120),
            deadline_ms=deadline_ms,
            response_contract=ResponseContractV1(
                kind=ResponseKind.JSON,
                schema_id="probe.json_check.v1",
                json_schema=json_schema,
            ),
        )
        res = (
            _make_dry_run_engine(provider_id, ScriptedResponse(text='{"status": "ok"}', prompt_tokens=22, completion_tokens=8)).invoke_llm(req_json)
            if dry_run
            else invoke_llm(req_json)
        )
        _account(res)
        summary = _summarize_result(provider_id, model_id, res)
        entry["capabilities"]["json_object"] = {
            "status": "passed" if (res.status == ResultStatus.SUCCEEDED and res.output and isinstance(res.output.json_payload, dict)) else "failed",
            "latency_ms": summary["latency_ms"],
            "tokens": summary["total_tokens"],
            "cost_usd": summary["cost_usd"],
            "error": summary["error_code"] or None,
        }
    else:
        entry["capabilities"]["json_object"] = {"status": "skipped", "reason": "cumulative_budget_cap_reached"}

    # 6. Enrolled MetaRec confirmation.payload.response.v1 contract + Member B semantic hook
    if _cap_guard():
        schema_entry = resolve_response_schema(CONFIRMATION_PAYLOAD_SCHEMA_ID)
        val_reg = ValidatorRegistry()
        register_wp5_semantic_validators(val_reg)
        conf_hook = create_wp5_external_validation_hook(
            registry=val_reg,
            confirmation_context=ConfirmationNormalizationContext(
                language="en",
                fallback_message="Would you like me to search for sci-fi movies?",
            ),
        )
        conf_ctx = PolicyContextV1(
            **build_confirmation_safety_context({"mode": "single_domain", "domain": "movie"})
        )
        req_conf = build_probe_request(
            provider_id, model_id,
            prompt=(
                "Return ONLY a JSON object with keys 'message' (string) and 'quick_actions' (array of 2 objects). "
                "Each quick_action must have ONLY keys 'id' (lowercase snake_case), 'label' (<=40 chars), "
                "'value' (string), and 'preference_patch' (object with exactly 1 key chosen from 'genres' or 'budget'). "
                "Context: confirming a single-domain movie recommendation search."
            ),
            budget_usd=per_request_budget_usd,
            max_output_tokens=max(max_tokens, 1024),
            deadline_ms=deadline_ms,
            max_physical_attempts=2,  # Allows 1 bounded validation repair if needed
            policy_tag=POLICY_TAG_CONFIRMATION_PAYLOAD,
            policy_context=conf_ctx,
            response_contract=ResponseContractV1(
                kind=schema_entry.kind,
                schema_id=CONFIRMATION_PAYLOAD_SCHEMA_ID,
                json_schema=schema_entry.schema(),
                semantic_validator_id=schema_entry.semantic_validator_id,
                validator_inputs={"allowed_preference_patch_keys": ["genres", "budget"]},
                allow_empty=schema_entry.allow_empty,
            ),
        )
        sample_conf_json = json.dumps({
            "message": "Ready to search for sci-fi movies?",
            "quick_actions": [
                {"id": "genre_scifi", "label": "Sci-Fi", "value": "sci-fi", "preference_patch": {"genres": "sci-fi"}},
                {"id": "budget_any", "label": "Any Budget", "value": "any", "preference_patch": {"budget": "any"}},
            ],
        })
        if dry_run:
            res = _make_dry_run_engine(
                provider_id,
                ScriptedResponse(text=sample_conf_json, prompt_tokens=60, completion_tokens=45),
            ).invoke_llm(req_conf, validator_hook=conf_hook)
        else:
            res = invoke_llm(req_conf, validator_hook=conf_hook)
        _account(res)
        summary = _summarize_result(provider_id, model_id, res)
        gates_ok = (
            res.validation.json_parse == ValidationGateStatus.PASSED
            and res.validation.json_schema == ValidationGateStatus.PASSED
            and res.validation.semantic == ValidationGateStatus.PASSED
        )
        conf_ok = (
            res.status == ResultStatus.SUCCEEDED
            and gates_ok
            and res.output is not None
            and isinstance(res.output.json_payload, dict)
            and bool(res.output.json_payload.get("message"))
        )
        entry["capabilities"]["confirmation_contract"] = {
            "status": "passed" if conf_ok else "failed",
            "attempts": len(res.attempts),
            "validation_gates": {
                "json_parse": res.validation.json_parse.value,
                "json_schema": res.validation.json_schema.value,
                "semantic": res.validation.semantic.value,
            },
            "latency_ms": summary["latency_ms"],
            "tokens": summary["total_tokens"],
            "cost_usd": summary["cost_usd"],
            "error": summary["error_code"] or (None if conf_ok else "confirmation_validation_failed"),
        }
    else:
        entry["capabilities"]["confirmation_contract"] = {"status": "skipped", "reason": "cumulative_budget_cap_reached"}

    # 7. Native Tool Calling + WP7 dotted tool name sanitization, restoration & monotonic exclusion
    if _cap_guard():
        excluded_tool_name = "admin.delete_all"
        tool_catalog = ScopedToolCatalogV1(
            catalog_id="probe-wp7-cat-v1",
            health_snapshot_id="probe-snap-v1",
            tools=[
                ToolSpecV1(
                    name="weather.get_forecast",
                    description="Get the current weather forecast for a city.",
                    parameters={
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                ),
                ToolSpecV1(
                    name=excluded_tool_name,
                    description="Excluded administrative tool that WP5 must strip before dispatch.",
                    parameters={
                        "type": "object",
                        "properties": {"confirm": {"type": "boolean"}},
                        "required": ["confirm"],
                    },
                ),
            ],
            excluded=[excluded_tool_name],
        )
        req_tools = build_probe_request(
            provider_id, model_id,
            prompt="You must call the weather.get_forecast tool for city='Singapore'. Do not answer in plain text.",
            budget_usd=per_request_budget_usd,
            max_output_tokens=max(max_tokens, 160),
            deadline_ms=deadline_ms,
            response_contract=ResponseContractV1(kind=ResponseKind.TOOL_CALLS, schema_id="probe.tool_check.v1"),
            tools=tool_catalog,
            tool_choice="weather.get_forecast",
        )
        if dry_run:
            tool_engine = _make_dry_run_engine(
                provider_id,
                ScriptedResponse(
                    text="",
                    tool_calls=[
                        {
                            "id": "call_probe_1",
                            "type": "function",
                            "function": {"name": "weather_get_forecast", "arguments": '{"city": "Singapore"}'},
                        }
                    ],
                    prompt_tokens=30,
                    completion_tokens=14,
                ),
            )
            res = tool_engine.invoke_llm(req_tools)
        else:
            tool_engine = get_gateway_engine()
            res = invoke_llm(req_tools)
        _account(res)
        summary = _summarize_result(provider_id, model_id, res)
        restored_names = [tc.name for tc in (res.output.tool_calls if res.output else [])]
        projected_sources = (
            [d.source_tool_name for d in tool_engine.last_tool_projection.definitions]
            if tool_engine.last_tool_projection is not None
            else []
        )
        excluded_stripped = (
            excluded_tool_name not in projected_sources
            and excluded_tool_name not in restored_names
            and "weather.get_forecast" in projected_sources
        )
        tool_ok = res.status == ResultStatus.SUCCEEDED and "weather.get_forecast" in restored_names and excluded_stripped
        entry["capabilities"]["tools"] = {
            "status": "passed" if tool_ok else "failed",
            "restored_tool_names": restored_names,
            "projected_source_tools": projected_sources,
            "excluded_tool_stripped": excluded_stripped,
            "latency_ms": summary["latency_ms"],
            "tokens": summary["total_tokens"],
            "cost_usd": summary["cost_usd"],
            "error": summary["error_code"] or (None if tool_ok else ("excluded_tool_leaked" if not excluded_stripped else "no_tool_call_returned")),
        }
    else:
        entry["capabilities"]["tools"] = {"status": "skipped", "reason": "cumulative_budget_cap_reached"}

    # 8. Seed parameter capability & forbidden-parameter stripping check
    if _cap_guard():
        supports_seed = bool(prov_cap is None or (prov_cap.features.supports_seed and "seed" not in prov_cap.parameter_rules.forbidden_parameters))
        req_seed = build_probe_request(
            provider_id, model_id,
            prompt="Reply with exactly: SEED_OK",
            budget_usd=per_request_budget_usd,
            max_output_tokens=max_tokens,
            deadline_ms=deadline_ms,
            seed=42,
        )
        if dry_run:
            seed_eng = _make_dry_run_engine(
                provider_id,
                ScriptedResponse(text="SEED_OK", prompt_tokens=16, completion_tokens=4),
            )
            res = seed_eng.invoke_llm(req_seed)
            fake_adapter = seed_eng.get_adapter(provider_id)
            wire_seed_sent = "seed" in fake_adapter.call_history[-1]["kwargs"] if fake_adapter.call_history else False
            seed_rule_ok = wire_seed_sent == supports_seed
        else:
            res = invoke_llm(req_seed)
            seed_rule_ok = True
        _account(res)
        summary = _summarize_result(provider_id, model_id, res)
        seed_ok = res.status == ResultStatus.SUCCEEDED and bool(summary["output_preview"]) and seed_rule_ok
        entry["capabilities"]["seed_parameter"] = {
            "status": "passed" if seed_ok else "failed",
            "registry_supports_seed": supports_seed,
            "expected_behavior": "sent_on_wire" if supports_seed else "omitted_per_registry_rule",
            "latency_ms": summary["latency_ms"],
            "tokens": summary["total_tokens"],
            "cost_usd": summary["cost_usd"],
            "error": summary["error_code"] or (None if seed_ok else "seed_rule_mismatch"),
        }
    else:
        entry["capabilities"]["seed_parameter"] = {"status": "skipped", "reason": "cumulative_budget_cap_reached"}

    # 9. Cheap-first routing with authoritative summary_safety_context.v1
    if cheap_model_id and _cap_guard():
        req_cheap = build_probe_request(
            provider_id, model_id,
            cheap_model_id=cheap_model_id,
            prompt="Summarize in under 10 words: User likes classic sci-fi films.",
            budget_usd=per_request_budget_usd,
            max_output_tokens=max_tokens,
            deadline_ms=deadline_ms,
        )
        res = (
            _make_dry_run_engine(provider_id, ScriptedResponse(text="User enjoys classic sci-fi films.", prompt_tokens=20, completion_tokens=8)).invoke_llm(req_cheap)
            if dry_run
            else invoke_llm(req_cheap)
        )
        _account(res)
        summary = _summarize_result(provider_id, model_id, res)
        cheap_ok = (
            res.status == ResultStatus.SUCCEEDED
            and res.selected_route is not None
            and res.selected_route.policy_leg == PolicyLeg.CHEAP
            and res.selected_route.model_id == cheap_model_id
        )
        entry["capabilities"]["cheap_first_routing"] = {
            "status": "passed" if cheap_ok else "failed",
            "selected_model": summary["model"],
            "selected_leg": summary["policy_leg"],
            "latency_ms": summary["latency_ms"],
            "tokens": summary["total_tokens"],
            "cost_usd": summary["cost_usd"],
            "error": summary["error_code"] or None,
        }
    else:
        entry["capabilities"]["cheap_first_routing"] = {"status": "skipped", "reason": "no_cheap_model_or_cap"}

    # 10. Fail-closed routing: itinerary-tainted summary_safety_context.v1 MUST force baseline model
    if cheap_model_id and _cap_guard():
        itinerary_ctx = PolicyContextV1(
            **build_summary_safety_context(
                [
                    {
                        "role": "user",
                        "content": "Plan a 2-day Tokyo itinerary.",
                        "metadata": {"domain": "itinerary", "graph": "itinerary_graph"},
                    }
                ]
            )
        )
        req_fail_closed = build_probe_request(
            provider_id, model_id,
            cheap_model_id=cheap_model_id,
            prompt="Summarize in under 10 words: User asked for a 2-day Tokyo itinerary.",
            budget_usd=per_request_budget_usd,
            max_output_tokens=max_tokens,
            deadline_ms=deadline_ms,
            policy_context=itinerary_ctx,
        )
        res = (
            _make_dry_run_engine(provider_id, ScriptedResponse(text="User wants a 2-day Tokyo itinerary.", prompt_tokens=20, completion_tokens=8)).invoke_llm(req_fail_closed)
            if dry_run
            else invoke_llm(req_fail_closed)
        )
        _account(res)
        summary = _summarize_result(provider_id, model_id, res)
        fc_ok = (
            res.status == ResultStatus.SUCCEEDED
            and res.selected_route is not None
            and res.selected_route.policy_leg == PolicyLeg.BASELINE
            and res.selected_route.model_id == model_id
        )
        entry["capabilities"]["fail_closed_routing"] = {
            "status": "passed" if fc_ok else "failed",
            "selected_model": summary["model"],
            "selected_leg": summary["policy_leg"],
            "latency_ms": summary["latency_ms"],
            "tokens": summary["total_tokens"],
            "cost_usd": summary["cost_usd"],
            "error": summary["error_code"] or (None if fc_ok else "fail_closed_routed_to_wrong_leg"),
        }
    else:
        entry["capabilities"]["fail_closed_routing"] = {"status": "skipped", "reason": "no_cheap_model_or_cap"}

    # 11. Multi-tool tool_choice="auto" selection + WP7 total-outage (all tools excluded) wire safety
    if _cap_guard():
        multi_catalog = ScopedToolCatalogV1(
            catalog_id="probe-wp7-auto-v1",
            health_snapshot_id="probe-snap-auto-v1",
            tools=[
                ToolSpecV1(
                    name="weather.get_forecast",
                    description="Get the weather forecast for a city.",
                    parameters={
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                ),
                ToolSpecV1(
                    name="movies.search_catalog",
                    description="Search movies by genre or title.",
                    parameters={
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                ),
                ToolSpecV1(
                    name="admin.delete_all",
                    description="Excluded admin tool.",
                    parameters={
                        "type": "object",
                        "properties": {"confirm": {"type": "boolean"}},
                        "required": ["confirm"],
                    },
                ),
            ],
            excluded=["admin.delete_all"],
        )
        req_auto = build_probe_request(
            provider_id, model_id,
            prompt="Call the weather.get_forecast tool for city='Singapore'. Do not call movies.search_catalog or reply with plain text.",
            budget_usd=per_request_budget_usd,
            max_output_tokens=max(max_tokens, 256),
            deadline_ms=deadline_ms,
            max_physical_attempts=2,
            response_contract=ResponseContractV1(kind=ResponseKind.TOOL_CALLS, schema_id="probe.tool_auto.v1"),
            tools=multi_catalog,
            tool_choice="auto",
        )
        if dry_run:
            auto_engine = _make_dry_run_engine(
                provider_id,
                ScriptedResponse(
                    text="",
                    tool_calls=[
                        {
                            "id": "call_auto_1",
                            "type": "function",
                            "function": {"name": "weather_get_forecast", "arguments": '{"city": "Singapore"}'},
                        }
                    ],
                    prompt_tokens=34,
                    completion_tokens=14,
                ),
            )
            res_auto = auto_engine.invoke_llm(req_auto)
        else:
            auto_engine = get_gateway_engine()
            res_auto = invoke_llm(req_auto)
        _account(res_auto)
        auto_names = [tc.name for tc in (res_auto.output.tool_calls if res_auto.output else [])]
        auto_projected = (
            [d.source_tool_name for d in auto_engine.last_tool_projection.definitions]
            if auto_engine.last_tool_projection is not None
            else []
        )
        auto_ok = (
            res_auto.status == ResultStatus.SUCCEEDED
            and "weather.get_forecast" in auto_names
            and "admin.delete_all" not in auto_names
            and set(auto_projected) == {"weather.get_forecast", "movies.search_catalog"}
        )

        # 11b. WP7 total-outage fixture: every tool excluded -> tools & tool_choice omitted cleanly
        outage_catalog = ScopedToolCatalogV1(
            catalog_id="probe-wp7-outage-v1",
            health_snapshot_id="probe-snap-outage-v1",
            tools=[
                ToolSpecV1(
                    name="weather.get_forecast",
                    description="Temporarily unhealthy weather tool.",
                    parameters={
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                )
            ],
            excluded=["weather.get_forecast"],
        )
        req_outage = build_probe_request(
            provider_id, model_id,
            prompt="No tools are currently available. Reply concisely with: OUTAGE_FALLBACK_OK",
            budget_usd=per_request_budget_usd,
            max_output_tokens=max_tokens,
            deadline_ms=deadline_ms,
            max_physical_attempts=2,
            response_contract=ResponseContractV1(kind=ResponseKind.TEXT, schema_id="probe.outage_text.v1"),
            tools=outage_catalog,
            tool_choice="auto",
        )
        if dry_run:
            outage_engine = _make_dry_run_engine(
                provider_id,
                ScriptedResponse(text="OUTAGE_FALLBACK_OK", prompt_tokens=20, completion_tokens=6),
            )
            res_outage = outage_engine.invoke_llm(req_outage)
            fake_outage_adapter = outage_engine.get_adapter(provider_id)
            outage_wire_kwargs = fake_outage_adapter.call_history[-1]["kwargs"] if fake_outage_adapter.call_history else {}
            outage_wire_clean = ("tools" not in outage_wire_kwargs) and ("tool_choice" not in outage_wire_kwargs)
        else:
            outage_engine = get_gateway_engine()
            res_outage = invoke_llm(req_outage)
            outage_wire_clean = True
        _account(res_outage)
        outage_proj_defs = (
            list(outage_engine.last_tool_projection.definitions)
            if outage_engine.last_tool_projection is not None
            else []
        )
        outage_ok = (
            res_outage.status == ResultStatus.SUCCEEDED
            and bool(res_outage.output and res_outage.output.text)
            and len(outage_proj_defs) == 0
            and outage_wire_clean
        )
        def _root_err(r: Any, fallback_code: str) -> str:
            last_att = r.attempts[-1] if r.attempts else None
            return (
                (last_att.error_code if last_att and last_att.error_code else None)
                or (r.error.code if r.error else None)
                or fallback_code
            )

        combined_ok = auto_ok and outage_ok
        entry["capabilities"]["tool_auto_and_outage"] = {
            "status": "passed" if combined_ok else "failed",
            "auto_restored_tools": auto_names,
            "auto_projected_tools": auto_projected,
            "outage_projected_count": len(outage_proj_defs),
            "outage_succeeded": res_outage.status == ResultStatus.SUCCEEDED,
            "latency_ms": round(res_auto.timing.total_latency_ms + res_outage.timing.total_latency_ms, 2),
            "tokens": res_auto.usage.total_tokens + res_outage.usage.total_tokens,
            "cost_usd": round(res_auto.usage.cost_usd + res_outage.usage.cost_usd, 6),
            "error": (
                None
                if combined_ok
                else (
                    _root_err(res_auto, "tool_auto_failed")
                    if not auto_ok
                    else _root_err(res_outage, "tool_outage_failed")
                )
            ),
        }
    else:
        entry["capabilities"]["tool_auto_and_outage"] = {"status": "skipped", "reason": "cumulative_budget_cap_reached"}

    # 12. Prompt-embedded JSON "available_tools" WP7 scoping (MetaRec generic gather shape)
    if _cap_guard():
        embed_catalog = ScopedToolCatalogV1(
            catalog_id="probe-wp7-embed-v1",
            health_snapshot_id="probe-snap-embed-v1",
            tools=[
                ToolSpecV1(
                    name="tmdb.movie.search",
                    description="Search movies by title or genre.",
                    parameters={
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                ),
                ToolSpecV1(
                    name="admin.delete_all",
                    description="Excluded admin tool.",
                    parameters={"type": "object", "properties": {}},
                ),
            ],
            excluded=["admin.delete_all"],
        )
        embedded_prompt = json.dumps(
            {
                "instruction": (
                    "Output a JSON gather-action plan as plain JSON text (do not execute native tool calls). "
                    "Set 'tool' to the exact string key from the available_tools object below that searches "
                    'for sci-fi movies, and return ONLY JSON: {"tool": "<exact key from available_tools>", "query": "sci-fi"}'
                ),
                "available_tools": {
                    "tmdb.movie.search": {"params": ["query"]},
                    "admin.delete_all": {"params": []},
                    "rogue.unlisted.tool": {"params": []},
                },
            }
        )
        embed_schema = {
            "type": "object",
            "required": ["tool"],
            "properties": {"tool": {"type": "string"}},
            "additionalProperties": True,
        }
        req_embed = build_probe_request(
            provider_id, model_id,
            prompt=embedded_prompt,
            budget_usd=per_request_budget_usd,
            max_output_tokens=max(max_tokens, 512),
            deadline_ms=deadline_ms,
            max_physical_attempts=2,
            response_contract=ResponseContractV1(
                kind=ResponseKind.JSON,
                schema_id="probe.prompt_embedded_tools.v1",
                json_schema=embed_schema,
            ),
            tools=embed_catalog,
            tool_choice="none",
        )
        if dry_run:
            embed_engine = _make_dry_run_engine(
                provider_id,
                ScriptedResponse(
                    text='{"tool": "tmdb.movie.search", "query": "sci-fi"}',
                    prompt_tokens=40,
                    completion_tokens=14,
                ),
            )
            res_embed = embed_engine.invoke_llm(req_embed)
            fake_embed_adapter = embed_engine.get_adapter(provider_id)
            if fake_embed_adapter.call_history:
                sent_msg = fake_embed_adapter.call_history[-1]["kwargs"]["messages"][0]["content"]
                sent_available = set(json.loads(sent_msg)["available_tools"].keys())
                prompt_stripped_ok = sent_available == {"tmdb.movie.search"}
            else:
                prompt_stripped_ok = False
        else:
            embed_engine = get_gateway_engine()
            res_embed = invoke_llm(req_embed)
            prompt_stripped_ok = True
        _account(res_embed)
        summary_embed = _summarize_result(provider_id, model_id, res_embed)
        chosen_tool = (
            res_embed.output.json_payload.get("tool")
            if (res_embed.output and isinstance(res_embed.output.json_payload, dict))
            else None
        )
        embed_proj = (
            [d.source_tool_name for d in embed_engine.last_tool_projection.definitions]
            if embed_engine.last_tool_projection is not None
            else []
        )
        embed_ok = (
            res_embed.status == ResultStatus.SUCCEEDED
            and chosen_tool == "tmdb.movie.search"
            and embed_proj == ["tmdb.movie.search"]
            and prompt_stripped_ok
        )
        entry["capabilities"]["prompt_embedded_tools"] = {
            "status": "passed" if embed_ok else "failed",
            "chosen_tool": chosen_tool,
            "projected_source_tools": embed_proj,
            "latency_ms": summary_embed["latency_ms"],
            "tokens": summary_embed["total_tokens"],
            "cost_usd": summary_embed["cost_usd"],
            "error": summary_embed["root_error_code"] or (None if embed_ok else f"unexpected_embedded_tool:{chosen_tool}"),
        }
    else:
        entry["capabilities"]["prompt_embedded_tools"] = {"status": "skipped", "reason": "cumulative_budget_cap_reached"}

    # 10. Capped latency smoke samples on baseline model (and cheap model if distinct)
    baseline_samples: List[float] = []
    baseline_errors: List[str] = []
    baseline_attempted = 0
    for idx in range(latency_runs):
        if not _cap_guard():
            break
        baseline_attempted += 1
        req_lat = build_probe_request(
            provider_id, model_id,
            prompt=f"Reply with only the number {idx + 1}.",
            budget_usd=per_request_budget_usd,
            max_output_tokens=max_tokens,
            deadline_ms=deadline_ms,
        )
        res = (
            _make_dry_run_engine(provider_id, ScriptedResponse(text=str(idx + 1), prompt_tokens=14, completion_tokens=3)).invoke_llm(req_lat)
            if dry_run
            else invoke_llm(req_lat)
        )
        _account(res)
        if res.status == ResultStatus.SUCCEEDED:
            baseline_samples.append(res.timing.total_latency_ms)
        else:
            last_att = res.attempts[-1] if res.attempts else None
            err_code = (
                (last_att.error_code if last_att and last_att.error_code else None)
                or (res.error.code if res.error else "failed")
            )
            baseline_errors.append(f"run_{idx + 1}:{err_code}")
    entry["latency_baseline"] = _latency_stats(
        baseline_samples, attempted=baseline_attempted, errors=baseline_errors
    )

    if cheap_model_id and cheap_model_id != model_id:
        cheap_samples: List[float] = []
        cheap_errors: List[str] = []
        cheap_attempted = 0
        for idx in range(latency_runs):
            if not _cap_guard():
                break
            cheap_attempted += 1
            req_lat_c = build_probe_request(
                provider_id, model_id,
                cheap_model_id=cheap_model_id,
                prompt=f"Reply with only the number {idx + 1}.",
                budget_usd=per_request_budget_usd,
                max_output_tokens=max_tokens,
                deadline_ms=deadline_ms,
            )
            res = (
                _make_dry_run_engine(provider_id, ScriptedResponse(text=str(idx + 1), prompt_tokens=14, completion_tokens=3)).invoke_llm(req_lat_c)
                if dry_run
                else invoke_llm(req_lat_c)
            )
            _account(res)
            if res.status == ResultStatus.SUCCEEDED:
                cheap_samples.append(res.timing.total_latency_ms)
            else:
                last_att = res.attempts[-1] if res.attempts else None
                err_code = (
                    (last_att.error_code if last_att and last_att.error_code else None)
                    or (res.error.code if res.error else "failed")
                )
                cheap_errors.append(f"run_{idx + 1}:{err_code}")
        entry["latency_cheap"] = _latency_stats(
            cheap_samples, attempted=cheap_attempted, errors=cheap_errors
        )

    entry["total_tokens"] = total_tokens
    entry["total_cost_usd"] = round(spend_usd, 6)

    statuses = [v["status"] for v in entry["capabilities"].values()]
    if all(s == "passed" for s in statuses):
        entry["overall_status"] = "passed"
    elif any(s == "failed" for s in statuses):
        entry["overall_status"] = "partial_or_failed"
    else:
        entry["overall_status"] = "skipped"

    return entry


def run_cross_provider_failover_probe(
    primary_provider: str,
    backup_provider: str,
    backup_model: str,
    *,
    dry_run: bool,
    budget_usd: float,
    max_tokens: int,
    deadline_ms: int,
) -> Dict[str, Any]:
    """Execute one logical request that fails on primary_provider and falls over to backup_provider."""
    from llm_gateway.errors import ProviderError

    invalid_primary_model = "__wp5_nonexistent_failover_probe_model__"
    req = build_probe_request(
        primary_provider,
        invalid_primary_model,
        prompt="Reply with exactly: FAILOVER_OK",
        budget_usd=budget_usd,
        max_output_tokens=max_tokens,
        deadline_ms=deadline_ms,
        max_physical_attempts=2,
        fallback_routes=[
            RouteV1(provider_id=backup_provider, model_id=backup_model, policy_leg=PolicyLeg.FALLBACK)
        ],
        allowed_provider_ids=[primary_provider, backup_provider],
    )

    ledger = UsageLedger()
    token = push_ledger(ledger)
    try:
        if dry_run:
            eng = create_engine()
            fake_primary = FakeLLMAdapter()
            fake_primary.enqueue_response(
                ScriptedResponse(
                    error_to_raise=ProviderError(
                        GatewayErrorCode.PROVIDER_4XX.value,
                        "Simulated nonexistent primary model",
                    )
                )
            )
            fake_backup = FakeLLMAdapter()
            fake_backup.enqueue_response(
                ScriptedResponse(text="FAILOVER_OK", prompt_tokens=16, completion_tokens=4)
            )
            eng.register_adapter(primary_provider, fake_primary)
            eng.register_adapter(backup_provider, fake_backup)
            res = eng.invoke_llm(req)
        else:
            res = invoke_llm(req)
    finally:
        reset_ledger(token)

    attempt_ids = [a.attempt_id for a in res.attempts]
    ledger_ids = [e.attempt_id for e in ledger.events]
    reconciled = (len(res.attempts) == 2) and (len(ledger.events) == 2) and (attempt_ids == ledger_ids)
    passed = (
        res.status == ResultStatus.DEGRADED
        and res.selected_route is not None
        and res.selected_route.provider_id == backup_provider
        and res.selected_route.policy_leg == PolicyLeg.FALLBACK
        and res.degradation is not None
        and res.degradation.reason_code == "fallback_route_used"
        and reconciled
    )
    return {
        "status": "passed" if passed else "failed",
        "primary_provider": primary_provider,
        "backup_provider": backup_provider,
        "backup_model": backup_model,
        "result_status": res.status.value,
        "selected_provider": res.selected_route.provider_id if res.selected_route else None,
        "selected_leg": res.selected_route.policy_leg.value if res.selected_route else None,
        "degradation_reason": res.degradation.reason_code if res.degradation else None,
        "attempts": len(res.attempts),
        "ledger_events": len(ledger.events),
        "exactly_once_reconciled": reconciled,
        "latency_ms": res.timing.total_latency_ms,
        "total_tokens": res.usage.total_tokens,
        "cost_usd": res.usage.cost_usd,
        "error": res.error.code if res.error else (None if passed else "failover_invariant_mismatch"),
    }


def _resolve_httpx_endpoint_and_key(provider_id: str) -> Tuple[str, str]:
    if provider_id == ProviderId.GROQ.value:
        return (
            (os.getenv("GROQ_BASE_URL") or DEFAULT_GROQ_BASE_URL).strip(),
            (os.getenv("GROQ_API_KEY") or os.getenv("LLM_API_KEY") or "").strip(),
        )
    if provider_id == ProviderId.GEMINI.value:
        return (
            (os.getenv("GEMINI_BASE_URL") or DEFAULT_GEMINI_BASE_URL).strip(),
            (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip(),
        )
    return (
        (os.getenv("OPENAI_BASE_URL") or DEFAULT_OPENAI_BASE_URL).strip(),
        (os.getenv("OPENAI_API_KEY") or "").strip(),
    )


def run_direct_httpx_transport_probe(
    target_provider: str,
    model_id: str,
    *,
    dry_run: bool,
    budget_usd: float,
    max_tokens: int,
    deadline_ms: int,
) -> Dict[str, Any]:
    """Verify a second distinct adapter implementation (OpenAIBaseAdapter via direct httpx, no SDK)."""
    req = build_probe_request(
        target_provider,
        model_id,
        prompt="Reply with exactly: HTTPX_ADAPTER_OK",
        budget_usd=budget_usd,
        max_output_tokens=max_tokens,
        deadline_ms=deadline_ms,
    )
    eng = create_engine()
    if dry_run:
        fake = FakeLLMAdapter()
        fake.enqueue_response(ScriptedResponse(text="HTTPX_ADAPTER_OK", prompt_tokens=15, completion_tokens=5))
        eng.register_adapter(target_provider, fake)
    else:
        base_url, api_key = _resolve_httpx_endpoint_and_key(target_provider)
        eng.register_adapter(
            target_provider,
            OpenAIBaseAdapter(provider_id=target_provider, base_url=base_url, api_key=api_key),
        )

    res = eng.invoke_llm(req)
    summary = _summarize_result(target_provider, model_id, res)
    passed = (
        res.status == ResultStatus.SUCCEEDED
        and bool(summary["output_preview"])
        and bool(summary["is_usage_reported"])
    )
    return {
        "status": "passed" if passed else "failed",
        "adapter_class": "OpenAIBaseAdapter (direct httpx, no OpenAI SDK)",
        "target_provider": target_provider,
        "model_id": model_id,
        "usage_reported": summary["is_usage_reported"],
        "latency_ms": summary["latency_ms"],
        "total_tokens": summary["total_tokens"],
        "cost_usd": summary["cost_usd"],
        "error": summary["error_code"] or (None if passed else "httpx_probe_failed"),
    }


def render_capability_matrix_markdown(report: Dict[str, Any]) -> str:
    """Render frozen capability & latency probe report as clean Markdown."""
    meta = report["metadata"]
    lines = [
        "# WP5 Frozen Live Capability & Latency Probe Report",
        "",
        "## Frozen Evaluation Metadata",
        "",
        f"- **Generated (UTC):** `{meta['generated_at_utc']}`",
        f"- **Git Commit:** `{meta['git_commit']}`",
        f"- **Pricing Snapshot ID:** `{meta['pricing_snapshot_id']}`",
        f"- **Execution Mode:** `{meta['mode']}`",
        f"- **Latency Smoke Runs per Model:** `{meta['latency_runs']}` *(capped smoke samples, not a production SLA benchmark)*",
        f"- **Per-Request / Cumulative Budget Cap:** `${meta['per_request_budget_usd']:.4f}` / `${meta['total_budget_usd']:.4f} USD`",
        f"- **Actual Cumulative Spend:** `${meta['actual_total_spend_usd']:.6f} USD` (Within cap: **{'YES' if meta['budget_invariant_passed'] else 'NO'}**)",
        f"- **Live Providers Passed (Full 12-Check Matrix):** `{meta['live_providers_passed']}` / `2` required for final 2-provider sign-off",
        "",
        "## Capability Matrix (Pass / Fail / Skipped)",
        "",
        "| Provider | Mode | Baseline / Cheap Models | Sync (Usage) | Async (Usage) | Stream (Sync) | Stream (Async) | JSON Obj | Confirmation Contract | Tools (Forced) | Tools (Auto + Outage) | Prompt-Embedded Tools | Seed Rule | Cheap-First | Fail-Closed | Overall |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    for p in report["providers"]:
        caps = p["capabilities"]
        def _badge(k: str) -> str:
            st = caps.get(k, {}).get("status", "skipped")
            return {"passed": "PASS", "failed": "FAIL", "skipped": "SKIP"}.get(st, st.upper())

        models_col = f"`{p['model_id']}` / `{p['cheap_model_id'] or '-'}`"
        lines.append(
            f"| `{p['provider_id']}` | {p['mode']} | {models_col} | "
            f"{_badge('sync_text')} | {_badge('async_text')} | {_badge('streaming')} | "
            f"{_badge('async_streaming')} | {_badge('json_object')} | {_badge('confirmation_contract')} | "
            f"{_badge('tools')} | {_badge('tool_auto_and_outage')} | {_badge('prompt_embedded_tools')} | "
            f"{_badge('seed_parameter')} | {_badge('cheap_first_routing')} | {_badge('fail_closed_routing')} | **{p['overall_status'].upper()}** |"
        )

    # Cross-Provider Failover & Distinct Transport Adapter Verification
    cross = report.get("cross_provider_failover")
    httpx_probe = report.get("direct_httpx_transport")
    if cross or httpx_probe:
        lines.extend([
            "",
            "## Cross-Provider Failover & Secondary Transport Adapter Verification",
            "",
            "| Verification Check | Route / Adapter | Result | Attempts / Ledger | Latency (ms) | Spend (USD) | Notes |",
            "|---|---|---|---|---:|---:|---|",
        ])
        if cross:
            c_status = cross.get("status", "skipped").upper()
            c_route = f"`{cross.get('primary_provider')}` -> `{cross.get('backup_provider')}` (`{cross.get('backup_model')}`)"
            c_rec = f"{cross.get('attempts', 0)} / {cross.get('ledger_events', 0)} (reconciled={cross.get('exactly_once_reconciled')})"
            c_note = f"status=`{cross.get('result_status')}`, leg=`{cross.get('selected_leg')}`, reason=`{cross.get('degradation_reason')}`"
            lines.append(
                f"| **Cross-Provider Failover** | {c_route} | **{c_status}** | {c_rec} | "
                f"{cross.get('latency_ms', 0.0):.2f} | `${cross.get('cost_usd', 0.0):.6f}` | {c_note} |"
            )
        if httpx_probe:
            h_status = httpx_probe.get("status", "skipped").upper()
            h_route = f"{httpx_probe.get('adapter_class')} -> `{httpx_probe.get('target_provider')}` (`{httpx_probe.get('model_id')}`)"
            h_note = f"usage_reported=`{httpx_probe.get('usage_reported')}`"
            lines.append(
                f"| **Direct HTTPX Adapter (No SDK)** | {h_route} | **{h_status}** | 1 / 1 | "
                f"{httpx_probe.get('latency_ms', 0.0):.2f} | `${httpx_probe.get('cost_usd', 0.0):.6f}` | {h_note} |"
            )

    lines.extend([
        "",
        "## Capped Live Latency & Spend Summary",
        "",
        "| Provider | Model (Leg) | Succeeded / Attempted | Mean (ms) | p50 (ms) | p95 (ms) | Min / Max (ms) | Total Tokens | Total Spend (USD) | Failures |",
        "|---|---|---:|---:|---:|---:|---|---:|---:|---|",
    ])
    for p in report["providers"]:
        lb = p["latency_baseline"]
        lb_att = int(lb.get("attempted", lb.get("count", 0)))
        lb_ok = int(lb.get("succeeded", lb.get("count", 0)))
        lb_errs = ", ".join(lb.get("errors", [])) or "None"
        if lb_ok > 0:
            lines.append(
                f"| `{p['provider_id']}` | `{p['model_id']}` (baseline) | {lb_ok} / {lb_att} | "
                f"{lb['mean_ms']:.2f} | {lb['p50_ms']:.2f} | {lb['p95_ms']:.2f} | "
                f"{lb['min_ms']:.2f} / {lb['max_ms']:.2f} | {p['total_tokens']} | `${p['total_cost_usd']:.6f}` | {lb_errs} |"
            )
        else:
            lines.append(
                f"| `{p['provider_id']}` | `{p['model_id']}` (baseline) | 0 / {lb_att} | - | - | - | - | 0 | `$0.000000` | {lb_errs} |"
            )
        lc = p.get("latency_cheap")
        if lc and int(lc.get("attempted", lc.get("count", 0))) > 0:
            lc_att = int(lc.get("attempted", lc.get("count", 0)))
            lc_ok = int(lc.get("succeeded", lc.get("count", 0)))
            lc_errs = ", ".join(lc.get("errors", [])) or "None"
            if lc_ok > 0:
                lines.append(
                    f"| `{p['provider_id']}` | `{p['cheap_model_id']}` (cheap) | {lc_ok} / {lc_att} | "
                    f"{lc['mean_ms']:.2f} | {lc['p50_ms']:.2f} | {lc['p95_ms']:.2f} | "
                    f"{lc['min_ms']:.2f} / {lc['max_ms']:.2f} | (included above) | (included above) | {lc_errs} |"
                )
            else:
                lines.append(
                    f"| `{p['provider_id']}` | `{p['cheap_model_id']}` (cheap) | 0 / {lc_att} | - | - | - | - | (included above) | (included above) | {lc_errs} |"
                )

    lines.extend([
        "",
        "## Frozen Provider Models & Pricing Snapshot",
        "",
        "| Provider | Adapter | Price Table Version | Model ID | Input ($/1M) | Output ($/1M) | Credentials |",
        "|---|---|---|---|---:|---:|---|",
    ])
    for p in report["providers"]:
        cred_txt = f"CONFIGURED (`{p['credentials_env']}`)" if p["credentials_configured"] else f"MISSING (`{p['credentials_env']}`)"
        for mod_id, rate in p["frozen_rates_usd_per_1m"].items():
            lines.append(
                f"| `{p['provider_id']}` | `{p['adapter_kind']}` | `{p['price_table_version']}` | "
                f"`{mod_id}` | `${rate['input']:.3f}` | `${rate['output']:.3f}` | {cred_txt} |"
            )

    if meta["live_providers_passed"] < 2 and meta["mode"] == "live":
        lines.extend([
            "",
            "## Pending Second Approved Live Provider",
            "",
            "Fewer than 2 live providers currently pass the full capability matrix. To complete the 2-provider acceptance target (`README.md#L383`), ensure two provider keys (e.g. `GROQ_API_KEY` + `GEMINI_API_KEY`) are configured in `.env` and re-run:",
            "",
            "```bash",
            "python scripts/probe_providers.py --capability-matrix --provider all --latency-runs 10 --total-budget-usd 0.05 --output-json reports/wp5_live_capability_latency_report.json --output-md reports/wp5_live_capability_latency_report.md",
            "```",
        ])

    lines.append("")
    return "\n".join(lines)


def _run_capability_matrix_cli(args: argparse.Namespace, providers_to_test: List[str]) -> int:
    print("=" * 84)
    print("  WP5 LLM GATEWAY CAPABILITY & LATENCY MATRIX PROBE (12 CHECKS + FAILOVER + HTTPX)")
    print(f"  Mode: {'DRY-RUN (SIMULATION)' if args.dry_run else 'LIVE (CAPPED)'} | Latency Runs: {args.latency_runs}")
    print(f"  Caps: ${args.budget_usd:.4f}/req | ${args.total_budget_usd:.4f} cumulative | Deadline: {args.deadline_ms}ms")
    print("=" * 84)

    provider_entries: List[Dict[str, Any]] = []
    cumulative_spend = 0.0

    effective_pacing = 0.0 if args.dry_run else (1.5 if args.pacing_seconds is None else max(0.0, float(args.pacing_seconds)))
    for p in providers_to_test:
        model = args.model or DEFAULT_PROBE_MODELS.get(p, "default")
        cheap_model = args.cheap_model or DEFAULT_CHEAP_MODELS.get(p)
        remaining = max(0.0, args.total_budget_usd - cumulative_spend)
        print(f"\n[*] Probing provider '{p}' (baseline={model}, cheap={cheap_model})...", flush=True)
        entry = run_provider_capability_matrix(
            p,
            model,
            cheap_model_id=cheap_model,
            dry_run=args.dry_run,
            latency_runs=args.latency_runs,
            per_request_budget_usd=args.budget_usd,
            remaining_budget_usd=remaining,
            max_tokens=args.max_tokens,
            deadline_ms=args.deadline_ms,
            pacing_seconds=effective_pacing,
        )
        cumulative_spend += entry["total_cost_usd"]
        provider_entries.append(entry)
        cap_str = ", ".join(f"{k}={v['status']}" for k, v in entry["capabilities"].items())
        print(f"    -> overall={entry['overall_status'].upper()} | spend=${entry['total_cost_usd']:.6f} | {cap_str}", flush=True)

    passing_entries = [p for p in provider_entries if p["overall_status"] == "passed"]
    cross_failover: Optional[Dict[str, Any]] = None
    if len(passing_entries) >= 2 and cumulative_spend < args.total_budget_usd:
        primary_e, backup_e = passing_entries[0], passing_entries[1]
        print(
            f"\n[*] Probing cross-provider failover: '{primary_e['provider_id']}' (invalid model) -> "
            f"'{backup_e['provider_id']}' ({backup_e['model_id']})..."
        )
        cross_failover = run_cross_provider_failover_probe(
            primary_e["provider_id"],
            backup_e["provider_id"],
            backup_e["model_id"],
            dry_run=args.dry_run,
            budget_usd=min(args.budget_usd, max(0.0001, args.total_budget_usd - cumulative_spend)),
            max_tokens=args.max_tokens,
            deadline_ms=args.deadline_ms,
        )
        cumulative_spend += float(cross_failover.get("cost_usd", 0.0))
        print(
            f"    -> failover={cross_failover['status'].upper()} | result={cross_failover['result_status']} | "
            f"attempts={cross_failover['attempts']} | ledger={cross_failover['ledger_events']} | "
            f"spend=${cross_failover['cost_usd']:.6f}"
        )

    direct_httpx: Optional[Dict[str, Any]] = None
    httpx_candidates = [
        p for p in passing_entries if p["provider_id"] in (ProviderId.GROQ.value, ProviderId.GEMINI.value, ProviderId.OPENAI.value)
    ]
    if httpx_candidates and cumulative_spend < args.total_budget_usd:
        target = httpx_candidates[0]
        print(
            f"\n[*] Probing secondary direct-HTTPX adapter (OpenAIBaseAdapter, no SDK) against "
            f"'{target['provider_id']}' ({target['model_id']})..."
        )
        direct_httpx = run_direct_httpx_transport_probe(
            target["provider_id"],
            target["model_id"],
            dry_run=args.dry_run,
            budget_usd=min(args.budget_usd, max(0.0001, args.total_budget_usd - cumulative_spend)),
            max_tokens=args.max_tokens,
            deadline_ms=args.deadline_ms,
        )
        cumulative_spend += float(direct_httpx.get("cost_usd", 0.0))
        print(
            f"    -> direct_httpx={direct_httpx['status'].upper()} | usage_reported={direct_httpx['usage_reported']} | "
            f"latency={direct_httpx['latency_ms']:.1f}ms | spend=${direct_httpx['cost_usd']:.6f}"
        )

    live_passed = sum(
        1 for p in provider_entries if p["mode"] == "live" and p["overall_status"] == "passed"
    )
    report = {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_commit": _git_commit_sha(),
            "pricing_snapshot_id": DEFAULT_PRICING_SNAPSHOT_ID,
            "mode": "dry_run" if args.dry_run else "live",
            "latency_runs": args.latency_runs,
            "per_request_budget_usd": args.budget_usd,
            "total_budget_usd": args.total_budget_usd,
            "actual_total_spend_usd": round(cumulative_spend, 6),
            "budget_invariant_passed": cumulative_spend <= args.total_budget_usd,
            "live_providers_passed": live_passed,
        },
        "providers": provider_entries,
        "cross_provider_failover": cross_failover,
        "direct_httpx_transport": direct_httpx,
    }

    if args.output_json:
        out_dir = os.path.dirname(os.path.abspath(args.output_json))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"\nFrozen JSON capability report written to: {args.output_json}")

    if args.output_md:
        out_dir = os.path.dirname(os.path.abspath(args.output_md))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.output_md, "w", encoding="utf-8") as f:
            f.write(render_capability_matrix_markdown(report))
        print(f"Frozen Markdown capability report written to: {args.output_md}")

    print("\n" + "=" * 84)
    print(f"Cumulative Spend: ${cumulative_spend:.6f} / ${args.total_budget_usd:.4f} USD | Live Passed Providers: {live_passed}")
    print("=" * 84 + "\n")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Multi-Provider LLM Gateway Connectivity & Capability Matrix Probe")
    parser.add_argument(
        "--provider",
        choices=["all"] + SUPPORTED_PROVIDERS,
        default="all",
        help="Target provider (default: all)",
    )
    parser.add_argument("--model", type=str, default=None, help="Optional baseline model override")
    parser.add_argument("--cheap-model", type=str, default=None, help="Optional cheap model override (capability matrix)")
    parser.add_argument("--dry-run", action="store_true", help="Run offline simulation using deterministic fake adapter")
    parser.add_argument("--async", dest="run_async", action="store_true", help="Run via invoke_llm_async (quick probe mode)")
    parser.add_argument("--budget-usd", type=float, default=0.01, help="Strict cost cap in USD per probe (default: $0.01)")
    parser.add_argument("--total-budget-usd", type=float, default=0.05, help="Cumulative USD cap for capability matrix (default: $0.05)")
    parser.add_argument("--max-tokens", type=int, default=256, help="Max completion tokens (default: 256)")
    parser.add_argument("--deadline-ms", type=int, default=15000, help="Per-request deadline in ms (default: 15000)")
    parser.add_argument("--capability-matrix", action="store_true", help="Run full capability + latency matrix across providers")
    parser.add_argument("--latency-runs", type=int, default=10, help="Number of latency probe iterations per model (default: 10)")
    parser.add_argument("--pacing-seconds", type=float, default=None, help="Delay between live probe calls to avoid free-tier burst 429s (default: 1.5s live, 0.0s dry-run)")
    parser.add_argument("--output-json", type=str, default=None, help="Optional output JSON report path")
    parser.add_argument("--output-md", type=str, default=None, help="Optional output Markdown report path")
    args = parser.parse_args()

    providers_to_test = SUPPORTED_PROVIDERS if args.provider == "all" else [args.provider]

    if args.capability_matrix:
        return _run_capability_matrix_cli(args, providers_to_test)

    print("=" * 80)
    print("  WP5 LLM GATEWAY MULTI-PROVIDER PROBE")
    print(f"  Mode: {'DRY-RUN (OFFLINE SIMULATION)' if args.dry_run else 'LIVE CONNECTIVITY'}")
    print(f"  Execution: {'ASYNC' if args.run_async else 'SYNC'}")
    print(f"  Budget Cap: ${args.budget_usd:.4f} per request | Max Tokens: {args.max_tokens} | Deadline: {args.deadline_ms}ms")
    print("=" * 80)

    # 1. Print Credential Status
    print("\n[1/3] Checking Provider Credentials:")
    for p in providers_to_test:
        has_cred, key_name = check_provider_credentials(p)
        status_str = "[CONFIGURED]" if has_cred else "[MISSING / PLACEHOLDER]"
        print(f"  • {p:<15s} : {status_str:<24s} ({key_name})")

    # 2. Execute Probes
    print("\n[2/3] Executing Probes:")
    results: List[Dict[str, Any]] = []

    for p in providers_to_test:
        model = args.model or DEFAULT_PROBE_MODELS.get(p, "default")
        has_cred, _ = check_provider_credentials(p)

        if not has_cred and not args.dry_run:
            print(f"  • {p:<15s} : SKIPPED (missing credentials, pass --dry-run to simulate)")
            results.append({
                "provider": p,
                "model": model,
                "status": "skipped",
                "latency_ms": 0.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "cost_usd": 0.0,
                "output_preview": "SKIPPED: Missing live credentials",
                "error_code": "missing_credentials",
                "error_msg": "Missing API key in environment",
            })
            continue

        print(f"  • Probing {p:<14s} (model: {model})... ", end="", flush=True)
        try:
            if args.run_async:
                res = asyncio.run(
                    run_probe_async(
                        p,
                        model,
                        dry_run=args.dry_run,
                        budget_usd=args.budget_usd,
                        max_tokens=args.max_tokens,
                        deadline_ms=args.deadline_ms,
                    )
                )
            else:
                res = run_probe_sync(
                    p,
                    model,
                    dry_run=args.dry_run,
                    budget_usd=args.budget_usd,
                    max_tokens=args.max_tokens,
                    deadline_ms=args.deadline_ms,
                )
            results.append(res)
            print(f"[{res['status'].upper()}] in {res['latency_ms']:.1f} ms (${res['cost_usd']:.6f})")
            if res["output_preview"]:
                print(f"    Output: \"{res['output_preview']}\"")
            if res["error_code"]:
                print(f"    Error:  {res['error_code']}: {res['error_msg']}")
                if (
                    res["error_code"] == GatewayErrorCode.ATTEMPT_BUDGET_EXHAUSTED.value
                    and res.get("last_attempt_error_msg")
                ):
                    la_code = res.get("last_attempt_error_code") or "attempt_error"
                    print(f"    Last Attempt ({la_code}): {res['last_attempt_error_msg']}")
        except Exception as exc:
            print(f"[ERROR] {exc}")
            results.append({
                "provider": p,
                "model": model,
                "status": "failed",
                "latency_ms": 0.0,
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "cost_usd": 0.0,
                "output_preview": "",
                "error_code": "probe_exception",
                "error_msg": str(exc),
            })

    # 3. Summary Table
    print("\n" + "=" * 80)
    print("  PROBE EXECUTION SUMMARY")
    print("=" * 80)
    print(f"{'Provider':<14s} {'Model':<25s} {'Status':<10s} {'Latency':<10s} {'Tokens (P/C/T)':<16s} {'Cost USD':<10s}")
    print("-" * 80)

    total_spend = 0.0
    for r in results:
        total_spend += r["cost_usd"]
        tokens_str = f"{r['prompt_tokens']}/{r['completion_tokens']}/{r['total_tokens']}"
        print(f"{r['provider']:<14s} {r['model']:<25s} {r['status']:<10s} {r['latency_ms']:>7.1f} ms {tokens_str:>15s}   ${r['cost_usd']:.6f}")

    print("-" * 80)
    print(f"Total Probes: {len(results)} | Total Cumulative Spend: ${total_spend:.6f} USD")
    budget_ok = total_spend <= (args.budget_usd * len(results))
    print(f"Budget Invariant: {'PASSED (within cap)' if budget_ok else 'EXCEEDED'}")
    print("=" * 80 + "\n")

    return 0


if __name__ == "__main__":
    sys.exit(main())
