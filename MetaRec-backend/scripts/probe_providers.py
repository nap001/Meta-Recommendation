"""Unified Multi-Provider CLI Probe & Frozen Capability/Latency Matrix Runner for WP5 LLM Gateway.

Tests live or dry-run connectivity and full capability matrices against Groq, OpenAI,
Azure OpenAI, and Anthropic under strict per-request and cumulative spending caps.

Usage:
    # Single connectivity probe (legacy/quick mode)
    python scripts/probe_providers.py [--provider {all,openai,azure_openai,groq,anthropic}]
                                      [--dry-run] [--async]
                                      [--budget-usd 0.01] [--max-tokens 30] [--deadline-ms 10000]

    # Full S2 capability + latency matrix with frozen JSON & Markdown reports
    python scripts/probe_providers.py --capability-matrix
                                      [--provider {all,openai,azure_openai,groq,anthropic}]
                                      [--latency-runs 5]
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
    create_engine,
    get_provider_registry,
    invoke_llm,
    invoke_llm_async,
    invoke_llm_stream,
)
from llm_gateway.adapters.fake import FakeLLMAdapter, ScriptedResponse
from llm_gateway.constants import (
    DEFAULT_PRICING_SNAPSHOT_ID,
    GatewayErrorCode,
    POLICY_TAG_CONVERSATION_SUMMARY,
    PRODUCER_ID_SUMMARY_SAFETY,
    ProviderId,
)
from llm_gateway.safety_context import build_summary_safety_context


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


def _latency_stats(samples_ms: List[float]) -> Dict[str, float]:
    if not samples_ms:
        return {"count": 0, "mean_ms": 0.0, "min_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    return {
        "count": float(len(samples_ms)),
        "mean_ms": round(sum(samples_ms) / len(samples_ms), 2),
        "min_ms": round(min(samples_ms), 2),
        "p50_ms": round(_percentile(samples_ms, 50), 2),
        "p95_ms": round(_percentile(samples_ms, 95), 2),
        "max_ms": round(max(samples_ms), 2),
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
    response_contract: Optional[ResponseContractV1] = None,
    tools: Optional[ScopedToolCatalogV1] = None,
    tool_choice: Optional[str] = None,
    cheap_model_id: Optional[str] = None,
) -> LLMRequestV1:
    """Build a strictly budgeted probe request."""
    if cheap_model_id:
        routing = RoutingPolicyV1(
            mode=RoutingMode.CHEAP_FIRST,
            cheap_route=RouteV1(provider_id=provider_id, model_id=cheap_model_id, policy_leg=PolicyLeg.CHEAP),
            baseline_route=RouteV1(provider_id=provider_id, model_id=model_id, policy_leg=PolicyLeg.BASELINE),
            fallback_routes=[],
            allowed_provider_ids=[provider_id],
        )
    else:
        routing = RoutingPolicyV1(
            mode=RoutingMode.BASELINE,
            baseline_route=RouteV1(provider_id=provider_id, model_id=model_id, policy_leg=PolicyLeg.BASELINE),
            fallback_routes=[],
            allowed_provider_ids=[provider_id],
        )
    ctx_dict = build_summary_safety_context(
        [{"role": "user", "content": prompt, "metadata": {"domain": "movie"}}]
    )
    return LLMRequestV1(
        request_id=f"probe-{provider_id}-{int(time.time() * 1000) % 1000000}",
        policy_tag=POLICY_TAG_CONVERSATION_SUMMARY,
        messages=[MessageV1(role=RequestRole.USER, content=prompt)],
        generation=GenerationConfigV1(temperature=0.2, max_output_tokens=max_output_tokens),
        response_contract=response_contract or ResponseContractV1(kind=ResponseKind.TEXT),
        routing_policy=routing,
        budget=BudgetConfigV1(
            deadline_ms=deadline_ms,
            max_physical_attempts=1,  # Strict: single attempt, no hidden amplification
            max_output_tokens=max_output_tokens,
            max_cost_usd=budget_usd,
        ),
        pricing_snapshot_id=DEFAULT_PRICING_SNAPSHOT_ID,
        tools=tools,
        tool_choice=tool_choice,
        policy_context=PolicyContextV1(**ctx_dict),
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

    cap_keys = ("sync_text", "async_text", "streaming", "json_object", "tools", "cheap_first_routing")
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

    # 1. Sync text completion + usage reporting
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
        entry["capabilities"]["sync_text"] = {
            "status": "passed" if (res.status == ResultStatus.SUCCEEDED and bool(summary["output_preview"])) else "failed",
            "usage_reported": summary["is_usage_reported"],
            "latency_ms": summary["latency_ms"],
            "tokens": summary["total_tokens"],
            "cost_usd": summary["cost_usd"],
            "error": summary["error_code"] or None,
        }
    else:
        entry["capabilities"]["sync_text"] = {"status": "skipped", "reason": "cumulative_budget_cap_reached"}

    # 2. Async text completion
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
        entry["capabilities"]["async_text"] = {
            "status": "passed" if (res.status == ResultStatus.SUCCEEDED and bool(summary["output_preview"])) else "failed",
            "usage_reported": summary["is_usage_reported"],
            "latency_ms": summary["latency_ms"],
            "tokens": summary["total_tokens"],
            "cost_usd": summary["cost_usd"],
            "error": summary["error_code"] or None,
        }
    else:
        entry["capabilities"]["async_text"] = {"status": "skipped", "reason": "cumulative_budget_cap_reached"}

    # 3. Streaming deltas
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

    # 4. JSON Object mode + JSON Schema validation gate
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

    # 5. Native Tool Calling + WP7 dotted tool name sanitization & restoration
    if _cap_guard():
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
                )
            ],
            excluded=[],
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
        res = (
            _make_dry_run_engine(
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
            ).invoke_llm(req_tools)
            if dry_run
            else invoke_llm(req_tools)
        )
        _account(res)
        summary = _summarize_result(provider_id, model_id, res)
        restored_names = [tc.name for tc in (res.output.tool_calls if res.output else [])]
        tool_ok = res.status == ResultStatus.SUCCEEDED and "weather.get_forecast" in restored_names
        entry["capabilities"]["tools"] = {
            "status": "passed" if tool_ok else "failed",
            "restored_tool_names": restored_names,
            "latency_ms": summary["latency_ms"],
            "tokens": summary["total_tokens"],
            "cost_usd": summary["cost_usd"],
            "error": summary["error_code"] or (None if tool_ok else "no_tool_call_returned"),
        }
    else:
        entry["capabilities"]["tools"] = {"status": "skipped", "reason": "cumulative_budget_cap_reached"}

    # 6. Cheap-first routing with authoritative summary_safety_context.v1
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

    # 7. Latency samples on baseline model (and cheap model if distinct)
    baseline_samples: List[float] = []
    for idx in range(latency_runs):
        if not _cap_guard():
            break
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
    entry["latency_baseline"] = _latency_stats(baseline_samples)

    if cheap_model_id and cheap_model_id != model_id:
        cheap_samples: List[float] = []
        for idx in range(latency_runs):
            if not _cap_guard():
                break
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
        entry["latency_cheap"] = _latency_stats(cheap_samples)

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
        f"- **Per-Request / Cumulative Budget Cap:** `${meta['per_request_budget_usd']:.4f}` / `${meta['total_budget_usd']:.4f} USD`",
        f"- **Actual Cumulative Spend:** `${meta['actual_total_spend_usd']:.6f} USD` (Within cap: **{'YES' if meta['budget_invariant_passed'] else 'NO'}**)",
        f"- **Live Providers Passed (Full Matrix):** `{meta['live_providers_passed']}` / `2` required for final 2-provider sign-off",
        "",
        "## Capability Matrix (Pass / Fail / Skipped)",
        "",
        "| Provider | Mode | Baseline Model | Cheap Model | Sync | Async | Streaming | JSON Object | Tools (WP7 Dotted) | Cheap-First | Overall |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    for p in report["providers"]:
        caps = p["capabilities"]
        def _badge(k: str) -> str:
            st = caps.get(k, {}).get("status", "skipped")
            return {"passed": "PASS", "failed": "FAIL", "skipped": "SKIP"}.get(st, st.upper())

        lines.append(
            f"| `{p['provider_id']}` | {p['mode']} | `{p['model_id']}` | `{p['cheap_model_id'] or '-'}` | "
            f"{_badge('sync_text')} | {_badge('async_text')} | {_badge('streaming')} | "
            f"{_badge('json_object')} | {_badge('tools')} | {_badge('cheap_first_routing')} | **{p['overall_status'].upper()}** |"
        )

    lines.extend([
        "",
        "## Capped Live Latency & Spend Summary",
        "",
        "| Provider | Model (Leg) | Samples | Mean (ms) | p50 (ms) | p95 (ms) | Min / Max (ms) | Total Tokens | Total Spend (USD) |",
        "|---|---|---:|---:|---:|---:|---|---:|---:|",
    ])
    for p in report["providers"]:
        lb = p["latency_baseline"]
        if lb["count"] > 0:
            lines.append(
                f"| `{p['provider_id']}` | `{p['model_id']}` (baseline) | {int(lb['count'])} | "
                f"{lb['mean_ms']:.2f} | {lb['p50_ms']:.2f} | {lb['p95_ms']:.2f} | "
                f"{lb['min_ms']:.2f} / {lb['max_ms']:.2f} | {p['total_tokens']} | `${p['total_cost_usd']:.6f}` |"
            )
        else:
            lines.append(
                f"| `{p['provider_id']}` | `{p['model_id']}` (baseline) | 0 | - | - | - | - | 0 | `$0.000000` |"
            )
        lc = p.get("latency_cheap")
        if lc and lc["count"] > 0:
            lines.append(
                f"| `{p['provider_id']}` | `{p['cheap_model_id']}` (cheap) | {int(lc['count'])} | "
                f"{lc['mean_ms']:.2f} | {lc['p50_ms']:.2f} | {lc['p95_ms']:.2f} | "
                f"{lc['min_ms']:.2f} / {lc['max_ms']:.2f} | (included above) | (included above) |"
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
            "Only 1 live provider currently has credentials configured in `.env`. To complete the 2-provider manual capability acceptance target (`README.md#L383`), add a second provider key (e.g. `GEMINI_API_KEY`, `OPENAI_API_KEY`, `AZURE_OPENAI_API_KEY` + `AZURE_OPENAI_ENDPOINT`, or `ANTHROPIC_API_KEY`) and re-run:",
            "",
            "```bash",
            "python scripts/probe_providers.py --capability-matrix --provider all --latency-runs 5 --total-budget-usd 0.05 --output-json reports/wp5_live_capability_latency_report.json --output-md reports/wp5_live_capability_latency_report.md",
            "```",
        ])

    lines.append("")
    return "\n".join(lines)


def _run_capability_matrix_cli(args: argparse.Namespace, providers_to_test: List[str]) -> int:
    print("=" * 84)
    print("  WP5 LLM GATEWAY CAPABILITY & LATENCY MATRIX PROBE")
    print(f"  Mode: {'DRY-RUN (SIMULATION)' if args.dry_run else 'LIVE (CAPPED)'} | Latency Runs: {args.latency_runs}")
    print(f"  Caps: ${args.budget_usd:.4f}/req | ${args.total_budget_usd:.4f} cumulative | Deadline: {args.deadline_ms}ms")
    print("=" * 84)

    provider_entries: List[Dict[str, Any]] = []
    cumulative_spend = 0.0

    for p in providers_to_test:
        model = args.model or DEFAULT_PROBE_MODELS.get(p, "default")
        cheap_model = args.cheap_model or DEFAULT_CHEAP_MODELS.get(p)
        remaining = max(0.0, args.total_budget_usd - cumulative_spend)
        print(f"\n[*] Probing provider '{p}' (baseline={model}, cheap={cheap_model})...")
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
        )
        cumulative_spend += entry["total_cost_usd"]
        provider_entries.append(entry)
        cap_str = ", ".join(f"{k}={v['status']}" for k, v in entry["capabilities"].items())
        print(f"    -> overall={entry['overall_status'].upper()} | spend=${entry['total_cost_usd']:.6f} | {cap_str}")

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
    parser.add_argument("--latency-runs", type=int, default=5, help="Number of latency probe iterations per model (default: 5)")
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
