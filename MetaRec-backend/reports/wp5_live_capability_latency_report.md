# WP5 Frozen Live Capability & Latency Probe Report

## Frozen Evaluation Metadata

- **Generated (UTC):** `2026-12-31T17:53:51Z`
- **Git Commit:** `b272639ec7421fe9b9702cf00cfa18d597ed69cd`
- **Pricing Snapshot ID:** `default-pricing-v1`
- **Execution Mode:** `live`
- **Latency Smoke Runs per Model:** `5` *(capped smoke samples, not a production SLA benchmark)*
- **Per-Request / Cumulative Budget Cap:** `$0.0100` / `$0.0500 USD`
- **Actual Cumulative Spend:** `$0.005100 USD` (Within cap: **YES**)
- **Live Providers Passed (Full 12-Check Matrix):** `3` / `2` required for final 2-provider sign-off

## Capability Matrix (Pass / Fail / Skipped)

| Provider | Mode | Baseline / Cheap Models | Sync (Usage) | Async (Usage) | Stream (Sync) | Stream (Async) | JSON Obj | Confirmation Contract | Tools (Forced) | Tools (Auto + Outage) | Prompt-Embedded Tools | Seed Rule | Cheap-First | Fail-Closed | Overall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `groq` | live | `openai/gpt-oss-120b` / `openai/gpt-oss-20b` | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | **PASSED** |
| `gemini` | live | `gemini-3.5-flash-lite` / `gemini-3.1-flash-lite` | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | **PASSED** |
| `openai` | live | `gpt-6.1-terra` / `gpt-6-luna` | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | **PASSED** |
| `azure_openai` | skipped | `gpt-6.1-terra` / `gpt-6-luna` | SKIP | SKIP | SKIP | SKIP | SKIP | SKIP | SKIP | SKIP | SKIP | SKIP | SKIP | SKIP | **SKIPPED** |
| `anthropic` | skipped | `claude-sonnet-5-5` / `claude-haiku-5-5` | SKIP | SKIP | SKIP | SKIP | SKIP | SKIP | SKIP | SKIP | SKIP | SKIP | SKIP | SKIP | **SKIPPED** |

## Cross-Provider Failover & Secondary Transport Adapter Verification

| Verification Check | Route / Adapter | Result | Attempts / Ledger | Latency (ms) | Spend (USD) | Notes |
|---|---|---|---|---:|---:|---|
| **Cross-Provider Failover** | `groq` -> `gemini` (`gemini-3.5-flash-lite`) | **PASSED** | 2 / 2 (reconciled=True) | 906.00 | `$0.000013` | status=`degraded`, leg=`fallback`, reason=`fallback_route_used` |
| **Direct HTTPX Adapter (No SDK)** | OpenAIBaseAdapter (direct httpx, no OpenAI SDK) -> `groq` (`openai/gpt-oss-120b`) | **PASSED** | 1 / 1 | 688.00 | `$0.000062` | usage_reported=`True` |

## Capped Live Latency & Spend Summary

| Provider | Model (Leg) | Succeeded / Attempted | Mean (ms) | p50 (ms) | p95 (ms) | Min / Max (ms) | Total Tokens | Total Spend (USD) | Failures |
|---|---|---:|---:|---:|---:|---|---:|---:|---|
| `groq` | `openai/gpt-oss-120b` (baseline) | 2 / 5 | 586.00 | 586.00 | 705.70 | 453.00 / 719.00 | 3238 | `$0.001412` | run_1:rate_limited, run_3:rate_limited, run_5:rate_limited |
| `groq` | `openai/gpt-oss-20b` (cheap) | 5 / 5 | 415.60 | 485.00 | 565.60 | 203.00 / 578.00 | (included above) | (included above) | None |
| `gemini` | `gemini-3.5-flash-lite` (baseline) | 5 / 5 | 3456.20 | 3656.00 | 3696.80 | 3062.00 / 3703.00 | 855 | `$0.000852` | None |
| `gemini` | `gemini-3.1-flash-lite` (cheap) | 5 / 5 | 434.40 | 406.00 | 634.40 | 297.00 / 672.00 | (included above) | (included above) | None |
| `openai` | `gpt-6.1-terra` (baseline) | 5 / 5 | 1447.00 | 1484.00 | 1812.60 | 1125.00 / 1875.00 | 1274 | `$0.002761` | None |
| `openai` | `gpt-6-luna` (cheap) | 5 / 5 | 1043.80 | 1078.00 | 1134.60 | 860.00 / 1141.00 | (included above) | (included above) | None |
| `azure_openai` | `gpt-6.1-terra` (baseline) | 0 / 0 | - | - | - | - | 0 | `$0.000000` | None |
| `anthropic` | `claude-sonnet-5-5` (baseline) | 0 / 0 | - | - | - | - | 0 | `$0.000000` | None |

## Frozen Provider Models & Pricing Snapshot

| Provider | Adapter | Price Table Version | Model ID | Input ($/1M) | Output ($/1M) | Credentials |
|---|---|---|---|---:|---:|---|
| `groq` | `openai_compatible` | `pricing-2026-v1` | `openai/gpt-oss-120b` | `$0.330` | `$0.710` | CONFIGURED (`GROQ_API_KEY`) |
| `groq` | `openai_compatible` | `pricing-2026-v1` | `openai/gpt-oss-20b` | `$0.170` | `$0.360` | CONFIGURED (`GROQ_API_KEY`) |
| `gemini` | `openai_compatible` | `pricing-2026-v1` | `gemini-3.5-flash-lite` | `$0.300` | `$2.500` | CONFIGURED (`GEMINI_API_KEY`) |
| `gemini` | `openai_compatible` | `pricing-2026-v1` | `gemini-3.1-flash-lite` | `$0.250` | `$1.500` | CONFIGURED (`GEMINI_API_KEY`) |
| `openai` | `openai_compatible` | `pricing-2026-v1` | `gpt-6.1-terra` | `$1.000` | `$5.000` | CONFIGURED (`OPENAI_API_KEY`) |
| `openai` | `openai_compatible` | `pricing-2026-v1` | `gpt-6-luna` | `$0.100` | `$0.500` | CONFIGURED (`OPENAI_API_KEY`) |
| `azure_openai` | `azure_openai` | `pricing-2026-v1` | `gpt-6.1-terra` | `$1.000` | `$5.000` | MISSING (`AZURE_OPENAI_ENDPOINT + API_KEY`) |
| `azure_openai` | `azure_openai` | `pricing-2026-v1` | `gpt-6-luna` | `$0.100` | `$0.500` | MISSING (`AZURE_OPENAI_ENDPOINT + API_KEY`) |
| `anthropic` | `anthropic` | `pricing-2026-v1` | `claude-sonnet-5-5` | `$2.000` | `$10.000` | MISSING (`ANTHROPIC_API_KEY`) |
| `anthropic` | `anthropic` | `pricing-2026-v1` | `claude-haiku-5-5` | `$0.100` | `$0.500` | MISSING (`ANTHROPIC_API_KEY`) |
