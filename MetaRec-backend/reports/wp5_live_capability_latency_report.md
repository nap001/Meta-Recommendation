# WP5 Frozen Live Capability & Latency Probe Report

## Frozen Evaluation Metadata

- **Generated (UTC):** `2026-12-26T16:40:10Z`
- **Git Commit:** `091a27e777743e60315fd61ee8eae6c6cc5ce726`
- **Pricing Snapshot ID:** `default-pricing-v1`
- **Execution Mode:** `live`
- **Latency Smoke Runs per Model:** `5` *(capped smoke samples, not a production SLA benchmark)*
- **Per-Request / Cumulative Budget Cap:** `$0.0100` / `$0.0500 USD`
- **Actual Cumulative Spend:** `$0.001765 USD` (Within cap: **YES**)
- **Live Providers Passed (Full 9-Check Matrix):** `2` / `2` required for final 2-provider sign-off

## Capability Matrix (Pass / Fail / Skipped)

| Provider | Mode | Baseline / Cheap Models | Sync (Usage) | Async (Usage) | Stream (Sync) | Stream (Async) | JSON Obj | Confirmation Contract | Tools (WP7 Dotted + Excl.) | Seed Rule | Cheap-First | Overall |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `groq` | live | `openai/gpt-oss-120b` / `openai/gpt-oss-20b` | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | **PASSED** |
| `gemini` | live | `gemini-3.5-flash-lite` / `gemini-3.1-flash-lite` | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | PASS | **PASSED** |
| `openai` | live | `gpt-6.1-terra` / `gpt-6-luna` | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | **PARTIAL_OR_FAILED** |
| `azure_openai` | skipped | `gpt-6.1-terra` / `gpt-6-luna` | SKIP | SKIP | SKIP | SKIP | SKIP | SKIP | SKIP | SKIP | SKIP | **SKIPPED** |
| `anthropic` | skipped | `claude-sonnet-5-5` / `claude-haiku-5-5` | SKIP | SKIP | SKIP | SKIP | SKIP | SKIP | SKIP | SKIP | SKIP | **SKIPPED** |

## Cross-Provider Failover & Secondary Transport Adapter Verification

| Verification Check | Route / Adapter | Result | Attempts / Ledger | Latency (ms) | Spend (USD) | Notes |
|---|---|---|---|---:|---:|---|
| **Cross-Provider Failover** | `groq` -> `gemini` (`gemini-3.5-flash-lite`) | **PASSED** | 2 / 2 (reconciled=True) | 844.00 | `$0.000013` | status=`degraded`, leg=`fallback`, reason=`fallback_route_used` |
| **Direct HTTPX Adapter (No SDK)** | OpenAIBaseAdapter (direct httpx, no OpenAI SDK) -> `groq` (`openai/gpt-oss-120b`) | **PASSED** | 1 / 1 | 765.00 | `$0.000062` | usage_reported=`True` |

## Capped Live Latency & Spend Summary

| Provider | Model (Leg) | Succeeded / Attempted | Mean (ms) | p50 (ms) | p95 (ms) | Min / Max (ms) | Total Tokens | Total Spend (USD) | Failures |
|---|---|---:|---:|---:|---:|---|---:|---:|---|
| `groq` | `openai/gpt-oss-120b` (baseline) | 3 / 5 | 318.00 | 219.00 | 486.30 | 219.00 / 516.00 | 2480 | `$0.001048` | run_3:rate_limited, run_5:rate_limited |
| `groq` | `openai/gpt-oss-20b` (cheap) | 5 / 5 | 428.20 | 468.00 | 553.60 | 203.00 / 563.00 | (included above) | (included above) | None |
| `gemini` | `gemini-3.5-flash-lite` (baseline) | 5 / 5 | 1328.20 | 1094.00 | 2347.00 | 672.00 / 2625.00 | 537 | `$0.000642` | None |
| `gemini` | `gemini-3.1-flash-lite` (cheap) | 4 / 5 | 9538.75 | 8460.50 | 15119.90 | 5296.00 / 15938.00 | (included above) | (included above) | run_3:timeout |
| `openai` | `gpt-6.1-terra` (baseline) | 0 / 5 | - | - | - | - | 0 | `$0.000000` | run_1:provider_4xx, run_2:provider_4xx, run_3:provider_4xx, run_4:provider_4xx, run_5:provider_4xx |
| `openai` | `gpt-6-luna` (cheap) | 0 / 5 | - | - | - | - | (included above) | (included above) | run_1:provider_4xx, run_2:provider_4xx, run_3:provider_4xx, run_4:provider_4xx, run_5:provider_4xx |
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
