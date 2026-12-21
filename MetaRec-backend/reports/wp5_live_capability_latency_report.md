# WP5 Frozen Live Capability & Latency Probe Report

## Frozen Evaluation Metadata

- **Generated (UTC):** `2026-12-21T07:38:07Z`
- **Git Commit:** `28ee4a1d37ce0b1432bf99c11016836cd690e6a5`
- **Pricing Snapshot ID:** `default-pricing-v1`
- **Execution Mode:** `live`
- **Per-Request / Cumulative Budget Cap:** `$0.0100` / `$0.0500 USD`
- **Actual Cumulative Spend:** `$0.000982 USD` (Within cap: **YES**)
- **Live Providers Passed (Full Matrix):** `2` / `2` required for final 2-provider sign-off

## Capability Matrix (Pass / Fail / Skipped)

| Provider | Mode | Baseline Model | Cheap Model | Sync | Async | Streaming | JSON Object | Tools (WP7 Dotted) | Cheap-First | Overall |
|---|---|---|---|---|---|---|---|---|---|---|
| `groq` | live | `openai/gpt-oss-120b` | `openai/gpt-oss-20b` | PASS | PASS | PASS | PASS | PASS | PASS | **PASSED** |
| `gemini` | live | `gemini-3.5-flash-lite` | `gemini-3.1-flash-lite` | PASS | PASS | PASS | PASS | PASS | PASS | **PASSED** |
| `openai` | live | `gpt-6.1-terra` | `gpt-6-luna` | FAIL | FAIL | FAIL | FAIL | FAIL | FAIL | **PARTIAL_OR_FAILED** |
| `azure_openai` | skipped | `gpt-6.1-terra` | `gpt-6-luna` | SKIP | SKIP | SKIP | SKIP | SKIP | SKIP | **SKIPPED** |
| `anthropic` | skipped | `claude-sonnet-5-5` | `claude-haiku-5-5` | SKIP | SKIP | SKIP | SKIP | SKIP | SKIP | **SKIPPED** |

## Capped Live Latency & Spend Summary

| Provider | Model (Leg) | Samples | Mean (ms) | p50 (ms) | p95 (ms) | Min / Max (ms) | Total Tokens | Total Spend (USD) |
|---|---|---:|---:|---:|---:|---|---:|---:|
| `groq` | `openai/gpt-oss-120b` (baseline) | 5 | 418.80 | 453.00 | 484.00 | 235.00 / 484.00 | 2043 | `$0.000788` |
| `groq` | `openai/gpt-oss-20b` (cheap) | 5 | 528.00 | 547.00 | 574.80 | 437.00 / 578.00 | (included above) | (included above) |
| `gemini` | `gemini-3.5-flash-lite` (baseline) | 5 | 2065.60 | 1000.00 | 4015.80 | 719.00 / 4094.00 | 269 | `$0.000194` |
| `gemini` | `gemini-3.1-flash-lite` (cheap) | 4 | 3125.00 | 2054.50 | 7169.05 | 500.00 / 7891.00 | (included above) | (included above) |
| `openai` | `gpt-6.1-terra` (baseline) | 0 | - | - | - | - | 0 | `$0.000000` |
| `azure_openai` | `gpt-6.1-terra` (baseline) | 0 | - | - | - | - | 0 | `$0.000000` |
| `anthropic` | `claude-sonnet-5-5` (baseline) | 0 | - | - | - | - | 0 | `$0.000000` |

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
