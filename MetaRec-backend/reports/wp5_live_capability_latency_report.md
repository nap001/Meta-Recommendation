# WP5 Frozen Live Capability & Latency Probe Report

## Frozen Evaluation Metadata

- **Generated (UTC):** `2026-12-15T13:36:29Z`
- **Git Commit:** `d54adb16266e33f58f4b6fe171f9b39bb89ed7bb`
- **Pricing Snapshot ID:** `default-pricing-v1`
- **Execution Mode:** `live`
- **Per-Request / Cumulative Budget Cap:** `$0.0100` / `$0.0500 USD`
- **Actual Cumulative Spend:** `$0.000507 USD` (Within cap: **YES**)
- **Live Providers Passed (Full Matrix):** `1` / `2` required for final 2-provider sign-off

## Capability Matrix (Pass / Fail / Skipped)

| Provider | Mode | Baseline Model | Cheap Model | Sync | Async | Streaming | JSON Object | Tools (WP7 Dotted) | Cheap-First | Overall |
|---|---|---|---|---|---|---|---|---|---|---|
| `groq` | live | `openai/gpt-oss-120b` | `openai/gpt-oss-20b` | PASS | PASS | PASS | PASS | PASS | PASS | **PASSED** |
| `openai` | skipped | `gpt-6-mini` | `gpt-6-mini` | SKIP | SKIP | SKIP | SKIP | SKIP | SKIP | **SKIPPED** |
| `azure_openai` | skipped | `gpt-6-mini` | `gpt-6-mini` | SKIP | SKIP | SKIP | SKIP | SKIP | SKIP | **SKIPPED** |
| `anthropic` | skipped | `claude-3-5-haiku-20241022` | `claude-3-5-haiku-20241022` | SKIP | SKIP | SKIP | SKIP | SKIP | SKIP | **SKIPPED** |

## Capped Live Latency & Spend Summary

| Provider | Model (Leg) | Samples | Mean (ms) | p50 (ms) | p95 (ms) | Min / Max (ms) | Total Tokens | Total Spend (USD) |
|---|---|---:|---:|---:|---:|---|---:|---:|
| `groq` | `openai/gpt-oss-120b` (baseline) | 4 | 586.00 | 578.50 | 760.00 | 406.00 / 781.00 | 1961 | `$0.000507` |
| `groq` | `openai/gpt-oss-20b` (cheap) | 5 | 378.20 | 453.00 | 497.00 | 203.00 / 500.00 | (included above) | (included above) |
| `openai` | `gpt-6-mini` (baseline) | 0 | - | - | - | - | 0 | `$0.000000` |
| `azure_openai` | `gpt-6-mini` (baseline) | 0 | - | - | - | - | 0 | `$0.000000` |
| `anthropic` | `claude-3-5-haiku-20241022` (baseline) | 0 | - | - | - | - | 0 | `$0.000000` |

## Frozen Provider Models & Pricing Snapshot

| Provider | Adapter | Price Table Version | Model ID | Input ($/1M) | Output ($/1M) | Credentials |
|---|---|---|---|---:|---:|---|
| `groq` | `openai_compatible` | `pricing-2026-v1` | `openai/gpt-oss-120b` | `$0.150` | `$0.600` | CONFIGURED (`GROQ_API_KEY`) |
| `groq` | `openai_compatible` | `pricing-2026-v1` | `openai/gpt-oss-20b` | `$0.075` | `$0.300` | CONFIGURED (`GROQ_API_KEY`) |
| `openai` | `openai_compatible` | `pricing-2026-v1` | `gpt-6-mini` | `$0.150` | `$0.600` | MISSING (`OPENAI_API_KEY`) |
| `azure_openai` | `azure_openai` | `pricing-2026-v1` | `gpt-6-mini` | `$0.150` | `$0.600` | MISSING (`AZURE_OPENAI_ENDPOINT + API_KEY`) |
| `anthropic` | `anthropic` | `pricing-2026-v1` | `claude-3-5-haiku-20241022` | `$0.800` | `$4.000` | MISSING (`ANTHROPIC_API_KEY`) |

## Pending Second Approved Live Provider

Only 1 live provider currently has credentials configured in `.env`. To complete the 2-provider manual capability acceptance target (`README.md#L383`), add a second provider key (e.g. `OPENAI_API_KEY`, `AZURE_OPENAI_API_KEY` + `AZURE_OPENAI_ENDPOINT`, or `ANTHROPIC_API_KEY`) and re-run:

```bash
python scripts/probe_providers.py --capability-matrix --provider all --latency-runs 5 --total-budget-usd 0.05 --output-json reports/wp5_live_capability_latency_report.json --output-md reports/wp5_live_capability_latency_report.md
```
