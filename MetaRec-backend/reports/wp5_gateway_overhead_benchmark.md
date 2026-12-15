# WP5 LLM Gateway Latency & Overhead Benchmark Report

## Frozen Run Metadata

- **Generated (UTC):** `2026-12-15T13:35:49Z`
- **Git Commit:** `d54adb16266e33f58f4b6fe171f9b39bb89ed7bb`
- **Pricing Snapshot ID:** `default-pricing-v1`
- **Python / Platform:** `3.12.7` (`Windows-11-10.0.26300-SP0`)
- **Baseline Samples / Warmup:** `500` / `50`
- **Specialized Leg Samples:** `150`
- **Acceptance Ceiling (Gateway-Only p95):** `<= 10.0 ms`
- **Acceptance Status:** **PASSED**

## Latency Summary by Execution Path (ms)

| Execution Path | Samples | Mean (ms) | Std (ms) | p50 (ms) | p90 (ms) | p95 (ms) | p99 (ms) | Max (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pure Fake Adapter | 500 | 0.004 | 0.003 | 0.003 | 0.004 | 0.006 | 0.014 | 0.058 |
| Gateway Sync (Total) | 500 | 0.046 | 0.039 | 0.039 | 0.047 | 0.072 | 0.206 | 0.691 |
| Gateway-Only Overhead (Sync) | 500 | 0.046 | 0.039 | 0.039 | 0.047 | 0.072 | 0.206 | 0.691 |
| Gateway Async (Total) | 500 | 0.047 | 0.030 | 0.040 | 0.052 | 0.073 | 0.202 | 0.313 |
| Gateway-Only Overhead (Async) | 500 | 0.047 | 0.030 | 0.040 | 0.052 | 0.073 | 0.202 | 0.313 |
| Accepted-Cheap Leg | 150 | 0.051 | 0.030 | 0.044 | 0.055 | 0.097 | 0.204 | 0.268 |
| Transport Retry Leg | 150 | 100.666 | 59.326 | 102.535 | 181.402 | 189.264 | 197.421 | 200.752 |
| Validation Repair Leg | 150 | 5.453 | 0.814 | 5.374 | 6.147 | 6.483 | 8.599 | 10.981 |
| Route Fallback / Escalation Leg | 150 | 0.107 | 0.062 | 0.071 | 0.192 | 0.226 | 0.329 | 0.359 |

## Separate p50 / p95 Breakdown (WP5 Acceptance View)

| Leg | p50 (ms) | p95 (ms) |
|---|---:|---:|
| Gateway-Only Overhead (Sync) | 0.039 | 0.072 |
| Gateway-Only Overhead (Async) | 0.040 | 0.073 |
| Accepted-Cheap | 0.044 | 0.097 |
| Transport Retry | 102.535 | 189.264 |
| Validation Repair | 5.374 | 6.483 |
| Route Escalation / Fallback | 0.071 | 0.226 |
