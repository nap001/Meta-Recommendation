# WP5 LLM Gateway Latency & Overhead Benchmark Report

## Frozen Run Metadata

- **Generated (UTC):** `2026-12-21T07:37:29Z`
- **Git Commit:** `28ee4a1d37ce0b1432bf99c11016836cd690e6a5`
- **Pricing Snapshot ID:** `default-pricing-v1`
- **Python / Platform:** `3.12.7` (`Windows-11-10.0.26300-SP0`)
- **Baseline Samples / Warmup:** `500` / `50`
- **Specialized Leg Samples:** `150`
- **Acceptance Ceiling (Gateway-Only p95):** `<= 10.0 ms`
- **Acceptance Status:** **PASSED**

## Latency Summary by Execution Path (ms)

| Execution Path | Samples | Mean (ms) | Std (ms) | p50 (ms) | p90 (ms) | p95 (ms) | p99 (ms) | Max (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pure Fake Adapter | 500 | 0.004 | 0.002 | 0.003 | 0.004 | 0.006 | 0.010 | 0.028 |
| Gateway Sync (Total) | 500 | 0.046 | 0.050 | 0.040 | 0.048 | 0.067 | 0.119 | 1.126 |
| Gateway-Only Overhead (Sync) | 500 | 0.046 | 0.050 | 0.040 | 0.048 | 0.067 | 0.119 | 1.126 |
| Gateway Async (Total) | 500 | 0.052 | 0.038 | 0.041 | 0.064 | 0.121 | 0.209 | 0.378 |
| Gateway-Only Overhead (Async) | 500 | 0.052 | 0.038 | 0.041 | 0.064 | 0.121 | 0.209 | 0.378 |
| Accepted-Cheap Leg | 150 | 0.050 | 0.019 | 0.043 | 0.057 | 0.083 | 0.149 | 0.155 |
| Transport Retry Leg | 150 | 109.224 | 55.949 | 115.247 | 183.863 | 192.802 | 200.138 | 200.475 |
| Validation Repair Leg | 150 | 7.482 | 2.982 | 6.282 | 12.234 | 13.385 | 15.666 | 20.859 |
| Route Fallback / Escalation Leg | 150 | 0.301 | 0.182 | 0.248 | 0.519 | 0.713 | 1.014 | 1.285 |

## Separate p50 / p95 Breakdown (WP5 Acceptance View)

| Leg | p50 (ms) | p95 (ms) |
|---|---:|---:|
| Gateway-Only Overhead (Sync) | 0.040 | 0.067 |
| Gateway-Only Overhead (Async) | 0.041 | 0.121 |
| Accepted-Cheap | 0.043 | 0.083 |
| Transport Retry | 115.247 | 192.802 |
| Validation Repair | 6.282 | 13.385 |
| Route Escalation / Fallback | 0.248 | 0.713 |
