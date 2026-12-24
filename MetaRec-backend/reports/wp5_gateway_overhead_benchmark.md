# WP5 LLM Gateway Latency & Overhead Benchmark Report

## Frozen Run Metadata

- **Generated (UTC):** `2026-12-24T16:01:13Z`
- **Git Commit:** `f5cd21e8b7df084aaae5e4c8d33c5ab93fcbfcdc`
- **Pricing Snapshot ID:** `default-pricing-v1`
- **Python / Platform:** `3.12.7` (`Windows-11-10.0.26300-SP0`)
- **Baseline Samples / Warmup:** `500` / `50`
- **Specialized Leg Samples:** `150`
- **Acceptance Ceiling (Gateway-Only p95):** `<= 10.0 ms`
- **Acceptance Status:** **PASSED**

## Latency Summary by Execution Path (ms)

| Execution Path | Samples | Mean (ms) | Std (ms) | p50 (ms) | p90 (ms) | p95 (ms) | p99 (ms) | Max (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Pure Fake Adapter | 500 | 0.008 | 0.008 | 0.007 | 0.009 | 0.012 | 0.021 | 0.162 |
| Gateway Sync (Total) | 500 | 0.097 | 0.060 | 0.088 | 0.116 | 0.145 | 0.275 | 1.062 |
| Gateway-Only Overhead (Sync) | 500 | 0.097 | 0.061 | 0.088 | 0.116 | 0.145 | 0.275 | 1.062 |
| Gateway Async (Total) | 500 | 0.064 | 0.046 | 0.066 | 0.081 | 0.094 | 0.195 | 0.713 |
| Gateway-Only Overhead (Async) | 500 | 0.064 | 0.046 | 0.066 | 0.081 | 0.094 | 0.195 | 0.713 |
| Accepted-Cheap Leg | 150 | 0.052 | 0.055 | 0.045 | 0.053 | 0.057 | 0.116 | 0.714 |
| Transport Retry Leg | 150 | 86.888 | 56.428 | 78.057 | 169.669 | 186.029 | 194.828 | 196.806 |
| Validation Repair Leg | 150 | 8.746 | 2.315 | 8.302 | 11.890 | 12.298 | 13.436 | 13.694 |
| Route Fallback / Escalation Leg | 150 | 0.125 | 0.081 | 0.099 | 0.216 | 0.255 | 0.543 | 0.624 |

## Separate p50 / p95 Breakdown (WP5 Acceptance View)

| Leg | p50 (ms) | p95 (ms) |
|---|---:|---:|
| Gateway-Only Overhead (Sync) | 0.088 | 0.145 |
| Gateway-Only Overhead (Async) | 0.066 | 0.094 |
| Accepted-Cheap | 0.045 | 0.057 |
| Transport Retry | 78.057 | 186.029 |
| Validation Repair | 8.302 | 12.298 |
| Route Escalation / Fallback | 0.099 | 0.255 |
