# WP5 LLM Gateway — Operations & Rollback Guide

> **Scope:** Member A Handover Deliverable (WP5 S2 W11–13) covering production operations, gradual call-site rollout, incident response, multi-level rollback, pricing/catalog governance, and verification commands for `MetaRec-backend/llm_gateway/`.

---

## 1. Operational Architecture & Safety Invariants

The WP5 LLM Gateway sits above the provider SDKs (`OpenAI`, `AsyncOpenAI`, `AzureOpenAI`, `AsyncAzureOpenAI`, `httpx` for `openai_base` and `anthropic`) and behind backward-compatible seams (`client.py`, `llm_compat.py`, `llm_gateway/legacy_shim.py`, `llm_usage.py`).

### Key Operational Boundaries
- **Logical Request (`LLMRequestV1`) vs. Policy Leg vs. Physical Attempt (`PhysicalAttemptV1`):**
  - One logical request may execute one or more **policy legs** (`cheap`, `baseline`, `escalation`, `fallback`), and each leg may execute bounded **physical attempts** (`initial`, `transport_retry`, `compatibility_retry`, `validation_retry`, `route_fallback`).
  - All managed SDK clients are constructed with **`max_retries=0`**, eliminating hidden SDK retry amplification so the gateway is the single retry owner.
- **Fail-Closed Cost Routing (`llm_gateway/engine/routing.py`):**
  - Only two v1 tags are cheap-route eligible:
    - `conversation.summary` — requires authoritative `summary_safety_context.v1` with `contains_itinerary_state=False` and `request_mode=single_domain`.
    - `confirmation.payload` — requires authoritative `confirmation_context.v1` with `contains_itinerary_state=False` and `request_mode=single_domain` (wired upstream from `request_orchestrator.py` through `service._create_confirmation_payload()`).
  - Context must pass strict type checks (`StrictBool`), registered producer-to-tag binding (`TAG_EXPECTED_CONTEXT_PRODUCERS`), version check (`1.0.0`), and freshness window (**300 seconds** max age, **5 seconds** max future skew).
  - All 12 high-risk call sites in `NEVER_CHEAP_ROUTE_TAGS` (gather actions, intent analysis, all 5 itinerary sites, restaurant agent plan/summary, debug endpoints) and any unknown tag **always** take `baseline_route`.
- **Validator Fault Isolation & Opt-In Validation Repair (`llm_gateway/engine/validation_runner.py`, `llm_gateway/engine/repair.py`):**
  - Unhandled exceptions escaping a validator hook (or invalid return types) are classified as terminal, non-retryable **`internal:validator_error`** (`InternalGatewayError`, sanitized error message without leaking secrets), ledgering the single physical attempt without burning retries, escalating routes, or penalizing healthy provider circuit breakers.
  - Versioned validation-repair templates (`RepairTemplateV1`) are **opt-in** per invocation via `repair_template=` (default `None` preserves original-prompt reuse on enrolled legacy calls); applied template versions are recorded on `PhysicalAttemptV1.repair_template_id`.
- **Exactly-Once Usage Accounting (`llm_usage.py`):**
  - Every physical provider invocation — including failed attempts with partial token usage, compatibility retries, validation repairs, discarded cheap attempts, and fallback legs — emits exactly one `UsageEvent` keyed by `attempt_id`.
  - Pre-call rejections (schema preflight, invalid tool scope, budget pre-check) invoke zero providers and record zero usage events.
- **Monotonic WP7 Tool Scoping (`llm_gateway/engine/projection.py`):**
  - Applies to both **native `tools=`** payloads and **prompt-embedded** JSON (`"available_tools"`) / ReAct (`[可用工具]`) blocks.
  - WP5 can only narrow the tool set and can never reintroduce a tool excluded by WP7 — even during failovers or when the kill switch is active.
- **Privacy by Default (`PrivacyConfigV1`):**
  - `allow_prompt_logging=False` by default; gateway attempt logs emit metadata only (IDs, route, attempt kind, status, tokens, cost, safe error codes) and never raw prompts, secrets, or provider payloads.

---

## 2. Environment Variables & Provider Configuration

> Never commit `.env` or log secret values. Credentials are strictly scoped per provider in `OpenAICompatibleAdapter._resolve_config()`, `OpenAIBaseAdapter`, and `AnthropicAdapter` so keys never leak across vendors.

### 2.1 Provider Credentials & Endpoints

| Provider ID | Adapter Kind | Credential Env Var(s) | Endpoint Env Var (Default) | Privacy / Terms Ref |
|---|---|---|---|---|
| `groq` | `openai_compatible` | `GROQ_API_KEY` (fallback `LLM_API_KEY`) | `GROQ_BASE_URL` (`https://api.groq.com/openai/v1`) | `default_policy` |
| `gemini` | `openai_compatible` | `GEMINI_API_KEY` (fallback `GOOGLE_API_KEY`) | `GEMINI_BASE_URL` (`https://generativelanguage.googleapis.com/v1beta/openai/`) | `google_gemini_api_terms` *(Note: Free Tier prompts may be used by Google for product improvement; link Cloud Billing for Paid Tier no-training guarantees)* |
| `openai` | `openai_compatible` | `OPENAI_API_KEY` (fallback `LLM_API_KEY`) | `OPENAI_BASE_URL` (`https://api.openai.com/v1`) | `default_policy` |
| `openai_base` | `openai_base` | `OPENAI_API_KEY` (fallback `LLM_API_KEY`) | `OPENAI_BASE_URL` (`https://api.openai.com/v1`), optional `OPENAI_ORG_ID` | `openai_standard_terms` |
| `azure_openai` | `azure_openai` | `AZURE_OPENAI_API_KEY` | `AZURE_OPENAI_ENDPOINT` (**required**, no default), `AZURE_OPENAI_API_VERSION` (`2024-12-01-preview`) | `default_policy` |
| `anthropic` | `anthropic` | `ANTHROPIC_API_KEY` | `ANTHROPIC_BASE_URL` (`https://api.anthropic.com`), `ANTHROPIC_VERSION` (`2023-06-01`) | `anthropic_standard_terms` |
| `fake_provider` | `fake` | None (in-memory) | `memory://fake_provider` | Offline CI / unit tests only |

### 2.2 Operational Controls & Rollout Knobs

| Variable | Default | Purpose |
|---|---|---|
| `LLM_GATEWAY_KILL_SWITCH` | `false` | Emergency global rollback flag (`true`/`1`/`yes`/`on`). Forces all `cheap_first` traffic onto `baseline_route` at process startup. |
| `LLM_GATEWAY_KILL_SWITCH_REASON` | `Manual override` | Audit reason logged and returned by `get_kill_switch_reason()` when `LLM_GATEWAY_KILL_SWITCH=true`. |
| `LLM_GATEWAY_ENROLLED_TAGS` | `conversation.summary,confirmation.payload` | Comma-separated allowlist of tags permitted to enter `cheap_first`. Set to `""` to keep all tags on baseline without activating the global kill switch. |
| `LLM_CHEAP_MODEL` | *(unset)* | Cheap-tier model ID used by `legacy_shim.py` for enrolled low-risk tags. When unset, legacy shim calls remain on `RoutingMode.BASELINE`. |
| `LLM_SDK_MAX_RETRIES` | `2` | Controls gateway-owned counted transport retries in `legacy_shim.py` (underlying SDK clients always use `max_retries=0`). |
| `LLM_GATEWAY_LEGACY_DEADLINE_MS` | `300000` | End-to-end deadline (ms) for legacy shim requests. |
| `LLM_GATEWAY_LEGACY_MAX_COST_USD` | `5.0` | Maximum USD budget per legacy shim request. |
| `LLM_PRICE_INPUT_PER_1M` / `LLM_PRICE_OUTPUT_PER_1M` | `0` | Fallback per-1M token pricing for `llm_usage.py` when outside a frozen `PricingSnapshotV1`. |
| `LLM_PRICE_TABLE_JSON` | *(unset)* | Optional JSON per-model pricing overrides for `llm_usage.py`. |

---

## 3. Safe Gradual Rollout Playbook

Follow a staged rollout when enabling cost routing in staging or production:

### Stage 0 — Baseline Only (Shadow Verification)
Keep all traffic on baseline while verifying structured validation, tool scoping, and exactly-once accounting:
```powershell
$env:LLM_GATEWAY_KILL_SWITCH="false"
$env:LLM_GATEWAY_ENROLLED_TAGS=""
```
Verify with `UsageLedger`:
- `totals_by_leg()` contains only `"baseline"` (and `"fallback"` on outages).
- `len(ledger.events)` equals total physical attempts across all requests.

### Stage 1 — Single-Tag Canary (`conversation.summary`)
Enroll only one low-risk site first:
```powershell
$env:LLM_GATEWAY_ENROLLED_TAGS="conversation.summary"
$env:LLM_CHEAP_MODEL="openai/gpt-oss-20b"   # or gemini-3.1-flash-lite
```
Monitor:
- Validation failure & escalation rate on `conversation.summary`.
- Confirm itinerary-bearing turns (`contains_itinerary_state=True`) still show `policy_leg="baseline"`.
- Confirm `confirmation.payload` and all `NEVER_CHEAP_ROUTE_TAGS` stay 100% on `baseline`.

### Stage 2 — Full v1 Low-Risk Scope
Once Stage 1 metrics meet the non-inferiority bound:
```powershell
$env:LLM_GATEWAY_ENROLLED_TAGS="conversation.summary,confirmation.payload"
```

---

## 4. Incident Response & Multi-Level Rollback Procedures

Choose the narrowest rollback level that contains the incident. Every rollback level **preserves structured validation, WP7 tool-scope enforcement, and exactly-once usage accounting**.

### Level 1 — Single-Tag Disenrollment (Narrowest Blast Radius)
**When to use:** Quality regression, schema validation spike, or unexpected escalation on one enrolled call site (e.g., `conversation.summary`), while other sites remain healthy.

- **Runtime (immediate, thread-safe, no restart):**
  ```python
  from llm_gateway import disable_tag_enrollment, get_enrolled_tags

  disable_tag_enrollment("conversation.summary")
  assert "conversation.summary" not in get_enrolled_tags()
  ```
- **Persistent across restarts (`.env` / deployment config):**
  ```dotenv
  LLM_GATEWAY_ENROLLED_TAGS=confirmation.payload
  ```
- **Expected effect:** `conversation.summary` routes immediately to `PolicyLeg.BASELINE`; `confirmation.payload` continues operating normally.

### Level 2 — Provider Isolation & Circuit-Breaker Failover
**When to use:** One upstream provider suffers elevated 5xx, timeouts, rate-limit storms, or account quota/credit exhaustion (`HTTP 429 credit_balance_exhausted` / `insufficient_quota`).

- **Automatic Gateway Protection (built-in):**
  - **Quota/Billing 429 fast-failover:** `is_quota_exhausted_error()` classifies billing 429s as non-retryable `ProviderError(provider_4xx)`, skipping backoff sleeps and failing over immediately to the next route in `fallback_routes`.
  - **Per-route Circuit Breaker (`RouteCircuitBreaker`):** Trips **OPEN** after **`5` consecutive failures** on a `(provider_id, model_id)` pair. Subsequent requests skip the tripped route without making network calls and route straight to the next fallback leg (`ResultStatus.DEGRADED`, `PolicyLeg.FALLBACK`). After **`30.0 seconds`**, the breaker enters half-open state and allows one probe attempt; a success resets the failure counter to `0`.
- **Manual Provider Disable (immediate in-process):**
  ```python
  from llm_gateway import get_provider_registry

  cap = get_provider_registry().get_provider("openai")
  if cap is not None:
      cap.enabled = False
  ```
  Disabled providers are skipped cleanly during route selection and fail over to configured fallback routes (e.g. `groq` → `gemini`).

### Level 3 — Global Emergency Kill Switch (Broadest, Zero-Downtime)
**When to use:** Broad cheap-model degradation, suspected safety-context producer bug, billing anomaly, or emergency freeze before investigation.

- **Runtime (instantaneous, thread-safe):**
  ```python
  from llm_gateway import set_kill_switch, is_kill_switch_active, get_kill_switch_reason

  set_kill_switch(True, reason="INC-2026-001: Reverting all cheap_first traffic to baseline")
  assert is_kill_switch_active() is True
  ```
- **Environment / Redeploy (survives restarts):**
  ```dotenv
  LLM_GATEWAY_KILL_SWITCH=true
  LLM_GATEWAY_KILL_SWITCH_REASON="INC-2026-001: Reverting all cheap_first traffic to baseline"
  ```
  *(If env vars are updated in-process during testing or reload hooks, call `reset_kill_switch()` to re-read `LLM_GATEWAY_KILL_SWITCH`.)*

#### Guaranteed Invariants While Kill Switch Is Active
1. **Routing:** Every `RoutingMode.CHEAP_FIRST` request starts directly on `routing_policy.baseline_route` (`PolicyLeg.BASELINE`). No cheap-tier model is invoked.
2. **Validation:** `preflight_request_contract()`, JSON parse, JSON Schema, and semantic validation hooks continue running identically.
3. **WP7 Tool Scoping:** Excluded tools remain stripped from both native `tools=` and prompt-embedded payloads; out-of-scope tool calls remain rejected.
4. **Accounting:** Every physical attempt is still recorded once in `UsageLedger` with accurate `attempt_id`, `policy_tag`, `provider_id`, `policy_leg="baseline"`, and `cost_usd`.

### Recovery & Re-Enable Checklist
1. Confirm the root cause is resolved and run a capped single-provider live probe:
   ```powershell
   .\.venv\Scripts\python.exe scripts\probe_providers.py --provider groq --budget-usd 0.01
   .\.venv\Scripts\python.exe scripts\probe_providers.py --provider gemini --budget-usd 0.01
   ```
2. Clear the kill switch (`set_kill_switch(False)` and set `LLM_GATEWAY_KILL_SWITCH=false`).
3. Re-enroll one tag at a time (`enable_tag_enrollment("conversation.summary")` → observe → `enable_tag_enrollment("confirmation.payload")`).
4. Verify `UsageLedger.totals_by_leg()` and validation error counts return to nominal baselines.

---

## 5. Model Catalog & Frozen Pricing Governance

- **Frozen Pricing Snapshots:** Every evaluation and production report binds an explicit `pricing_snapshot_id` (`default-pricing-v1`) and per-provider `price_table_version` (`pricing-2026-v1`) stored in `llm_gateway/registry/store.py`. Never silently substitute live vendor prices into a locked experiment.
- **Active Model Verification:** Before freezing a release or evaluation run:
  1. Audit registered models against live provider `/models` endpoints (e.g., Groq, Gemini, OpenAI) and purge any deprecated/retired model IDs.
  2. Never run live probes inside PR CI; run live capability probes manually under explicit USD caps (`--budget-usd` and `--total-budget-usd`).
- **Optional Dynamic Catalog Sync:** `DynamicProviderRegistry.fetch_and_sync_catalog(url)` enforces **HTTPS-only** URLs and **SSRF protection** (blocks loopback, private RFC1918/link-local IPs, `169.254.169.254`, `metadata.google.internal`, `.local`, `.internal`) and falls back safely to in-memory defaults on fetch/parse errors.

---

## 6. Verification, Diagnostics & Demo Commands

Run all commands from `MetaRec-backend/`:

### 6.1 Reproducible Rollback Demo (Offline Deterministic & Optional Live)
```powershell
# Offline deterministic 6-scenario rollback & safety demo (0 network calls, <1s)
.\.venv\Scripts\python.exe scripts\demo_wp5_rollback.py

# Export machine-readable transcript JSON
.\.venv\Scripts\python.exe scripts\demo_wp5_rollback.py --output-json reports\wp5_rollback_demo_transcript.json

# Optional capped live kill-switch demo against Groq or Gemini (<= $0.01 cap)
.\.venv\Scripts\python.exe scripts\demo_wp5_rollback.py --live --provider groq --budget-usd 0.01
.\.venv\Scripts\python.exe scripts\demo_wp5_rollback.py --live --provider gemini --budget-usd 0.01
```

### 6.2 Offline WP5 Unit & Acceptance Test Suite (CI Gate)
```powershell
$files = Get-ChildItem tests\*.py | Where-Object { $_.Name -match 'gateway|wp5|anthropic|openai|dynamic|llm_|validation|constants|benchmark|conversation_context|conversation_summary|client' -and $_.Name -notmatch 'branch_tree|time_travel' } | ForEach-Object { "tests/$($_.Name)" }
.\.venv\Scripts\python.exe -m pytest @files -q
```

### 6.3 Capped Live Capability Probes & Interactive Request Inspector
```powershell
# Single-provider capped smoke probe
.\.venv\Scripts\python.exe scripts\probe_providers.py --provider groq --budget-usd 0.01
.\.venv\Scripts\python.exe scripts\probe_providers.py --provider gemini --budget-usd 0.01

# Full 2-provider capability & latency matrix report (frozen JSON + Markdown)
.\.venv\Scripts\python.exe scripts\probe_providers.py --capability-matrix --provider all --latency-runs 5 --total-budget-usd 0.05 --output-json reports\wp5_live_capability_latency_report.json --output-md reports\wp5_live_capability_latency_report.md

# Interactive LLMRequestV1 inspector & test runner
.\.venv\Scripts\python.exe scripts\test_llm_request_cli.py --status
.\.venv\Scripts\python.exe scripts\test_llm_request_cli.py --preset minimal_text --provider gemini --dry-run
```

### 6.4 Gateway Latency & Overhead Benchmark
```powershell
.\.venv\Scripts\python.exe scripts\benchmark_gateway_overhead.py --samples 500 --leg-samples 150 --output-json reports\wp5_gateway_overhead_benchmark.json --output-md reports\wp5_gateway_overhead_benchmark.md
```

---

## 7. Post-Incident Audit & Telemetry Inspection

Inspect execution outcomes without exposing prompt content:

- **Per-Request Trace (`LLMResultV1`):**
  - `result.status`: `succeeded`, `degraded` (fallback/escalation released a valid output), or `failed`.
  - `result.selected_route`: `{provider_id, model_id, policy_leg}` for the released output.
  - `result.attempts`: ordered `PhysicalAttemptV1[]` showing `attempt_id`, `attempt_kind`, `outcome`, `http_status`, `latency_ms`, `applied_compatibility_changes`, `repair_template_id`, `error_code`, `prompt_tokens`, `completion_tokens`, `cost_usd`, and `price_table_version`.
  - `result.validation`: `{json_parse, json_schema, semantic, validator_id, errors}`.
  - `result.degradation`: `{reason_code, from_route, to_route, released_fallback}` when degraded.
- **Aggregate Accounting (`UsageLedger`):**
  - `ledger.totals`: overall prompt/completion/total tokens and `cost_usd`.
  - `ledger.totals_by_tag()`: spend and attempt counts grouped by `policy_tag`.
  - `ledger.totals_by_provider()`: spend and attempt counts grouped by `provider_id`.
  - `ledger.totals_by_leg()`: spend and attempt counts grouped by `policy_leg` (`cheap`, `baseline`, `escalation`, `fallback`) — primary signal confirming rollback took effect.
