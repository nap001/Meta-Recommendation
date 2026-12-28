"""WP5 Member A regression tests for atomic summary snapshot persistence,
branch-scoped itinerary state monotonicity, missing vs. explicit False handling,
and single-transaction optimistic stale-write protection.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from types import SimpleNamespace
import uuid

import pytest

import business_repositories as br
from business_orm import ConversationORM
from conftest import make_service
from conversation_context import (
    build_conversation_context,
    compute_summary_update,
)
from llm_gateway import kill_switch, legacy_shim
from llm_gateway.safety_context import build_summary_safety_context


pytestmark = [pytest.mark.backend_unit]


class _FakeScalarSession:
    """Minimal DB-free SQLAlchemy async session fake capturing FOR UPDATE queries."""

    def __init__(self, conv_row: ConversationORM | None):
        self._conv_row = conv_row
        self.statements = []
        self.scalar_calls = 0

    async def scalar(self, stmt):
        self.scalar_calls += 1
        self.statements.append(stmt)
        if self._conv_row is None or self._conv_row.deleted_at is not None:
            return None
        return self._conv_row


class _CountingSessionScope:
    def __init__(self, session: _FakeScalarSession, counter: list[int]):
        self._session = session
        self._counter = counter

    async def __aenter__(self):
        self._counter[0] += 1
        return self._session

    async def __aexit__(self, *exc):
        return False


def _make_conv_row(
    *,
    active_branch_id: str = "branch-main",
    metadata_json: dict | None = None,
    deleted_at=None,
) -> tuple[str, str, ConversationORM]:
    user_id = str(uuid.uuid4())
    conv_id = str(uuid.uuid4())
    row = ConversationORM(
        id=conv_id,
        user_id=user_id,
        active_branch_id=active_branch_id,
        metadata_json=deepcopy(metadata_json) if metadata_json is not None else {},
        updated_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        deleted_at=deleted_at,
    )
    return user_id, conv_id, row


def _patch_repo_session(monkeypatch, conv_row: ConversationORM | None) -> tuple[_FakeScalarSession, list[int]]:
    session = _FakeScalarSession(conv_row)
    tx_count = [0]
    monkeypatch.setattr(br, "session_scope", lambda: _CountingSessionScope(session, tx_count))
    return session, tx_count


def _fake_summary_sdk(*outcomes):
    remaining = iter(outcomes)
    calls = []

    async def create(**kwargs):
        calls.append(deepcopy(kwargs))
        outcome = next(remaining)
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=outcome))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )

    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), calls


def _make_branch_messages(branch_id: str, domains: list[str], prefix: str = "m") -> list[dict]:
    return [
        {
            "id": f"{prefix}{idx}",
            "role": "user" if idx % 2 == 0 else "assistant",
            "content": f"{branch_id} turn {idx}",
            "branch_id": branch_id,
            "metadata": {"domain": domain, "branch_id": branch_id},
        }
        for idx, domain in enumerate(domains)
    ]


# ── 1. Single-transaction atomicity & row-level locking ─────────────────────


@pytest.mark.asyncio
async def test_update_summary_uses_single_row_locked_transaction_and_preserves_other_metadata(
    monkeypatch,
):
    repo = br.PostgresConversationRepository()
    user_id, conv_id, conv_row = _make_conv_row(
        active_branch_id="branch-main",
        metadata_json={"unrelated_flag": "keep-me"},
    )
    original_metadata_ref = conv_row.metadata_json
    session, tx_count = _patch_repo_session(monkeypatch, conv_row)

    ok = await repo.update_conversation_context_summary(
        user_id,
        conv_id,
        "Concise summary.",
        "m4",
        contains_itinerary_state=False,
        expected_watermark_id=None,
        expected_branch_id="branch-main",
    )

    assert ok is True
    assert tx_count[0] == 1
    assert session.scalar_calls == 1
    assert session.statements[0]._for_update_arg is not None
    # Fresh dict assigned so SQLAlchemy JSONB dirty tracking always detects mutation.
    assert conv_row.metadata_json is not original_metadata_ref
    assert conv_row.metadata_json["unrelated_flag"] == "keep-me"
    snap = conv_row.metadata_json["context_summary"]
    assert snap["summary"] == "Concise summary."
    assert snap["summarized_through_message_id"] == "m4"
    assert snap["branch_id"] == "branch-main"
    assert snap["contains_itinerary_state"] is False
    assert isinstance(snap["updated_at"], str) and snap["updated_at"]


# ── 2. Missing vs. explicit False & type safety ─────────────────────────────


@pytest.mark.asyncio
async def test_missing_vs_explicit_false_preserved_for_older_conversations(monkeypatch):
    repo = br.PostgresConversationRepository()
    user_id, conv_id, conv_row = _make_conv_row(
        active_branch_id="branch-main",
        metadata_json={
            "context_summary": {
                "summary": "older summary without itinerary key",
                "summarized_through_message_id": "m1",
            }
        },
    )
    _patch_repo_session(monkeypatch, conv_row)

    # 1. Missing (None) stays omitted rather than fabricating False.
    ok = await repo.update_conversation_context_summary(
        user_id,
        conv_id,
        "updated summary without safety flag",
        "m2",
        contains_itinerary_state=None,
        expected_watermark_id="m1",
        expected_branch_id="branch-main",
    )
    assert ok is True
    assert "contains_itinerary_state" not in conv_row.metadata_json["context_summary"]

    # 2. Explicit False persists False.
    ok = await repo.update_conversation_context_summary(
        user_id,
        conv_id,
        "verified non-itinerary summary",
        "m4",
        contains_itinerary_state=False,
        expected_watermark_id="m2",
        expected_branch_id="branch-main",
    )
    assert ok is True
    assert conv_row.metadata_json["context_summary"]["contains_itinerary_state"] is False

    # 3. Later call omitting the flag does not fabricate False for unverified turns.
    ok = await repo.update_conversation_context_summary(
        user_id,
        conv_id,
        "unverified follow-up summary",
        "m6",
        contains_itinerary_state=None,
        expected_watermark_id="m4",
        expected_branch_id="branch-main",
    )
    assert ok is True
    assert "contains_itinerary_state" not in conv_row.metadata_json["context_summary"]


@pytest.mark.asyncio
async def test_repository_rejects_non_bool_contains_itinerary_state(monkeypatch):
    repo = br.PostgresConversationRepository()
    user_id, conv_id, conv_row = _make_conv_row()
    _, tx_count = _patch_repo_session(monkeypatch, conv_row)

    with pytest.raises(TypeError, match="contains_itinerary_state"):
        await repo.update_conversation_context_summary(
            user_id,
            conv_id,
            "summary",
            "m1",
            contains_itinerary_state="false",  # type: ignore[arg-type]
        )
    assert tx_count[0] == 0


# ── 3. Same-branch monotonicity & cross-branch isolation ────────────────────


@pytest.mark.asyncio
async def test_itinerary_state_is_monotonic_within_same_branch(monkeypatch):
    repo = br.PostgresConversationRepository()
    user_id, conv_id, conv_row = _make_conv_row(active_branch_id="branch-main")
    _patch_repo_session(monkeypatch, conv_row)

    assert await repo.update_conversation_context_summary(
        user_id,
        conv_id,
        "itinerary summary",
        "m2",
        contains_itinerary_state=True,
        expected_watermark_id=None,
        expected_branch_id="branch-main",
    ) is True
    assert conv_row.metadata_json["context_summary"]["contains_itinerary_state"] is True

    # Explicit False on same branch must NOT downgrade persisted True.
    assert await repo.update_conversation_context_summary(
        user_id,
        conv_id,
        "later movie summary on same branch",
        "m4",
        contains_itinerary_state=False,
        expected_watermark_id="m2",
        expected_branch_id="branch-main",
    ) is True
    assert conv_row.metadata_json["context_summary"]["contains_itinerary_state"] is True

    # Missing (None) on same branch also preserves persisted True.
    assert await repo.update_conversation_context_summary(
        user_id,
        conv_id,
        "untagged follow-up on same branch",
        "m6",
        contains_itinerary_state=None,
        expected_watermark_id="m4",
        expected_branch_id="branch-main",
    ) is True
    assert conv_row.metadata_json["context_summary"]["contains_itinerary_state"] is True


@pytest.mark.asyncio
async def test_branch_change_does_not_carry_over_previous_branch_itinerary_state(monkeypatch):
    repo = br.PostgresConversationRepository()
    user_id, conv_id, conv_row = _make_conv_row(
        active_branch_id="branch-a",
        metadata_json={
            "context_summary": {
                "summary": "Branch A itinerary plan",
                "summarized_through_message_id": "a4",
                "branch_id": "branch-a",
                "contains_itinerary_state": True,
            }
        },
    )
    _patch_repo_session(monkeypatch, conv_row)

    # User switches active branch to branch-b (clean single-domain movie branch).
    conv_row.active_branch_id = "branch-b"

    # Read path: compute_summary_update & build_summary_safety_context isolate branch-b.
    conv_dict = {
        "active_branch_id": "branch-b",
        "metadata": deepcopy(conv_row.metadata_json),
        "messages": (
            _make_branch_messages("branch-a", ["itinerary"] * 6, prefix="a")
            + _make_branch_messages("branch-b", ["movie"] * 6, prefix="b")
        ),
    }
    ctx_b = build_conversation_context(conv_dict, active_branch_id="branch-b")
    assert ctx_b.summary == ""  # Branch A prose does not leak into Branch B context

    upd_b = compute_summary_update(conv_dict, active_branch_id="branch-b", window_turns=2, trigger_min=2)
    assert upd_b is not None
    assert upd_b.prior_summary == ""
    assert upd_b.branch_id == "branch-b"
    assert upd_b.prior_watermark_id == "a4"  # CAS slot against currently persisted watermark
    assert upd_b.enforce_preconditions is True
    assert upd_b.contains_itinerary_state is False
    assert upd_b.safety_context is not None
    assert upd_b.safety_context["contains_itinerary_state"] is False
    assert upd_b.safety_context["request_mode"] == "single_domain"

    # Write path: persisting branch-b snapshot does NOT inherit branch-a's True.
    ok = await repo.update_conversation_context_summary(
        user_id,
        conv_id,
        "Branch B movie summary",
        upd_b.new_watermark_id,
        contains_itinerary_state=upd_b.contains_itinerary_state,
        expected_watermark_id=upd_b.prior_watermark_id,
        expected_branch_id=upd_b.branch_id,
    )
    assert ok is True
    snap = conv_row.metadata_json["context_summary"]
    assert snap["branch_id"] == "branch-b"
    assert snap["summarized_through_message_id"] == "b3"
    assert snap["contains_itinerary_state"] is False


def test_build_summary_safety_context_branch_and_malformed_flag_semantics():
    movie_msgs = [{"role": "user", "metadata": {"domain": "movie"}}]

    # Same branch inherits True
    same_branch_meta = {
        "context_summary": {
            "summary": "prior",
            "branch_id": "branch-a",
            "contains_itinerary_state": True,
        }
    }
    ctx_same = build_summary_safety_context(
        movie_msgs, conversation_metadata=same_branch_meta, active_branch_id="branch-a"
    )
    assert ctx_same["contains_itinerary_state"] is True
    assert ctx_same["safety_class"] == "itinerary"

    # Different branch ignores branch-a taint
    ctx_other = build_summary_safety_context(
        movie_msgs, conversation_metadata=same_branch_meta, active_branch_id="branch-b"
    )
    assert ctx_other["contains_itinerary_state"] is False
    assert ctx_other["request_mode"] == "single_domain"

    # Legacy snapshot without branch_id fails closed on True
    legacy_tainted = {"context_summary": {"summary": "prior", "contains_itinerary_state": True}}
    ctx_legacy_tainted = build_summary_safety_context(
        movie_msgs, conversation_metadata=legacy_tainted, active_branch_id="branch-main"
    )
    assert ctx_legacy_tainted["contains_itinerary_state"] is True

    # Legacy snapshot without contains_itinerary_state inspects messages cleanly
    legacy_missing = {"context_summary": {"summary": "prior", "summarized_through_message_id": "m1"}}
    ctx_legacy_missing = build_summary_safety_context(
        movie_msgs, conversation_metadata=legacy_missing, active_branch_id="branch-main"
    )
    assert ctx_legacy_missing["contains_itinerary_state"] is False
    assert ctx_legacy_missing["request_mode"] == "single_domain"

    # Malformed non-bool persisted contains_itinerary_state fails closed to unknown
    malformed_meta = {
        "context_summary": {
            "summary": "prior",
            "branch_id": "branch-main",
            "contains_itinerary_state": "false",
        }
    }
    ctx_malformed = build_summary_safety_context(
        movie_msgs, conversation_metadata=malformed_meta, active_branch_id="branch-main"
    )
    assert ctx_malformed["contains_itinerary_state"] is True
    assert ctx_malformed["safety_class"] == "unknown"


# ── 4. Stale-write protection (watermark & branch preconditions) ────────────


@pytest.mark.asyncio
async def test_stale_watermark_write_rejected_without_modifying_snapshot(monkeypatch):
    repo = br.PostgresConversationRepository()
    existing_snapshot = {
        "summary": "Newer summary through m6",
        "summarized_through_message_id": "m6",
        "branch_id": "branch-main",
        "contains_itinerary_state": True,
        "updated_at": "2026-01-01T00:05:00+00:00",
    }
    user_id, conv_id, conv_row = _make_conv_row(
        active_branch_id="branch-main",
        metadata_json={"context_summary": existing_snapshot},
    )
    updated_before = conv_row.updated_at
    _patch_repo_session(monkeypatch, conv_row)

    # Slower task computed from prior watermark "m2" attempts to write "m4"
    ok = await repo.update_conversation_context_summary(
        user_id,
        conv_id,
        "Stale summary through m4",
        "m4",
        contains_itinerary_state=False,
        expected_watermark_id="m2",
        expected_branch_id="branch-main",
    )

    assert ok is False
    assert conv_row.metadata_json["context_summary"] == existing_snapshot
    assert conv_row.updated_at == updated_before

    # Concurrent initial-write race (expected_watermark_id=None when m6 is already stored)
    ok_initial = await repo.update_conversation_context_summary(
        user_id,
        conv_id,
        "Stale initial summary",
        "m3",
        contains_itinerary_state=False,
        expected_watermark_id=None,
        expected_branch_id="branch-main",
    )
    assert ok_initial is False
    assert conv_row.metadata_json["context_summary"] == existing_snapshot
    assert conv_row.updated_at == updated_before


@pytest.mark.asyncio
async def test_stale_branch_write_rejected_without_modifying_snapshot(monkeypatch):
    repo = br.PostgresConversationRepository()
    existing_snapshot = {
        "summary": "Existing snapshot",
        "summarized_through_message_id": "m2",
        "branch_id": "branch-main",
        "contains_itinerary_state": False,
        "updated_at": "2026-01-01T00:05:00+00:00",
    }
    user_id, conv_id, conv_row = _make_conv_row(
        active_branch_id="branch-2",  # Active branch moved while task ran
        metadata_json={"context_summary": existing_snapshot},
    )
    updated_before = conv_row.updated_at
    _patch_repo_session(monkeypatch, conv_row)

    ok = await repo.update_conversation_context_summary(
        user_id,
        conv_id,
        "Stale main-branch summary",
        "m4",
        contains_itinerary_state=True,
        expected_watermark_id="m2",
        expected_branch_id="branch-main",
    )

    assert ok is False
    assert conv_row.metadata_json["context_summary"] == existing_snapshot
    assert conv_row.updated_at == updated_before


# ── 5. End-to-end service integration (concurrent tasks, failure, reload) ───


@pytest.mark.asyncio
async def test_service_end_to_end_concurrent_tasks_and_failed_generation_preserve_snapshot(
    monkeypatch,
):
    monkeypatch.setattr(legacy_shim, "_ENGINE", None)
    monkeypatch.setenv("LLM_SDK_MAX_RETRIES", "0")
    monkeypatch.setenv("LLM_CHEAP_MODEL", "fake-cheap-model")
    monkeypatch.setenv("LLM_GATEWAY_ENROLLED_TAGS", "conversation.summary")
    monkeypatch.setattr(kill_switch, "_GLOBAL_KILL_SWITCH", kill_switch.KillSwitchManager())

    repo = br.PostgresConversationRepository()
    user_id, conv_id, conv_row = _make_conv_row(active_branch_id="branch-main")
    _patch_repo_session(monkeypatch, conv_row)
    monkeypatch.setattr(br, "conversation_repository", repo)

    service, _ = make_service([])
    service.llm_model = "baseline-summary"

    async def fake_flush(*_args, **_kwargs):
        return None

    monkeypatch.setattr(service, "_flush_usage_ledger", fake_flush)

    # Build two overlapping summary updates computed against the same initial empty snapshot
    conv_t1 = {
        "active_branch_id": "branch-main",
        "metadata": deepcopy(conv_row.metadata_json),
        "messages": _make_branch_messages("branch-main", ["movie"] * 6),
    }
    upd_older = compute_summary_update(conv_t1, active_branch_id="branch-main", window_turns=2, trigger_min=2)
    assert upd_older is not None and upd_older.new_watermark_id == "m3"

    conv_t2 = {
        "active_branch_id": "branch-main",
        "metadata": deepcopy(conv_row.metadata_json),
        "messages": _make_branch_messages(
            "branch-main", ["movie", "movie", "movie", "movie", "itinerary", "movie", "movie", "movie"]
        ),
    }
    upd_newer = compute_summary_update(conv_t2, active_branch_id="branch-main", window_turns=2, trigger_min=2)
    assert upd_newer is not None and upd_newer.new_watermark_id == "m5"
    assert upd_newer.contains_itinerary_state is True

    # Newer task completes FIRST -> persists watermark m5 + contains_itinerary_state=True
    service.async_client, calls_newer = _fake_summary_sdk("Newer itinerary summary through m5.")
    await service._apply_conversation_summary(user_id, conv_id, upd_newer)
    assert calls_newer[0]["model"] == "baseline-summary"
    snap_after_newer = deepcopy(conv_row.metadata_json["context_summary"])
    assert snap_after_newer["summary"] == "Newer itinerary summary through m5."
    assert snap_after_newer["summarized_through_message_id"] == "m5"
    assert snap_after_newer["contains_itinerary_state"] is True
    assert snap_after_newer["branch_id"] == "branch-main"

    # Older overlapping task completes SECOND -> rejected by expected_watermark_id=None
    service.async_client, calls_older = _fake_summary_sdk("Stale movie summary through m3.")
    await service._apply_conversation_summary(user_id, conv_id, upd_older)
    assert calls_older[0]["model"] == "fake-cheap-model"
    assert conv_row.metadata_json["context_summary"] == snap_after_newer

    # Failed generation later on the same branch NEVER calls repository writer or alters snapshot
    conv_t3 = {
        "active_branch_id": "branch-main",
        "metadata": deepcopy(conv_row.metadata_json),
        "messages": _make_branch_messages("branch-main", ["movie"] * 10),  # Notice: even pure movie messages
    }
    upd_follow_up = compute_summary_update(conv_t3, active_branch_id="branch-main", window_turns=2, trigger_min=2)
    assert upd_follow_up is not None
    # Persisted contains_itinerary_state=True keeps subsequent turns fail-closed on baseline!
    assert upd_follow_up.contains_itinerary_state is True
    assert upd_follow_up.prior_watermark_id == "m5"
    assert upd_follow_up.new_watermark_id == "m7"

    writer_called = False
    real_writer = repo.update_conversation_context_summary

    async def spy_writer(*args, **kwargs):
        nonlocal writer_called
        writer_called = True
        return await real_writer(*args, **kwargs)

    monkeypatch.setattr(repo, "update_conversation_context_summary", spy_writer)
    service.async_client, calls_fail = _fake_summary_sdk(RuntimeError("provider down"))
    await service._apply_conversation_summary(user_id, conv_id, upd_follow_up)

    assert calls_fail[0]["model"] == "baseline-summary"
    assert writer_called is False
    assert conv_row.metadata_json["context_summary"] == snap_after_newer
