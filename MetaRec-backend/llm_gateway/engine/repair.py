"""Opt-in versioned validation-repair templates and safe error sanitization.

Per WP5 specification (README.md#L293) and Member A / Member B ownership boundaries:
- Member A provides the opt-in engine mechanism (template contract, per-engine registry,
  safe bounded error sanitization, adapter hook, and attempt-level version traceability).
- Member B owns call-site repair template wording and evaluates targeted repair against
  original-prompt reuse during the Cost policy threshold pilot.
- No repair templates are registered or enabled by default; enrolled legacy calls retain
  original-prompt reuse unless a caller explicitly opts in via ``repair_template``.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import re
from typing import Callable, Dict, List, Optional, Sequence

from llm_gateway.contracts import LLMRequestV1

logger = logging.getLogger(__name__)

_ALLOWED_REPAIR_ROLES = frozenset({"user", "system", "assistant"})
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WHITESPACE_RE = re.compile(r"\s+")

RepairMessageBuilder = Callable[[LLMRequestV1, Sequence[str]], List[Dict[str, str]]]


@dataclass(frozen=True)
class RepairTemplateV1:
    """Versioned validation-repair prompt template for opt-in targeted repair.

    ``build_messages(request, safe_errors)`` receives the original ``LLMRequestV1``
    and bounded, sanitized validation error strings, and returns one or more chat
    messages (``{"role": ..., "content": ...}``) appended to the request on a
    ``VALIDATION_RETRY`` attempt. It must never ask the model to invent missing
    evidence.
    """

    template_id: str
    version: str
    build_messages: RepairMessageBuilder
    policy_tag: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.template_id, str) or not self.template_id.strip():
            raise ValueError("RepairTemplateV1.template_id must be a non-empty string")
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("RepairTemplateV1.version must be a non-empty string")
        if not callable(self.build_messages):
            raise TypeError("RepairTemplateV1.build_messages must be callable")
        if self.policy_tag is not None and (
            not isinstance(self.policy_tag, str) or not self.policy_tag.strip()
        ):
            raise ValueError("RepairTemplateV1.policy_tag must be a non-empty string or None")

    @property
    def full_id(self) -> str:
        """Canonical versioned identifier recorded on ``PhysicalAttemptV1.repair_template_id``."""
        return f"{self.template_id.strip()}@{self.version.strip()}"


class RepairTemplateRegistry:
    """Per-engine registry of opt-in versioned validation-repair templates (empty by default)."""

    def __init__(self) -> None:
        self._templates: Dict[str, RepairTemplateV1] = {}

    def register(self, template: RepairTemplateV1) -> None:
        if not isinstance(template, RepairTemplateV1):
            raise TypeError(f"Expected RepairTemplateV1, got {type(template).__name__}")
        self._templates[template.full_id] = template

    def get(self, template_id: str) -> Optional[RepairTemplateV1]:
        if not isinstance(template_id, str):
            return None
        return self._templates.get(template_id.strip())

    def list_ids(self) -> List[str]:
        return sorted(self._templates.keys())


def sanitize_validation_errors(
    errors: Sequence[str],
    *,
    max_items: int = 3,
    max_chars: int = 200,
) -> List[str]:
    """Return bounded, single-line sanitized validation error strings safe for repair prompts."""
    cleaned: List[str] = []
    for raw in errors or ():
        if len(cleaned) >= max_items:
            break
        if not isinstance(raw, str):
            continue
        text = _CONTROL_CHARS_RE.sub(" ", raw)
        text = _WHITESPACE_RE.sub(" ", text).strip()
        if not text:
            continue
        if len(text) > max_chars:
            text = text[: max(1, max_chars - 3)].rstrip() + "..."
        cleaned.append(text)
    return cleaned


def render_repair_messages(
    template: RepairTemplateV1,
    request: LLMRequestV1,
    errors: Sequence[str],
) -> Optional[List[Dict[str, str]]]:
    """Render repair messages safely; return ``None`` on error so caller falls back to original prompt."""
    safe_errors = sanitize_validation_errors(errors)
    try:
        raw_messages = template.build_messages(request, safe_errors)
    except Exception as exc:
        logger.warning(
            "Repair template '%s' raised %s; falling back to original-prompt reuse.",
            template.full_id,
            type(exc).__name__,
            exc_info=True,
        )
        return None

    if not isinstance(raw_messages, list) or not raw_messages:
        logger.warning(
            "Repair template '%s' returned empty/non-list messages; falling back to original-prompt reuse.",
            template.full_id,
        )
        return None

    rendered: List[Dict[str, str]] = []
    for item in raw_messages:
        if not isinstance(item, dict):
            logger.warning(
                "Repair template '%s' produced non-dict message entry; falling back to original-prompt reuse.",
                template.full_id,
            )
            return None
        role = item.get("role")
        content = item.get("content")
        if (
            not isinstance(role, str)
            or role not in _ALLOWED_REPAIR_ROLES
            or not isinstance(content, str)
            or not content.strip()
        ):
            logger.warning(
                "Repair template '%s' produced invalid role/content; falling back to original-prompt reuse.",
                template.full_id,
            )
            return None
        rendered.append({"role": role, "content": content})

    return rendered
