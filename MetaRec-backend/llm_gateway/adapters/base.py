"""Base adapter contract for LLM providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import math
import re
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field

from llm_gateway.contracts import LLMRequestV1, RouteV1


_RESPONSE_FORMAT_REJECT_PATTERNS = (
    # e.g. "'response_format' is not supported", "response_format unsupported", "response_format invalid"
    re.compile(
        r"['\"`]?response_format['\"`]?\s*(?:parameter\s*)?(?:is\s+|are\s+)?"
        r"(?:not\s+supported|unsupported|not\s+allowed|not\s+permitted|not\s+available|"
        r"unknown|unrecognized|not\s+valid|invalid|cannot\s+be\s+used|disallowed|disabled)"
    ),
    # e.g. "Unsupported parameter: 'response_format'", "Unrecognized request argument supplied: response_format"
    re.compile(
        r"(?:unsupported|not\s+supported|does\s+not\s+support|doesn't\s+support|"
        r"unknown|unrecognized|invalid|disallowed|not\s+allowed)\s+"
        r"(?:request\s+)?(?:parameter|argument|field|option|value|feature)?\s*"
        r"(?:for\s+)?(?:supplied)?\s*[:=]?\s*['\"`]?response_format['\"`]?"
    ),
    # e.g. "This model does not support response_format / json_object / json mode"
    re.compile(
        r"(?:does\s+not\s+support|doesn't\s+support|do\s+not\s+support|not\s+support(?:ed)?)\b"
        r"[^.;\n]{0,48}\b(?:response_format|json_object|json\s+mode)\b"
    ),
    # e.g. "json_object is not supported", "json mode is disabled"
    re.compile(
        r"\b(?:json_object|json\s+mode)\b[^.;\n]{0,48}\b"
        r"(?:is\s+|are\s+)?(?:not\s+supported|unsupported|not\s+available|not\s+allowed|disabled)\b"
    ),
)

_RESPONSE_FORMAT_ACCEPTED_RE = re.compile(
    r"['\"`]?response_format['\"`]?\s+(?:was\s+|is\s+)?(?:accepted|supported|valid|ok)\b"
)

_RESPONSE_FORMAT_UNSUPPORTED_CODES = frozenset({
    "unsupported_parameter",
    "unknown_parameter",
    "invalid_parameter",
    "unsupported_value",
    "invalid_value",
})


def is_unsupported_response_format_error(
    exc: Optional[BaseException] = None,
    *,
    error_data: Any = None,
    message: Optional[str] = None,
) -> bool:
    """Return True only when structured error metadata or specific text rejects ``response_format`` / JSON mode.

    Avoids false positives on unrelated HTTP 400 errors that merely mention ``response_format``
    (e.g., ``"response_format was accepted, but ..."`` or prompt requirements on ``messages``).
    """
    body = error_data if error_data is not None else getattr(exc, "body", None)
    err_obj = body.get("error") if isinstance(body, dict) and isinstance(body.get("error"), dict) else None

    err_param = str(err_obj.get("param") or "").strip().lower() if err_obj else ""
    err_code = str(err_obj.get("code") or "").strip().lower() if err_obj else ""
    err_msg = str(err_obj.get("message") or "").strip().lower() if err_obj else ""

    text_parts = [p for p in (message, err_msg, str(exc) if exc is not None else None) if p]
    text = " ".join(text_parts).lower()

    # If the provider explicitly notes response_format was accepted, never treat it as unsupported.
    if _RESPONSE_FORMAT_ACCEPTED_RE.search(text):
        return False

    # 1. Structured provider metadata: `error.param` is authoritative when present.
    if err_param:
        if err_param == "response_format" or err_param.startswith("response_format."):
            return True
        # Provider explicitly blamed a different parameter (e.g. "messages", "temperature").
        return False

    # 2. Structured error code referencing response_format.
    if err_code in _RESPONSE_FORMAT_UNSUPPORTED_CODES and "response_format" in text:
        return True

    # 3. Tight text fallback when structured `param` is unavailable.
    return any(pattern.search(text) for pattern in _RESPONSE_FORMAT_REJECT_PATTERNS)


def parse_retry_after_seconds(headers: Any) -> Optional[float]:
    """Extract non-negative ``Retry-After`` seconds from HTTP headers, if present."""
    if headers is None:
        return None
    raw: Any = None
    if hasattr(headers, "get"):
        raw = headers.get("retry-after")
        if raw is None:
            raw = headers.get("Retry-After")
    if raw is None and hasattr(headers, "items"):
        for k, v in headers.items():
            if isinstance(k, str) and k.lower() == "retry-after":
                raw = v
                break
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    try:
        seconds = float(text)
        if math.isfinite(seconds) and seconds >= 0.0:
            return seconds
        return None
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        return max(0.0, delta)
    except Exception:
        return None


class RawAdapterResponse(BaseModel):
    text: Optional[str] = None
    tool_calls: List[Dict[str, Any]] = Field(default_factory=list)
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    is_usage_reported: bool = False
    http_status: int = 200
    provider_request_id: Optional[str] = None
    model: str = ""
    raw_response: Optional[Any] = None
    model_config = ConfigDict(extra="forbid")


class BaseLLMAdapter(ABC):
    """Abstract interface that all provider adapters must implement."""

    @abstractmethod
    def execute(self, request: LLMRequestV1, route: RouteV1, normalized_kwargs: Dict[str, Any]) -> RawAdapterResponse:
        """Execute synchronous request to provider."""
        raise NotImplementedError

    @abstractmethod
    async def execute_async(
        self, request: LLMRequestV1, route: RouteV1, normalized_kwargs: Dict[str, Any]
    ) -> RawAdapterResponse:
        """Execute asynchronous request to provider."""
        raise NotImplementedError

    def execute_stream(
        self, request: LLMRequestV1, route: RouteV1, normalized_kwargs: Dict[str, Any]
    ):
        """Execute synchronous streaming request yielding string delta tokens."""
        raise NotImplementedError(f"Streaming not implemented for adapter {type(self).__name__}")

    async def execute_stream_async(
        self, request: LLMRequestV1, route: RouteV1, normalized_kwargs: Dict[str, Any]
    ):
        """Execute asynchronous streaming request yielding string delta tokens."""
        raise NotImplementedError(f"Async streaming not implemented for adapter {type(self).__name__}")
