"""Base adapter contract for LLM providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import math
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field

from llm_gateway.contracts import LLMRequestV1, RouteV1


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
