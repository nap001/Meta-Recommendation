"""WP5 legacy-adapter usage accounting: failed-call usage, partial (completion-only) usage, text parity.

Uses the real OpenAI SDK (sync + async) over ``httpx.MockTransport`` so error translation
runs through the exact SDK exception shapes (``BadRequestError.body`` is the unwrapped inner
error object; a sibling top-level ``usage`` is only reachable via ``exc.response.json()``).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List

import httpx
import pytest
from openai import AsyncOpenAI, OpenAI

import llm_usage
from llm_compat import create_chat_completion, create_chat_completion_async
from llm_gateway.adapters.base import extract_error_usage, extract_usage_tokens
from llm_gateway.adapters.legacy_client import parse_legacy_response

pytestmark = pytest.mark.backend_unit

_MODEL = "deployment-alias"
_MESSAGES = [{"role": "user", "content": "hi"}]


def _ok_body(*, usage: Any, content: Any = "ok") -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 0,
        "model": _MODEL,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
    }
    if usage is not None:
        body["usage"] = usage
    return body


def _response_format_400(usage: Dict[str, int]) -> httpx.Response:
    return httpx.Response(
        400,
        json={
            "error": {
                "message": "Invalid parameter: response_format is not supported by this model",
                "type": "invalid_request_error",
                "param": "response_format",
                "code": "invalid_parameter",
            },
            "usage": usage,
        },
    )


def _server_500(usage: Dict[str, int]) -> httpx.Response:
    return httpx.Response(
        500,
        json={"error": {"message": "upstream exploded", "type": "server_error"}, "usage": usage},
    )


def _run(mode: str, responses: List[httpx.Response], **kwargs: Any):
    """Run one legacy call through the shim; return (result_or_exc, call_count, ledger)."""
    calls: List[int] = []
    queue = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return queue.pop(0)

    ledger = llm_usage.UsageLedger()
    token = llm_usage.push_ledger(ledger)
    return mode, handler, calls, ledger, token


async def _invoke(mode: str, handler, **kwargs: Any):
    if mode == "sync":
        client = OpenAI(
            api_key="k",
            base_url="https://example.test/v1",
            max_retries=0,
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        )
        return create_chat_completion(client, model=_MODEL, messages=_MESSAGES, **kwargs)
    client = AsyncOpenAI(
        api_key="k",
        base_url="https://example.test/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    return await create_chat_completion_async(client, model=_MODEL, messages=_MESSAGES, **kwargs)


async def _execute(mode: str, responses: List[httpx.Response], **kwargs: Any):
    mode, handler, calls, ledger, token = _run(mode, responses)
    result: Any = None
    error: Any = None
    try:
        result = await _invoke(mode, handler, **kwargs)
    except Exception as exc:  # noqa: BLE001 - tests assert on the raised type
        error = exc
    finally:
        llm_usage.reset_ledger(token)
    return result, error, len(calls), ledger


# ── 1. Usage from failed SDK calls survives error translation ─────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_transport_500_usage_is_ledgered_and_consumes_token_budget(mode):
    result, error, call_count, ledger = await _execute(
        mode,
        [
            _server_500({"prompt_tokens": 75, "completion_tokens": 0}),
            httpx.Response(200, json=_ok_body(usage={"prompt_tokens": 4, "completion_tokens": 3})),
        ],
        budget={"max_total_tokens": 50, "max_physical_attempts": 3, "deadline_ms": 30_000},
    )

    # The 75 reported tokens already exceed the 50-token budget -> no second provider call.
    assert call_count == 1
    assert result is None and error is not None
    assert len(ledger.events) == 1
    assert ledger.events[0].prompt_tokens == 75
    assert ledger.events[0].total_tokens == 75
    assert ledger.events[0].is_usage_reported is True


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_compat_400_usage_is_ledgered_and_consumes_token_budget(mode):
    result, error, call_count, ledger = await _execute(
        mode,
        [
            _response_format_400({"prompt_tokens": 75, "completion_tokens": 0}),
            httpx.Response(200, json=_ok_body(usage={"prompt_tokens": 4, "completion_tokens": 3})),
        ],
        response_format={"type": "json_object"},
        budget={"max_total_tokens": 50, "max_physical_attempts": 3, "deadline_ms": 30_000},
    )

    assert call_count == 1
    assert result is None and error is not None
    assert len(ledger.events) == 1
    assert ledger.events[0].total_tokens == 75


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_compat_400_usage_is_cumulative_with_retry_when_budget_allows(mode):
    result, error, call_count, ledger = await _execute(
        mode,
        [
            _response_format_400({"prompt_tokens": 75, "completion_tokens": 0}),
            httpx.Response(200, json=_ok_body(usage={"prompt_tokens": 4, "completion_tokens": 3})),
        ],
        response_format={"type": "json_object"},
        budget={"max_total_tokens": 500, "max_physical_attempts": 3, "deadline_ms": 30_000},
    )

    assert error is None and result is not None
    assert call_count == 2
    assert [e.total_tokens for e in ledger.events] == [75, 7]
    assert ledger.totals["total_tokens"] == 82


# ── 2. Completion-only usage is recognised ────────────────────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_completion_only_usage_is_reported_in_ledger(mode):
    result, error, call_count, ledger = await _execute(
        mode,
        [httpx.Response(200, json=_ok_body(usage={"completion_tokens": 7}))],
    )

    assert error is None and result is not None
    assert call_count == 1
    assert len(ledger.events) == 1
    event = ledger.events[0]
    assert event.is_usage_reported is True
    assert event.prompt_tokens == 0
    assert event.completion_tokens == 7
    assert event.total_tokens == 7


# ── Unit-level helpers ────────────────────────────────────────────────────────

@pytest.mark.parametrize(
    "usage, expected",
    [
        (None, (None, None, None, False)),
        ({}, (None, None, None, False)),
        ({"prompt_tokens": 5}, (5, None, 5, True)),
        ({"completion_tokens": 7}, (None, 7, 7, True)),
        ({"prompt_tokens": 5, "completion_tokens": 7}, (5, 7, 12, True)),
        ({"total_tokens": 9}, (None, None, 9, True)),
        ({"input_tokens": 3, "output_tokens": 4}, (3, 4, 7, True)),
        ({"prompt_tokens": 0, "completion_tokens": 0}, (0, 0, 0, True)),
        ({"prompt_tokens": "bad", "completion_tokens": True}, (None, None, None, False)),
        (SimpleNamespace(prompt_tokens=None, completion_tokens=2, total_tokens=None), (None, 2, 2, True)),
    ],
)
def test_extract_usage_tokens_accepts_partial_usage(usage, expected):
    assert extract_usage_tokens(usage) == expected


def test_extract_error_usage_reads_attr_body_and_response_json():
    assert extract_error_usage(SimpleNamespace(usage={"prompt_tokens": 3}, body=None, response=None))[3] is True
    assert extract_error_usage(SimpleNamespace(body={"usage": {"completion_tokens": 2}}, response=None))[:3] == (
        None,
        2,
        2,
    )
    response = SimpleNamespace(json=lambda: {"error": {"message": "x"}, "usage": {"prompt_tokens": 9}})
    assert extract_error_usage(SimpleNamespace(body={"message": "x"}, response=response))[:3] == (9, None, 9)
    assert extract_error_usage(RuntimeError("no usage")) == (None, None, None, False)


# ── 3. Text-extraction parity with llm_service._extract_message_content ───────

def _resp(message: Any = None, text: Any = None) -> SimpleNamespace:
    choice = SimpleNamespace(message=message, text=text)
    return SimpleNamespace(choices=[choice], usage=None, id="r1")


def test_parse_legacy_response_supports_list_valued_content():
    message = SimpleNamespace(
        content=["a", {"type": "text", "text": "b"}, SimpleNamespace(text="c"), {"content": "d"}, 5],
        tool_calls=None,
    )
    assert parse_legacy_response(_resp(message=message), "m").text == "abcd"


def test_parse_legacy_response_falls_back_to_choice_text():
    assert parse_legacy_response(_resp(message=None, text="legacy"), "m").text == "legacy"
    message = SimpleNamespace(content=None, tool_calls=None)
    assert parse_legacy_response(_resp(message=message, text="legacy"), "m").text == "legacy"


def test_parse_legacy_response_string_content_unchanged_and_empty_kept():
    message = SimpleNamespace(content="hello", tool_calls=None)
    assert parse_legacy_response(_resp(message=message, text="ignored"), "m").text == "hello"
    message = SimpleNamespace(content="", tool_calls=None)
    assert parse_legacy_response(_resp(message=message), "m").text == ""
