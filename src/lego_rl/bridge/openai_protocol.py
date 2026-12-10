"""Pure OpenAI wire-protocol helpers for ``LocalHarnessProxy``.

Contains stateless request models, tool-schema parsing, semantic message-prefix
comparison (preventing false TITO splits on harmless SDK roundtrip mutations),
and OpenAI SSE ``chat.completion.chunk`` serialization.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from lego_rl.env.protocol import ToolSchema, parse_tool_arguments


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible ``/v1/chat/completions`` request payload."""

    model_config = ConfigDict(extra="allow")

    model: str = "lego-rl-policy"
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    tool_choice: Any = None
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    max_completion_tokens: int | None = None
    stream: bool = False
    stream_options: dict[str, Any] | None = None
    session_id: str | None = None
    extra_body: dict[str, Any] = Field(default_factory=dict)


def parse_openai_tools(raw_tools: list[dict[str, Any]] | None) -> list[ToolSchema] | None:
    """Parse OpenAI ``tools`` JSON array into ``ToolSchema`` objects."""
    if not raw_tools:
        return None
    parsed: list[ToolSchema] = []
    for item in raw_tools:
        fn = item.get("function", item) if isinstance(item, dict) else {}
        if "name" in fn:
            parsed.append(
                ToolSchema(
                    name=str(fn["name"]),
                    description=str(fn.get("description", "")),
                    parameters=dict(fn.get("parameters", {})),
                )
            )
    return parsed or None


def _normalize_content(raw: Any) -> Any:
    if raw is None or raw == "":
        return ""
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        parts = []
        for part in raw:
            if isinstance(part, dict) and part.get("type") == "text":
                parts.append(str(part.get("text", "")))
            else:
                parts.append(part)
        if all(isinstance(p, str) for p in parts):
            return "".join(parts)
        return parts
    return raw


def _normalize_tool_calls(raw_calls: Any) -> list[tuple[str, str, str]]:
    if not isinstance(raw_calls, list):
        return []
    normalized: list[tuple[str, str, str]] = []
    for tc in raw_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        tc_id = str(tc.get("id") or "")
        name = str(fn.get("name") or "")
        args_obj = parse_tool_arguments(fn.get("arguments", "{}"))
        canonical_args = json.dumps(args_obj, sort_keys=True, ensure_ascii=False)
        normalized.append((tc_id, name, canonical_args))
    return normalized


def _normalize_message(msg: dict[str, Any]) -> tuple[str, Any, list[tuple[str, str, str]], str]:
    """Canonicalize an OpenAI message so harmless SDK roundtrip mutations don't break TITO."""
    return (
        str(msg.get("role") or ""),
        _normalize_content(msg.get("content")),
        _normalize_tool_calls(msg.get("tool_calls")),
        str(msg.get("tool_call_id") or ""),
    )


def messages_semantically_equal(
    incoming_prefix: list[dict[str, Any]],
    recorded: list[dict[str, Any]],
) -> bool:
    """Return True iff ``incoming_prefix`` matches ``recorded`` semantically."""
    if len(incoming_prefix) != len(recorded):
        return False
    return all(
        _normalize_message(a) == _normalize_message(b)
        for a, b in zip(incoming_prefix, recorded, strict=True)
    )


def build_sse_chunks(
    *,
    completion_id: str,
    created: int,
    model: str,
    assistant_msg: dict[str, Any],
    finish_reason: str,
    usage: dict[str, int],
    include_usage: bool,
) -> list[str]:
    """Serialize a completed turn as OpenAI-compatible SSE ``chat.completion.chunk`` frames."""
    delta: dict[str, Any] = {"role": "assistant"}
    if assistant_msg.get("content"):
        delta["content"] = assistant_msg["content"]
    if assistant_msg.get("tool_calls"):
        delta["tool_calls"] = [
            {"index": idx, **tc} for idx, tc in enumerate(assistant_msg["tool_calls"])
        ]

    first_chunk = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
    }
    final_chunk: dict[str, Any] = {
        "id": completion_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
    }
    frames = [
        f"data: {json.dumps(first_chunk, ensure_ascii=False)}\n\n",
        f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n",
    ]
    if include_usage:
        usage_chunk: dict[str, Any] = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [],
            "usage": usage,
        }
        frames.append(f"data: {json.dumps(usage_chunk, ensure_ascii=False)}\n\n")
    frames.append("data: [DONE]\n\n")
    return frames
