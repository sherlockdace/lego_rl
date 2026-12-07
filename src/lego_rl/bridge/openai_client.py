"""OpenAI-compatible HTTP policy client for offline evaluation & environment testing.

Works out-of-the-box with DeepSeek official API (``https://api.deepseek.com/v1``),
OpenAI, OpenRouter, Ollama, or standalone vLLM/SGLang HTTP servers so developers
can validate real multi-turn environments, sandboxes, and verifiers on pure CPU
without needing local GPUs.

Note: Chat completion HTTP APIs operate on text ``messages`` rather than exact
TITO ``token_ids``, so this client is intended for **offline evaluation and
environment verification**; on-cluster RL training should use ``VerlPolicyClient``.
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any, Literal

import httpx

from lego_rl.bridge.policy_client import (
    AbstractPolicyClient,
    SamplingOutput,
    SamplingRequest,
)
from lego_rl.bridge.token_builder import SimpleUTF8TokenBuilder
from lego_rl.env.protocol import ToolCall
from lego_rl.provenance.records import TurnSamplingRecord

_THINK_BLOCK_RE = re.compile(r"^<think>(.*?)</think>\s*(.*)$", re.DOTALL)


def _normalize_openai_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert internal assistant messages to OpenAI / DeepSeek Chat API wire format."""
    normalized: list[dict[str, Any]] = []
    for msg in messages:
        copy = dict(msg)
        if copy.get("role") == "assistant":
            # DeepSeek thinking + tool-calling API expects `reasoning_content` separated
            # from `content` on multi-turn assistant messages.
            if "reasoning_content" not in copy and isinstance(copy.get("content"), str):
                match = _THINK_BLOCK_RE.match(copy["content"])
                if match:
                    copy["reasoning_content"] = match.group(1)
                    copy["content"] = match.group(2)
            if copy.get("tool_calls"):
                wire_calls: list[dict[str, Any]] = []
                for tc in copy["tool_calls"]:
                    if isinstance(tc, dict) and "function" in tc:
                        wire_calls.append(tc)
                    elif isinstance(tc, dict):
                        raw_args = tc.get("arguments", {})
                        args_str = (
                            raw_args
                            if isinstance(raw_args, str)
                            else json.dumps(raw_args, ensure_ascii=False)
                        )
                        wire_calls.append(
                            {
                                "id": str(tc.get("id") or f"call_{uuid.uuid4().hex[:8]}"),
                                "type": "function",
                                "function": {
                                    "name": str(tc.get("name", "")),
                                    "arguments": args_str,
                                },
                            }
                        )
                copy["tool_calls"] = wire_calls
        normalized.append(copy)
    return normalized


def _parse_openai_tool_calls(raw_calls: Any) -> list[ToolCall]:
    if not isinstance(raw_calls, list):
        return []
    parsed: list[ToolCall] = []
    for idx, item in enumerate(raw_calls):
        if not isinstance(item, dict):
            continue
        fn = item.get("function") or {}
        name = str(fn.get("name") or item.get("name") or "")
        if not name:
            continue
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                args_obj = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                args_obj = {"raw": raw_args}
        else:
            args_obj = raw_args
        arguments = args_obj if isinstance(args_obj, dict) else {"value": args_obj}
        parsed.append(
            ToolCall(
                id=str(item.get("id") or f"call_{idx}_{uuid.uuid4().hex[:6]}"),
                name=name,
                arguments=arguments,
            )
        )
    return parsed


def _map_finish_reason(raw: str | None, *, has_tool_calls: bool) -> Literal["stop", "tool_calls", "length"]:
    if raw == "length":
        return "length"
    if raw == "tool_calls" or has_tool_calls:
        return "tool_calls"
    return "stop"


class OpenAIPolicyClient(AbstractPolicyClient):
    """Async OpenAI-compatible Chat Completions client (DeepSeek / OpenAI / Ollama / vLLM)."""

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str = "https://api.deepseek.com/v1",
        timeout_s: float = 120.0,
        default_sampling_params: dict[str, Any] | None = None,
        http_client: httpx.AsyncClient | None = None,
        tokenizer: SimpleUTF8TokenBuilder | None = None,
    ) -> None:
        self._model = model
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._default_sampling_params = dict(default_sampling_params or {})
        self._external_client = http_client is not None
        self._client = http_client or httpx.AsyncClient(
            timeout=timeout_s,
            headers={"Authorization": f"Bearer {api_key}"},
        )
        self._tokenizer = tokenizer or SimpleUTF8TokenBuilder()

    async def sample_turn(
        self,
        request: SamplingRequest,
        *,
        turn_index: int,
    ) -> SamplingOutput:
        if request.messages is None:
            raise ValueError(
                "OpenAIPolicyClient requires SamplingRequest.messages "
                "(automatically populated by EpisodeRunner)."
            )

        payload: dict[str, Any] = {
            "model": self._model,
            "messages": _normalize_openai_messages(request.messages),
        }
        if request.tools:
            payload["tools"] = request.tools

        params = dict(self._default_sampling_params)
        params.update(request.sampling_params)
        for key in (
            "temperature",
            "top_p",
            "max_tokens",
            "stop",
            "seed",
            "presence_penalty",
            "frequency_penalty",
            "reasoning_effort",
        ):
            if key in params and params[key] is not None:
                payload[key] = params[key]

        resp = await self._client.post(
            f"{self._base_url}/chat/completions",
            json=payload,
            headers={"Authorization": f"Bearer {self._api_key}"},
        )
        if resp.status_code >= 400:
            raise httpx.HTTPStatusError(
                f"Chat completions HTTP {resp.status_code}: {resp.text}",
                request=resp.request,
                response=resp,
            )
        data = resp.json()

        choice = data["choices"][0]
        message = choice.get("message") or {}
        content = message.get("content") or ""
        reasoning = message.get("reasoning_content")
        text = f"<think>{reasoning}</think>\n{content}".strip() if reasoning else str(content)

        tool_calls = _parse_openai_tool_calls(message.get("tool_calls"))
        stop_reason = _map_finish_reason(
            choice.get("finish_reason"),
            has_tool_calls=bool(tool_calls),
        )

        # Encode text with the local token builder for offline eval accounting.
        gen_ids = self._tokenizer.encode_text(text)
        sequence_id = f"{request.request_id}:t{turn_index}:{uuid.uuid4().hex[:8]}"
        record = TurnSamplingRecord(
            sequence_id=sequence_id,
            turn_index=turn_index,
            policy_version=0,
            prompt_token_ids=list(request.prompt_token_ids),
            gen_token_ids=gen_ids,
            rollout_logprobs=None,
            sampling_logprobs=None,
            finish_reason=stop_reason,
        )
        return SamplingOutput(
            record=record,
            text=text,
            tool_calls=tool_calls,
            stop_reason=stop_reason,
        )

    async def aclose(self) -> None:
        if not self._external_client:
            await self._client.aclose()

    async def __aenter__(self) -> OpenAIPolicyClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()
