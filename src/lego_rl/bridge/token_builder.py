"""Token-In-Token-Out (TITO) conversation token builders.

Design invariant:
- Past model generations are ALWAYS kept as exact ``token_ids`` and NEVER
  re-tokenized during normal multi-turn rollouts.
- Only newly appended environment observations (and chat-template turn
  delimiters) are delta-encoded onto ``prev_prompt_ids + gen_token_ids``.
- If a model-specific template or compactor rewrites history (e.g. stripping
  old ``<think>`` blocks), ``append_turn()`` returns the rewritten
  ``next_prompt_ids`` so ``TrajectoryPacker`` automatically detects the prefix
  discontinuity and splits a clean ``SubTrajectory``.
"""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from lego_rl.env.protocol import ToolSchema


@dataclass(frozen=True)
class TurnTokenUpdate:
    """Result of advancing a TITO token sequence with one turn's observation."""

    obs_token_ids: list[int]
    next_prompt_ids: list[int]
    trimmed_gen_tokens: int = 0

    def is_prefix_continuous(self, prev_prompt_ids: list[int], gen_token_ids: list[int]) -> bool:
        """True iff ``next_prompt_ids`` strictly extends ``prev_prompt_ids + gen_token_ids`` (after boundary trim)."""
        if self.trimmed_gen_tokens < 0 or self.trimmed_gen_tokens > len(gen_token_ids):
            return False
        effective_gen = (
            gen_token_ids[: len(gen_token_ids) - self.trimmed_gen_tokens]
            if self.trimmed_gen_tokens > 0
            else gen_token_ids
        )
        return self.next_prompt_ids == prev_prompt_ids + effective_gen + self.obs_token_ids


@runtime_checkable
class TokenizerProtocol(Protocol):
    """Minimal stateless tokenizer protocol (for simple local/mock setups)."""

    def encode_messages(
        self,
        messages: list[dict[str, Any]],
        tools: list[ToolSchema] | None = None,
    ) -> list[int]: ...

    def encode_observation(self, messages: list[dict[str, Any]]) -> list[int]: ...

    def decode(self, token_ids: list[int]) -> str: ...


@runtime_checkable
class ConversationTokenBuilder(Protocol):
    """Context-aware TITO token builder aligning with ``verl`` continuous token builders."""

    def encode_messages(
        self,
        messages: list[dict[str, Any]],
        tools: list[ToolSchema] | None = None,
    ) -> list[int]: ...

    def append_turn(
        self,
        prev_prompt_ids: list[int],
        gen_token_ids: list[int],
        obs_messages: list[dict[str, Any]],
        *,
        stop_reason: str = "stop",
        history_messages: list[dict[str, Any]] | None = None,
        tools: list[ToolSchema] | None = None,
    ) -> TurnTokenUpdate: ...

    def decode(self, token_ids: list[int]) -> str: ...


class _LegacyTokenizerAdapter:
    """Adapts a stateless ``TokenizerProtocol`` into a ``ConversationTokenBuilder``."""

    def __init__(self, tokenizer: TokenizerProtocol) -> None:
        self._tokenizer = tokenizer

    def encode_messages(
        self,
        messages: list[dict[str, Any]],
        tools: list[ToolSchema] | None = None,
    ) -> list[int]:
        return self._tokenizer.encode_messages(messages, tools=tools)

    def append_turn(
        self,
        prev_prompt_ids: list[int],
        gen_token_ids: list[int],
        obs_messages: list[dict[str, Any]],
        *,
        stop_reason: str = "stop",
        history_messages: list[dict[str, Any]] | None = None,
        tools: list[ToolSchema] | None = None,
    ) -> TurnTokenUpdate:
        del stop_reason, history_messages, tools
        obs_ids = self._tokenizer.encode_observation(obs_messages)
        return TurnTokenUpdate(
            obs_token_ids=obs_ids,
            next_prompt_ids=prev_prompt_ids + gen_token_ids + obs_ids,
        )

    def decode(self, token_ids: list[int]) -> str:
        return self._tokenizer.decode(token_ids)


def ensure_token_builder(
    tokenizer_or_builder: ConversationTokenBuilder | TokenizerProtocol,
) -> ConversationTokenBuilder:
    """Normalize either a ``ConversationTokenBuilder`` or ``TokenizerProtocol``."""
    if isinstance(tokenizer_or_builder, ConversationTokenBuilder):
        return tokenizer_or_builder
    return _LegacyTokenizerAdapter(tokenizer_or_builder)


def invoke_append_turn(
    builder: ConversationTokenBuilder,
    prev_prompt_ids: list[int],
    gen_token_ids: list[int],
    obs_messages: list[dict[str, Any]],
    *,
    stop_reason: str = "stop",
    history_messages: list[dict[str, Any]] | None = None,
    tools: list[ToolSchema] | None = None,
) -> TurnTokenUpdate:
    """Invoke ``builder.append_turn``, passing ``tools`` when supported by the implementation."""
    params = inspect.signature(builder.append_turn).parameters
    kwargs: dict[str, Any] = {
        "stop_reason": stop_reason,
        "history_messages": history_messages,
    }
    if "tools" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        kwargs["tools"] = tools
    return builder.append_turn(prev_prompt_ids, gen_token_ids, obs_messages, **kwargs)


class SimpleUTF8TokenBuilder:
    """Lossless, pure-CPU byte-level TITO token builder for tests and dry runs."""

    def encode_text(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def encode_completion(self, text: str, limit: int | None) -> tuple[str, list[int], bool]:
        """Return text, its byte IDs and a truncation flag, keeping whole characters within limit bytes."""
        ids = self.encode_text(text)
        if limit is None or len(ids) <= limit:
            return text, ids, False
        prefix = bytes(ids[:limit]).decode("utf-8", errors="ignore")
        return prefix, self.encode_text(prefix), True

    def encode_messages(
        self,
        messages: list[dict[str, Any]],
        tools: list[ToolSchema] | None = None,
    ) -> list[int]:
        payload: dict[str, Any] = {"messages": messages}
        if tools:
            payload["tools"] = [t.model_dump() for t in tools]
        return self.encode_text(json.dumps(payload, sort_keys=True, ensure_ascii=False))

    def encode_observation(self, messages: list[dict[str, Any]]) -> list[int]:
        if not messages:
            return []
        return self.encode_text("\n<obs>" + json.dumps(messages, sort_keys=True, ensure_ascii=False) + "</obs>")

    def append_turn(
        self,
        prev_prompt_ids: list[int],
        gen_token_ids: list[int],
        obs_messages: list[dict[str, Any]],
        *,
        stop_reason: str = "stop",
        history_messages: list[dict[str, Any]] | None = None,
        tools: list[ToolSchema] | None = None,
    ) -> TurnTokenUpdate:
        del stop_reason, history_messages, tools
        obs_ids = self.encode_observation(obs_messages)
        return TurnTokenUpdate(
            obs_token_ids=obs_ids,
            next_prompt_ids=prev_prompt_ids + gen_token_ids + obs_ids,
        )

    def decode(self, token_ids: list[int]) -> str:
        return bytes(tok % 256 for tok in token_ids).decode("utf-8", errors="replace")


def truncate_prompt_tokens(
    prompt_ids: list[int],
    max_prompt_tokens: int | None,
    mode: str = "left",
) -> list[int]:
    """Truncate initial ``prompt_ids`` to ``max_prompt_tokens`` (raising ``ValueError`` when ``mode='error'``)."""
    if max_prompt_tokens is None or len(prompt_ids) <= max_prompt_tokens:
        return prompt_ids
    if mode == "right":
        return prompt_ids[:max_prompt_tokens]
    if mode == "error":
        raise ValueError(
            f"Encoded prompt length ({len(prompt_ids)}) exceeds max_prompt_tokens ({max_prompt_tokens})."
        )
    return prompt_ids[-max_prompt_tokens:]


# Backward-compatible alias
SimpleUTF8Tokenizer = SimpleUTF8TokenBuilder
