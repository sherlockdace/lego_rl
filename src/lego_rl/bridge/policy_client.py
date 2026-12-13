"""Abstract Token-In-Token-Out (TITO) policy sampling client and CPU mock."""

from __future__ import annotations

import json
import re
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from lego_rl.bridge.token_builder import (
    SimpleUTF8Tokenizer,
)
from lego_rl.env.protocol import Action, ToolCall, parse_tool_arguments
from lego_rl.provenance.records import TurnSamplingRecord
from lego_rl.provenance.store import ProvenanceStore


class ToolParser(Protocol):
    """Decoupled model-family parser extracting ``ToolCall`` items from raw text."""

    def parse(self, raw_text: str) -> list[ToolCall]: ...


_HERMES_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


class HermesToolParser:
    """Reusable example ``ToolParser`` for Hermes / Qwen ``<tool_call>{...}</tool_call>`` syntax.

    Note: When running inside ``verl``, prefer ``VerlPolicyClient(verl_tool_parser=...)``
    to reuse ``verl``'s built-in multi-family tool parsers directly; when using
    ``OpenAIPolicyClient`` (e.g. DeepSeek/OpenAI API), structured ``tool_calls``
    are returned directly by the API without text parsing.
    """

    def parse(self, raw_text: str) -> list[ToolCall]:
        calls: list[ToolCall] = []
        for idx, block in enumerate(_HERMES_TOOL_CALL_RE.findall(raw_text)):
            try:
                payload = json.loads(block)
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict) or "name" not in payload:
                continue
            args = parse_tool_arguments(payload.get("arguments", {}))
            calls.append(
                ToolCall(
                    id=str(payload.get("id") or f"call_{idx}_{uuid.uuid4().hex[:6]}"),
                    name=str(payload["name"]),
                    arguments=args,
                )
            )
        return calls


class SamplingRequest(BaseModel):
    """Bridge-side TITO sampling request (never visible to ``Environment``).

    ``messages`` and ``tools`` are optional semantic context used ONLY by
    offline chat-API clients (such as ``OpenAIPolicyClient`` for DeepSeek/OpenAI
    API evaluation). TITO training clients (``VerlPolicyClient``) ignore them
    and sample strictly from ``prompt_token_ids``. A token-only truncation
    invalidates the original messages, so callers omit them in that case.
    """

    request_id: str
    prompt_token_ids: list[int]
    sampling_params: dict[str, Any] = Field(default_factory=dict)
    record_rollout_logprobs: bool = True
    record_sampling_logprobs: bool = False
    record_stability_info: bool = False
    enable_tool_parser: bool = True
    messages: list[dict[str, Any]] | None = None
    tools: list[dict[str, Any]] | None = None
    remaining_response_tokens: int | None = Field(default=None, gt=0)

    def resolved_sampling_params(self, defaults: dict[str, Any] | None = None) -> dict[str, Any]:
        """Merge client defaults with this request, capping generation at the remaining budget."""
        params = {**(defaults or {}), **self.sampling_params}
        if self.remaining_response_tokens is not None:
            limit = self.remaining_response_tokens
            for key in ("max_tokens", "max_new_tokens"):
                value = params.pop(key, None)
                if value is not None:
                    limit = min(limit, int(value))
            params["max_tokens"] = limit
        return params


class SamplingOutput(BaseModel):
    """Bridge-side sampling result pairing ``TurnSamplingRecord`` with parsed text/tools."""

    record: TurnSamplingRecord
    text: str
    tool_calls: list[ToolCall] = Field(default_factory=list)
    stop_reason: Literal["stop", "tool_calls", "length"] = "stop"


class AbstractPolicyClient(ABC):
    """Abstract sampling interface separating bridge orchestration from ``verl``."""

    @abstractmethod
    async def sample_turn(
        self,
        request: SamplingRequest,
        *,
        turn_index: int,
    ) -> SamplingOutput:
        """Return the sample for request at turn_index using request.resolved_sampling_params()."""

    def to_action(
        self,
        output: SamplingOutput,
        *,
        tool_parser: ToolParser | None = None,
    ) -> Action:
        """Build an action from output, using tool_parser only for complete text without structured calls."""
        tool_calls = []
        if output.stop_reason != "length":
            tool_calls = list(output.tool_calls)
            if not tool_calls and tool_parser is not None:
                tool_calls = tool_parser.parse(output.text)
        return Action(
            raw_text=output.text,
            tool_calls=tool_calls,
            stop_reason=output.stop_reason,
        )


@dataclass
class MockTurnScript:
    """Single scripted turn for ``MockPolicyClient``."""

    text: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: Literal["stop", "tool_calls", "length"] = "stop"
    policy_version: int = 0
    rollout_logprob_value: float = -0.25
    sampling_logprob_value: float = -0.20
    scalar_extras: dict[str, float] = field(default_factory=dict)
    stability_payload: dict[str, Any] | None = None
    delay_s: float = 0.0


ScriptResponder = Callable[[SamplingRequest, int], MockTurnScript]


class MockPolicyClient(AbstractPolicyClient):
    """Deterministic pure-CPU policy client for unit and contract tests."""

    def __init__(
        self,
        responder: ScriptResponder,
        *,
        tokenizer: SimpleUTF8Tokenizer | None = None,
        provenance_store: ProvenanceStore | None = None,
        provenance_schema: str = "rollout_provenance_v1",
    ) -> None:
        self._responder = responder
        self._tokenizer = tokenizer or SimpleUTF8Tokenizer()
        self._provenance_store = provenance_store
        self._provenance_schema = provenance_schema

    async def sample_turn(
        self,
        request: SamplingRequest,
        *,
        turn_index: int,
    ) -> SamplingOutput:
        """Return the scripted reply for request at turn_index with its effective sampling limits."""
        import asyncio

        params = request.resolved_sampling_params()
        script = self._responder(request.model_copy(update={"sampling_params": params}), turn_index)
        if script.delay_s > 0:
            await asyncio.sleep(script.delay_s)

        text, gen_ids, cropped = self._tokenizer.encode_completion(script.text, params.get("max_tokens"))
        stop_reason = "length" if cropped else script.stop_reason
        n = len(gen_ids)
        sequence_id = f"{request.request_id}:t{turn_index}:{uuid.uuid4().hex[:8]}"

        rollout_lps = [script.rollout_logprob_value] * n if request.record_rollout_logprobs else None
        sampling_lps = [script.sampling_logprob_value] * n if request.record_sampling_logprobs else None
        scalar_extras = {k: [v] * n for k, v in script.scalar_extras.items()}

        prov_ref = None
        if request.record_stability_info and self._provenance_store is not None:
            payload = (
                script.stability_payload
                if script.stability_payload is not None
                else {"sequence_id": sequence_id, "num_tokens": n, "topk_mass": [0.95] * n}
            )
            prov_ref = await self._provenance_store.put(
                sequence_id=sequence_id,
                payload=payload,
                schema_name=self._provenance_schema,
                policy_version=script.policy_version,
            )

        record = TurnSamplingRecord(
            sequence_id=sequence_id,
            turn_index=turn_index,
            policy_version=script.policy_version,
            prompt_token_ids=list(request.prompt_token_ids),
            gen_token_ids=gen_ids,
            rollout_logprobs=rollout_lps,
            sampling_logprobs=sampling_lps,
            scalar_extras=scalar_extras,
            provenance_ref=prov_ref,
            finish_reason=stop_reason,
        )
        return SamplingOutput(
            record=record,
            text=text,
            tool_calls=[] if cropped else script.tool_calls,
            stop_reason=stop_reason,
        )
