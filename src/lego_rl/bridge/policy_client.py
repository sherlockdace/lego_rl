"""Abstract Token-In-Token-Out (TITO) policy sampling client and CPU mock."""

from __future__ import annotations

import json
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

from lego_rl.env.protocol import Action, ToolCall, ToolSchema
from lego_rl.provenance.records import TurnSamplingRecord
from lego_rl.provenance.store import ProvenanceStore


class TokenizerProtocol(Protocol):
    """Minimal tokenizer contract used by the bridge layer."""

    def encode_messages(
        self,
        messages: list[dict[str, Any]],
        tools: list[ToolSchema] | None = None,
    ) -> list[int]: ...

    def encode_observation(self, messages: list[dict[str, Any]]) -> list[int]: ...

    def decode(self, token_ids: list[int]) -> str: ...


class SimpleUTF8Tokenizer:
    """Lossless, pure-CPU byte-level tokenizer for local tests and dry runs."""

    def encode_text(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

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

    def decode(self, token_ids: list[int]) -> str:
        return bytes(tok % 256 for tok in token_ids).decode("utf-8", errors="replace")


class SamplingRequest(BaseModel):
    """Bridge-side TITO sampling request (never visible to ``Environment``)."""

    request_id: str
    prompt_token_ids: list[int]
    sampling_params: dict[str, Any] = Field(default_factory=dict)
    record_rollout_logprobs: bool = True
    record_sampling_logprobs: bool = False
    record_stability_info: bool = False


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
        """Generate one turn from ``prompt_token_ids`` and record provenance."""

    def to_action(self, output: SamplingOutput) -> Action:
        """Convert a ``SamplingOutput`` to a pure semantic ``Action`` for ``Environment``."""
        return Action(
            raw_text=output.text,
            tool_calls=list(output.tool_calls),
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
        stability_schema: str = "stable_reinforce_v1",
    ) -> None:
        self._responder = responder
        self._tokenizer = tokenizer or SimpleUTF8Tokenizer()
        self._provenance_store = provenance_store
        self._stability_schema = stability_schema

    async def sample_turn(
        self,
        request: SamplingRequest,
        *,
        turn_index: int,
    ) -> SamplingOutput:
        import asyncio

        script = self._responder(request, turn_index)
        if script.delay_s > 0:
            await asyncio.sleep(script.delay_s)

        gen_ids = self._tokenizer.encode_text(script.text)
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
                schema_name=self._stability_schema,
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
            finish_reason=script.stop_reason,
        )
        return SamplingOutput(
            record=record,
            text=script.text,
            tool_calls=script.tool_calls,
            stop_reason=script.stop_reason,
        )
