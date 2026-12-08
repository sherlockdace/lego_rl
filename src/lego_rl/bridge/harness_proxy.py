"""Local Token-Tracking Proxy for optional black-box external Agent Harnesses.

Borrows the lightweight gateway pattern from ``uni-agent`` while upholding
``lego-rl``'s core invariants:
1. Runs locally next to the rollout worker and forwards directly to
   ``AbstractPolicyClient`` (TITO), never behind an environment-side ModelServer.
2. Preserves exact prior ``token_ids`` whenever the external agent sends
   append-only message histories; if the external agent rewrites/compacts
   history, re-encodes the prompt and lets ``TrajectoryPacker`` automatically
   split a fresh ``SubTrajectory``.
3. Captures full ``TurnSamplingRecord`` + ``ProvenanceRef`` metadata cleanly.
"""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from lego_rl.bridge.policy_client import (
    AbstractPolicyClient,
    SamplingRequest,
    ToolParser,
)
from lego_rl.bridge.token_builder import (
    ConversationTokenBuilder,
    TokenizerProtocol,
    ensure_token_builder,
    invoke_append_turn,
)
from lego_rl.env.protocol import ToolSchema
from lego_rl.provenance.records import (
    Trajectory,
    TrajectoryMeta,
    TrajectoryRole,
    TrajectoryStatus,
    TurnEvent,
)
from lego_rl.provenance.store import ProvenanceStore


class ChatCompletionRequest(BaseModel):
    """Minimal OpenAI-compatible ``/v1/chat/completions`` request payload."""

    model: str = "lego-rl-policy"
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None = None
    temperature: float | None = None
    top_p: float | None = None
    max_tokens: int | None = None
    extra_body: dict[str, Any] = Field(default_factory=dict)


@dataclass
class _HarnessSession:
    session_id: str
    group_id: str
    task_id: str
    expires_at: float
    lease_ttl_s: float
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    turns: list[TurnEvent] = field(default_factory=list)
    last_messages: list[dict[str, Any]] = field(default_factory=list)
    last_prompt_ids: list[int] = field(default_factory=list)
    last_gen_ids: list[int] = field(default_factory=list)
    last_stop_reason: str = "stop"
    tools: list[ToolSchema] | None = None


def _parse_openai_tools(raw_tools: list[dict[str, Any]] | None) -> list[ToolSchema] | None:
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


class LocalHarnessProxy:
    """In-process FastAPI proxy capturing TITO trajectories from external harnesses."""

    def __init__(
        self,
        policy_client: AbstractPolicyClient,
        tokenizer: ConversationTokenBuilder | TokenizerProtocol,
        *,
        tool_parser: ToolParser | None = None,
        provenance_store: ProvenanceStore | None = None,
        session_ttl_s: float = 1800.0,
        reap_interval_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
        record_rollout_logprobs: bool = True,
        record_sampling_logprobs: bool = True,
        record_stability_info: bool = False,
    ) -> None:
        if session_ttl_s <= 0:
            raise ValueError(f"session_ttl_s must be positive, got {session_ttl_s}")
        self._policy_client = policy_client
        self._token_builder = ensure_token_builder(tokenizer)
        self._tool_parser = tool_parser
        self._provenance_store = provenance_store
        self._session_ttl_s = session_ttl_s
        self._reap_interval_s = reap_interval_s
        self._clock = clock
        self._record_rollout_logprobs = record_rollout_logprobs
        self._record_sampling_logprobs = record_sampling_logprobs
        self._record_stability_info = record_stability_info
        self._sessions: dict[str, _HarnessSession] = {}
        self.app = self._build_app()

    @property
    def active_session_count(self) -> int:
        return len(self._sessions)

    def open_session(
        self,
        *,
        task_id: str,
        group_id: str,
        session_id: str | None = None,
        lease_ttl_s: float | None = None,
    ) -> str:
        """Register a tracked rollout session and return its ``session_id``."""
        sid = session_id or f"harness-{uuid.uuid4().hex[:10]}"
        ttl = self._session_ttl_s if lease_ttl_s is None else lease_ttl_s
        self._sessions[sid] = _HarnessSession(
            session_id=sid,
            group_id=group_id,
            task_id=task_id,
            expires_at=self._clock() + ttl,
            lease_ttl_s=ttl,
        )
        return sid

    async def reap_expired_sessions(self) -> int:
        """Evict expired/abandoned harness sessions and purge any sidecar provenance."""
        now = self._clock()
        candidate_ids = [sid for sid, sess in list(self._sessions.items()) if sess.expires_at <= now]
        reaped = 0
        for sid in candidate_ids:
            sess = self._sessions.get(sid)
            if sess is None:
                continue
            async with sess.lock:
                # Re-check after acquiring lock in case an in-flight turn refreshed or finished it.
                if self._sessions.get(sid) is not sess or sess.expires_at > self._clock():
                    continue
                self._sessions.pop(sid, None)
                if self._provenance_store is not None:
                    seq_ids = [
                        t.sampling.provenance_ref.sequence_id
                        for t in sess.turns
                        if t.sampling.provenance_ref is not None
                    ]
                    if seq_ids:
                        await self._provenance_store.delete(seq_ids)
                reaped += 1
        return reaped

    @staticmethod
    def _materialize_session(
        sess: _HarnessSession,
        *,
        reward: float | None = None,
        success: bool | None = None,
        status: TrajectoryStatus = TrajectoryStatus.COMPLETED,
    ) -> Trajectory:
        turns = list(sess.turns)
        if turns:
            turns[-1] = turns[-1].model_copy(update={"done": True})
        return Trajectory(
            meta=TrajectoryMeta(
                episode_id=sess.session_id,
                group_id=sess.group_id,
                task_id=sess.task_id,
                role=TrajectoryRole.PRIMARY,
                trainable=True,
                status=status,
            ),
            turns=turns,
            reward=reward,
            success=success,
        )

    def finish_session(
        self,
        session_id: str,
        *,
        reward: float | None = None,
        success: bool | None = None,
        status: TrajectoryStatus = TrajectoryStatus.COMPLETED,
    ) -> Trajectory:
        """Pop ``session_id`` and materialize its captured ``Trajectory``."""
        sess = self._sessions.pop(session_id, None)
        if sess is None:
            raise KeyError(f"Harness session '{session_id}' not found.")
        return self._materialize_session(sess, reward=reward, success=success, status=status)

    async def afinish_session(
        self,
        session_id: str,
        *,
        reward: float | None = None,
        success: bool | None = None,
        status: TrajectoryStatus = TrajectoryStatus.COMPLETED,
    ) -> Trajectory:
        """Async variant of ``finish_session`` that waits for any in-flight turn lock."""
        sess = self._sessions.get(session_id)
        if sess is None:
            raise KeyError(f"Harness session '{session_id}' not found.")
        async with sess.lock:
            popped = self._sessions.pop(session_id, None)
            if popped is None:
                raise KeyError(f"Harness session '{session_id}' not found.")
            return self._materialize_session(popped, reward=reward, success=success, status=status)

    def _build_app(self) -> FastAPI:
        @asynccontextmanager
        async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
            stop_event = asyncio.Event()

            async def _reaper_loop() -> None:
                while not stop_event.is_set():
                    try:
                        await asyncio.wait_for(stop_event.wait(), timeout=self._reap_interval_s)
                    except TimeoutError:
                        await self.reap_expired_sessions()

            reaper_task = asyncio.create_task(_reaper_loop())
            try:
                yield
            finally:
                stop_event.set()
                await reaper_task
                await self.reap_expired_sessions()

        app = FastAPI(title="lego-rl Local Harness Proxy", lifespan=lifespan)

        @app.post("/v1/chat/completions")
        async def chat_completions(
            req: ChatCompletionRequest,
            x_lego_session_id: str | None = Header(default=None),
        ) -> dict[str, Any]:
            sid = x_lego_session_id or req.extra_body.get("session_id")
            sess = self._sessions.get(sid) if sid else None
            if not sid or sess is None:
                raise HTTPException(
                    status_code=400,
                    detail="Missing or unknown X-Lego-Session-Id header for harness tracking.",
                )

            async with sess.lock:
                if self._sessions.get(sid) is not sess:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Harness session '{sid}' was already closed or expired.",
                    )
                sess.expires_at = self._clock() + sess.lease_ttl_s
                tools = _parse_openai_tools(req.tools) or sess.tools
                sess.tools = tools

                if not sess.turns:
                    prompt_ids = self._token_builder.encode_messages(req.messages, tools=tools)
                else:
                    # Preserve exact prior TITO token IDs when external agent appended observations.
                    prev_len = len(sess.last_messages)
                    if len(req.messages) >= prev_len and req.messages[:prev_len] == sess.last_messages:
                        obs_messages = req.messages[prev_len:]
                        update = invoke_append_turn(
                            self._token_builder,
                            sess.last_prompt_ids,
                            sess.last_gen_ids,
                            obs_messages,
                            stop_reason=sess.last_stop_reason,
                            history_messages=req.messages,
                            tools=tools,
                        )
                        sess.turns[-1] = sess.turns[-1].model_copy(
                            update={"obs_token_ids": update.obs_token_ids}
                        )
                        prompt_ids = update.next_prompt_ids
                    else:
                        # External agent rewrote/compacted history -> prefix break triggers SubTrajectory split.
                        prompt_ids = self._token_builder.encode_messages(req.messages, tools=tools)

                sampling_params: dict[str, Any] = {}
                if req.temperature is not None:
                    sampling_params["temperature"] = req.temperature
                if req.top_p is not None:
                    sampling_params["top_p"] = req.top_p
                if req.max_tokens is not None:
                    sampling_params["max_tokens"] = req.max_tokens

                turn_index = len(sess.turns)
                sample_out = await self._policy_client.sample_turn(
                    SamplingRequest(
                        request_id=sid,
                        prompt_token_ids=prompt_ids,
                        sampling_params=sampling_params,
                        record_rollout_logprobs=self._record_rollout_logprobs,
                        record_sampling_logprobs=self._record_sampling_logprobs,
                        record_stability_info=self._record_stability_info,
                    ),
                    turn_index=turn_index,
                )

                action = self._policy_client.to_action(sample_out, tool_parser=self._tool_parser)
                assistant_msg: dict[str, Any] = {"role": "assistant", "content": sample_out.text}
                if action.tool_calls:
                    assistant_msg["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                            },
                        }
                        for tc in action.tool_calls
                    ]

                sess.turns.append(TurnEvent(sampling=sample_out.record, done=False))
                sess.last_messages = list(req.messages) + [assistant_msg]
                sess.last_prompt_ids = list(sample_out.record.prompt_token_ids)
                sess.last_gen_ids = list(sample_out.record.gen_token_ids)
                sess.last_stop_reason = sample_out.stop_reason

                return {
                    "id": f"chatcmpl-{sample_out.record.sequence_id}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": req.model,
                    "choices": [
                        {
                            "index": 0,
                            "message": assistant_msg,
                            "finish_reason": sample_out.stop_reason,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": len(prompt_ids),
                        "completion_tokens": len(sample_out.record.gen_token_ids),
                        "total_tokens": len(prompt_ids) + len(sample_out.record.gen_token_ids),
                    },
                }

        return app
