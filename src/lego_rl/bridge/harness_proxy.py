"""Local Token-Tracking Proxy for external black-box Agent Harnesses.

Borrows the lightweight gateway pattern from ``uni-agent`` while upholding
``lego-rl``'s core invariants:
1. Runs locally next to the rollout worker and forwards directly to
   ``AbstractPolicyClient`` (TITO), never behind an environment-side ModelServer.
2. Preserves exact prior ``token_ids`` whenever the external agent sends
   semantically append-only message histories; if the external agent rewrites/
   compacts history, re-encodes the prompt and lets ``TrajectoryPacker``
   automatically split a fresh ``SubTrajectory``.
3. Supports real-world OpenAI-compatible black-box harnesses (SWE-agent,
   OpenHands, Codex CLI, OpenAI SDK):
   - URL-scoped session routing: ``POST /sessions/{sid}/v1/chat/completions``
     (just set ``OPENAI_BASE_URL=http://127.0.0.1:<port>/sessions/{sid}/v1``)
   - Header/body routing: ``POST /v1/chat/completions`` + ``X-Lego-Session-Id``
   - SSE streaming (``stream: true``) & non-streaming responses
   - Training-side ``sampling_params`` enforcement (so greedy harness defaults
     never break GRPO exploration or ``verl`` Score Centering ``topk_log_probs``)
"""

from __future__ import annotations

import asyncio
import socket
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse

from lego_rl.bridge.openai_protocol import (
    ChatCompletionRequest,
    build_sse_chunks,
    messages_semantically_equal,
    parse_openai_tools,
)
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
    truncate_prompt_tokens,
)
from lego_rl.env.protocol import ToolSchema, tools_to_openai
from lego_rl.provenance.records import (
    Trajectory,
    TrajectoryMeta,
    TrajectoryRole,
    TrajectoryStatus,
    TurnEvent,
)
from lego_rl.provenance.store import ProvenanceStore


@dataclass
class _HarnessSession:
    session_id: str
    group_id: str
    task_id: str
    expires_at: float
    lease_ttl_s: float
    sampling_params: dict[str, Any] = field(default_factory=dict)
    enforce_sampling_params: bool = False
    record_rollout_logprobs: bool = True
    record_sampling_logprobs: bool = True
    record_stability_info: bool = False
    max_turns: int | None = None
    max_prompt_tokens: int | None = None
    max_response_tokens: int | None = None
    prompt_truncation: str = "left"
    role: TrajectoryRole = TrajectoryRole.PRIMARY
    trainable: bool = True
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    turns: list[TurnEvent] = field(default_factory=list)
    last_messages: list[dict[str, Any]] = field(default_factory=list)
    last_prompt_ids: list[int] = field(default_factory=list)
    last_gen_ids: list[int] = field(default_factory=list)
    last_stop_reason: str = "stop"
    tools: list[ToolSchema] | None = None
    accumulated_response_tokens: int = 0
    truncated_by_budget: bool = False
    last_error: str | None = None

    def remaining_tokens(self) -> int | None:
        """Return the remaining response budget, or None if unlimited. Reject exhausted sessions."""
        if self.max_response_tokens is None:
            return None
        remaining = self.max_response_tokens - self.accumulated_response_tokens
        if remaining <= 0:
            self.truncated_by_budget = True
            raise HTTPException(
                status_code=400,
                detail=f"Harness session '{self.session_id}' reached max_response_tokens={self.max_response_tokens}.",
            )
        return remaining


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
        self._server: Any | None = None
        self._server_task: asyncio.Task[None] | None = None
        self._server_socket: socket.socket | None = None
        self._base_url: str | None = None
        self._server_lock = asyncio.Lock()
        self.app = self._build_app()

    @property
    def active_session_count(self) -> int:
        return len(self._sessions)

    @property
    def base_url(self) -> str | None:
        """Loopback base URL (e.g. ``http://127.0.0.1:54321``) when TCP server is started."""
        return self._base_url

    def session_base_url(self, session_id: str, *, fallback_origin: str = "http://harness.local") -> str:
        """Return an OpenAI-compatible ``OPENAI_BASE_URL`` scoped to ``session_id``."""
        origin = (self._base_url or fallback_origin).rstrip("/")
        return f"{origin}/sessions/{session_id}/v1"

    async def start_server(self, *, host: str = "127.0.0.1", port: int = 0) -> str:
        """Start a non-blocking loopback ``uvicorn`` server on ``host:port`` (idempotent)."""
        async with self._server_lock:
            if self._base_url is not None and self._server_task is not None and not self._server_task.done():
                return self._base_url

            import uvicorn

            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((host, port))
            sock.listen(128)
            sock.setblocking(False)
            bound_host, bound_port = sock.getsockname()[:2]

            config = uvicorn.Config(
                self.app,
                host=bound_host,
                port=bound_port,
                log_level="warning",
                access_log=False,
            )
            server = uvicorn.Server(config)
            server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
            task = asyncio.create_task(server.serve(sockets=[sock]))

            deadline = time.monotonic() + 10.0
            while not server.started:
                if task.done():
                    sock.close()
                    exc = task.exception()
                    raise RuntimeError(f"LocalHarnessProxy server failed to start: {exc}") from exc
                if time.monotonic() >= deadline:
                    server.should_exit = True
                    task.cancel()
                    sock.close()
                    raise TimeoutError("Timed out waiting for LocalHarnessProxy server startup.")
                await asyncio.sleep(0.01)

            self._server = server
            self._server_task = task
            self._server_socket = sock
            self._base_url = f"http://{bound_host}:{bound_port}"
            return self._base_url

    async def stop_server(self) -> None:
        """Gracefully shut down the loopback ``uvicorn`` server if running."""
        async with self._server_lock:
            server = self._server
            task = self._server_task
            sock = self._server_socket
            self._server = None
            self._server_task = None
            self._server_socket = None
            self._base_url = None
            if server is not None:
                server.should_exit = True
            if task is not None:
                try:
                    await asyncio.wait_for(task, timeout=5.0)
                except (TimeoutError, asyncio.CancelledError):
                    task.cancel()
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass

    def open_session(
        self,
        *,
        task_id: str,
        group_id: str,
        session_id: str | None = None,
        lease_ttl_s: float | None = None,
        sampling_params: dict[str, Any] | None = None,
        enforce_sampling_params: bool | None = None,
        record_rollout_logprobs: bool | None = None,
        record_sampling_logprobs: bool | None = None,
        record_stability_info: bool | None = None,
        max_turns: int | None = None,
        max_prompt_tokens: int | None = None,
        max_response_tokens: int | None = None,
        prompt_truncation: str = "left",
        role: TrajectoryRole = TrajectoryRole.PRIMARY,
        trainable: bool = True,
    ) -> str:
        """Register a tracked rollout session and return its ``session_id``."""
        sid = session_id or f"harness-{uuid.uuid4().hex[:10]}"
        ttl = self._session_ttl_s if lease_ttl_s is None else lease_ttl_s
        sp = dict(sampling_params or {})
        enforce = bool(sp) if enforce_sampling_params is None else enforce_sampling_params
        self._sessions[sid] = _HarnessSession(
            session_id=sid,
            group_id=group_id,
            task_id=task_id,
            expires_at=self._clock() + ttl,
            lease_ttl_s=ttl,
            sampling_params=sp,
            enforce_sampling_params=enforce,
            record_rollout_logprobs=(
                self._record_rollout_logprobs if record_rollout_logprobs is None else record_rollout_logprobs
            ),
            record_sampling_logprobs=(
                self._record_sampling_logprobs if record_sampling_logprobs is None else record_sampling_logprobs
            ),
            record_stability_info=(
                self._record_stability_info if record_stability_info is None else record_stability_info
            ),
            max_turns=max_turns,
            max_prompt_tokens=max_prompt_tokens,
            max_response_tokens=max_response_tokens,
            prompt_truncation=prompt_truncation,
            role=role,
            trainable=trainable,
        )
        return sid

    def get_session_diagnostics(self, session_id: str) -> tuple[bool, str | None]:
        """Return ``(truncated_by_budget, last_error)`` for an active ``session_id``."""
        sess = self._sessions.get(session_id)
        if sess is None:
            return False, None
        return sess.truncated_by_budget, sess.last_error

    def get_session_turn_count(self, session_id: str) -> int:
        """Return the number of policy turns already sampled in ``session_id``."""
        sess = self._sessions.get(session_id)
        return len(sess.turns) if sess is not None else 0

    async def _delete_session_provenance(self, sess: _HarnessSession) -> None:
        if self._provenance_store is None:
            return
        seq_ids = [
            t.sampling.provenance_ref.sequence_id
            for t in sess.turns
            if t.sampling.provenance_ref is not None
        ]
        if seq_ids:
            await self._provenance_store.delete(seq_ids)

    async def abort_session(self, session_id: str) -> None:
        """Idempotently evict an aborted/failed session and purge any sidecar provenance."""
        sess = self._sessions.get(session_id)
        if sess is None:
            return
        async with sess.lock:
            popped = self._sessions.pop(session_id, None)
            if popped is not None:
                await self._delete_session_provenance(popped)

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
                await self._delete_session_provenance(sess)
                reaped += 1
        return reaped

    @staticmethod
    def _materialize_session(
        sess: _HarnessSession,
        *,
        reward: float | None = None,
        success: bool | None = None,
        status: TrajectoryStatus = TrajectoryStatus.COMPLETED,
        reward_components: dict[str, float] | None = None,
        diagnostics: dict[str, Any] | None = None,
        error_detail: str | None = None,
    ) -> Trajectory:
        turns = list(sess.turns)
        if turns:
            turns[-1] = turns[-1].model_copy(update={"done": True})
        return Trajectory(
            meta=TrajectoryMeta(
                episode_id=sess.session_id,
                group_id=sess.group_id,
                task_id=sess.task_id,
                role=sess.role,
                trainable=sess.trainable,
                status=status,
                error_detail=error_detail,
            ),
            turns=turns,
            reward=reward,
            reward_components=dict(reward_components or {}),
            success=success,
            diagnostics=dict(diagnostics or {}),
        )

    def finish_session(
        self,
        session_id: str,
        *,
        reward: float | None = None,
        success: bool | None = None,
        status: TrajectoryStatus = TrajectoryStatus.COMPLETED,
        reward_components: dict[str, float] | None = None,
        diagnostics: dict[str, Any] | None = None,
        error_detail: str | None = None,
    ) -> Trajectory:
        """Pop ``session_id`` and materialize its captured ``Trajectory``."""
        sess = self._sessions.get(session_id)
        if sess is None:
            raise KeyError(f"Harness session '{session_id}' not found.")
        if sess.lock.locked():
            raise RuntimeError(
                f"Harness session '{session_id}' has an in-flight turn; use await afinish_session(...)."
            )
        self._sessions.pop(session_id, None)
        return self._materialize_session(
            sess,
            reward=reward,
            success=success,
            status=status,
            reward_components=reward_components,
            diagnostics=diagnostics,
            error_detail=error_detail,
        )

    async def afinish_session_with_messages(
        self,
        session_id: str,
        *,
        reward: float | None = None,
        success: bool | None = None,
        status: TrajectoryStatus = TrajectoryStatus.COMPLETED,
        reward_components: dict[str, float] | None = None,
        diagnostics: dict[str, Any] | None = None,
        error_detail: str | None = None,
    ) -> tuple[Trajectory, list[dict[str, Any]]]:
        """Atomically finish ``session_id`` under its lock and return ``(trajectory, messages)``."""
        sess = self._sessions.get(session_id)
        if sess is None:
            raise KeyError(f"Harness session '{session_id}' not found.")
        async with sess.lock:
            popped = self._sessions.pop(session_id, None)
            if popped is None:
                raise KeyError(f"Harness session '{session_id}' not found.")
            traj = self._materialize_session(
                popped,
                reward=reward,
                success=success,
                status=status,
                reward_components=reward_components,
                diagnostics=diagnostics,
                error_detail=error_detail,
            )
            return traj, list(popped.last_messages)

    async def afinish_session(
        self,
        session_id: str,
        *,
        reward: float | None = None,
        success: bool | None = None,
        status: TrajectoryStatus = TrajectoryStatus.COMPLETED,
        reward_components: dict[str, float] | None = None,
        diagnostics: dict[str, Any] | None = None,
        error_detail: str | None = None,
    ) -> Trajectory:
        """Async variant of ``finish_session`` that waits for any in-flight turn lock."""
        traj, _ = await self.afinish_session_with_messages(
            session_id,
            reward=reward,
            success=success,
            status=status,
            reward_components=reward_components,
            diagnostics=diagnostics,
            error_detail=error_detail,
        )
        return traj

    def _resolve_sampling_params(
        self,
        sess: _HarnessSession,
        req: ChatCompletionRequest,
    ) -> dict[str, Any]:
        client_params: dict[str, Any] = {}
        if req.temperature is not None:
            client_params["temperature"] = req.temperature
        if req.top_p is not None:
            client_params["top_p"] = req.top_p
        max_toks = req.max_completion_tokens if req.max_completion_tokens is not None else req.max_tokens
        if max_toks is not None:
            client_params["max_tokens"] = max_toks

        if sess.enforce_sampling_params:
            # Training-side sampling parameters (temperature, top_p, top_k, logprobs,
            # topk_log_probs) take precedence over greedy harness defaults.
            merged = dict(client_params)
            merged.update(sess.sampling_params)
            return merged

        merged = dict(sess.sampling_params)
        merged.update(client_params)
        # Always preserve training-only metadata flags (logprobs / topk_log_probs) if configured.
        for key in ("logprobs", "topk_log_probs"):
            if key in sess.sampling_params:
                merged[key] = sess.sampling_params[key]
        return merged

    async def _handle_chat_completion(self, sid: str | None, req: ChatCompletionRequest) -> Any:
        """Sample req for session sid, returning JSON or a stream and recording the turn."""
        sess = self._sessions.get(sid) if sid else None
        if not sid or sess is None:
            raise HTTPException(
                status_code=400,
                detail="Missing or unknown session_id (use /sessions/{sid}/v1 or X-Lego-Session-Id).",
            )

        async with sess.lock:
            if self._sessions.get(sid) is not sess:
                raise HTTPException(
                    status_code=400,
                    detail=f"Harness session '{sid}' was already closed or expired.",
                )
            if sess.max_turns is not None and len(sess.turns) >= sess.max_turns:
                raise HTTPException(
                    status_code=400,
                    detail=f"Harness session '{sid}' exceeded max_turns={sess.max_turns}.",
                )
            remaining = sess.remaining_tokens()
            sess.expires_at = self._clock() + sess.lease_ttl_s
            tools = parse_openai_tools(req.tools) or sess.tools
            sess.tools = tools

            if not sess.turns:
                prompt_ids = self._token_builder.encode_messages(req.messages, tools=tools)
            else:
                # Preserve exact prior TITO token IDs when external agent appended observations,
                # tolerating harmless OpenAI SDK roundtrip normalizations (e.g. tool_calls.index).
                prev_len = len(sess.last_messages)
                if len(req.messages) >= prev_len and messages_semantically_equal(
                    req.messages[:prev_len], sess.last_messages
                ):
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
                    updated_sampling = sess.turns[-1].sampling
                    if update.trimmed_gen_tokens > 0:
                        updated_sampling = updated_sampling.trim_trailing_gen_tokens(update.trimmed_gen_tokens)
                        sess.accumulated_response_tokens -= update.trimmed_gen_tokens
                    sess.turns[-1] = sess.turns[-1].model_copy(
                        update={
                            "sampling": updated_sampling,
                            "obs_token_ids": update.obs_token_ids,
                        }
                    )
                    sess.accumulated_response_tokens += len(update.obs_token_ids)
                    remaining = sess.remaining_tokens()
                    prompt_ids = update.next_prompt_ids
                else:
                    # External agent rewrote/compacted history -> prefix break triggers SubTrajectory split.
                    prompt_ids = self._token_builder.encode_messages(req.messages, tools=tools)

            request_messages = req.messages
            if sess.max_prompt_tokens is not None and len(prompt_ids) > sess.max_prompt_tokens:
                if not sess.turns:
                    try:
                        prompt_ids = truncate_prompt_tokens(
                            prompt_ids,
                            sess.max_prompt_tokens,
                            sess.prompt_truncation,
                        )
                        request_messages = None
                    except ValueError as exc:
                        sess.last_error = str(exc)
                        raise HTTPException(status_code=400, detail=sess.last_error) from exc
                else:
                    sess.truncated_by_budget = True
                    raise HTTPException(
                        status_code=400,
                        detail=f"Harness session '{sid}' exceeded max_prompt_tokens={sess.max_prompt_tokens}.",
                    )

            sampling_params = self._resolve_sampling_params(sess, req)
            turn_index = len(sess.turns)
            allow_tools = req.tool_choice != "none"
            try:
                sample_out = await self._policy_client.sample_turn(
                    SamplingRequest(
                        request_id=sid,
                        prompt_token_ids=prompt_ids,
                        messages=request_messages,
                        remaining_response_tokens=remaining,
                        sampling_params=sampling_params,
                        record_rollout_logprobs=sess.record_rollout_logprobs,
                        record_sampling_logprobs=sess.record_sampling_logprobs,
                        record_stability_info=sess.record_stability_info,
                        enable_tool_parser=allow_tools,
                        tools=tools_to_openai(tools) if allow_tools else None,
                    ),
                    turn_index=turn_index,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                sess.last_error = f"Policy sampling failed on turn {turn_index}: {exc}"
                raise HTTPException(status_code=502, detail=sess.last_error) from exc

            action = self._policy_client.to_action(
                sample_out,
                tool_parser=self._tool_parser if allow_tools else None,
            )
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": sample_out.text}
            if action.tool_calls:
                assistant_msg["tool_calls"] = [tc.to_openai_dict() for tc in action.tool_calls]

            finish_reason = (
                "tool_calls"
                if (action.tool_calls and sample_out.stop_reason == "stop")
                else sample_out.stop_reason
            )
            sess.turns.append(TurnEvent(sampling=sample_out.record, done=False))
            sess.accumulated_response_tokens += len(sample_out.record.gen_token_ids)
            if sample_out.stop_reason == "length":
                sess.truncated_by_budget = True
            sess.last_messages = list(req.messages) + [assistant_msg]
            sess.last_prompt_ids = list(sample_out.record.prompt_token_ids)
            sess.last_gen_ids = list(sample_out.record.gen_token_ids)
            sess.last_stop_reason = finish_reason

            completion_id = f"chatcmpl-{sample_out.record.sequence_id}"
            created = int(time.time())
            usage = {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(sample_out.record.gen_token_ids),
                "total_tokens": len(prompt_ids) + len(sample_out.record.gen_token_ids),
            }

            if req.stream:
                include_usage = bool((req.stream_options or {}).get("include_usage", False))
                chunks = build_sse_chunks(
                    completion_id=completion_id,
                    created=created,
                    model=req.model,
                    assistant_msg=assistant_msg,
                    finish_reason=finish_reason,
                    usage=usage,
                    include_usage=include_usage,
                )

                async def _event_stream() -> AsyncIterator[str]:
                    for chunk in chunks:
                        yield chunk

                return StreamingResponse(_event_stream(), media_type="text/event-stream")

            return {
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": req.model,
                "choices": [
                    {
                        "index": 0,
                        "message": assistant_msg,
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": usage,
            }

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

        @app.get("/v1/models")
        @app.get("/sessions/{session_id}/v1/models")
        async def list_models(session_id: str | None = None) -> dict[str, Any]:
            del session_id
            return {
                "object": "list",
                "data": [{"id": "lego-rl-policy", "object": "model", "owned_by": "lego-rl"}],
            }

        @app.post("/v1/chat/completions")
        async def chat_completions(
            req: ChatCompletionRequest,
            x_lego_session_id: str | None = Header(default=None),
        ) -> Any:
            extra_sid = (req.model_extra or {}).get("session_id")
            sid = x_lego_session_id or req.session_id or req.extra_body.get("session_id") or extra_sid
            return await self._handle_chat_completion(sid, req)

        @app.post("/sessions/{session_id}/v1/chat/completions")
        async def session_chat_completions(
            session_id: str,
            req: ChatCompletionRequest,
        ) -> Any:
            return await self._handle_chat_completion(session_id, req)

        return app
