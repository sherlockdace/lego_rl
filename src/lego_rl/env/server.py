"""Remote Env Server (FastAPI) and RemoteEnvClient (httpx) protocol.

Implements the NeMo-Gym-inspired decoupled Resources Server boundary:
- ``POST   /v1/sessions``
- ``POST   /v1/sessions/{session_id}/step``   (idempotent by turn_index)
- ``POST   /v1/sessions/{session_id}/verify``
- ``DELETE /v1/sessions/{session_id}``        (idempotent close)
- ``GET    /v1/health``

Includes mandatory session lease TTL + automatic orphan reaping so crashed
training workers never leak sandboxes or stateful environment sessions.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from lego_rl.env.protocol import (
    Action,
    EnvGroupBuilder,
    Environment,
    Observation,
    RewardResult,
    StepResult,
    StepStatus,
    TaskSpec,
    ToolSchema,
    TrajectorySummary,
    VerifyStatus,
)

logger = logging.getLogger(__name__)
TaskLoader = Callable[[str], TaskSpec | Awaitable[TaskSpec]]


class CreateSessionRequest(BaseModel):
    task: TaskSpec | None = None
    task_id: str | None = None
    seed: int | None = None
    lease_ttl_s: float | None = Field(default=None, gt=0)


class CreateSessionResponse(BaseModel):
    session_id: str
    observation: Observation
    tools: list[ToolSchema] = Field(default_factory=list)
    lease_expires_at: float
    worker_url: str | None = None


class StepSessionRequest(BaseModel):
    action: Action
    turn_index: int | None = None


class VerifySessionRequest(BaseModel):
    trajectory_summary: TrajectorySummary


class HealthResponse(BaseModel):
    status: str = "ok"
    active_sessions: int
    max_sessions: int
    reaped_sessions: int
    avg_step_latency_ms: float


@dataclass
class _SessionEntry:
    session_id: str
    env: Environment
    lease_ttl_s: float
    expires_at: float
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    step_cache: dict[int, StepResult] = field(default_factory=dict)
    phase: Literal["active", "done", "verification"] = "active"
    closed: bool = False


class RemoteEnvServer:
    """Stateful HTTP server exposing any ``Environment`` factory over REST."""

    def __init__(
        self,
        env_factory: Callable[[], Environment],
        *,
        task_loader: TaskLoader | None = None,
        advertised_url: str | None = None,
        max_sessions: int = 1024,
        default_lease_ttl_s: float = 600.0,
        reaper_interval_s: float = 5.0,
        max_step_cache_size: int = 2,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if max_sessions <= 0:
            raise ValueError(f"max_sessions must be positive, got {max_sessions}")
        if default_lease_ttl_s <= 0:
            raise ValueError(f"default_lease_ttl_s must be positive, got {default_lease_ttl_s}")
        if reaper_interval_s <= 0:
            raise ValueError(f"reaper_interval_s must be positive, got {reaper_interval_s}")
        if max_step_cache_size < 0:
            raise ValueError(f"max_step_cache_size must be >= 0, got {max_step_cache_size}")
        self._env_factory = env_factory
        self._task_loader = task_loader
        self._advertised_url = advertised_url.rstrip("/") if advertised_url else None
        self._max_sessions = max_sessions
        self._default_lease_ttl_s = default_lease_ttl_s
        self._reaper_interval_s = reaper_interval_s
        self._max_step_cache_size = max_step_cache_size
        self._clock = clock

        self._sessions: dict[str, _SessionEntry] = {}
        self._inflight_creates = 0
        self._reaped_count = 0
        self._total_steps = 0
        self._total_step_latency_ms = 0.0
        self.app = self._build_app()

    @property
    def active_session_count(self) -> int:
        return len(self._sessions)

    @property
    def reaped_session_count(self) -> int:
        return self._reaped_count

    async def _close_entry_unlocked(self, entry: _SessionEntry) -> None:
        if entry.closed:
            return
        entry.closed = True
        entry.step_cache.clear()
        try:
            await entry.env.close()
        except Exception:
            logger.exception("Error closing remote environment session '%s'", entry.session_id)

    async def _close_entry(self, entry: _SessionEntry) -> None:
        """Serialize ``env.close()`` behind ``entry.lock`` so in-flight steps never race."""
        async with entry.lock:
            await self._close_entry_unlocked(entry)

    async def reap_expired_sessions(self) -> int:
        """Close and evict every session whose lease TTL has elapsed."""
        now = self._clock()
        expired_ids = [sid for sid, entry in list(self._sessions.items()) if entry.expires_at <= now]
        reaped = 0
        for sid in expired_ids:
            entry = self._sessions.pop(sid, None)
            if entry is None:
                continue
            await self._close_entry(entry)
            reaped += 1
            self._reaped_count += 1
        return reaped

    async def close_all_sessions(self) -> None:
        """Gracefully close all active sessions on shutdown."""
        entries = list(self._sessions.values())
        self._sessions.clear()
        for entry in entries:
            await self._close_entry(entry)

    async def _resolve_task(self, req: CreateSessionRequest) -> TaskSpec:
        if req.task_id is not None and self._task_loader is not None:
            try:
                loaded = self._task_loader(req.task_id)
                if inspect.isawaitable(loaded):
                    loaded = await loaded
                return loaded
            except KeyError as exc:
                raise HTTPException(
                    status_code=404,
                    detail=f"Unknown task_id: {req.task_id!r}",
                ) from exc
            except HTTPException:
                raise
            except Exception as exc:
                raise HTTPException(
                    status_code=500,
                    detail=f"Failed to load task_id {req.task_id!r}: {exc}",
                ) from exc
        if req.task is not None:
            return req.task
        raise HTTPException(
            status_code=400,
            detail="Either 'task' or a server-resolvable 'task_id' must be provided.",
        )

    @asynccontextmanager
    async def _acquire_live_session(self, session_id: str):
        """Yield the locked entry for session_id, rejecting expired or closed sessions."""
        entry = self._sessions.get(session_id)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found or expired.")
        if entry.expires_at <= self._clock():
            popped = self._sessions.pop(session_id, None)
            if popped is not None:
                await self._close_entry(popped)
                self._reaped_count += 1
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found or expired.")

        async with entry.lock:
            if entry.closed or entry.expires_at <= self._clock():
                if self._sessions.pop(session_id, None) is not None:
                    self._reaped_count += 1
                await self._close_entry_unlocked(entry)
                raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found or expired.")
            yield entry

    def _build_app(self) -> FastAPI:
        """Return the remote session API with lease maintenance and shutdown cleanup."""
        @asynccontextmanager
        async def lifespan(_app: FastAPI):
            stop_event = asyncio.Event()

            async def _reaper_loop() -> None:
                while not stop_event.is_set():
                    try:
                        await asyncio.wait_for(stop_event.wait(), timeout=self._reaper_interval_s)
                    except TimeoutError:
                        try:
                            await self.reap_expired_sessions()
                        except Exception:
                            logger.exception("Unhandled error during RemoteEnvServer session reap")

            reaper_task = asyncio.create_task(_reaper_loop())
            try:
                yield
            finally:
                stop_event.set()
                try:
                    await reaper_task
                finally:
                    await self.close_all_sessions()

        app = FastAPI(title="lego-rl Remote Env Server", lifespan=lifespan)

        @app.post("/v1/sessions", response_model=CreateSessionResponse)
        async def create_session(req: CreateSessionRequest) -> CreateSessionResponse:
            """Reset req's task and return a leased session, closing the environment if reset fails."""
            await self.reap_expired_sessions()
            if len(self._sessions) + self._inflight_creates >= self._max_sessions:
                raise HTTPException(
                    status_code=503,
                    detail=f"RemoteEnvServer capacity exhausted ({self._max_sessions} active sessions).",
                )

            self._inflight_creates += 1
            try:
                task = await self._resolve_task(req)
                env = self._env_factory()
                try:
                    obs, tools = await env.reset(task, seed=req.seed)
                except BaseException as exc:
                    try:
                        await env.close()
                    except Exception:
                        logger.exception("Error closing failed reset environment")
                    if not isinstance(exc, Exception):
                        raise
                    raise HTTPException(status_code=500, detail=f"Environment reset failed: {exc}") from exc

                ttl = req.lease_ttl_s if req.lease_ttl_s is not None else self._default_lease_ttl_s
                expires_at = self._clock() + ttl
                session_id = uuid.uuid4().hex
                self._sessions[session_id] = _SessionEntry(
                    session_id=session_id,
                    env=env,
                    lease_ttl_s=ttl,
                    expires_at=expires_at,
                )
            finally:
                self._inflight_creates -= 1

            return CreateSessionResponse(
                session_id=session_id,
                observation=obs,
                tools=tools,
                lease_expires_at=expires_at,
                worker_url=self._advertised_url,
            )

        @app.post("/v1/sessions/{session_id}/step", response_model=StepResult)
        async def step_session(session_id: str, req: StepSessionRequest) -> StepResult:
            """Return the cached or new step for req in session_id, rejecting actions after termination."""
            async with self._acquire_live_session(session_id) as entry:
                if req.turn_index is not None and req.turn_index in entry.step_cache:
                    return entry.step_cache[req.turn_index]
                if entry.phase != "active":
                    raise HTTPException(status_code=409, detail="Session no longer accepts actions.")

                start = self._clock()
                entry.expires_at = start + entry.lease_ttl_s
                try:
                    result = await entry.env.step(req.action)
                except Exception as exc:
                    raise HTTPException(status_code=500, detail=f"Environment step failed: {exc}") from exc
                finally:
                    elapsed_ms = max(0.0, (self._clock() - start) * 1000.0)
                    self._total_steps += 1
                    self._total_step_latency_ms += elapsed_ms

                if result.done:
                    entry.phase = "done"
                if req.turn_index is not None and self._max_step_cache_size > 0:
                    entry.step_cache[req.turn_index] = result
                    while len(entry.step_cache) > self._max_step_cache_size:
                        oldest_turn = next(iter(entry.step_cache))
                        entry.step_cache.pop(oldest_turn, None)
                return result

        @app.post("/v1/sessions/{session_id}/verify", response_model=RewardResult)
        async def verify_session(session_id: str, req: VerifySessionRequest) -> RewardResult:
            """Seal session_id and score req once, including when a budget ended interaction early."""
            async with self._acquire_live_session(session_id) as entry:
                if entry.phase == "verification":
                    raise HTTPException(status_code=409, detail="Verification already started.")
                # Verification may expose hidden fixtures before it fails or is cancelled.
                entry.phase = "verification"
                entry.step_cache.clear()
                entry.expires_at = self._clock() + entry.lease_ttl_s
                try:
                    return await entry.env.verify(req.trajectory_summary)
                except Exception as exc:
                    raise HTTPException(status_code=500, detail=f"Environment verify failed: {exc}") from exc

        @app.delete("/v1/sessions/{session_id}")
        async def close_session(session_id: str) -> dict[str, Any]:
            entry = self._sessions.pop(session_id, None)
            if entry is not None:
                await self._close_entry(entry)
            return {"closed": True, "session_id": session_id}

        @app.get("/v1/health", response_model=HealthResponse)
        async def health() -> HealthResponse:
            avg_ms = (self._total_step_latency_ms / self._total_steps) if self._total_steps else 0.0
            return HealthResponse(
                active_sessions=len(self._sessions),
                max_sessions=self._max_sessions,
                reaped_sessions=self._reaped_count,
                avg_step_latency_ms=avg_ms,
            )

        return app


class RemoteEnvClient(Environment):
    """``Environment`` client backed by a ``RemoteEnvServer`` over HTTP."""

    def __init__(
        self,
        base_url: str,
        *,
        lease_ttl_s: float = 600.0,
        timeout_s: float = 60.0,
        use_task_id_only: bool = False,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._lease_ttl_s = lease_ttl_s
        self._timeout_s = timeout_s
        self._use_task_id_only = use_task_id_only
        self._external_client = http_client is not None
        self._client = http_client or httpx.AsyncClient(base_url=self._base_url, timeout=timeout_s)

        self._session_id: str | None = None
        self._session_base_url: str = self._base_url
        self._turn_index = 0

    @property
    def session_id(self) -> str | None:
        return self._session_id

    @property
    def session_base_url(self) -> str:
        return self._session_base_url

    async def reset(
        self,
        task: TaskSpec,
        seed: int | None = None,
    ) -> tuple[Observation, list[ToolSchema]]:
        if self._session_id is not None:
            await self._close_remote_session()
        if self._client.is_closed:
            if self._external_client:
                raise RuntimeError("External http_client passed to RemoteEnvClient is closed.")
            self._client = httpx.AsyncClient(base_url=self._base_url, timeout=self._timeout_s)

        payload = CreateSessionRequest(
            task=None if self._use_task_id_only else task,
            task_id=task.task_id if self._use_task_id_only else None,
            seed=seed,
            lease_ttl_s=self._lease_ttl_s,
        )
        resp = await self._client.post(f"{self._base_url}/v1/sessions", json=payload.model_dump())
        resp.raise_for_status()
        data = CreateSessionResponse.model_validate(resp.json())
        self._session_id = data.session_id
        self._session_base_url = (data.worker_url or self._base_url).rstrip("/")
        self._turn_index = 0
        return data.observation, data.tools

    async def step(self, action: Action) -> StepResult:
        if self._session_id is None:
            raise RuntimeError("RemoteEnvClient.reset() must be called before step().")

        turn_index = self._turn_index
        res = await self.step_with_turn_index(action, turn_index=turn_index)
        if res.status != StepStatus.INFRA_ERROR:
            self._turn_index += 1
        return res

    async def step_with_turn_index(self, action: Action, *, turn_index: int) -> StepResult:
        """Execute a step with an explicit idempotency ``turn_index``."""
        if self._session_id is None:
            raise RuntimeError("RemoteEnvClient.reset() must be called before step().")

        payload = StepSessionRequest(action=action, turn_index=turn_index)
        try:
            resp = await self._client.post(
                f"{self._session_base_url}/v1/sessions/{self._session_id}/step",
                json=payload.model_dump(),
            )
            if resp.status_code >= 500 or resp.status_code == 404:
                return StepResult(
                    status=StepStatus.INFRA_ERROR,
                    done=True,
                    error_detail=f"Remote env step HTTP {resp.status_code}: {resp.text}",
                )
            resp.raise_for_status()
            return StepResult.model_validate(resp.json())
        except (httpx.HTTPError, ValueError) as exc:
            return StepResult(
                status=StepStatus.INFRA_ERROR,
                done=True,
                error_detail=f"Remote env step transport error: {exc}",
            )

    async def verify(self, trajectory_summary: TrajectorySummary) -> RewardResult:
        if self._session_id is None:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"error": "No active remote session for verification."},
            )

        payload = VerifySessionRequest(trajectory_summary=trajectory_summary)
        try:
            resp = await self._client.post(
                f"{self._session_base_url}/v1/sessions/{self._session_id}/verify",
                json=payload.model_dump(),
            )
            if resp.status_code >= 500 or resp.status_code == 404:
                return RewardResult(
                    reward=0.0,
                    status=VerifyStatus.INFRA_ERROR,
                    diagnostics={"http_status": resp.status_code, "body": resp.text},
                )
            resp.raise_for_status()
            return RewardResult.model_validate(resp.json())
        except httpx.TimeoutException as exc:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.TIMEOUT,
                diagnostics={"error": str(exc)},
            )
        except (httpx.HTTPError, ValueError) as exc:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"error": str(exc)},
            )

    async def _close_remote_session(self) -> None:
        session_id = self._session_id
        session_base_url = self._session_base_url
        self._session_id = None
        self._session_base_url = self._base_url
        if session_id is not None and not self._client.is_closed:
            try:
                await self._client.delete(f"{session_base_url}/v1/sessions/{session_id}")
            except httpx.HTTPError:
                pass

    async def close(self) -> None:
        await self._close_remote_session()
        if not self._external_client and not self._client.is_closed:
            await self._client.aclose()

    async def aclose(self) -> None:
        await self.close()

    async def __aenter__(self) -> RemoteEnvClient:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()


class RemoteEnvGroupBuilder(EnvGroupBuilder):
    """Builds groups of ``RemoteEnvClient`` instances sharing one HTTP connection pool."""

    def __init__(
        self,
        base_url: str,
        *,
        lease_ttl_s: float = 600.0,
        timeout_s: float = 60.0,
        use_task_id_only: bool = False,
        http_client: httpx.AsyncClient | None = None,
        max_connections: int = 256,
        max_keepalive_connections: int = 64,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._lease_ttl_s = lease_ttl_s
        self._timeout_s = timeout_s
        self._use_task_id_only = use_task_id_only
        self._external_client = http_client is not None
        self._http_client = http_client or httpx.AsyncClient(
            timeout=timeout_s,
            limits=httpx.Limits(
                max_connections=max_connections,
                max_keepalive_connections=max_keepalive_connections,
            ),
        )

    @property
    def http_client(self) -> httpx.AsyncClient:
        return self._http_client

    async def make_envs(self, task: TaskSpec, group_size: int) -> list[Environment]:
        if group_size <= 0:
            raise ValueError(f"group_size must be positive, got {group_size}")
        return [
            RemoteEnvClient(
                self._base_url,
                lease_ttl_s=self._lease_ttl_s,
                timeout_s=self._timeout_s,
                use_task_id_only=self._use_task_id_only,
                http_client=self._http_client,
            )
            for _ in range(group_size)
        ]

    async def aclose(self) -> None:
        if not self._external_client:
            await self._http_client.aclose()

    async def __aenter__(self) -> RemoteEnvGroupBuilder:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()
