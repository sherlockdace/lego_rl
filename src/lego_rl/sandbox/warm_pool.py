"""Sandbox WarmPool Broker (reference service) and ``WarmPoolSandboxProvider`` client.

Implements the Stage 2/3 control-plane boundary from ``docs/architecture/05-sandbox-management.md``:
- Per-image pre-warmed standby pools (``warm_pool_targets`` + ``prefetch_images``)
- Concurrency cap & fast backpressure (HTTP 503)
- Mandatory lease TTL + lock-serialized orphan Lease Reaper
- Prometheus ``/metrics`` exposition (hit rate, latency, active count, orphan kills, timeouts)
- Decoupled HTTP contract so the reference Python Broker can be swapped for a
  Go/Rust K8s controller at 5,000-20,000+ concurrency with zero ``lego-rl`` changes.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import logging
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from functools import partial
from typing import Any
from weakref import WeakValueDictionary

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from lego_rl.sandbox.spi import (
    ExecResult,
    SandboxHandle,
    SandboxProvider,
    SandboxSpec,
)

logger = logging.getLogger(__name__)


class AcquireSandboxRequest(BaseModel):
    spec: SandboxSpec
    timeout_s: float = Field(default=60.0, gt=0)


class ExecSandboxRequest(BaseModel):
    command: str
    timeout_s: float = Field(default=30.0, gt=0)
    cwd: str | None = None
    env: dict[str, str] | None = None


class UploadFileRequest(BaseModel):
    remote_path: str
    data_b64: str


class PrefetchImagesRequest(BaseModel):
    images: list[str | SandboxSpec]
    count_per_image: int = Field(default=1, gt=0)
    lease_ttl_s: float | None = Field(default=None, gt=0, allow_inf_nan=False)


@dataclass
class WarmPoolMetrics:
    """Prometheus-ready telemetry counters for a ``WarmPoolBroker``."""

    acquire_total: int = 0
    warm_pool_hits: int = 0
    warm_pool_misses: int = 0
    infra_errors: int = 0
    reaper_killed_orphans: int = 0
    exec_total: int = 0
    exec_timeouts: int = 0
    total_acquire_latency_ms: float = 0.0

    @property
    def warm_pool_hit_rate(self) -> float:
        denom = self.warm_pool_hits + self.warm_pool_misses
        return (self.warm_pool_hits / denom) if denom else 0.0

    @property
    def avg_acquire_latency_ms(self) -> float:
        return (self.total_acquire_latency_ms / self.acquire_total) if self.acquire_total else 0.0

    def to_prometheus_text(self, *, active_sandboxes: int, standby_sandboxes: int) -> str:
        lines = [
            "# TYPE lego_sandbox_active gauge",
            f"lego_sandbox_active {active_sandboxes}",
            "# TYPE lego_sandbox_warm_standby gauge",
            f"lego_sandbox_warm_standby {standby_sandboxes}",
            "# TYPE lego_sandbox_acquire_total counter",
            f"lego_sandbox_acquire_total {self.acquire_total}",
            "# TYPE lego_sandbox_warm_pool_hit_rate gauge",
            f"lego_sandbox_warm_pool_hit_rate {self.warm_pool_hit_rate:.6f}",
            "# TYPE lego_sandbox_acquire_latency_avg_ms gauge",
            f"lego_sandbox_acquire_latency_avg_ms {self.avg_acquire_latency_ms:.3f}",
            "# TYPE lego_sandbox_infra_errors_total counter",
            f"lego_sandbox_infra_errors_total {self.infra_errors}",
            "# TYPE lego_sandbox_reaper_killed_orphans_total counter",
            f"lego_sandbox_reaper_killed_orphans_total {self.reaper_killed_orphans}",
            "# TYPE lego_sandbox_exec_total counter",
            f"lego_sandbox_exec_total {self.exec_total}",
            "# TYPE lego_sandbox_exec_timeouts_total counter",
            f"lego_sandbox_exec_timeouts_total {self.exec_timeouts}",
        ]
        return "\n".join(lines) + "\n"


@dataclass
class _LeasedSandbox:
    broker_id: str
    backend_handle: SandboxHandle
    spec: SandboxSpec
    expires_at: float
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    released: bool = False


class WarmPoolBroker:
    """Dedicated Sandbox WarmPool Broker wrapping any ``SandboxProvider`` backend."""

    def __init__(
        self,
        backend: SandboxProvider,
        *,
        max_active_sandboxes: int = 256,
        max_standby_sandboxes: int | None = None,
        warm_pool_targets: dict[str, int] | None = None,
        reaper_interval_s: float = 5.0,
        prewarm_concurrency: int = 8,
        warm_lease_ttl_s: float = SandboxSpec().lease_ttl_s,
        clock: Callable[[], float] = time.time,
    ) -> None:
        """Wrap backend and maintain warm_pool_targets counts by image.

        Limit active leases to max_active_sandboxes and concurrent warm starts to
        prewarm_concurrency. Cap ready and starting leases at max_standby_sandboxes
        (by default the larger of active capacity and the sum of configured targets).
        Use clock (Unix seconds) for expiry. Every reaper_interval_s
        seconds refresh targets for a borrower lifetime of warm_lease_ttl_s seconds.
        """
        if max_active_sandboxes <= 0:
            raise ValueError(f"max_active_sandboxes must be positive, got {max_active_sandboxes}")
        if prewarm_concurrency <= 0:
            raise ValueError(f"prewarm_concurrency must be positive, got {prewarm_concurrency}")
        backend.require_persistent_workspace("WarmPoolBroker")
        self._backend = backend
        self._max_active = max_active_sandboxes
        self._warm_targets: dict[str, int] = dict(warm_pool_targets or {})
        targets = sum(max(0, count) for count in self._warm_targets.values())
        if max_standby_sandboxes is None:
            max_standby_sandboxes = max(max_active_sandboxes, targets)
        if max_standby_sandboxes < targets:
            raise ValueError(f"max_standby_sandboxes must cover warm_pool_targets ({targets})")
        self._max_standby = max_standby_sandboxes
        self._inflight_standbys = 0
        self._reaper_interval_s = reaper_interval_s
        self._standby_spec = SandboxSpec(lease_ttl_s=2 * warm_lease_ttl_s)
        self._prewarm_slots = asyncio.Semaphore(prewarm_concurrency)
        self._prewarm_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self._clock = clock

        self._active: dict[str, _LeasedSandbox] = {}
        self._inflight_acquires: int = 0
        self._warm_pools: dict[str, deque[tuple[SandboxHandle, SandboxSpec]]] = {}
        self.metrics = WarmPoolMetrics()
        self.app = self._build_app()

    @property
    def active_count(self) -> int:
        return len(self._active)

    @property
    def standby_count(self) -> int:
        return sum(len(q) for q in self._warm_pools.values())

    @property
    def _standby_capacity(self) -> int:
        """Return unreserved standby slots across all images and task specifications."""
        return self._max_standby - self.standby_count - self._inflight_standbys

    async def prewarm_image(
        self,
        image: str,
        count: int = 1,
        *,
        base_spec: SandboxSpec | None = None,
    ) -> int:
        """Return the number added towards count for image, subject to available capacity.

        An explicit base_spec sets the backend's full lifetime. Reserve half
        for the borrower, the other half for waiting in the pool.
        """
        spec = (base_spec or self._standby_spec).model_copy(update={"image": image})
        async with self._prewarm_locks.setdefault(image, asyncio.Lock()):
            deadline = self._clock() + spec.lease_ttl_s / 2
            await self._discard_standbys(image, deadline, spec)
            pool = self._warm_pools.get(image, ())
            ready = sum(self._is_warm_spec_compatible(other, spec) for _, other in pool)
            needed = min(count - ready, self._standby_capacity)
            if needed <= 0:
                return 0

            # Reserve before creating tasks so concurrent images cannot queue the same slots.
            self._inflight_standbys += needed
            added = 0

            async def start() -> None:
                """Move one reservation to the ready pool when its backend lease arrives."""
                nonlocal added
                async with self._prewarm_slots:
                    handle = await self._backend.acquire(spec)
                    self._warm_pools.setdefault(image, deque()).append((handle, spec))
                    added += 1
                    self._inflight_standbys -= 1

            try:
                for result in await asyncio.gather(*(start() for _ in range(needed)), return_exceptions=True):
                    if isinstance(result, BaseException):
                        raise result
                return added
            finally:
                self._inflight_standbys -= needed - added

    async def prefetch_images(
        self, images: Sequence[str | SandboxSpec], *, count_per_image: int = 1, lease_ttl_s: float | None = None
    ) -> int:
        """Return additions for images, warming count_per_image matching standbys.

        For image names, lease_ttl_s overrides the default borrower lifetime in seconds.
        Full task specs provide their own lease and workspace requirements.
        """
        total = 0
        for item in images:
            if isinstance(item, SandboxSpec):
                image, count = item.image, count_per_image
                spec = SandboxSpec.model_validate(item.model_dump() | {"lease_ttl_s": 2 * item.lease_ttl_s})
            else:
                image = item
                count = max(count_per_image, self._warm_targets.get(image, 0))
                spec = SandboxSpec(lease_ttl_s=2 * lease_ttl_s) if lease_ttl_s is not None else None
            total += await self.prewarm_image(image, count, base_spec=spec)
        return total

    @staticmethod
    def _is_warm_spec_compatible(warm_spec: SandboxSpec, req_spec: SandboxSpec) -> bool:
        return (
            warm_spec.image == req_spec.image
            and warm_spec.environment_dir == req_spec.environment_dir
            and warm_spec.workdir == req_spec.workdir
            and warm_spec.labels == req_spec.labels
            and warm_spec.cpu_cores >= req_spec.cpu_cores
            and warm_spec.memory_mb >= req_spec.memory_mb
            and warm_spec.disk_mb >= req_spec.disk_mb
            and warm_spec.max_output_bytes == req_spec.max_output_bytes
            and warm_spec.network_mode == req_spec.network_mode
            and warm_spec.env_vars == req_spec.env_vars
        )

    def _pop_compatible_warm(self, req_spec: SandboxSpec) -> SandboxHandle | None:
        """Take a matching standby covering the entire req_spec lease, or return None."""
        pool = self._warm_pools.get(req_spec.image)
        if not pool:
            return None
        deadline = self._clock() + req_spec.lease_ttl_s
        for index, (handle, spec) in enumerate(pool):
            if handle.lease_expires_at >= deadline and self._is_warm_spec_compatible(spec, req_spec):
                del pool[index]
                if not pool:
                    del self._warm_pools[req_spec.image]
                return handle
        return None

    async def _release_entry_unlocked(self, entry: _LeasedSandbox, *, dirty: bool) -> None:
        """Destroy entry unless it is clean, unexpired and needed for a target. Always destroy dirty leases."""
        if entry.released:
            return
        entry.released = True
        target = self._warm_targets.get(entry.spec.image, 0)
        if (
            not dirty
            and len(self._warm_pools.get(entry.spec.image, ())) < target
            and entry.backend_handle.lease_expires_at > self._clock()
            and self._standby_capacity > 0
        ):
            self._warm_pools.setdefault(entry.spec.image, deque()).append((entry.backend_handle, entry.spec))
            return
        try:
            await self._backend.release(entry.backend_handle, dirty=True)
        except Exception:
            logger.exception("Error releasing backend sandbox '%s'", entry.backend_handle.sandbox_id)

    async def _release_entry(self, entry: _LeasedSandbox, *, dirty: bool) -> None:
        async with entry.lock:
            await self._release_entry_unlocked(entry, dirty=dirty)

    async def _discard_standbys(
        self, image: str, deadline: float, spec: SandboxSpec | None = None
    ) -> None:
        """Release standbys for image expiring before deadline for spec, or all expired if spec is omitted."""
        pool = self._warm_pools.get(image)
        if not pool:
            return
        stale = []
        for _ in range(len(pool)):
            handle, other = pool.popleft()
            if spec is None:
                discard = handle.lease_expires_at <= deadline
            else:
                discard = handle.lease_expires_at < deadline and self._is_warm_spec_compatible(other, spec)
            if discard:
                stale.append(handle)
            else:
                pool.append((handle, other))
        if not pool:
            del self._warm_pools[image]
        for handle in stale:
            try:
                await self._backend.release(handle, dirty=True)
            except Exception:
                logger.exception("Error releasing standby sandbox '%s'", handle.sandbox_id)

    async def reap_expired(self) -> int:
        """Release expired leases and standbys and return the number of active leases reaped."""
        now = self._clock()
        expired_ids = [bid for bid, entry in list(self._active.items()) if entry.expires_at <= now]
        reaped = 0
        for bid in expired_ids:
            entry = self._active.pop(bid, None)
            if entry is None:
                continue
            await self._release_entry(entry, dirty=True)
            reaped += 1
            self.metrics.reaper_killed_orphans += 1

        for image in list(self._warm_pools):
            await self._discard_standbys(image, now)
        return reaped

    async def shutdown(self) -> None:
        """Release all active and warm standby sandboxes cleanly."""
        active_entries = list(self._active.values())
        self._active.clear()
        for entry in active_entries:
            await self._release_entry(entry, dirty=True)

        for image in list(self._warm_pools):
            await self._discard_standbys(image, float("inf"))

    async def _get_valid_active_entry(self, sandbox_id: str) -> _LeasedSandbox:
        entry = self._active.get(sandbox_id)
        if entry is None:
            raise HTTPException(status_code=404, detail=f"Sandbox '{sandbox_id}' not found or expired.")
        if entry.expires_at <= self._clock():
            popped = self._active.pop(sandbox_id, None)
            if popped is not None:
                await self._release_entry(popped, dirty=True)
                self.metrics.reaper_killed_orphans += 1
            raise HTTPException(status_code=404, detail=f"Sandbox '{sandbox_id}' not found or expired.")
        return entry

    @asynccontextmanager
    async def _acquire_leased_sandbox(self, sandbox_id: str):
        """Acquire an active leased sandbox under its lock and refresh its TTL."""
        entry = await self._get_valid_active_entry(sandbox_id)
        async with entry.lock:
            if entry.released or entry.expires_at <= self._clock():
                if self._active.pop(sandbox_id, None) is not None:
                    self.metrics.reaper_killed_orphans += 1
                await self._release_entry_unlocked(entry, dirty=True)
                raise HTTPException(status_code=404, detail=f"Sandbox '{sandbox_id}' already released or expired.")
            entry.expires_at = min(entry.backend_handle.lease_expires_at, self._clock() + entry.spec.lease_ttl_s)
            yield entry

    @asynccontextmanager
    async def _lifespan(self, _app: FastAPI):
        """Maintain configured targets while _app serves requests and release leases on exit."""
        stop = asyncio.Event()
        targets = [image for image, count in self._warm_targets.items() if count > 0]

        async def maintain(action: Callable[[], Awaitable[int]]) -> None:
            """Run action periodically until shutdown, retrying failures on the next tick."""
            while not stop.is_set():
                try:
                    await asyncio.wait_for(stop.wait(), self._reaper_interval_s)
                except TimeoutError:
                    pass
                else:
                    break
                try:
                    await action()
                except Exception:
                    logger.exception("WarmPoolBroker maintenance failed for %r", action)

        try:
            await self.prefetch_images(targets)
            async with asyncio.TaskGroup() as group:
                group.create_task(maintain(self.reap_expired))
                if targets:
                    group.create_task(maintain(partial(self.prefetch_images, targets)))
                try:
                    yield
                finally:
                    stop.set()
        finally:
            await self.shutdown()

    def _build_app(self) -> FastAPI:
        """Return the broker's HTTP API with startup, maintenance and shutdown hooks."""

        app = FastAPI(title="lego-rl Sandbox WarmPool Broker", lifespan=self._lifespan)

        @app.post("/v1/sandboxes/acquire", response_model=SandboxHandle)
        async def acquire(req: AcquireSandboxRequest) -> SandboxHandle:
            """Lease a compatible sandbox for req or create one when standby lifetime is insufficient."""
            # The lifespan reaper owns cleanup. Never wait for an unrelated lease's command here.
            if len(self._active) + self._inflight_acquires >= self._max_active:
                self.metrics.infra_errors += 1
                raise HTTPException(
                    status_code=503,
                    detail=f"WarmPoolBroker backpressure: {self._max_active} active sandboxes.",
                )

            # Reserve capacity slot BEFORE any await to prevent concurrent cold-start overshoot.
            self._inflight_acquires += 1
            start = time.monotonic()
            try:
                warm_handle = self._pop_compatible_warm(req.spec)
                if warm_handle is not None:
                    backend_handle = warm_handle
                    self.metrics.warm_pool_hits += 1
                else:
                    backend_handle = await self._backend.acquire(req.spec, timeout_s=req.timeout_s)
                    self.metrics.warm_pool_misses += 1

                elapsed_ms = (time.monotonic() - start) * 1000.0
                self.metrics.acquire_total += 1
                self.metrics.total_acquire_latency_ms += elapsed_ms

                broker_id = f"wp-{uuid.uuid4().hex[:12]}"
                expires_at = min(backend_handle.lease_expires_at, self._clock() + req.spec.lease_ttl_s)
                self._active[broker_id] = _LeasedSandbox(
                    broker_id=broker_id,
                    backend_handle=backend_handle,
                    spec=req.spec,
                    expires_at=expires_at,
                )
            except Exception as exc:
                self.metrics.infra_errors += 1
                raise HTTPException(status_code=500, detail=f"Sandbox acquire failed: {exc}") from exc
            finally:
                self._inflight_acquires -= 1

            return SandboxHandle(
                sandbox_id=broker_id,
                provider="warm_pool",
                lease_expires_at=expires_at,
                workdir=backend_handle.workdir,
            )

        @app.post("/v1/sandboxes/{sandbox_id}/exec", response_model=ExecResult)
        async def exec_cmd(sandbox_id: str, req: ExecSandboxRequest) -> ExecResult:
            async with self._acquire_leased_sandbox(sandbox_id) as entry:
                try:
                    result = await self._backend.exec(
                        entry.backend_handle,
                        req.command,
                        timeout_s=req.timeout_s,
                        cwd=req.cwd,
                        env=req.env,
                    )
                except Exception as exc:
                    self.metrics.infra_errors += 1
                    raise HTTPException(status_code=500, detail=f"Sandbox exec failed: {exc}") from exc
                self.metrics.exec_total += 1
                if result.timed_out:
                    self.metrics.exec_timeouts += 1
                return result

        @app.put("/v1/sandboxes/{sandbox_id}/files")
        async def upload_file(sandbox_id: str, req: UploadFileRequest) -> dict[str, Any]:
            async with self._acquire_leased_sandbox(sandbox_id) as entry:
                try:
                    data = base64.b64decode(req.data_b64.encode("ascii"), validate=True)
                except (binascii.Error, UnicodeEncodeError) as exc:
                    raise HTTPException(status_code=400, detail=f"Invalid base64 file payload: {exc}") from exc
                try:
                    await self._backend.upload_bytes(entry.backend_handle, req.remote_path, data)
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
                except Exception as exc:
                    self.metrics.infra_errors += 1
                    raise HTTPException(status_code=500, detail=f"Sandbox upload failed: {exc}") from exc
                return {"uploaded": True, "bytes": len(data)}

        @app.get("/v1/sandboxes/{sandbox_id}/files")
        async def download_file(
            sandbox_id: str,
            remote_path: str = Query(...),
        ) -> dict[str, Any]:
            async with self._acquire_leased_sandbox(sandbox_id) as entry:
                try:
                    data = await self._backend.download_bytes(entry.backend_handle, remote_path)
                except FileNotFoundError as exc:
                    raise HTTPException(status_code=404, detail=str(exc)) from exc
                except ValueError as exc:
                    raise HTTPException(status_code=400, detail=str(exc)) from exc
                except Exception as exc:
                    self.metrics.infra_errors += 1
                    raise HTTPException(status_code=500, detail=f"Sandbox download failed: {exc}") from exc
                return {"data_b64": base64.b64encode(data).decode("ascii")}

        @app.delete("/v1/sandboxes/{sandbox_id}")
        async def release(sandbox_id: str, dirty: bool = True) -> dict[str, Any]:
            entry = self._active.pop(sandbox_id, None)
            if entry is not None:
                await self._release_entry(entry, dirty=dirty)
            return {"released": True, "sandbox_id": sandbox_id}

        @app.post("/v1/prefetch")
        async def prefetch(req: PrefetchImagesRequest) -> dict[str, Any]:
            """Warm the images in req and return new and total standby counts."""
            warmed = await self.prefetch_images(
                req.images, count_per_image=req.count_per_image, lease_ttl_s=req.lease_ttl_s
            )
            return {"warmed": warmed, "standby_sandboxes": self.standby_count}

        @app.get("/v1/health")
        async def health() -> dict[str, Any]:
            """Return active and standby capacity, usage and acquisition metrics."""
            return {
                "status": "ok",
                "active_sandboxes": self.active_count,
                "max_active_sandboxes": self._max_active,
                "max_standby_sandboxes": self._max_standby,
                "standby_sandboxes": self.standby_count,
                "warm_pool_hit_rate": self.metrics.warm_pool_hit_rate,
                "avg_acquire_latency_ms": self.metrics.avg_acquire_latency_ms,
                "reaper_killed_orphans": self.metrics.reaper_killed_orphans,
            }

        @app.get("/metrics", response_class=PlainTextResponse)
        async def prometheus_metrics() -> str:
            return self.metrics.to_prometheus_text(
                active_sandboxes=self.active_count,
                standby_sandboxes=self.standby_count,
            )

        return app


class WarmPoolSandboxProvider(SandboxProvider):
    """``SandboxProvider`` client speaking to a remote Sandbox WarmPool Broker."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout_s: float = 60.0,
        max_connections: int = 512,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout_s = timeout_s
        self._external_client = http_client is not None
        self._client = http_client or httpx.AsyncClient(
            base_url=self._base_url,
            timeout=timeout_s,
            limits=httpx.Limits(max_connections=max_connections),
        )

    async def acquire(self, spec: SandboxSpec, timeout_s: float = 60.0) -> SandboxHandle:
        req = AcquireSandboxRequest(spec=spec, timeout_s=timeout_s)
        http_timeout = max(self._timeout_s, timeout_s + 10.0)
        resp = await self._client.post(
            f"{self._base_url}/v1/sandboxes/acquire",
            json=req.model_dump(),
            timeout=http_timeout,
        )
        resp.raise_for_status()
        handle = SandboxHandle.model_validate(resp.json())
        return handle.model_copy(update={"endpoint": self._base_url})

    async def exec(
        self,
        handle: SandboxHandle,
        command: str,
        *,
        timeout_s: float = 30.0,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        req = ExecSandboxRequest(command=command, timeout_s=timeout_s, cwd=cwd, env=env)
        http_timeout = max(self._timeout_s, timeout_s + 10.0)
        resp = await self._client.post(
            f"{self._base_url}/v1/sandboxes/{handle.sandbox_id}/exec",
            json=req.model_dump(),
            timeout=http_timeout,
        )
        resp.raise_for_status()
        return ExecResult.model_validate(resp.json())

    async def upload_bytes(self, handle: SandboxHandle, remote_path: str, data: bytes) -> None:
        req = UploadFileRequest(
            remote_path=remote_path,
            data_b64=base64.b64encode(data).decode("ascii"),
        )
        resp = await self._client.put(
            f"{self._base_url}/v1/sandboxes/{handle.sandbox_id}/files",
            json=req.model_dump(),
        )
        resp.raise_for_status()

    async def download_bytes(self, handle: SandboxHandle, remote_path: str) -> bytes:
        resp = await self._client.get(
            f"{self._base_url}/v1/sandboxes/{handle.sandbox_id}/files",
            params={"remote_path": remote_path},
        )
        resp.raise_for_status()
        return base64.b64decode(resp.json()["data_b64"].encode("ascii"))

    async def release(self, handle: SandboxHandle, *, dirty: bool = True) -> None:
        try:
            await self._client.delete(
                f"{self._base_url}/v1/sandboxes/{handle.sandbox_id}",
                params={"dirty": str(dirty).lower()},
            )
        except httpx.HTTPError:
            pass

    async def prefetch_images(
        self, images: Sequence[str | SandboxSpec], *, count_per_image: int = 1, lease_ttl_s: float | None = None
    ) -> dict[str, Any]:
        """Request count_per_image standbys for images and return the broker's counts.

        lease_ttl_s specifies borrower seconds for image names. A SandboxSpec includes its own lease.
        """
        req = PrefetchImagesRequest(images=list(images), count_per_image=count_per_image, lease_ttl_s=lease_ttl_s)
        resp = await self._client.post(f"{self._base_url}/v1/prefetch", json=req.model_dump(exclude_none=True))
        resp.raise_for_status()
        return dict(resp.json())

    async def health(self) -> dict[str, Any]:
        resp = await self._client.get(f"{self._base_url}/v1/health")
        resp.raise_for_status()
        return dict(resp.json())

    async def aclose(self) -> None:
        if not self._external_client:
            await self._client.aclose()

    async def __aenter__(self) -> WarmPoolSandboxProvider:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()
