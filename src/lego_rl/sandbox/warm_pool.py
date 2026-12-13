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
from collections.abc import Callable, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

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
    images: list[str]
    count_per_image: int = Field(default=1, gt=0)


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
        warm_pool_targets: dict[str, int] | None = None,
        reaper_interval_s: float = 5.0,
        prewarm_concurrency: int = 8,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if max_active_sandboxes <= 0:
            raise ValueError(f"max_active_sandboxes must be positive, got {max_active_sandboxes}")
        if prewarm_concurrency <= 0:
            raise ValueError(f"prewarm_concurrency must be positive, got {prewarm_concurrency}")
        backend.require_persistent_workspace("WarmPoolBroker")
        self._backend = backend
        self._max_active = max_active_sandboxes
        self._warm_targets: dict[str, int] = dict(warm_pool_targets or {})
        self._reaper_interval_s = reaper_interval_s
        self._prewarm_concurrency = prewarm_concurrency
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

    async def prewarm_image(
        self,
        image: str,
        count: int = 1,
        *,
        base_spec: SandboxSpec | None = None,
    ) -> int:
        """Pre-provision standby sandboxes for ``image`` up to ``count`` concurrently."""
        pool = self._warm_pools.setdefault(image, deque())
        needed = max(0, count - len(pool))
        if needed == 0:
            return 0
        spec = (
            base_spec.model_copy(update={"image": image})
            if base_spec is not None
            else SandboxSpec(image=image, network_mode="none")
        )
        sem = asyncio.Semaphore(self._prewarm_concurrency)

        async def _acquire_one() -> SandboxHandle:
            async with sem:
                return await self._backend.acquire(spec)

        results = await asyncio.gather(*(_acquire_one() for _ in range(needed)), return_exceptions=True)
        added = 0
        first_error: BaseException | None = None
        for res in results:
            if isinstance(res, BaseException):
                if first_error is None:
                    first_error = res
            else:
                pool.append((res, spec))
                added += 1
        if first_error is not None:
            raise first_error
        return added

    async def prefetch_images(self, images: Sequence[str], *, count_per_image: int = 1) -> int:
        """Warm standby sandboxes for an upcoming batch's images."""
        total = 0
        for img in dict.fromkeys(images):
            target = max(count_per_image, self._warm_targets.get(img, 0))
            total += await self.prewarm_image(img, target)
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

    async def _pop_compatible_warm(self, req_spec: SandboxSpec) -> SandboxHandle | None:
        pool = self._warm_pools.get(req_spec.image)
        if not pool:
            return None
        now = self._clock()
        expired_handles: list[SandboxHandle] = []
        chosen: SandboxHandle | None = None
        kept: deque[tuple[SandboxHandle, SandboxSpec]] = deque()
        while pool:
            handle, warm_spec = pool.popleft()
            if handle.lease_expires_at <= now:
                expired_handles.append(handle)
            elif chosen is None and self._is_warm_spec_compatible(warm_spec, req_spec):
                chosen = handle
            else:
                kept.append((handle, warm_spec))
        self._warm_pools[req_spec.image] = kept
        for stale in expired_handles:
            try:
                await self._backend.release(stale, dirty=True)
            except Exception:
                logger.exception("Error releasing expired warm standby sandbox '%s'", stale.sandbox_id)
        return chosen

    async def _release_entry_unlocked(self, entry: _LeasedSandbox, *, dirty: bool) -> None:
        if entry.released:
            return
        entry.released = True
        target = self._warm_targets.get(entry.spec.image, 0)
        pool = self._warm_pools.setdefault(entry.spec.image, deque())
        if not dirty and len(pool) < target and entry.backend_handle.lease_expires_at > self._clock():
            pool.append((entry.backend_handle, entry.spec))
            return
        try:
            await self._backend.release(entry.backend_handle, dirty=True)
        except Exception:
            logger.exception("Error releasing backend sandbox '%s'", entry.backend_handle.sandbox_id)

    async def _release_entry(self, entry: _LeasedSandbox, *, dirty: bool) -> None:
        async with entry.lock:
            await self._release_entry_unlocked(entry, dirty=dirty)

    async def reap_expired(self) -> int:
        """Reclaim all active leases and stale warm standbys whose TTL has elapsed."""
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

        for img, pool in list(self._warm_pools.items()):
            if not pool:
                continue
            kept: deque[tuple[SandboxHandle, SandboxSpec]] = deque()
            stale_handles: list[SandboxHandle] = []
            while pool:
                handle, spec = pool.popleft()
                if handle.lease_expires_at <= now:
                    stale_handles.append(handle)
                else:
                    kept.append((handle, spec))
            self._warm_pools[img] = kept
            for stale in stale_handles:
                try:
                    await self._backend.release(stale, dirty=True)
                except Exception:
                    logger.exception("Error releasing expired standby sandbox '%s'", stale.sandbox_id)
        return reaped

    async def shutdown(self) -> None:
        """Release all active and warm standby sandboxes cleanly."""
        active_entries = list(self._active.values())
        self._active.clear()
        for entry in active_entries:
            await self._release_entry(entry, dirty=True)

        for pool in self._warm_pools.values():
            while pool:
                handle, _ = pool.popleft()
                try:
                    await self._backend.release(handle, dirty=True)
                except Exception:
                    logger.exception("Error releasing standby sandbox '%s' on shutdown", handle.sandbox_id)
        self._warm_pools.clear()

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

    def _build_app(self) -> FastAPI:
        @asynccontextmanager
        async def lifespan(_app: FastAPI):
            stop_event = asyncio.Event()
            try:
                for img, count in self._warm_targets.items():
                    if count > 0:
                        await self.prewarm_image(img, count)
            except BaseException:
                await self.shutdown()
                raise

            async def _reaper_loop() -> None:
                while not stop_event.is_set():
                    try:
                        await asyncio.wait_for(stop_event.wait(), timeout=self._reaper_interval_s)
                    except TimeoutError:
                        try:
                            await self.reap_expired()
                        except Exception:
                            logger.exception("Unhandled error during WarmPoolBroker reap")

            reaper_task = asyncio.create_task(_reaper_loop())
            try:
                yield
            finally:
                stop_event.set()
                try:
                    await reaper_task
                finally:
                    await self.shutdown()

        app = FastAPI(title="lego-rl Sandbox WarmPool Broker", lifespan=lifespan)

        @app.post("/v1/sandboxes/acquire", response_model=SandboxHandle)
        async def acquire(req: AcquireSandboxRequest) -> SandboxHandle:
            await self.reap_expired()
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
                warm_handle = await self._pop_compatible_warm(req.spec)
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
            warmed = await self.prefetch_images(req.images, count_per_image=req.count_per_image)
            return {"warmed": warmed, "standby_sandboxes": self.standby_count}

        @app.get("/v1/health")
        async def health() -> dict[str, Any]:
            return {
                "status": "ok",
                "active_sandboxes": self.active_count,
                "max_active_sandboxes": self._max_active,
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

    async def prefetch_images(self, images: Sequence[str], *, count_per_image: int = 1) -> dict[str, Any]:
        req = PrefetchImagesRequest(images=list(images), count_per_image=count_per_image)
        resp = await self._client.post(f"{self._base_url}/v1/prefetch", json=req.model_dump())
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
