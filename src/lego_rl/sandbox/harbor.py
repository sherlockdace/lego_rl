"""Adapt a Harbor container backend to the shared sandbox lifecycle."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import contextlib
from dataclasses import dataclass
import inspect
import math
from pathlib import Path, PurePosixPath
import shlex
import shutil
import tempfile
import time
from typing import Any, Protocol
import uuid

import anyio

from lego_rl.sandbox.spi import (
    ExecResult,
    SandboxHandle,
    SandboxProvider,
    SandboxSpec,
    _SandboxLease,
    _active_lease,
    truncate_output,
)


class HarborEnvironmentBackend(Protocol):
    """Minimal async interface satisfied by Harbor environment/container instances."""

    async def start(self, force_build: bool = False) -> None: ...

    async def exec(
        self,
        command: str,
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
    ) -> Any: ...

    async def upload_file(self, source_path: str | Path, target_path: str) -> None: ...

    async def download_file(self, source_path: str, target_path: str | Path) -> None: ...

    async def stop(self, delete: bool = True) -> None: ...


HarborBackendFactory = Callable[[SandboxSpec], HarborEnvironmentBackend | Awaitable[HarborEnvironmentBackend]]


@dataclass
class _HarborInstance(_SandboxLease):
    backend: HarborEnvironmentBackend
    trial_dir: Path | None = None


class HarborSandboxProvider(SandboxProvider):
    """``SandboxProvider`` adapter wrapping Harbor container backends (Docker/Modal/Daytona)."""

    def __init__(
        self,
        backend_factory: HarborBackendFactory | None = None,
        *,
        backend_name: str = "docker",
        max_concurrent_acquires: int | None = None,
        trials_dir: str | Path | None = None,
        backend_kwargs: dict[str, Any] | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if max_concurrent_acquires is not None and max_concurrent_acquires <= 0:
            raise ValueError(
                f"max_concurrent_acquires must be positive when set, got {max_concurrent_acquires}"
            )
        self._backend_factory = backend_factory
        self._backend_name = backend_name
        self._acquire_sem = (
            asyncio.Semaphore(max_concurrent_acquires)
            if max_concurrent_acquires is not None
            else None
        )
        self._trials_dir = Path(trials_dir) if trials_dir is not None else None
        self._backend_kwargs = dict(backend_kwargs or {})
        self._clock = clock
        self._instances: dict[str, _HarborInstance] = {}

    @property
    def active_count(self) -> int:
        return len(self._instances)

    async def _cleanup_trial_dir(self, trial_dir: Path | None) -> None:
        if trial_dir is not None:
            await asyncio.to_thread(shutil.rmtree, trial_dir, True)

    async def _create_backend(
        self,
        spec: SandboxSpec,
        *,
        session_id: str,
    ) -> tuple[HarborEnvironmentBackend, Path | None]:
        """Build a backend and optional trial directory for spec and session_id."""
        if self._backend_factory is not None:
            created = self._backend_factory(spec)
            if inspect.isawaitable(created):
                return await created, None
            return created, None

        creation = asyncio.create_task(asyncio.to_thread(self._build_harbor_backend, spec, session_id))
        try:
            return await asyncio.shield(creation)
        except asyncio.CancelledError:
            # No container has started yet. Reclaim the trial directory once the SDK returns.
            with contextlib.suppress(Exception):
                _, trial_dir = await creation
                await self._cleanup_trial_dir(trial_dir)
            raise

    def _build_harbor_backend(
        self, spec: SandboxSpec, session_id: str
    ) -> tuple[HarborEnvironmentBackend, Path]:
        """Prepare the SDK backend and trial directory for spec and session_id off the event loop."""
        if spec.network_mode != "none":
            raise ValueError("Harbor cannot enforce egress_proxy. Supply a backend_factory with a managed proxy.")
        try:
            from harbor.environments.factory import EnvironmentFactory  # type: ignore[import-not-found]
            from harbor.models.environment_type import EnvironmentType  # type: ignore[import-not-found]
            from harbor.models.task.config import EnvironmentConfig, NetworkMode  # type: ignore[import-not-found]
            from harbor.models.trial.paths import TrialPaths  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "HarborSandboxProvider requires the optional 'harbor' package "
                "(e.g. `uv sync --extra harbor`) or an explicit backend_factory."
            ) from exc

        if self._trials_dir is not None:
            self._trials_dir.mkdir(parents=True, exist_ok=True)
        trial_dir = Path(
            tempfile.mkdtemp(
                prefix=f"lego_harbor_{session_id}_",
                dir=str(self._trials_dir) if self._trials_dir is not None else None,
            )
        )
        try:
            trial_paths = TrialPaths(trial_dir=trial_dir)
            trial_paths.mkdir()
            explicit_image = spec.image if (spec.image and spec.image != "local") else None
            if spec.environment_dir:
                env_dir = Path(spec.environment_dir)
                docker_image = explicit_image
            else:
                env_dir = trial_dir / "environment"
                env_dir.mkdir(parents=True, exist_ok=True)
                docker_image = explicit_image or "ubuntu:24.04"

            backend = EnvironmentFactory.create_environment(
                type=EnvironmentType(self._backend_name),
                environment_dir=env_dir,
                environment_name=spec.labels.get("task_id") or env_dir.parent.name or session_id,
                session_id=session_id,
                trial_paths=trial_paths,
                task_env_config=EnvironmentConfig(
                    docker_image=docker_image,
                    cpus=spec.cpu_cores,
                    memory_mb=spec.memory_mb,
                    storage_mb=spec.disk_mb,
                    network_mode=NetworkMode.NO_NETWORK,
                    workdir=spec.workdir,
                    env=dict(spec.env_vars),
                ),
                **self._backend_kwargs,
            )
            return backend, trial_dir  # type: ignore[return-value]
        except BaseException:
            shutil.rmtree(trial_dir, ignore_errors=True)
            raise

    async def acquire(self, spec: SandboxSpec, timeout_s: float = 60.0) -> SandboxHandle:
        """Return a lease for spec with setup budget timeout_s in seconds."""
        if timeout_s <= 0:
            raise ValueError(f"timeout_s must be positive, got {timeout_s}")
        session_id = uuid.uuid4().hex[:12]
        backend: HarborEnvironmentBackend | None = None
        trial_dir: Path | None = None
        try:
            async with asyncio.timeout(timeout_s):
                async with self._acquire_sem or contextlib.nullcontext():
                    backend, trial_dir = await self._create_backend(spec, session_id=session_id)
                    await backend.start(force_build=False)
        except BaseException:
            if backend is not None:
                with contextlib.suppress(Exception):
                    await backend.stop(delete=True)
            await self._cleanup_trial_dir(trial_dir)
            raise

        sandbox_id = f"harbor-{self._backend_name}-{session_id}"
        handle = SandboxHandle(
            sandbox_id=sandbox_id,
            provider=f"harbor:{self._backend_name}",
            lease_expires_at=self._clock() + spec.lease_ttl_s,
            workdir=spec.workdir,
        )
        self._instances[sandbox_id] = _HarborInstance(handle, spec, backend, trial_dir)
        return handle

    async def exec(
        self,
        handle: SandboxHandle,
        command: str,
        *,
        timeout_s: float = 30.0,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        """Run command with optional cwd and env on live handle, returning output within timeout_s seconds."""
        inst = _active_lease(self._instances, handle, self._clock())
        backend, spec = inst.backend, inst.spec
        merged_env: dict[str, str] | None = None
        if spec.env_vars or env:
            merged_env = {**spec.env_vars, **(env or {})}
        effective_cwd = cwd if cwd is not None else spec.workdir
        timeout_sec = max(1, math.ceil(timeout_s))
        start = time.monotonic()
        try:
            raw = await asyncio.wait_for(
                backend.exec(
                    command,
                    cwd=effective_cwd,
                    env=merged_env,
                    timeout_sec=timeout_sec,
                ),
                timeout=timeout_s + 5.0,
            )
        except TimeoutError:
            duration_ms = (time.monotonic() - start) * 1000.0
            return ExecResult(exit_code=-1, timed_out=True, duration_ms=duration_ms)
        duration_ms = (time.monotonic() - start) * 1000.0

        stdout_bytes = (getattr(raw, "stdout", "") or "").encode("utf-8", errors="replace")
        stderr_bytes = (getattr(raw, "stderr", "") or "").encode("utf-8", errors="replace")
        stdout, out_trunc = truncate_output(stdout_bytes, spec.max_output_bytes)
        stderr, err_trunc = truncate_output(stderr_bytes, spec.max_output_bytes)
        exit_code = int(getattr(raw, "return_code", getattr(raw, "exit_code", 0)))
        timed_out = bool(getattr(raw, "timed_out", False))
        return ExecResult(
            stdout=stdout,
            stderr=stderr,
            exit_code=exit_code,
            timed_out=timed_out,
            truncated=out_trunc or err_trunc,
            duration_ms=duration_ms,
        )

    async def upload_bytes(self, handle: SandboxHandle, remote_path: str, data: bytes) -> None:
        """Write data to remote_path on a live handle, raising KeyError after expiry."""
        inst = _active_lease(self._instances, handle, self._clock())
        parent = PurePosixPath(remote_path).parent.as_posix()
        if parent not in ("", ".", "/"):
            await inst.backend.exec(f"mkdir -p -- {shlex.quote(parent)}", timeout_sec=15)
        async with anyio.NamedTemporaryFile() as tmp:
            await tmp.write(data)
            await tmp.flush()
            await inst.backend.upload_file(Path(tmp.name), remote_path)

    async def download_bytes(self, handle: SandboxHandle, remote_path: str) -> bytes:
        """Read remote_path as bytes on a live handle, raising KeyError after expiry."""
        inst = _active_lease(self._instances, handle, self._clock())
        async with anyio.NamedTemporaryFile() as tmp:
            await inst.backend.download_file(remote_path, Path(tmp.name))
            return await anyio.Path(tmp.name).read_bytes()

    async def release(self, handle: SandboxHandle, *, dirty: bool = True) -> None:
        inst = self._instances.pop(handle.sandbox_id, None)
        if inst is not None:
            try:
                await inst.backend.stop(delete=dirty)
            finally:
                await self._cleanup_trial_dir(inst.trial_dir)

    async def aclose(self) -> None:
        items = list(self._instances.values())
        self._instances.clear()
        for inst in items:
            with contextlib.suppress(Exception):
                await inst.backend.stop(delete=True)
            await self._cleanup_trial_dir(inst.trial_dir)
