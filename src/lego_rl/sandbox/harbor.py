"""Thin Harbor ``SandboxProvider`` SPI adapter.

Isolates Harbor container backends (Docker / Modal / Daytona / E2B) behind
``SandboxProvider`` so switching from Harbor (Stage 1) to a WarmPool Broker or
K8s pod backend (Stage 3) requires zero changes to environment or verifier code.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import inspect
import math
from pathlib import Path
import tempfile
import time
from typing import Any, Protocol
import uuid

from lego_rl.sandbox.spi import (
    ExecResult,
    SandboxHandle,
    SandboxProvider,
    SandboxSpec,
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


class HarborSandboxProvider(SandboxProvider):
    """``SandboxProvider`` adapter wrapping Harbor container backends (Docker/Modal/Daytona)."""

    def __init__(
        self,
        backend_factory: HarborBackendFactory | None = None,
        *,
        backend_name: str = "docker",
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._backend_factory = backend_factory
        self._backend_name = backend_name
        self._clock = clock
        self._instances: dict[str, tuple[HarborEnvironmentBackend, SandboxSpec]] = {}

    @property
    def active_count(self) -> int:
        return len(self._instances)

    def _get_instance(self, handle: SandboxHandle) -> tuple[HarborEnvironmentBackend, SandboxSpec]:
        item = self._instances.get(handle.sandbox_id)
        if item is None:
            raise KeyError(f"Harbor sandbox '{handle.sandbox_id}' is not active.")
        return item

    async def _create_backend(self, spec: SandboxSpec) -> HarborEnvironmentBackend:
        if self._backend_factory is not None:
            created = self._backend_factory(spec)
            if inspect.isawaitable(created):
                return await created
            return created

        try:
            from harbor.environments.factory import EnvironmentFactory  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "HarborSandboxProvider requires the optional 'harbor' package "
                "or an explicit backend_factory."
            ) from exc

        return EnvironmentFactory.create_environment_from_spec(  # type: ignore[return-value]
            backend=self._backend_name,
            image=spec.image,
            cpu_cores=spec.cpu_cores,
            memory_mb=spec.memory_mb,
            network_mode=spec.network_mode,
        )

    async def acquire(self, spec: SandboxSpec, timeout_s: float = 60.0) -> SandboxHandle:
        if timeout_s <= 0:
            raise ValueError(f"timeout_s must be positive, got {timeout_s}")
        deadline = time.monotonic() + timeout_s
        backend = await asyncio.wait_for(self._create_backend(spec), timeout=timeout_s)
        try:
            remaining = max(0.001, deadline - time.monotonic())
            await asyncio.wait_for(backend.start(force_build=False), timeout=remaining)
        except BaseException:
            try:
                await backend.stop(delete=True)
            except Exception:
                pass
            raise
        sandbox_id = f"harbor-{self._backend_name}-{uuid.uuid4().hex[:12]}"
        self._instances[sandbox_id] = (backend, spec)
        return SandboxHandle(
            sandbox_id=sandbox_id,
            provider=f"harbor:{self._backend_name}",
            lease_expires_at=self._clock() + spec.lease_ttl_s,
        )

    async def exec(
        self,
        handle: SandboxHandle,
        command: str,
        *,
        timeout_s: float = 30.0,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        backend, spec = self._get_instance(handle)
        merged_env: dict[str, str] | None = None
        if spec.env_vars or env:
            merged_env = {**spec.env_vars, **(env or {})}
        timeout_sec = max(1, math.ceil(timeout_s))
        start = time.monotonic()
        try:
            raw = await asyncio.wait_for(
                backend.exec(
                    command,
                    cwd=cwd,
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
        backend, _ = self._get_instance(handle)
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp.write(data)
            tmp_path = Path(tmp.name)
        try:
            await backend.upload_file(tmp_path, remote_path)
        finally:
            tmp_path.unlink(missing_ok=True)

    async def download_bytes(self, handle: SandboxHandle, remote_path: str) -> bytes:
        backend, _ = self._get_instance(handle)
        with tempfile.NamedTemporaryFile(delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            await backend.download_file(remote_path, tmp_path)
            return tmp_path.read_bytes()
        finally:
            tmp_path.unlink(missing_ok=True)

    async def release(self, handle: SandboxHandle, *, dirty: bool = True) -> None:
        item = self._instances.pop(handle.sandbox_id, None)
        if item is not None:
            backend, _ = item
            await backend.stop(delete=dirty)

    async def aclose(self) -> None:
        items = list(self._instances.values())
        self._instances.clear()
        for backend, _ in items:
            try:
                await backend.stop(delete=True)
            except Exception:
                pass
