"""Unified SandboxProvider SPI and pure-CPU local subprocess provider.

Architectural invariant: ``lego_rl.sandbox`` MUST NOT import ``verl``, ``torch``,
``ray``, or ``lego_rl.adapters``.
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import signal
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import anyio
from pydantic import BaseModel, Field


class SandboxSpec(BaseModel):
    """Resource, isolation, and lease specification for acquiring a sandbox."""

    image: str = "local"
    environment_dir: str | None = None
    workdir: str | None = None
    cpu_cores: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    memory_mb: int = Field(default=2048, gt=0)
    disk_mb: int = Field(default=4096, gt=0)
    network_mode: Literal["none", "egress_proxy"] = "none"
    lease_ttl_s: float = Field(default=600.0, gt=0, allow_inf_nan=False)
    max_output_bytes: int = Field(default=65536, gt=0)
    env_vars: dict[str, str] = Field(default_factory=dict)
    labels: dict[str, str] = Field(default_factory=dict)


class SandboxHandle(BaseModel):
    """Opaque handle to a leased sandbox instance."""

    sandbox_id: str
    provider: str
    endpoint: str | None = None
    lease_expires_at: float
    workdir: str | None = None


class ExecResult(BaseModel):
    """Bounded command execution result returned by ``SandboxProvider.exec()``."""

    stdout: str = ""
    stderr: str = ""
    exit_code: int = 0
    timed_out: bool = False
    truncated: bool = False
    duration_ms: float = 0.0


def truncate_output(raw: bytes, max_bytes: int) -> tuple[str, bool]:
    """Decode ``raw`` bytes while enforcing an upper byte bound."""
    if max_bytes < 0:
        raise ValueError(f"max_bytes must be >= 0, got {max_bytes}")
    if len(raw) <= max_bytes:
        return raw.decode("utf-8", errors="replace"), False
    clipped = raw[:max_bytes].decode("utf-8", errors="replace")
    return f"{clipped}\n...[truncated to {max_bytes} bytes]", True


async def read_stream_bounded(
    stream: asyncio.StreamReader | None,
    max_bytes: int,
    *,
    chunk_size: int = 65536,
) -> bytes:
    """Drain ``stream`` completely while retaining at most ``max_bytes + 1`` bytes in RAM.

    Prevents unbounded memory OOM when a subprocess floods stdout/stderr (e.g. ``yes``).
    Retaining ``max_bytes + 1`` bytes preserves exact ``len(raw) > max_bytes`` detection
    for :func:`truncate_output`.
    """
    if stream is None:
        return b""
    cap = max(0, max_bytes) + 1
    buf = bytearray()
    while True:
        chunk = await stream.read(chunk_size)
        if not chunk:
            break
        remaining = cap - len(buf)
        if remaining > 0:
            buf.extend(chunk[:remaining])
    return bytes(buf)


def kill_process_tree(proc: asyncio.subprocess.Process) -> None:
    """Terminate ``proc`` and its POSIX process group (when ``start_new_session=True``)."""
    if os.name == "posix" and proc.pid is not None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
            return
        except (ProcessLookupError, PermissionError):
            pass
    try:
        proc.kill()
    except ProcessLookupError:
        pass


class SandboxProvider(ABC):
    """Minimal 5-primitive asynchronous SPI hiding sandbox runtime differences."""

    # A stateful workspace preserves file changes across exec calls within a lease.
    supports_persistent_workspace = True

    def require_persistent_workspace(self, consumer: str) -> None:
        """Raise if consumer requires files to survive between commands on this provider."""
        if not self.supports_persistent_workspace:
            raise ValueError(f"{consumer} requires a persistent workspace, got {type(self).__name__}.")

    @abstractmethod
    async def acquire(self, spec: SandboxSpec, timeout_s: float = 60.0) -> SandboxHandle:
        """Lease a warm or newly provisioned sandbox matching ``spec``."""

    @abstractmethod
    async def exec(
        self,
        handle: SandboxHandle,
        command: str,
        *,
        timeout_s: float = 30.0,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        """Return timed_out=True for a command deadline. Raise on transport or backend failure."""

    @abstractmethod
    async def upload_bytes(self, handle: SandboxHandle, remote_path: str, data: bytes) -> None:
        """Write raw bytes to ``remote_path`` inside the sandbox."""

    @abstractmethod
    async def download_bytes(self, handle: SandboxHandle, remote_path: str) -> bytes:
        """Read raw bytes from ``remote_path`` inside the sandbox."""

    @abstractmethod
    async def release(self, handle: SandboxHandle, *, dirty: bool = True) -> None:
        """Idempotently release or destroy the sandbox."""

    async def snapshot(self, handle: SandboxHandle) -> str:
        """Optional capability: snapshot filesystem state and return ``snapshot_id``."""
        raise NotImplementedError(f"{type(self).__name__} does not support snapshot().")


@dataclass
class _SandboxLease:
    """Provider-owned record of a sandbox and its original expiry."""

    handle: SandboxHandle
    spec: SandboxSpec

    def __post_init__(self) -> None:
        """Keep edits to the caller's handle from changing the recorded lease."""
        self.handle = self.handle.model_copy()


def _active_lease[T: _SandboxLease](leases: dict[str, T], handle: SandboxHandle, now: float) -> T:
    """Look up handle in leases at Unix time now, raising KeyError if released or expired."""
    lease = leases.get(handle.sandbox_id)
    if lease is None:
        raise KeyError(f"Sandbox '{handle.sandbox_id}' is not active.")
    if lease.handle.lease_expires_at <= now:
        raise KeyError(f"Sandbox '{handle.sandbox_id}' lease expired.")
    return lease


@dataclass
class _LocalSandboxEntry(_SandboxLease):
    root_dir: Path


_SENSITIVE_HOST_ENV_RE = re.compile(
    r"(?:API_?KEY|AUTH_?TOKEN|ACCESS_?KEY|SECRET|PASSWORD|PASSWD|CREDENTIAL)"
    r"|(?:^|_)(?:KEY|TOKEN|AUTH|PRIVATE|COOKIE)(?:$|_)"
    r"|^(?:KUBECONFIG|GOOGLE_APPLICATION_CREDENTIALS|DATABASE_URL|REDIS_URL|SSH_AUTH_SOCK|SSH_AGENT_PID)$",
    re.IGNORECASE,
)


def scrub_sensitive_env(env: dict[str, str]) -> dict[str, str]:
    """Return a copy of ``env`` with host API keys, tokens, credentials, and SSH/K8s sockets removed."""
    return {k: v for k, v in env.items() if not _SENSITIVE_HOST_ENV_RE.search(k)}


class LocalSubprocessSandboxProvider(SandboxProvider):
    """Lightweight local temp-dir subprocess provider for CPU dev and contract tests.

    Not intended for untrusted production workloads (use Harbor / gVisor / Kata
    isolated from GPU nodes in production). Scrubs sensitive host credentials
    (``*_API_KEY``, ``*_TOKEN``, ``*_SECRET``, ``KUBECONFIG``, ``SSH_AUTH_SOCK``, etc.)
    from inherited ``os.environ`` by default while preserving ``SandboxSpec.env_vars``.
    """

    def __init__(
        self,
        *,
        base_dir: str | Path | None = None,
        scrub_host_env: bool = True,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._base_dir = Path(base_dir) if base_dir is not None else None
        self._scrub_host_env = scrub_host_env
        self._clock = clock
        self._entries: dict[str, _LocalSandboxEntry] = {}

    @property
    def active_count(self) -> int:
        return len(self._entries)

    @staticmethod
    async def _resolve_safe_path(root: Path, remote_path: str) -> anyio.Path:
        """Return remote_path resolved under root, rejecting paths outside the workspace."""
        rel = remote_path.lstrip("/")
        root_resolved = await anyio.Path(root).resolve()
        resolved = await (root_resolved / rel).resolve()
        if resolved != root_resolved and root_resolved not in resolved.parents:
            raise ValueError(f"Path '{remote_path}' escapes sandbox root.")
        return resolved

    async def acquire(self, spec: SandboxSpec, timeout_s: float = 60.0) -> SandboxHandle:
        """Return a lease for spec with setup budget timeout_s in seconds."""
        async with asyncio.timeout(timeout_s):
            if self._base_dir is not None:
                await anyio.Path(self._base_dir).mkdir(parents=True, exist_ok=True)
            creation = asyncio.create_task(anyio.mkdtemp(prefix="lego_sbx_", dir=self._base_dir))
            try:
                root_dir = Path(await asyncio.shield(creation))
            except asyncio.CancelledError:
                # Cancelling a waiter cannot stop an in-flight filesystem operation.
                await asyncio.to_thread(shutil.rmtree, await creation, True)
                raise
        sandbox_id = f"local-{uuid.uuid4().hex[:12]}"
        handle = SandboxHandle(
            sandbox_id=sandbox_id,
            provider="local_subprocess",
            lease_expires_at=self._clock() + spec.lease_ttl_s,
            workdir=str(root_dir),
        )
        self._entries[sandbox_id] = _LocalSandboxEntry(handle=handle, root_dir=root_dir, spec=spec)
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
        entry = _active_lease(self._entries, handle, self._clock())
        exec_cwd = (
            await self._resolve_safe_path(entry.root_dir, cwd) if cwd is not None else entry.root_dir
        )
        merged_env = scrub_sensitive_env(dict(os.environ)) if self._scrub_host_env else dict(os.environ)
        merged_env.update(entry.spec.env_vars)
        if env:
            merged_env.update(env)

        start = time.monotonic()
        proc = await asyncio.create_subprocess_shell(
            command,
            cwd=str(exec_cwd),
            env=merged_env,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=(os.name == "posix"),
        )

        async def _communicate_bounded() -> tuple[bytes, bytes, int]:
            out_b, err_b, _ = await asyncio.gather(
                read_stream_bounded(proc.stdout, entry.spec.max_output_bytes),
                read_stream_bounded(proc.stderr, entry.spec.max_output_bytes),
                proc.wait(),
            )
            rc = proc.returncode if proc.returncode is not None else -1
            return out_b, err_b, rc

        timed_out = False
        try:
            stdout_raw, stderr_raw, exit_code = await asyncio.wait_for(
                _communicate_bounded(),
                timeout=timeout_s,
            )
        except TimeoutError:
            timed_out = True
            kill_process_tree(proc)
            try:
                stdout_raw, stderr_raw, _ = await asyncio.wait_for(
                    _communicate_bounded(),
                    timeout=5.0,
                )
            except TimeoutError:
                stdout_raw, stderr_raw = b"", b""
                try:
                    await asyncio.wait_for(proc.wait(), timeout=2.0)
                except TimeoutError:
                    pass
            exit_code = -1
        except asyncio.CancelledError:
            kill_process_tree(proc)
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except TimeoutError:
                pass
            raise

        duration_ms = (time.monotonic() - start) * 1000.0
        stdout, out_trunc = truncate_output(stdout_raw, entry.spec.max_output_bytes)
        stderr, err_trunc = truncate_output(stderr_raw, entry.spec.max_output_bytes)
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
        entry = _active_lease(self._entries, handle, self._clock())
        target = await self._resolve_safe_path(entry.root_dir, remote_path)
        await target.parent.mkdir(parents=True, exist_ok=True)
        await target.write_bytes(data)

    async def download_bytes(self, handle: SandboxHandle, remote_path: str) -> bytes:
        """Read remote_path as bytes on a live handle, raising KeyError after expiry."""
        entry = _active_lease(self._entries, handle, self._clock())
        target = await self._resolve_safe_path(entry.root_dir, remote_path)
        return await target.read_bytes()

    async def release(self, handle: SandboxHandle, *, dirty: bool = True) -> None:
        del dirty
        entry = self._entries.pop(handle.sandbox_id, None)
        if entry is not None:
            await asyncio.to_thread(shutil.rmtree, entry.root_dir, True)

    async def reap_expired(self) -> int:
        """Destroy any local sandboxes whose lease TTL has elapsed."""
        now = self._clock()
        expired = [
            entry.handle
            for entry in list(self._entries.values())
            if entry.handle.lease_expires_at <= now
        ]
        for handle in expired:
            await self.release(handle)
        return len(expired)

    async def aclose(self) -> None:
        """Release all remaining workspaces on provider shutdown, including expired leases."""
        for lease in list(self._entries.values()):
            await self.release(lease.handle)
