"""Tier-1 stateless lightweight code execution pool client (SandboxFusion-compatible).

Designed for single-file algorithmic coding / unit-test workloads (e.g.
LiveCodeBench, CodeContests) where spinning up full OS containers per rollout
is unnecessary overhead. Exposes both:
- Direct ``run_code(...)`` for stateless verifiers (20-200ms latency), and
- Full ``SandboxProvider`` SPI with lightweight virtual handles + staged files.
"""

from __future__ import annotations

import base64
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import httpx

from lego_rl.sandbox.spi import (
    ExecResult,
    SandboxHandle,
    SandboxProvider,
    SandboxSpec,
    truncate_output,
)


@dataclass
class _VirtualSession:
    handle: SandboxHandle
    spec: SandboxSpec
    files: dict[str, bytes] = field(default_factory=dict)


class StatelessCodePoolProvider(SandboxProvider):
    """Async HTTP client for SandboxFusion / stateless code-execution pools."""

    def __init__(
        self,
        base_url: str,
        *,
        run_endpoint: str = "/run_code",
        default_language: str = "bash",
        timeout_s: float = 30.0,
        max_connections: int = 256,
        http_client: httpx.AsyncClient | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._run_endpoint = run_endpoint if run_endpoint.startswith("/") else f"/{run_endpoint}"
        self._default_language = default_language
        self._timeout_s = timeout_s
        self._external_client = http_client is not None
        self._client = http_client or httpx.AsyncClient(
            base_url=self._base_url,
            timeout=timeout_s,
            limits=httpx.Limits(max_connections=max_connections),
        )
        self._clock = clock
        self._sessions: dict[str, _VirtualSession] = {}

    @property
    def active_count(self) -> int:
        return len(self._sessions)

    async def run_code(
        self,
        code: str,
        *,
        language: str = "python",
        timeout_s: float = 10.0,
        stdin: str = "",
        files: dict[str, bytes] | None = None,
        max_output_bytes: int = 65536,
    ) -> ExecResult:
        """Execute stateless code via SandboxFusion-compatible ``POST /run_code``."""
        encoded_files = {
            path: base64.b64encode(data).decode("ascii")
            for path, data in (files or {}).items()
        }
        payload: dict[str, Any] = {
            "code": code,
            "language": language,
            "run_timeout": timeout_s,
            "stdin": stdin,
        }
        if encoded_files:
            payload["files"] = encoded_files

        start = time.monotonic()
        # Ensure HTTP client read timeout always exceeds remote run_timeout so code
        # timeouts return structured `timed_out=True` instead of raising httpx.ReadTimeout.
        http_timeout = max(self._timeout_s, timeout_s + 10.0)
        resp = await self._client.post(
            f"{self._base_url}{self._run_endpoint}",
            json=payload,
            timeout=http_timeout,
        )
        resp.raise_for_status()
        body = resp.json()
        duration_ms = (time.monotonic() - start) * 1000.0

        # Support both SandboxFusion nested `run_result` and flat response shapes.
        run_res = body.get("run_result") if isinstance(body.get("run_result"), dict) else body
        status_str = str(run_res.get("status", body.get("status", ""))).lower()
        timed_out = bool(
            run_res.get("timed_out", False)
            or "timeout" in status_str
            or "timelimit" in status_str
            or "time_limit" in status_str
        )
        stdout_raw = str(run_res.get("stdout", "") or "").encode("utf-8", errors="replace")
        stderr_raw = str(run_res.get("stderr", "") or "").encode("utf-8", errors="replace")
        stdout, out_trunc = truncate_output(stdout_raw, max_output_bytes)
        stderr, err_trunc = truncate_output(stderr_raw, max_output_bytes)
        exit_code = int(run_res.get("return_code", run_res.get("exit_code", -1 if timed_out else 0)))

        return ExecResult(
            stdout=stdout,
            stderr=stderr,
            exit_code=exit_code,
            timed_out=timed_out,
            truncated=out_trunc or err_trunc,
            duration_ms=duration_ms,
        )

    async def acquire(self, spec: SandboxSpec, timeout_s: float = 60.0) -> SandboxHandle:
        """Create a zero-latency virtual handle backed by the stateless pool."""
        del timeout_s
        sandbox_id = f"codepool-{uuid.uuid4().hex[:12]}"
        handle = SandboxHandle(
            sandbox_id=sandbox_id,
            provider="code_pool",
            endpoint=self._base_url,
            lease_expires_at=self._clock() + spec.lease_ttl_s,
        )
        self._sessions[sandbox_id] = _VirtualSession(handle=handle, spec=spec)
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
        session = self._sessions[handle.sandbox_id]
        del cwd, env
        return await self.run_code(
            command,
            language=self._default_language,
            timeout_s=timeout_s,
            files=session.files,
            max_output_bytes=session.spec.max_output_bytes,
        )

    async def upload_bytes(self, handle: SandboxHandle, remote_path: str, data: bytes) -> None:
        self._sessions[handle.sandbox_id].files[remote_path] = bytes(data)

    async def download_bytes(self, handle: SandboxHandle, remote_path: str) -> bytes:
        return self._sessions[handle.sandbox_id].files[remote_path]

    async def release(self, handle: SandboxHandle, *, dirty: bool = True) -> None:
        del dirty
        self._sessions.pop(handle.sandbox_id, None)

    async def aclose(self) -> None:
        self._sessions.clear()
        if not self._external_client:
            await self._client.aclose()

    async def __aenter__(self) -> StatelessCodePoolProvider:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()
