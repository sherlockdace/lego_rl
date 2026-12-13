"""Tier-1 stateless lightweight code execution pool client (SandboxFusion-compatible).

Designed for single-file algorithmic coding / unit-test workloads (e.g.
LiveCodeBench, CodeContests) where spinning up full OS containers per rollout
is unnecessary overhead. Exposes both:
- Direct ``run_code(...)`` for stateless verifiers (20-200ms latency), and
- Full ``SandboxProvider`` SPI with lightweight virtual handles + staged files.
"""

from __future__ import annotations

import base64
import shlex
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

    supports_persistent_workspace = False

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

        # Support both SandboxFusion nested `compile_result`/`run_result` and flat response shapes.
        compile_res = body.get("compile_result") if isinstance(body.get("compile_result"), dict) else None
        raw_run_res = body.get("run_result")
        if isinstance(raw_run_res, dict):
            run_res = raw_run_res
        elif compile_res is not None:
            run_res = compile_res
        else:
            run_res = body

        if compile_res is not None and raw_run_res is None:
            comp_rc = compile_res.get("return_code")
            if comp_rc is None:
                comp_rc = compile_res.get("exit_code")
            comp_status = str(compile_res.get("status", body.get("status", ""))).lower()
            if comp_rc is None and comp_status not in ("", "finished", "success", "ok"):
                comp_rc = 1
        else:
            comp_rc = None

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

        raw_rc = comp_rc if comp_rc is not None else run_res.get("return_code")
        if raw_rc is None:
            raw_rc = run_res.get("exit_code")
        if raw_rc is None:
            exit_code = 0 if (not timed_out and status_str in ("", "finished", "success", "ok")) else -1
        else:
            exit_code = int(raw_rc)

        return ExecResult(
            stdout=stdout,
            stderr=stderr,
            exit_code=exit_code,
            timed_out=timed_out,
            truncated=out_trunc or err_trunc,
            duration_ms=duration_ms,
        )

    def _get_session(self, handle: SandboxHandle) -> _VirtualSession:
        session = self._sessions.get(handle.sandbox_id)
        if session is None:
            raise KeyError(f"Code-pool virtual sandbox '{handle.sandbox_id}' is not active.")
        return session

    async def reap_expired(self) -> int:
        """Evict any virtual sessions whose lease TTL has elapsed."""
        now = self._clock()
        expired = [sid for sid, sess in list(self._sessions.items()) if sess.handle.lease_expires_at <= now]
        for sid in expired:
            self._sessions.pop(sid, None)
        return len(expired)

    async def acquire(self, spec: SandboxSpec, timeout_s: float = 60.0) -> SandboxHandle:
        """Create a zero-latency virtual handle backed by the stateless pool."""
        del timeout_s
        await self.reap_expired()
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
        session = self._get_session(handle)
        effective_cmd = command
        if self._default_language in ("bash", "sh"):
            prefix_parts: list[str] = []
            if cwd:
                prefix_parts.append(f"cd {shlex.quote(cwd)}")
            merged_env = {**session.spec.env_vars, **(env or {})}
            if merged_env:
                exports = " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(merged_env.items()))
                prefix_parts.append(f"export {exports}")
            if prefix_parts:
                effective_cmd = " && ".join([*prefix_parts, command])
        return await self.run_code(
            effective_cmd,
            language=self._default_language,
            timeout_s=timeout_s,
            files=session.files,
            max_output_bytes=session.spec.max_output_bytes,
        )

    async def upload_bytes(self, handle: SandboxHandle, remote_path: str, data: bytes) -> None:
        self._get_session(handle).files[remote_path] = bytes(data)

    async def download_bytes(self, handle: SandboxHandle, remote_path: str) -> bytes:
        session = self._get_session(handle)
        if remote_path not in session.files:
            raise FileNotFoundError(f"Staged file '{remote_path}' not found in stateless code pool session.")
        return session.files[remote_path]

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
