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
    _SandboxLease,
    _active_lease,
    truncate_output,
)


@dataclass
class _VirtualSession(_SandboxLease):
    files: dict[str, bytes] = field(default_factory=dict)


def _parse_result(body: Any, max_output_bytes: int, duration_ms: float) -> ExecResult:
    """Decode a flat or SandboxFusion body with measured duration_ms and per-stream max_output_bytes.

    Raise httpx.RemoteProtocolError if execution cannot be confirmed. A compile
    failure or explicit code timeout is a valid result even without a run phase.
    """
    if not isinstance(body, dict):
        raise httpx.RemoteProtocolError("Code pool response must be an object.")
    nested = "run_result" in body or "compile_result" in body
    result = body.get("run_result") if nested else body
    compile_only = result is None
    if compile_only:
        result = body.get("compile_result")
    if not isinstance(result, dict):
        raise httpx.RemoteProtocolError("Code pool response lacks a command result.")

    status = str(result.get("status", "")).lower()
    timed_out = result.get("timed_out", False)
    if not isinstance(timed_out, bool):
        raise httpx.RemoteProtocolError("Code pool timed_out must be boolean.")
    timeout_status = status in {"timeout", "timed_out", "timelimitexceeded", "time_limit_exceeded"}
    timed_out = timed_out or timeout_status
    rc = result.get("return_code")
    if rc is None:
        rc = result.get("exit_code")
    elif result.get("exit_code") is not None and result["exit_code"] != rc:
        raise httpx.RemoteProtocolError("Code pool returned conflicting exit codes.")
    if rc is None and timed_out:
        rc = -1
    if isinstance(rc, bool) or not isinstance(rc, int):
        raise httpx.RemoteProtocolError("Code pool returned no integer exit code.")

    succeeded = rc == 0 and not timed_out
    if status not in {"", "finished"} and not timeout_status:
        valid_statuses = {"success", "ok"} if succeeded else {"failed", "error"}
        if status not in valid_statuses:
            raise httpx.RemoteProtocolError("Code pool returned an invalid command status.")
    if nested:
        outer = str(body.get("status", "")).lower()
        expected = "success" if succeeded else "failed"
        if (compile_only and succeeded) or outer not in {"", expected}:
            raise httpx.RemoteProtocolError("Code pool response has missing or inconsistent execution results.")

    def output(key: str) -> tuple[str, bool]:
        """Return bounded text and truncation flag for the optional stream at key."""
        value = result.get(key)
        if value is not None and not isinstance(value, str):
            raise httpx.RemoteProtocolError(f"Code pool {key} must be text or null.")
        return truncate_output((value or "").encode("utf-8", errors="replace"), max_output_bytes)

    stdout, out_trunc = output("stdout")
    stderr, err_trunc = output("stderr")
    return ExecResult(
        stdout=stdout,
        stderr=stderr,
        exit_code=rc,
        timed_out=timed_out,
        truncated=out_trunc or err_trunc,
        duration_ms=duration_ms,
    )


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
        """Run code in language with stdin and staged files under timeout_s seconds.

        Return an ExecResult capped at max_output_bytes per stream. HTTP and
        protocol errors propagate so the caller can retry infrastructure failures.
        """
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
        try:
            body = resp.json()
        except ValueError as exc:
            raise httpx.RemoteProtocolError("Code pool returned invalid JSON.") from exc
        return _parse_result(body, max_output_bytes, (time.monotonic() - start) * 1000.0)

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
        """Run command with optional cwd and env on live handle, returning output within timeout_s seconds."""
        session = _active_lease(self._sessions, handle, self._clock())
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
        """Write data to remote_path on a live handle, raising KeyError after expiry."""
        _active_lease(self._sessions, handle, self._clock()).files[remote_path] = bytes(data)

    async def download_bytes(self, handle: SandboxHandle, remote_path: str) -> bytes:
        """Read remote_path as bytes on a live handle, raising KeyError after expiry."""
        session = _active_lease(self._sessions, handle, self._clock())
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
