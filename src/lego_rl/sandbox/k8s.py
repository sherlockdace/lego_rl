"""Hardened Kubernetes ``SandboxProvider`` for physically isolated CPU sandbox clusters.

Enforces production security defaults from ``docs/architecture/05-sandbox-management.md``:
- Hardened runtimeClassName (``gvisor`` / ``kata`` / ``firecracker`` — never bare runc by default)
- Default-deny egress labeling (``network_mode="none"``) for Kubernetes NetworkPolicy
- Explicit CPU, memory, and ephemeral-storage cgroup limits
- Disabled ServiceAccount token auto-mount and dropped Linux capabilities

Can be used directly or behind a WarmPoolBroker.
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import math
import re
import shlex
import time
import uuid
from collections.abc import Callable
from contextlib import AsyncExitStack
from typing import Any, Protocol

from lego_rl.sandbox.spi import (
    ExecResult,
    SandboxHandle,
    SandboxProvider,
    SandboxSpec,
    _SandboxLease,
    _active_lease,
    truncate_output,
)


class K8sPodBackend(Protocol):
    """Minimal async pod-lifecycle interface decoupling ``K8sSandboxProvider`` from SDK details."""

    async def create_pod(self, namespace: str, manifest: dict[str, Any], timeout_s: float) -> None: ...

    async def exec_in_pod(
        self,
        namespace: str,
        pod_name: str,
        command: str,
        *,
        timeout_s: float,
        stdin_data: bytes | None = None,
    ) -> tuple[bytes, bytes, int, bool]: ...

    async def delete_pod(self, namespace: str, pod_name: str) -> None: ...


class _KubernetesClientBackend:
    """Lazy-imported ``kubernetes`` Python SDK backend (runs blocking calls in executor)."""

    def __init__(self, *, in_cluster: bool = False, container_name: str = "sandbox") -> None:
        try:
            from kubernetes import client, config  # type: ignore[import-not-found]
            from kubernetes.stream import stream  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "K8sSandboxProvider requires the optional 'kubernetes' package "
                "(install via `uv sync --extra k8s`) or an explicit K8sPodBackend."
            ) from exc

        if in_cluster:
            config.load_incluster_config()
        else:
            config.load_kube_config()
        self._v1 = client.CoreV1Api()
        self._stream = stream
        self._container_name = container_name

    async def create_pod(self, namespace: str, manifest: dict[str, Any], timeout_s: float) -> None:
        """Create manifest in namespace and await Running for timeout_s seconds. The provider owns rollback."""
        pod_name = manifest["metadata"]["name"]
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, lambda: self._v1.create_namespaced_pod(namespace=namespace, body=manifest))
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            pod = await loop.run_in_executor(
                None, lambda: self._v1.read_namespaced_pod(name=pod_name, namespace=namespace)
            )
            phase = getattr(getattr(pod, "status", None), "phase", None)
            if phase == "Running":
                return
            if phase in ("Failed", "Succeeded"):
                raise RuntimeError(f"Sandbox pod '{pod_name}' terminated during startup (phase={phase}).")
            await asyncio.sleep(0.25)
        raise TimeoutError(f"Sandbox pod '{pod_name}' did not reach Running within {timeout_s}s.")

    async def exec_in_pod(
        self,
        namespace: str,
        pod_name: str,
        command: str,
        *,
        timeout_s: float,
        stdin_data: bytes | None = None,
    ) -> tuple[bytes, bytes, int, bool]:
        loop = asyncio.get_running_loop()
        deadline = time.monotonic() + timeout_s

        def _run() -> tuple[bytes, bytes, int, bool]:
            ws = self._stream(
                self._v1.connect_get_namespaced_pod_exec,
                pod_name,
                namespace,
                container=self._container_name,
                command=["/bin/sh", "-c", command],
                stderr=True,
                stdin=stdin_data is not None,
                stdout=True,
                tty=False,
                _preload_content=False,
            )
            stdout_chunks: list[str] = []
            stderr_chunks: list[str] = []
            timed_out = False
            try:
                if stdin_data is not None:
                    text_in = stdin_data.decode("utf-8", errors="surrogateescape")
                    for offset in range(0, len(text_in), 32768):
                        ws.write_stdin(text_in[offset : offset + 32768])
                    close_stdin = getattr(ws, "close_stdin", None)
                    if callable(close_stdin):
                        close_stdin()
                while ws.is_open():
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        timed_out = True
                        break
                    ws.update(timeout=min(1.0, remaining))
                    if ws.peek_stdout():
                        stdout_chunks.append(ws.read_stdout())
                    if ws.peek_stderr():
                        stderr_chunks.append(ws.read_stderr())
                rc = -1 if timed_out else (ws.returncode if ws.returncode is not None else 0)
            finally:
                # Always close the WebSocket inside the worker thread so timed-out
                # exec calls never leak threads in the default executor.
                try:
                    ws.close()
                except Exception:
                    pass
            return (
                "".join(stdout_chunks).encode("utf-8", errors="replace"),
                "".join(stderr_chunks).encode("utf-8", errors="replace"),
                int(rc),
                timed_out,
            )

        return await loop.run_in_executor(None, _run)

    async def delete_pod(self, namespace: str, pod_name: str) -> None:
        loop = asyncio.get_running_loop()
        try:
            await loop.run_in_executor(
                None,
                lambda: self._v1.delete_namespaced_pod(
                    name=pod_name, namespace=namespace, grace_period_seconds=0
                ),
            )
        except Exception:
            pass


_K8S_LABEL_INVALID_RE = re.compile(r"[^A-Za-z0-9_.-]+")


def _sanitize_k8s_label_token(raw: str) -> str:
    cleaned = _K8S_LABEL_INVALID_RE.sub("-", raw).strip("-._")[:63].rstrip("-._")
    return cleaned or "default"


def build_hardened_pod_manifest(
    pod_name: str,
    spec: SandboxSpec,
    *,
    namespace: str = "lego-rl-sandboxes",
    runtime_class_name: str = "gvisor",
    node_selector: dict[str, str] | None = None,
    container_name: str = "sandbox",
) -> dict[str, Any]:
    """Build a hardened, isolated CPU Kubernetes Pod manifest for ``spec``."""
    labels = {
        "app.kubernetes.io/managed-by": "lego-rl",
        "lego-rl.io/sandbox-id": pod_name,
        "lego-rl.io/network-mode": spec.network_mode,
    }
    for k, v in spec.labels.items():
        safe_key = _sanitize_k8s_label_token(str(k))
        safe_val = _sanitize_k8s_label_token(str(v))
        key = f"lego-rl.io/{safe_key}"
        if key in labels:
            raise ValueError(f"Reserved or duplicate Kubernetes label {key!r}.")
        labels[key] = safe_val

    cpu_str = f"{spec.cpu_cores:g}"
    mem_str = f"{spec.memory_mb}Mi"
    disk_str = f"{spec.disk_mb}Mi"
    env_list = [{"name": k, "value": v} for k, v in sorted(spec.env_vars.items())]

    container_spec: dict[str, Any] = {
        "name": container_name,
        "image": spec.image,
        "command": ["/bin/sh", "-c", "sleep infinity"],
        "env": env_list,
        "resources": {
            "requests": {"cpu": cpu_str, "memory": mem_str, "ephemeral-storage": disk_str},
            "limits": {"cpu": cpu_str, "memory": mem_str, "ephemeral-storage": disk_str},
        },
        "securityContext": {
            "allowPrivilegeEscalation": False,
            "capabilities": {"drop": ["ALL"]},
        },
    }
    if spec.workdir:
        container_spec["workingDir"] = spec.workdir

    pod_spec: dict[str, Any] = {
        "restartPolicy": "Never",
        "automountServiceAccountToken": False,
        "activeDeadlineSeconds": max(60, math.ceil(spec.lease_ttl_s * 2)),
        "containers": [container_spec],
    }
    if runtime_class_name:
        pod_spec["runtimeClassName"] = runtime_class_name
    if node_selector:
        pod_spec["nodeSelector"] = dict(node_selector)

    return {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {
            "name": pod_name,
            "namespace": namespace,
            "labels": labels,
            "annotations": {"lego-rl.io/lease-ttl-s": str(spec.lease_ttl_s)},
        },
        "spec": pod_spec,
    }


class K8sSandboxProvider(SandboxProvider):
    """Hardened Kubernetes Pod ``SandboxProvider`` (gVisor / Kata / default-deny egress)."""

    def __init__(
        self,
        *,
        namespace: str = "lego-rl-sandboxes",
        runtime_class_name: str = "gvisor",
        node_selector: dict[str, str] | None = None,
        backend: K8sPodBackend | None = None,
        in_cluster: bool = False,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._namespace = namespace
        self._runtime_class_name = runtime_class_name
        self._node_selector = (
            {"lego-rl.io/pool": "cpu-sandbox"} if node_selector is None else dict(node_selector)
        )
        self._backend = backend
        self._backend_lock = asyncio.Lock()
        self._in_cluster = in_cluster
        self._clock = clock
        self._leases: dict[str, _SandboxLease] = {}

    async def _get_backend(self) -> K8sPodBackend:
        """Return the shared backend, loading SDK credentials off the event loop on first use."""
        async with self._backend_lock:
            if self._backend is None:
                self._backend = await asyncio.to_thread(_KubernetesClientBackend, in_cluster=self._in_cluster)
            return self._backend

    @property
    def active_count(self) -> int:
        return len(self._leases)

    async def acquire(self, spec: SandboxSpec, timeout_s: float = 60.0) -> SandboxHandle:
        """Return a lease for spec with setup budget timeout_s in seconds."""
        pod_name = f"lego-sbx-{uuid.uuid4().hex[:12]}"
        manifest = build_hardened_pod_manifest(
            pod_name,
            spec,
            namespace=self._namespace,
            runtime_class_name=self._runtime_class_name,
            node_selector=self._node_selector,
        )
        backend = await self._get_backend()
        try:
            await backend.create_pod(self._namespace, manifest, timeout_s=timeout_s)
        except BaseException:
            try:
                await backend.delete_pod(self._namespace, pod_name)
            except Exception:
                pass
            raise
        handle = SandboxHandle(
            sandbox_id=pod_name,
            provider=f"k8s:{self._runtime_class_name}",
            endpoint=f"k8s://{self._namespace}/{pod_name}",
            lease_expires_at=self._clock() + spec.lease_ttl_s,
            workdir=spec.workdir,
        )
        self._leases[pod_name] = _SandboxLease(handle, spec)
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
        spec = _active_lease(self._leases, handle, self._clock()).spec
        effective_cwd = cwd if cwd is not None else spec.workdir
        prefix_parts: list[str] = []
        if effective_cwd:
            prefix_parts.append(f"cd {shlex.quote(effective_cwd)}")
        if env:
            exports = " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(env.items()))
            prefix_parts.append(f"export {exports}")
        full_cmd = " && ".join([*prefix_parts, command]) if prefix_parts else command

        start = time.monotonic()
        backend = await self._get_backend()
        stdout_raw, stderr_raw, rc, timed_out = await backend.exec_in_pod(
            self._namespace,
            handle.sandbox_id,
            full_cmd,
            timeout_s=timeout_s,
        )
        duration_ms = (time.monotonic() - start) * 1000.0
        stdout, out_trunc = truncate_output(stdout_raw, spec.max_output_bytes)
        stderr, err_trunc = truncate_output(stderr_raw, spec.max_output_bytes)
        return ExecResult(
            stdout=stdout,
            stderr=stderr,
            exit_code=rc,
            timed_out=timed_out,
            truncated=out_trunc or err_trunc,
            duration_ms=duration_ms,
        )

    async def upload_bytes(self, handle: SandboxHandle, remote_path: str, data: bytes) -> None:
        """Write data to remote_path on a live handle, raising KeyError after expiry."""
        _active_lease(self._leases, handle, self._clock())
        b64 = base64.b64encode(data).decode("ascii")
        quoted_path = shlex.quote(remote_path)
        backend = await self._get_backend()
        exec_params = inspect.signature(backend.exec_in_pod).parameters

        # Prefer streaming over stdin (no Linux ARG_MAX ceiling for large test suites/patches).
        # Use an explicit EOF sentinel line because K8s exec WebSocket (v4.channel.k8s.io)
        # does not reliably close stdin on all client/apiserver versions.
        if "stdin_data" in exec_params and len(b64) > 32768:
            sentinel = "__LEGO_RL_B64_EOF__"
            wrapped_b64 = "\n".join(b64[i : i + 4096] for i in range(0, len(b64), 4096))
            cmd = (
                f"mkdir -p \"$(dirname {quoted_path})\" && "
                f"sed -n '/^{sentinel}$/q;p' | base64 -d > {quoted_path}"
            )
            _, err_raw, rc, timed_out = await backend.exec_in_pod(
                self._namespace,
                handle.sandbox_id,
                cmd,
                timeout_s=30.0,
                stdin_data=f"{wrapped_b64}\n{sentinel}\n".encode("ascii"),
            )
            if rc != 0 or timed_out:
                raise RuntimeError(
                    f"Failed to upload '{remote_path}' to pod '{handle.sandbox_id}': "
                    f"{err_raw.decode('utf-8', errors='replace')}"
                )
            return

        # Small payloads or custom backends without stdin_data: safe <=32KB chunked base64 writes.
        chunk_size = 32768
        if len(b64) <= chunk_size:
            cmd = f"mkdir -p \"$(dirname {quoted_path})\" && printf '%s' {shlex.quote(b64)} | base64 -d > {quoted_path}"
            res = await self.exec(handle, cmd, timeout_s=30.0)
            if res.exit_code != 0 or res.timed_out:
                raise RuntimeError(f"Failed to upload '{remote_path}' to pod '{handle.sandbox_id}': {res.stderr}")
            return

        tmp_b64_path = f"{remote_path}.lego_b64.tmp"
        quoted_tmp = shlex.quote(tmp_b64_path)
        init_res = await self.exec(
            handle,
            f"mkdir -p \"$(dirname {quoted_path})\" && : > {quoted_tmp}",
            timeout_s=30.0,
        )
        if init_res.exit_code != 0 or init_res.timed_out:
            raise RuntimeError(f"Failed to initialize upload '{remote_path}': {init_res.stderr}")
        try:
            for offset in range(0, len(b64), chunk_size):
                chunk = b64[offset : offset + chunk_size]
                chunk_res = await self.exec(
                    handle,
                    f"printf '%s' {shlex.quote(chunk)} >> {quoted_tmp}",
                    timeout_s=30.0,
                )
                if chunk_res.exit_code != 0 or chunk_res.timed_out:
                    raise RuntimeError(f"Failed to stream chunk for '{remote_path}': {chunk_res.stderr}")
            fin_res = await self.exec(
                handle,
                f"base64 -d < {quoted_tmp} > {quoted_path}",
                timeout_s=30.0,
            )
            if fin_res.exit_code != 0 or fin_res.timed_out:
                raise RuntimeError(f"Failed to decode uploaded '{remote_path}': {fin_res.stderr}")
        finally:
            try:
                await self.exec(handle, f"rm -f {quoted_tmp}", timeout_s=10.0)
            except Exception:
                pass

    async def download_bytes(self, handle: SandboxHandle, remote_path: str) -> bytes:
        """Read remote_path as bytes on a live handle, raising KeyError after expiry."""
        _active_lease(self._leases, handle, self._clock())
        quoted_path = shlex.quote(remote_path)
        # Invoke backend.exec_in_pod directly so spec.max_output_bytes command truncation
        # never corrupts files larger than 48 KB!
        backend = await self._get_backend()
        stdout_raw, stderr_raw, rc, timed_out = await backend.exec_in_pod(
            self._namespace,
            handle.sandbox_id,
            f"base64 < {quoted_path}",
            timeout_s=60.0,
        )
        if rc != 0 or timed_out:
            err_msg = stderr_raw.decode("utf-8", errors="replace")
            raise RuntimeError(f"Failed to download '{remote_path}' from pod '{handle.sandbox_id}': {err_msg}")
        b64_clean = b"".join(stdout_raw.split())
        return base64.b64decode(b64_clean, validate=True)

    async def release(self, handle: SandboxHandle, *, dirty: bool = True) -> None:
        """Delete the pod for handle once, regardless of dirty since pods are never reused here."""
        del dirty
        existed = self._leases.pop(handle.sandbox_id, None)
        if existed is not None:
            backend = await self._get_backend()
            await backend.delete_pod(self._namespace, handle.sandbox_id)

    async def aclose(self) -> None:
        """Release all remaining pods on provider shutdown, including expired leases."""
        async with AsyncExitStack() as cleanup:
            for lease in self._leases.values():
                cleanup.push_async_callback(self.release, lease.handle)
