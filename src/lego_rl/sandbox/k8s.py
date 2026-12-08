"""Hardened Kubernetes ``SandboxProvider`` for physically isolated CPU sandbox clusters.

Enforces production security defaults from ``docs/05-sandbox-management.md``:
- Hardened runtimeClassName (``gvisor`` / ``kata`` / ``firecracker`` — never bare runc by default)
- Default-deny egress labeling (``network_mode="none"``) for Kubernetes NetworkPolicy
- Explicit CPU, memory, and ephemeral-storage cgroup limits
- Disabled ServiceAccount token auto-mount and dropped Linux capabilities

Pairs cleanly with ``WarmPoolBroker(backend=K8sSandboxProvider(...))`` for
2,000-20,000+ concurrent sandboxes.
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import shlex
import time
import uuid
from collections.abc import Callable
from typing import Any, Protocol

from lego_rl.sandbox.spi import (
    ExecResult,
    SandboxHandle,
    SandboxProvider,
    SandboxSpec,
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
                    text_in = stdin_data.decode("ascii")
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
        labels[f"lego-rl.io/{k}"] = str(v)

    cpu_str = f"{spec.cpu_cores:g}"
    mem_str = f"{spec.memory_mb}Mi"
    disk_str = f"{spec.disk_mb}Mi"
    env_list = [{"name": k, "value": v} for k, v in sorted(spec.env_vars.items())]

    pod_spec: dict[str, Any] = {
        "restartPolicy": "Never",
        "automountServiceAccountToken": False,
        "containers": [
            {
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
        ],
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
        self._node_selector = dict(node_selector or {"lego-rl.io/pool": "cpu-sandbox"})
        self._backend = backend
        self._in_cluster = in_cluster
        self._clock = clock
        self._specs: dict[str, SandboxSpec] = {}

    def _get_backend(self) -> K8sPodBackend:
        if self._backend is None:
            self._backend = _KubernetesClientBackend(in_cluster=self._in_cluster)
        return self._backend

    @property
    def active_count(self) -> int:
        return len(self._specs)

    async def acquire(self, spec: SandboxSpec, timeout_s: float = 60.0) -> SandboxHandle:
        pod_name = f"lego-sbx-{uuid.uuid4().hex[:12]}"
        manifest = build_hardened_pod_manifest(
            pod_name,
            spec,
            namespace=self._namespace,
            runtime_class_name=self._runtime_class_name,
            node_selector=self._node_selector,
        )
        await self._get_backend().create_pod(self._namespace, manifest, timeout_s=timeout_s)
        self._specs[pod_name] = spec
        return SandboxHandle(
            sandbox_id=pod_name,
            provider=f"k8s:{self._runtime_class_name}",
            endpoint=f"k8s://{self._namespace}/{pod_name}",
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
        spec = self._specs[handle.sandbox_id]
        prefix_parts: list[str] = []
        if cwd:
            prefix_parts.append(f"cd {shlex.quote(cwd)}")
        if env:
            exports = " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(env.items()))
            prefix_parts.append(f"export {exports}")
        full_cmd = " && ".join([*prefix_parts, command]) if prefix_parts else command

        start = time.monotonic()
        stdout_raw, stderr_raw, rc, timed_out = await self._get_backend().exec_in_pod(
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
        b64 = base64.b64encode(data).decode("ascii")
        quoted_path = shlex.quote(remote_path)
        backend = self._get_backend()
        exec_params = inspect.signature(backend.exec_in_pod).parameters

        # Prefer streaming over stdin (no Linux ARG_MAX ceiling for large test suites/patches).
        # Use an explicit EOF sentinel line because K8s exec WebSocket (v4.channel.k8s.io)
        # does not reliably close stdin on all client/apiserver versions.
        if "stdin_data" in exec_params and len(b64) > 32768:
            sentinel = "__LEGO_RL_B64_EOF__"
            cmd = (
                f"mkdir -p \"$(dirname {quoted_path})\" && "
                f"sed -n '/^{sentinel}$/q;p' | base64 -d > {quoted_path}"
            )
            _, err_raw, rc, timed_out = await backend.exec_in_pod(
                self._namespace,
                handle.sandbox_id,
                cmd,
                timeout_s=30.0,
                stdin_data=f"{b64}\n{sentinel}\n".encode("ascii"),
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
            f"base64 -d < {quoted_tmp} > {quoted_path} && rm -f {quoted_tmp}",
            timeout_s=30.0,
        )
        if fin_res.exit_code != 0 or fin_res.timed_out:
            raise RuntimeError(f"Failed to decode uploaded '{remote_path}': {fin_res.stderr}")

    async def download_bytes(self, handle: SandboxHandle, remote_path: str) -> bytes:
        quoted_path = shlex.quote(remote_path)
        res = await self.exec(handle, f"base64 < {quoted_path}", timeout_s=30.0)
        if res.exit_code != 0 or res.timed_out:
            raise RuntimeError(f"Failed to download '{remote_path}' from pod '{handle.sandbox_id}': {res.stderr}")
        return base64.b64decode("".join(res.stdout.split()).encode("ascii"))

    async def release(self, handle: SandboxHandle, *, dirty: bool = True) -> None:
        del dirty
        existed = self._specs.pop(handle.sandbox_id, None)
        if existed is not None:
            await self._get_backend().delete_pod(self._namespace, handle.sandbox_id)
