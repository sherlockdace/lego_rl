"""Terminal-Bench / Harbor Post-Rollout Test Injection Environment example.

Aligned with the official Harbor task specification (Terminal-Bench 2.0 / SWE-bench Harbor):
- ``HarborTaskAdapter`` parses ``instruction.md``, ``task.toml`` (including
  ``environment/Dockerfile`` build contexts, size strings like ``"4G"``, and
  ``[verifier]`` timeouts), and ``tests/`` (inlining small test suites while keeping
  large fixture trees on disk via ``tests_dir`` to avoid Parquet bloat).
- ``make_post_rollout_test_verifier`` purges pre-existing ``/tests`` and
  ``/logs/verifier/reward.*`` files before injecting hidden tests, guards against
  ``PWD=/`` early-exit scripts, and reads rewards from ``reward.txt`` / ``reward.json``
  (with optional ``exit_code == 0`` fallback).
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
from pathlib import Path, PurePosixPath
import random
import shlex
import tomllib
from typing import Any, Literal

import yaml

from lego_rl.env import Environment, RewardResult, TaskSpec, VerifyContext, VerifyStatus
from lego_rl.sandbox import (
    LocalSubprocessSandboxProvider,
    SandboxEnvironment,
    SandboxProvider,
    SandboxSpec,
    upload_files,
)

_CONFIG_PATH = Path(__file__).resolve().parent / "configs" / "env_defaults.yaml"
_DEFAULTS: dict[str, Any] = yaml.safe_load(_CONFIG_PATH.read_text(encoding="utf-8")) or {}
_TASK_CFG: dict[str, Any] = _DEFAULTS.get("task_loading", {})
_EXEC_CFG: dict[str, Any] = _DEFAULTS.get("execution", {})

DOMAIN: str = str(_DEFAULTS.get("domain", "terminal_bench"))
HARBOR_CACHE_DIR = Path.home() / ".cache" / "harbor" / "tasks"
_SIZE_UNITS_MB = (("GB", 1024.0), ("G", 1024.0), ("MB", 1.0), ("M", 1.0), ("KB", 1 / 1024.0), ("K", 1 / 1024.0))


def _parse_size_to_mb(value: Any, default_mb: int) -> int:
    if value is None or isinstance(value, bool):
        return default_mb
    if isinstance(value, (int, float)):
        return max(1, int(value))
    text = str(value).strip().upper()
    for suffix, scale in _SIZE_UNITS_MB:
        if text.endswith(suffix):
            return max(1, math.ceil(float(text[: -len(suffix)].strip()) * scale))
    return max(1, int(float(text))) if text else default_mb


def _resolve_network_mode(env_cfg: dict[str, Any], *, respect: bool) -> Literal["none", "egress_proxy"]:
    if not respect:
        return "none"
    mode = str(env_cfg.get("network_mode") or "").strip().lower()
    if mode in ("public", "allowlist", "egress_proxy"):
        return "egress_proxy"
    if mode in ("no-network", "none"):
        return "none"
    return "egress_proxy" if env_cfg.get("allow_internet") is True else "none"


def _collect_tests_tree(tests_dir: Path, boundary_root: Path) -> tuple[dict[str, bytes], int]:
    """Walk ``tests_dir`` recursively, validating symlinks stay within ``boundary_root``."""
    if not tests_dir.is_dir():
        return {}, 0
    raw_files: dict[str, bytes] = {}
    boundary = boundary_root.resolve()
    for path in sorted(tests_dir.rglob("*")):
        if path.is_symlink() and not path.resolve().is_relative_to(boundary):
            raise ValueError(f"Symlink in Harbor tests escapes task root: {path}")
        if path.is_file():
            raw_files[f"tests/{path.relative_to(tests_dir).as_posix()}"] = path.read_bytes()
    return raw_files, sum(len(b) for b in raw_files.values())


class HarborTaskAdapter:
    """Loads Harbor / Terminal-Bench task directories and datasets into ``TaskSpec`` items."""

    @staticmethod
    def load_task_dir(
        task_dir: str | Path,
        *,
        domain: str = DOMAIN,
        test_command: str | None = None,
        inline_tests_max_bytes: int | None = int(_TASK_CFG.get("inline_tests_max_bytes", 262_144)),
        respect_task_network: bool = bool(_TASK_CFG.get("respect_task_network", False)),
        lease_ttl_s: float = float(_TASK_CFG["lease_ttl_s"]),
    ) -> TaskSpec:
        """Read task_dir into a TaskSpec for domain with a fixed lease_ttl_s in seconds.

        Override test_command or inline_tests_max_bytes (None inlines all tests).
        Enable respect_task_network to honor the task's network settings.
        """
        root = Path(task_dir)
        instruction_path = root / "instruction.md"
        if not instruction_path.exists():
            raise FileNotFoundError(f"Harbor task missing instruction.md: {instruction_path}")

        toml_path = root / "task.toml"
        task_meta = tomllib.loads(toml_path.read_text(encoding="utf-8")) if toml_path.exists() else {}
        pkg_cfg = task_meta.get("task") if isinstance(task_meta.get("task"), dict) else {}
        env_cfg = task_meta.get("environment") if isinstance(task_meta.get("environment"), dict) else {}
        verifier_cfg = task_meta.get("verifier") if isinstance(task_meta.get("verifier"), dict) else {}
        agent_cfg = task_meta.get("agent") if isinstance(task_meta.get("agent"), dict) else {}

        registry_name = str(pkg_cfg["name"]) if pkg_cfg.get("name") else None
        task_id = str(
            task_meta.get("task_id")
            or (registry_name.split("/")[-1] if registry_name else None)
            or root.name
        )

        env_dir = root / "environment"
        sandbox_spec = SandboxSpec(
            image=str(env_cfg["docker_image"]) if env_cfg.get("docker_image") else "local",
            environment_dir=str(env_dir.resolve()) if env_dir.is_dir() else None,
            workdir=str(env_cfg["workdir"]) if env_cfg.get("workdir") else None,
            cpu_cores=float(env_cfg.get("cpus") or _TASK_CFG.get("default_cpus", 1.0)),
            memory_mb=_parse_size_to_mb(
                env_cfg.get("memory_mb", env_cfg.get("memory")),
                int(_TASK_CFG.get("default_memory_mb", 2048)),
            ),
            disk_mb=_parse_size_to_mb(
                env_cfg.get("storage_mb", env_cfg.get("storage")),
                int(_TASK_CFG.get("default_disk_mb", 4096)),
            ),
            lease_ttl_s=lease_ttl_s,
            network_mode=_resolve_network_mode(env_cfg, respect=respect_task_network),
            labels={"task_id": task_id},
        )

        tests_dir = root / "tests"
        raw_tests, total_bytes = _collect_tests_tree(tests_dir, root)
        inline = inline_tests_max_bytes is None or total_bytes <= inline_tests_max_bytes
        ground_truth: dict[str, Any] = {
            "hidden_tests": (
                {k: base64.b64encode(v).decode("ascii") for k, v in raw_tests.items()} if inline else {}
            ),
            "test_command": str(
                test_command
                or verifier_cfg.get("test_command")
                or _TASK_CFG.get("default_test_command", "bash /tests/test.sh")
            ),
        }
        if not inline and tests_dir.is_dir():
            ground_truth["tests_dir"] = str(tests_dir.resolve())
        if verifier_cfg.get("timeout_sec") is not None:
            ground_truth["timeout_sec"] = float(verifier_cfg["timeout_sec"])

        metadata: dict[str, Any] = {"source": "harbor", "task_dir": str(root.resolve())}
        if registry_name:
            metadata["registry_name"] = registry_name
        if agent_cfg.get("timeout_sec") is not None:
            metadata["agent_timeout_sec"] = float(agent_cfg["timeout_sec"])

        return TaskSpec(
            task_id=task_id,
            domain=domain,
            prompt=[{"role": "user", "content": instruction_path.read_text(encoding="utf-8").strip()}],
            ground_truth=ground_truth,
            sandbox_spec=sandbox_spec.model_dump(),
            metadata=metadata,
        )

    @staticmethod
    def discover_task_dirs(dataset: str | Path) -> list[Path]:
        """Locate Harbor task folders (single task, 1-level folder, or 2-level Harbor cache)."""
        candidates = [Path(dataset).expanduser(), HARBOR_CACHE_DIR / str(dataset)]
        folder = next((p for p in candidates if p.is_dir()), None)
        if folder is None:
            raise FileNotFoundError(f"Harbor dataset folder not found: {dataset}")
        if (folder / "instruction.md").is_file():
            return [folder]

        found: list[Path] = []
        for child in sorted(folder.iterdir(), key=lambda p: p.name):
            if not child.is_dir():
                continue
            if (child / "instruction.md").is_file():
                found.append(child)
            else:
                found.extend(
                    gc for gc in sorted(child.iterdir(), key=lambda p: p.name)
                    if gc.is_dir() and (gc / "instruction.md").is_file()
                )
        return sorted(found, key=lambda p: (p.name, str(p)))

    @classmethod
    def load_dataset(cls, dataset: str | Path, **kwargs: Any) -> list[TaskSpec]:
        """Load all Harbor tasks from ``dataset`` in deterministic ``task_id`` order."""
        tasks = [cls.load_task_dir(td, **kwargs) for td in cls.discover_task_dirs(dataset)]
        return sorted(tasks, key=lambda t: (t.task_id, str(t.metadata.get("task_dir", ""))))

    @staticmethod
    def shuffle_tasks(tasks: list[TaskSpec], *, seed: int = 0) -> list[TaskSpec]:
        return random.Random(seed).sample(tasks, len(tasks))

    @staticmethod
    def hold_out_eval_tasks(
        tasks: list[TaskSpec],
        num_eval_tasks: int,
        *,
        seed: int = 0,
    ) -> tuple[list[TaskSpec], list[TaskSpec]]:
        if num_eval_tasks < 0 or (num_eval_tasks > 0 and num_eval_tasks >= len(tasks)):
            raise ValueError(f"num_eval_tasks must be in [0, {len(tasks) - 1}], got {num_eval_tasks}.")
        if num_eval_tasks == 0:
            return list(tasks), []
        held_out = set(random.Random(seed).sample(range(len(tasks)), num_eval_tasks))
        return (
            [t for i, t in enumerate(tasks) if i not in held_out],
            [t for i, t in enumerate(tasks) if i in held_out],
        )


def _normalize_test_target_path(rel_path: str, *, containerized: bool) -> str:
    clean = PurePosixPath(rel_path.lstrip("/"))
    if ".." in clean.parts or not clean.parts:
        raise ValueError(f"Unsafe hidden-test path: {rel_path!r}")
    if clean.parts[0] != "tests":
        clean = PurePosixPath("tests") / clean
    return f"/{clean.as_posix()}" if containerized else clean.as_posix()


def _parse_harbor_reward(
    source: str,
    text: str,
    *,
    verifier_dir: str,
    exit_code: int,
    strict_reward_file: bool,
) -> tuple[float, str, dict[str, float], str | None]:
    if source == "reward.txt":
        try:
            val = float(text.partition("\n")[0].strip())
            if not math.isfinite(val):
                raise ValueError("non-finite reward")
            return val, "reward.txt", {}, None
        except ValueError as exc:
            return 0.0, "reward.txt", {}, f"Malformed reward.txt: {exc}"

    if source == "reward.json":
        try:
            data = json.loads(text)
            if isinstance(data, dict):
                nums = {
                    str(k): float(v)
                    for k, v in data.items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))
                }
                if nums:
                    val = nums["reward"] if "reward" in nums else next(iter(nums.values()))
                    return val, "reward.json", nums, None
            return 0.0, "reward.json", {}, f"Unsupported reward.json: {text[:100]!r}"
        except (ValueError, json.JSONDecodeError) as exc:
            return 0.0, "reward.json", {}, f"Malformed reward.json: {exc}"

    if strict_reward_file:
        return 0.0, "missing_reward_file", {}, f"No reward.txt or reward.json under {verifier_dir}"
    return (1.0 if exit_code == 0 else 0.0), "exit_code", {}, None


def make_post_rollout_test_verifier(
    *,
    verify_timeout_s: float = float(_EXEC_CFG.get("verify_timeout_s", 120.0)),
    strict_reward_file: bool = bool(_EXEC_CFG.get("strict_reward_file", False)),
    pass_threshold: float = float(_EXEC_CFG.get("pass_threshold", 1.0)),
    fallback_container_workdir: str = str(_EXEC_CFG.get("fallback_container_workdir", "/root")),
):
    """Post-Rollout Test Injection verifier for Terminal-Bench / Harbor tasks."""

    async def _verify(ctx: VerifyContext) -> RewardResult:
        """Inject tests for ctx after rollout and return the verified reward or infrastructure error."""
        provider, handle = ctx.sandbox_provider, ctx.sandbox_handle
        if provider is None or handle is None:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"error": "No active sandbox for post-rollout verification."},
            )

        containerized = handle.provider != "local_subprocess"
        tests_root = "/tests" if containerized else "tests"
        verifier_dir = "/logs/verifier" if containerized else "logs/verifier"
        task_timeout = ctx.task.ground_truth.get("timeout_sec")
        timeout_s = float(task_timeout) if isinstance(task_timeout, (int, float)) and task_timeout > 0 else verify_timeout_s

        try:
            files_to_upload: dict[str, bytes] = {
                _normalize_test_target_path(k, containerized=containerized): base64.b64decode(v)
                for k, v in (ctx.task.ground_truth.get("hidden_tests") or {}).items()
                if v is not None
            }
            if not files_to_upload and (lazy_dir := ctx.task.ground_truth.get("tests_dir")):
                raw_tree, _ = await asyncio.to_thread(_collect_tests_tree, Path(lazy_dir), Path(lazy_dir))
                files_to_upload = {
                    _normalize_test_target_path(k, containerized=containerized): data
                    for k, data in raw_tree.items()
                }
        except (ValueError, OSError) as exc:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"stage": "load_hidden_tests", "error": str(exc)},
            )

        raw_cmd = str(ctx.task.ground_truth.get("test_command") or "bash /tests/test.sh")
        cmd = raw_cmd.replace("/tests/", "tests/") if not containerized else raw_cmd
        if containerized and not handle.workdir:
            cmd = f'if [ "$PWD" = "/" ]; then cd {shlex.quote(fallback_container_workdir)} 2>/dev/null || cd /tmp; fi; {cmd}'
        exec_cwd = handle.workdir if containerized else None

        async def checked_exec(command: str) -> str:
            """Require verifier housekeeping commands to succeed before using their results."""
            result = await provider.exec(handle, command, timeout_s=min(15.0, timeout_s), cwd=exec_cwd)
            if result.timed_out or result.exit_code != 0:
                raise RuntimeError(f"exit_code={result.exit_code}, timed_out={result.timed_out}: {result.stderr}")
            return result.stdout.strip()

        stage = "prepare_verifier"
        try:
            # Purge any agent-planted `/tests` symlinks or fake `/logs/verifier/reward.*` files first.
            prep_cmd = (
                f"rm -rf -- {shlex.quote(tests_root)} "
                f"{shlex.quote(f'{verifier_dir}/reward.txt')} {shlex.quote(f'{verifier_dir}/reward.json')} && "
                f"mkdir -p -- {shlex.quote(tests_root)} {shlex.quote(verifier_dir)}"
            )
            await checked_exec(prep_cmd)
            stage = "upload_hidden_tests"
            await upload_files(provider, handle, files_to_upload)
            if sh_files := [shlex.quote(p) for p in files_to_upload if p.endswith(".sh")]:
                await checked_exec(f"chmod +x {' '.join(sh_files)}")

            stage = "run_tests"
            exec_res = await provider.exec(
                handle, cmd, timeout_s=timeout_s, cwd=exec_cwd, env={"HARBOR_VERIFIER_DIR": verifier_dir}
            )
            if exec_res.timed_out:
                return RewardResult(
                    reward=0.0,
                    success=False,
                    components={"tests": 0.0, "test_passed": 0.0},
                    status=VerifyStatus.OK,
                    diagnostics={"timed_out": True, "stdout": exec_res.stdout, "stderr": exec_res.stderr},
                )

            # Providers report missing files differently. Confirm absence before using the exit code.
            stage = "read_reward"
            source = await checked_exec(
                f"cd {shlex.quote(verifier_dir)} && "
                "if [ -e reward.txt ]; then echo reward.txt; "
                "elif [ -e reward.json ]; then echo reward.json; else echo missing; fi"
            )
            text = ""
            if source in ("reward.txt", "reward.json"):
                data = await provider.download_bytes(handle, f"{verifier_dir}/{source}")
                text = data.decode("utf-8", errors="replace").strip()
            elif source != "missing":
                raise RuntimeError(f"Unexpected reward file lookup result: {source!r}")
        except Exception as exc:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"stage": stage, "error": f"Verifier sandbox error: {exc}"},
            )

        reward, source, extra, parse_err = _parse_harbor_reward(
            source, text, verifier_dir=verifier_dir, exit_code=exec_res.exit_code, strict_reward_file=strict_reward_file
        )
        diagnostics: dict[str, Any] = {
            "reward_source": source,
            "exit_code": exec_res.exit_code,
            "stdout": exec_res.stdout,
            "stderr": exec_res.stderr,
        }
        if parse_err:
            diagnostics["reward_parse_error"] = parse_err

        return RewardResult(
            reward=reward,
            success=(parse_err is None and reward >= pass_threshold),
            components={**extra, "tests": reward, "test_passed": 1.0 if reward > 0.0 else 0.0},
            status=VerifyStatus.OK,
            diagnostics=diagnostics,
        )

    return _verify


class HarborTaskEnvironment(SandboxEnvironment):
    """Terminal-Bench / Harbor ``SandboxEnvironment`` with Post-Rollout Test Injection."""

    def __init__(
        self,
        sandbox_provider: SandboxProvider | None = None,
        *,
        exec_timeout_s: float = float(_EXEC_CFG.get("exec_timeout_s", 30.0)),
        verify_timeout_s: float = float(_EXEC_CFG.get("verify_timeout_s", 120.0)),
        strict_reward_file: bool = bool(_EXEC_CFG.get("strict_reward_file", False)),
        pass_threshold: float = float(_EXEC_CFG.get("pass_threshold", 1.0)),
    ) -> None:
        super().__init__(
            sandbox_provider or LocalSubprocessSandboxProvider(),
            verifier=make_post_rollout_test_verifier(
                verify_timeout_s=verify_timeout_s,
                strict_reward_file=strict_reward_file,
                pass_threshold=pass_threshold,
            ),
            exec_timeout_s=exec_timeout_s,
        )


def create_env(sandbox_provider: SandboxProvider | None = None, **kwargs: Any) -> Environment:
    """Factory entry point for ``lego_rl.environment.factory``."""
    return HarborTaskEnvironment(sandbox_provider, **kwargs)
