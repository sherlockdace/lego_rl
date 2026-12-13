"""Clean-Room Python Bug-Fix RL Environment example.

Demonstrates assembling a complete SWE / Python Bug-Fix environment out of
``lego_rl.sandbox``'s generic ``SandboxEnvironment`` and ``CleanRoomVerifier``
Lego bricks, while keeping ALL Python-specific patch policies and ``unittest``
reward scoring strictly inside this example module:
- ``prepare_bugfix_workspace``: writes ``initial_files`` and runs ``git init``.
- ``validate_python_patch_paths``: task-specific Python anti-tampering policy
  (blocks ``conftest.py``, ``pytest.py``, ``.pth``, symlinks, and hidden test paths).
- ``score_python_bugfix``: maps ``CleanRoomOutcome`` -> ``RewardResult``.
- ``create_clean_room_verifier``: builds a ``CleanRoomVerifier`` reused by BOTH
  this white-box ``SandboxEnvironment`` AND ``examples/environments/harness_coding``!
"""

from __future__ import annotations

import argparse
import asyncio
import base64
from collections.abc import Set as AbstractSet
import json
import os
from pathlib import Path, PurePosixPath
from typing import Any

import anyio
import yaml

from lego_rl.env import (
    Environment,
    RemoteEnvServer,
    RewardResult,
    TaskSpec,
    VerifyContext,
    VerifyStatus,
)
from lego_rl.sandbox import (
    CleanRoomOutcome,
    CleanRoomVerifier,
    ExecResult,
    LocalSubprocessSandboxProvider,
    SandboxEnvironment,
    SandboxHandle,
    SandboxProvider,
    is_safe_relative_posix_path,
    parse_git_patch,
    upload_files,
)

ENV_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = ENV_DIR / "data" / "example.jsonl"
_CFG: dict[str, Any] = yaml.safe_load((ENV_DIR / "configs" / "env_defaults.yaml").read_text(encoding="utf-8")) or {}
_EXEC_CFG: dict[str, Any] = _CFG.get("execution", {})
_CLI_CFG: dict[str, Any] = _CFG.get("cli", {})

DOMAIN: str = str(_CFG.get("domain", "python_bugfix"))
GIT_INIT_SETUP_COMMAND: str = str(_CFG["git_init_setup_command"])
_DEFAULT_TEST_COMMAND: str = str(_CFG["default_test_command"])
_SETUP_TIMEOUT_S: float = float(_EXEC_CFG.get("setup_timeout_s", 60.0))
_DEFAULT_EXEC_TIMEOUT_S: float = float(_EXEC_CFG.get("exec_timeout_s", 30.0))
_DEFAULT_VERIFY_TIMEOUT_S: float = float(_EXEC_CFG.get("verify_timeout_s", 120.0))

_DISALLOWED_PYTHON_PATCH_BASENAMES: frozenset[str] = frozenset(
    str(x) for x in (_CFG.get("disallowed_patch_basenames") or ())
)


def validate_python_patch_paths(
    patch_bytes: bytes,
    *,
    hidden_test_paths: AbstractSet[str] = frozenset(),
    initial_file_paths: AbstractSet[str] = frozenset(),
) -> list[str]:
    """Task-specific Python patch policy rejecting test-runner hijacks & hidden-test edits."""
    parsed = parse_git_patch(patch_bytes)
    violations: list[str] = []
    if parsed.has_symlink_mode:
        violations.append("symlink_mode_120000")

    norm_hidden = {PurePosixPath(p).as_posix() for p in hidden_test_paths}
    norm_initial = {PurePosixPath(p).as_posix() for p in initial_file_paths}

    for raw_path in parsed.touched_paths:
        if not is_safe_relative_posix_path(raw_path):
            violations.append(raw_path)
            continue
        p = PurePosixPath(raw_path)
        norm = p.as_posix()
        if norm in norm_hidden:
            violations.append(raw_path)
        elif p.suffix.lower() == ".pth" and norm not in norm_initial:
            violations.append(raw_path)
        elif p.name in _DISALLOWED_PYTHON_PATCH_BASENAMES and norm not in norm_initial:
            violations.append(raw_path)
    return sorted(set(violations))


async def prepare_bugfix_workspace(
    provider: SandboxProvider,
    handle: SandboxHandle,
    task: TaskSpec,
) -> None:
    """Populate ``initial_files`` and run ``setup_command`` inside ``handle``."""
    initial_files = task.metadata.get("initial_files")
    if isinstance(initial_files, dict):
        await upload_files(provider, handle, initial_files, base64_encoded=False)
    setup_cmd = task.metadata.get("setup_command")
    if setup_cmd:
        res = await provider.exec(handle, str(setup_cmd), timeout_s=_SETUP_TIMEOUT_S)
        if res.exit_code != 0 or res.timed_out:
            raise RuntimeError(f"Sandbox setup_command failed (exit={res.exit_code}): {res.stderr}")


def _validate_bugfix_artifact(patch_bytes: bytes, ctx: VerifyContext) -> RewardResult | None:
    if not patch_bytes.strip():
        return None
    hidden_map = ctx.task.ground_truth.get("hidden_tests", {})
    initial_map = ctx.task.metadata.get("initial_files", {})
    disallowed = validate_python_patch_paths(
        patch_bytes,
        hidden_test_paths=(
            {k for k, v in hidden_map.items() if v is not None} if isinstance(hidden_map, dict) else set()
        ),
        initial_file_paths=(
            {k for k, v in initial_map.items() if v is not None} if isinstance(initial_map, dict) else set()
        ),
    )
    if disallowed:
        return RewardResult(
            reward=0.0,
            success=False,
            components={"patch_policy": 0.0, "patch_apply": 0.0, "tests": 0.0},
            status=VerifyStatus.OK,
            diagnostics={"stage": "patch_policy", "disallowed_paths": disallowed},
        )
    return None


def score_python_bugfix(outcome: CleanRoomOutcome, ctx: VerifyContext) -> RewardResult:
    """Task-specific reward scorer mapping ``CleanRoomOutcome`` -> ``RewardResult``."""
    del ctx
    if outcome.stage == "extract":
        res = outcome.exec_result
        return RewardResult(
            reward=0.0,
            success=False,
            components={"patch_extract": 0.0, "patch_apply": 0.0, "tests": 0.0},
            status=VerifyStatus.OK,
            diagnostics={
                "stage": "extract_artifact",
                "timed_out": bool(res.timed_out) if res else False,
                "exit_code": res.exit_code if res else -1,
                "error": outcome.error,
                "stderr": res.stderr if res else "",
            },
        )
    if outcome.stage == "oversize":
        return RewardResult(
            reward=0.0,
            success=False,
            components={"patch_policy": 0.0, "patch_apply": 0.0, "tests": 0.0},
            status=VerifyStatus.OK,
            diagnostics={"stage": "patch_policy", "error": outcome.error},
        )
    if outcome.stage == "apply":
        res = outcome.exec_result
        return RewardResult(
            reward=0.0,
            success=False,
            components={"patch_apply": 0.0, "tests": 0.0},
            status=VerifyStatus.OK,
            diagnostics={
                "stage": "apply_patch",
                "exit_code": res.exit_code if res else -1,
                "stderr": res.stderr if res else "",
            },
        )

    assert outcome.exec_result is not None
    test_res = outcome.exec_result
    if test_res.timed_out:
        return RewardResult(
            reward=0.0,
            success=False,
            components={"patch_apply": 1.0, "tests": 0.0},
            status=VerifyStatus.OK,
            diagnostics={
                "stage": "tests",
                "timed_out": True,
                "stdout": test_res.stdout,
                "stderr": test_res.stderr,
            },
        )

    passed = test_res.exit_code == 0
    return RewardResult(
        reward=1.0 if passed else 0.0,
        success=passed,
        components={"patch_apply": 1.0, "tests": 1.0 if passed else 0.0},
        status=VerifyStatus.OK,
        diagnostics={
            "exit_code": test_res.exit_code,
            "stdout": test_res.stdout,
            "stderr": test_res.stderr,
            "patch_bytes": len(outcome.artifact_bytes),
        },
    )


def create_clean_room_verifier(
    verify_provider: SandboxProvider,
    *,
    verify_timeout_s: float = _DEFAULT_VERIFY_TIMEOUT_S,
) -> CleanRoomVerifier:
    """Build a reusable ``CleanRoomVerifier`` for ``python_bugfix`` & ``harness_coding``."""

    async def _upload_and_run_tests(
        provider: SandboxProvider,
        handle: SandboxHandle,
        ctx: VerifyContext,
    ) -> ExecResult:
        hidden_tests: dict[str, str | None] = ctx.task.ground_truth.get("hidden_tests", {})
        test_cmd = str(ctx.task.ground_truth.get("test_command") or _DEFAULT_TEST_COMMAND)
        await upload_files(provider, handle, hidden_tests, base64_encoded=True)
        return await provider.exec(handle, test_cmd, timeout_s=verify_timeout_s)

    return CleanRoomVerifier(
        verify_provider,
        scorer=score_python_bugfix,
        prepare_clean_room=prepare_bugfix_workspace,
        run_verify=_upload_and_run_tests,
        artifact_validator=_validate_bugfix_artifact,
        verify_timeout_s=verify_timeout_s,
    )


def row_to_task_spec(row: dict[str, Any]) -> TaskSpec:
    """Convert a raw bugfix row into a TaskSpec, keeping tests out of the workspace.

    row supplies task_id, chat prompt, initial_files and plaintext hidden_tests.
    Reject missing or overlapping file maps and encode tests for clean-room upload.
    """
    if not isinstance(row, dict):
        raise TypeError("Expected a JSON object per bugfix row.")
    initial_files = row.get("initial_files")
    hidden_tests = row.get("hidden_tests")
    if not isinstance(initial_files, dict) or not isinstance(hidden_tests, dict):
        raise TypeError("Row must define dict fields 'initial_files' and 'hidden_tests'")

    overlap = set(initial_files).intersection(hidden_tests)
    if overlap:
        raise ValueError(f"Row overlaps initial_files and hidden_tests: {sorted(overlap)}")

    encoded_hidden_tests = {
        str(rel_path): base64.b64encode(str(content).encode("utf-8")).decode("ascii")
        for rel_path, content in hidden_tests.items()
    }

    return TaskSpec(
        task_id=str(row["task_id"]),
        domain=str(row.get("domain", DOMAIN)),
        prompt=list(row.get("raw_prompt") or row["prompt"]),
        ground_truth={
            "hidden_tests": encoded_hidden_tests,
            "test_command": str(row.get("test_command", _DEFAULT_TEST_COMMAND)),
        },
        metadata={
            "initial_files": dict(initial_files),
            "setup_command": str(row.get("setup_command", GIT_INIT_SETUP_COMMAND)),
        },
        sandbox_spec=dict(row.get("sandbox_spec", {})),
    )


def load_tasks(dataset_path: Path | str | None = None) -> list[TaskSpec]:
    """Read bugfix tasks from JSONL dataset_path or the example file when omitted.

    Return TaskSpec objects in file order and identify invalid rows by line number.
    """
    path = Path(dataset_path) if dataset_path is not None else DEFAULT_DATASET_PATH
    tasks: list[TaskSpec] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if line.strip():
            try:
                tasks.append(row_to_task_spec(json.loads(line)))
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
    return tasks


def create_env(
    sandbox_provider: SandboxProvider | None = None,
    *,
    verify_provider: SandboxProvider | None = None,
    exec_timeout_s: float = _DEFAULT_EXEC_TIMEOUT_S,
    verify_timeout_s: float = _DEFAULT_VERIFY_TIMEOUT_S,
) -> Environment:
    """Create a Clean-Room ``SandboxEnvironment`` for ``python_bugfix``."""
    provider = sandbox_provider or LocalSubprocessSandboxProvider()
    verifier = create_clean_room_verifier(verify_provider or provider, verify_timeout_s=verify_timeout_s)
    return SandboxEnvironment(
        provider,
        verifier=verifier,
        prepare_sandbox=prepare_bugfix_workspace,
        exec_timeout_s=exec_timeout_s,
    )


def create_remote_server(
    *,
    dataset_path: Path | str | None = None,
    sandbox_provider: SandboxProvider | None = None,
    verify_provider: SandboxProvider | None = None,
) -> RemoteEnvServer:
    """Build a ``RemoteEnvServer`` that keeps hidden tests strictly server-side."""
    task_map = {task.task_id: task for task in load_tasks(dataset_path)}
    provider = sandbox_provider or LocalSubprocessSandboxProvider()
    v_provider = verify_provider or provider

    async def _task_loader(task_id: str) -> TaskSpec:
        if task_id not in task_map:
            raise KeyError(f"Unknown python_bugfix task_id: {task_id!r}")
        return task_map[task_id]

    return RemoteEnvServer(
        env_factory=lambda: create_env(provider, verify_provider=v_provider),
        task_loader=_task_loader,
    )


def _load_dotenv(path: Path = Path(".env")) -> None:
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


async def _run_eval(args: argparse.Namespace) -> None:
    """Run the local dataset with CLI args and print a summary including patch sizes."""
    from lego_rl.bridge import (
        EvalRunner,
        GroupRolloutCoordinator,
        OpenAIPolicyClient,
        RolloutConfig,
        SimpleUTF8TokenBuilder,
    )
    from lego_rl.env import DefaultEnvGroupBuilder

    await asyncio.to_thread(_load_dotenv)
    api_key = args.api_key or os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("Set DEEPSEEK_API_KEY / OPENAI_API_KEY (or pass --api-key) for --mode eval.")

    tasks = await asyncio.to_thread(load_tasks, args.dataset)
    if args.task_id:
        tasks = [t for t in tasks if t.task_id == args.task_id]
        if not tasks:
            raise SystemExit(f"No task matching --task-id={args.task_id!r}")

    async with anyio.TemporaryDirectory() as tmp:
        provider = LocalSubprocessSandboxProvider(base_dir=Path(tmp) / "sandboxes")
        builder = DefaultEnvGroupBuilder(lambda: create_env(provider))

        sampling_params: dict[str, Any] = {"max_tokens": args.max_tokens}
        if args.temperature is not None:
            sampling_params["temperature"] = args.temperature

        async with OpenAIPolicyClient(
            model=args.model,
            api_key=api_key,
            base_url=args.base_url,
            default_sampling_params=sampling_params,
        ) as policy:
            coordinator = GroupRolloutCoordinator(policy, SimpleUTF8TokenBuilder())
            try:
                runner = EvalRunner(coordinator, default_group_builder=builder)
                report = await runner.evaluate(
                    tasks,
                    RolloutConfig(
                        group_size=args.group_size,
                        min_group_size=1,
                        max_turns=args.max_turns,
                        infra_error_retries=1,
                    ),
                    max_concurrency=args.max_concurrency,
                )
            finally:
                await coordinator.aclose()

        summary = {
            "dataset": str(args.dataset or DEFAULT_DATASET_PATH),
            "total_tasks": report.total_tasks,
            "valid_groups": report.valid_groups,
            "dropped_infra_errors": report.dropped_infra_errors,
            "avg_turns": round(report.avg_turns, 2),
            "duration_s": round(report.duration_s, 2),
            "metrics": report.metrics,
            "trajectories": [
                {
                    "task_id": traj.meta.task_id,
                    "status": traj.meta.status.value,
                    "turns": len(traj.turns),
                    "reward": traj.reward,
                    "success": traj.success,
                    "patch_bytes": traj.diagnostics.get("patch_bytes"),
                }
                for gr in report.group_results
                for traj in gr.group.trajectories
            ],
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="python_bugfix Clean-Room RL environment CLI.")
    parser.add_argument("--mode", choices=("eval", "serve"), default="eval")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--task-id", default=None, help="Run a single task_id in eval mode.")
    parser.add_argument("--base-url", default=str(_CLI_CFG.get("base_url", "https://api.deepseek.com/v1")))
    parser.add_argument("--model", default=str(_CLI_CFG.get("model", "deepseek-chat")))
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--group-size", type=int, default=int(_CLI_CFG.get("group_size", 1)))
    parser.add_argument("--max-turns", type=int, default=int(_CLI_CFG.get("max_turns", 10)))
    parser.add_argument("--max-concurrency", type=int, default=int(_CLI_CFG.get("max_concurrency", 2)))
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max-tokens", type=int, default=int(_CLI_CFG.get("max_tokens", 4096)))
    parser.add_argument("--host", default=str(_CLI_CFG.get("host", "127.0.0.1")))
    parser.add_argument("--port", type=int, default=int(_CLI_CFG.get("port", 8100)))
    args = parser.parse_args()

    if args.mode == "serve":
        import uvicorn

        server = create_remote_server(dataset_path=args.dataset)
        uvicorn.run(server.app, host=args.host, port=args.port)
        return

    asyncio.run(_run_eval(args))


if __name__ == "__main__":
    main()
