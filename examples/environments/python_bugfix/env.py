"""Clean-Room Python Bug-Fix RL Environment example.

Demonstrates the recommended `lego-rl` environment packaging pattern:
- Loads tasks from ``data/example.jsonl`` into ``TaskSpec`` objects.
- Uses ``CleanRoomCodingEnvironment`` (Anti-Hacking Mode 2):
  1. Model explores and edits the repo inside a rollout sandbox (no hidden tests).
  2. During ``verify()``, only ``git diff`` is extracted and the rollout sandbox is
     released immediately.
  3. A brand-new clean-room sandbox receives the base repo, applies the pure patch,
     injects ``hidden_tests``, and runs ``unittest``.
- Works identically across:
  - Pure-CPU unit tests (``uv run pytest examples/environments/python_bugfix/test_env.py``)
  - Live OpenAI-compatible API offline eval (``--mode eval``)
  - Standalone HTTP ``RemoteEnvServer`` (``--mode serve`` — hidden tests stay server-side)
  - Upstream ``verl`` V1 GRPO training (see ``configs/verl_grpo.yaml``)
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from lego_rl.bridge import (
    EvalRunner,
    GroupRolloutCoordinator,
    OpenAIPolicyClient,
    RolloutConfig,
    SimpleUTF8TokenBuilder,
)
from lego_rl.env import DefaultEnvGroupBuilder, EnvRegistry, RemoteEnvServer, TaskSpec
from lego_rl.sandbox import (
    CleanRoomCodingEnvironment,
    LocalSubprocessSandboxProvider,
    SandboxProvider,
)

ENV_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_PATH = ENV_DIR / "data" / "example.jsonl"
DOMAIN = "python_bugfix"
GIT_INIT_SETUP_COMMAND = (
    "git init -q && "
    "git config user.email dev@lego-rl.local && "
    "git config user.name dev && "
    "git add -A && "
    "git commit -q -m init"
)


def load_tasks(dataset_path: Path | str | None = None) -> list[TaskSpec]:
    """Load bug-fix tasks from a JSONL file into ``TaskSpec`` objects."""
    path = Path(dataset_path) if dataset_path is not None else DEFAULT_DATASET_PATH
    tasks: list[TaskSpec] = []
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        row: dict[str, Any] = json.loads(line)
        initial_files = row.get("initial_files")
        hidden_tests = row.get("hidden_tests")
        if not isinstance(initial_files, dict) or not isinstance(hidden_tests, dict):
            raise ValueError(f"{path}:{line_no} must define dict fields 'initial_files' and 'hidden_tests'")

        # Guard against accidentally leaking hidden test files into rollout initial_files.
        overlap = set(initial_files).intersection(hidden_tests)
        if overlap:
            raise ValueError(f"{path}:{line_no} overlaps initial_files and hidden_tests: {sorted(overlap)}")

        # CleanRoomArtifactVerifier / HarborTaskEnvironment expect base64-encoded
        # payloads in ground_truth["hidden_tests"] so both text and binary test assets
        # serialize cleanly through JSON/HTTP. Keep example.jsonl human-readable plain
        # text and encode here when building TaskSpec.
        encoded_hidden_tests = {
            str(rel_path): base64.b64encode(str(content).encode("utf-8")).decode("ascii")
            for rel_path, content in hidden_tests.items()
        }

        tasks.append(
            TaskSpec(
                task_id=str(row["task_id"]),
                domain=str(row.get("domain", DOMAIN)),
                prompt=list(row["prompt"]),
                ground_truth={
                    "hidden_tests": encoded_hidden_tests,
                    "test_command": str(
                        row.get("test_command", 'python3 -m unittest discover -s tests -p "test_hidden.py" -v')
                    ),
                },
                metadata={
                    "initial_files": dict(initial_files),
                    "setup_command": str(row.get("setup_command", GIT_INIT_SETUP_COMMAND)),
                },
                sandbox_spec=dict(row.get("sandbox_spec", {})),
            )
        )
    return tasks


def create_env(
    sandbox_provider: SandboxProvider | None = None,
    *,
    verify_provider: SandboxProvider | None = None,
    exec_timeout_s: float = 30.0,
) -> CleanRoomCodingEnvironment:
    """Create a ``CleanRoomCodingEnvironment`` for ``python_bugfix``."""
    provider = sandbox_provider or LocalSubprocessSandboxProvider()
    return CleanRoomCodingEnvironment(
        provider,
        verify_provider=verify_provider or provider,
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
    _load_dotenv()
    api_key = args.api_key or os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("Set DEEPSEEK_API_KEY / OPENAI_API_KEY (or pass --api-key) for --mode eval.")

    tasks = load_tasks(args.dataset)
    if args.task_id:
        tasks = [t for t in tasks if t.task_id == args.task_id]
        if not tasks:
            raise SystemExit(f"No task matching --task-id={args.task_id!r}")

    with tempfile.TemporaryDirectory() as tmp:
        provider = LocalSubprocessSandboxProvider(base_dir=Path(tmp) / "sandboxes")
        registry = EnvRegistry()
        registry.register_group_builder(
            DOMAIN,
            lambda: DefaultEnvGroupBuilder(lambda: create_env(provider)),
        )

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
            runner = EvalRunner(coordinator, env_registry=registry)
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
    parser.add_argument("--base-url", default="https://api.deepseek.com")
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--group-size", type=int, default=1)
    parser.add_argument("--max-turns", type=int, default=10)
    parser.add_argument("--max-concurrency", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8100)
    args = parser.parse_args()

    if args.mode == "serve":
        import uvicorn

        server = create_remote_server(dataset_path=args.dataset)
        uvicorn.run(server.app, host=args.host, port=args.port)
        return

    asyncio.run(_run_eval(args))


if __name__ == "__main__":
    main()
