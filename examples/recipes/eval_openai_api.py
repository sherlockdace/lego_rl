"""Run a real multi-turn CPU evaluation using DeepSeek official API (or any OpenAI-compatible API).

Usage:
    export DEEPSEEK_API_KEY="sk-..."
    uv run python examples/recipes/eval_openai_api.py

    # Optional overrides (e.g. OpenAI / Ollama / vLLM):
    uv run python examples/recipes/eval_openai_api.py \
        --base-url https://api.deepseek.com/v1 \
        --model deepseek-chat \
        --group-size 2
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import tempfile
from pathlib import Path

from examples.environments.calculator_math.env import CalculatorMathEnv
from examples.environments.terminal_bench.env import HarborTaskAdapter, HarborTaskEnvironment
from lego_rl.bridge import (
    EvalRunner,
    GroupRolloutCoordinator,
    OpenAIPolicyClient,
    RolloutConfig,
    SimpleUTF8TokenBuilder,
)
from lego_rl.env import DefaultEnvGroupBuilder, EnvRegistry, TaskSpec
from lego_rl.sandbox import LocalSubprocessSandboxProvider


def _create_sample_harbor_task(root: Path) -> TaskSpec:
    task_dir = root / "hello-terminal"
    (task_dir / "tests").mkdir(parents=True, exist_ok=True)
    (task_dir / "instruction.md").write_text(
        "Use the bash tool to create a file named `result.txt` in the current directory "
        "containing exactly the text `lego-rl-ok` (with no extra lines). "
        "When done, reply with a short confirmation without tool calls.",
        encoding="utf-8",
    )
    (task_dir / "tests" / "test.sh").write_text(
        '#!/bin/sh\ntest "$(cat result.txt)" = "lego-rl-ok"\n',
        encoding="utf-8",
    )
    return HarborTaskAdapter.load_task_dir(task_dir, domain="terminal_bench")


def _load_dotenv(path: Path = Path(".env")) -> None:
    """Minimal stdlib .env loader (does not overwrite existing environment variables)."""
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


async def run_eval(args: argparse.Namespace) -> None:
    _load_dotenv()
    api_key = args.api_key or os.environ.get("DEEPSEEK_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("Set DEEPSEEK_API_KEY (or pass --api-key) to run live API evaluation.")

    tokenizer = SimpleUTF8TokenBuilder()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        sandbox_provider = LocalSubprocessSandboxProvider(base_dir=tmp_path / "sandboxes")
        terminal_task = _create_sample_harbor_task(tmp_path / "tasks")

        registry = EnvRegistry()
        registry.register_env("math", CalculatorMathEnv)
        registry.register_group_builder(
            "terminal_bench",
            lambda: DefaultEnvGroupBuilder(lambda: HarborTaskEnvironment(sandbox_provider)),
        )

        tasks = [
            TaskSpec(
                task_id="math-1",
                domain="math",
                prompt=[
                    {
                        "role": "user",
                        "content": (
                            "Compute (137 * 29) + 412 using the calculate tool, "
                            "then end your final reply with 'ANSWER: <number>'."
                        ),
                    }
                ],
                ground_truth={"answer": 137 * 29 + 412},
            ),
            terminal_task,
        ]

        sampling_params: dict[str, object] = {"max_tokens": args.max_tokens}
        if args.temperature is not None:
            sampling_params["temperature"] = args.temperature
        if args.reasoning_effort is not None:
            sampling_params["reasoning_effort"] = args.reasoning_effort

        async with OpenAIPolicyClient(
            model=args.model,
            api_key=api_key,
            base_url=args.base_url,
            default_sampling_params=sampling_params,
        ) as policy:
            coordinator = GroupRolloutCoordinator(policy, tokenizer)
            try:
                runner = EvalRunner(coordinator, env_registry=registry)
                report = await runner.evaluate(
                    tasks,
                    RolloutConfig(
                        group_size=args.group_size,
                        min_group_size=1,
                        max_turns=6,
                        infra_error_retries=1,
                    ),
                    max_concurrency=2,
                )
            finally:
                await coordinator.aclose()

        trajectory_details = []
        for gr in report.group_results:
            for traj in gr.group.trajectories:
                trajectory_details.append(
                    {
                        "task_id": traj.meta.task_id,
                        "status": traj.meta.status.value,
                        "num_turns": len(traj.turns),
                        "reward": traj.reward,
                        "success": traj.success,
                        "diagnostics": traj.diagnostics,
                    }
                )

        print(
            json.dumps(
                {
                    "total_tasks": report.total_tasks,
                    "valid_groups": report.valid_groups,
                    "total_trajectories": report.total_trajectories,
                    "dropped_infra_errors": report.dropped_infra_errors,
                    "avg_turns": round(report.avg_turns, 2),
                    "duration_s": round(report.duration_s, 2),
                    "metrics": report.metrics,
                    "trajectories": trajectory_details,
                },
                indent=2,
                ensure_ascii=False,
            )
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Live multi-turn eval with DeepSeek / OpenAI API.")
    parser.add_argument("--base-url", default="https://api.deepseek.com/v1")
    parser.add_argument("--model", default="deepseek-chat")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--group-size", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--reasoning-effort", default=None)
    parser.add_argument("--max-tokens", type=int, default=4096)
    asyncio.run(run_eval(parser.parse_args()))


if __name__ == "__main__":
    main()
