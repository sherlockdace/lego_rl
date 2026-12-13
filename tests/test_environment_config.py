"""Environment-only composition and data checks, independent of trainer adapters."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from lego_rl.bridge import MockPolicyClient, MockTurnScript, evaluate_from_config
from lego_rl.env import RewardResult, TaskSpec, ToolEnvironment


def make_quiz() -> ToolEnvironment:
    """Return a one-turn environment with a deterministic verifier."""
    return ToolEnvironment(verifier=lambda ctx: RewardResult(reward=1.0))


def question_to_task(row: dict) -> TaskSpec:
    """Map a custom row containing question and id to a native TaskSpec."""
    return TaskSpec(task_id=row["id"], domain="quiz", prompt=[{"role": "user", "content": row["question"]}])


async def test_custom_row_without_verl_columns(tmp_path: Path) -> None:
    """Check a dataset under tmp_path whose converter supplies the prompt."""
    from lego_rl.cli import check_datasets

    path = tmp_path / "questions.jsonl"
    path.write_text(json.dumps({"id": "case_1", "uid": "meta_1", "question": "2+2?"}), encoding="utf-8")
    report = await check_datasets(
        [path],
        config={
            "lego_rl": {
                "environment": {"domain": "quiz", "factory": f"{__name__}:make_quiz"},
                "task_spec_converter": f"{__name__}:question_to_task",
            }
        },
    )
    assert report.ok, report.errors
    assert report.dry_run_domains == {"quiz": []}
    assert {issue.code for issue in report.warnings} == {"empty_ground_truth"}


def test_native_preflight_without_adapters(tmp_path: Path) -> None:
    """Run the CLI in a fresh process on native data in tmp_path and inspect loaded modules."""
    path = tmp_path / "tasks.jsonl"
    path.write_text(
        '{"task_id":"case_1","uid":"meta_1","prompt":[{"role":"user","content":"2+2?"}]}', encoding="utf-8"
    )
    script = """
import asyncio
import json
import sys
from pathlib import Path
from lego_rl.cli import main
from lego_rl.bridge import MockPolicyClient, MockTurnScript, evaluate_from_config
assert main(["check-data", sys.argv[1], "--set", "lego_rl.environment.factory=lego_rl.env:ToolEnvironment"]) == 0
row = json.loads(Path(sys.argv[1]).read_text())
row["data_source"] = "my_metadata"
Path(sys.argv[1]).write_text(json.dumps(row))
assert main(["check-data", sys.argv[1], "--adapter", "native"]) == 0
row["ground_truth"] = {"answer": 4}
cfg = {"environment": {"factory": "examples.environments.calculator_math.env:create_env"}, "rollout": {"max_turns": 1}}
policy = MockPolicyClient(lambda req, turn: MockTurnScript(text="ANSWER: 4"))
report = asyncio.run(evaluate_from_config(cfg, [row], policy))
assert report.total_trajectories == 1 and report.dropped_infra_errors == 0
assert report.group_results[0].group.trajectories[0].meta.task_id == "case_1"
assert report.group_results[0].group.trajectories[0].reward == 1.0
assert not {"lego_rl.adapters", "verl", "torch", "ray"}.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-c", script, str(path)], check=True, timeout=30)


async def test_eval_resolves_each_domain_without_training_config() -> None:
    """Check native rollout settings, original domains, and rejection of unknown routes."""
    lego = {
        "rollout": {"group_size": 1, "max_turns": 1},
        "environments": {
            "a": {"factory": f"{__name__}:make_quiz"},
            "b": {"factory": f"{__name__}:make_quiz", "rollout": {"group_size": 2}},
        },
    }
    client = MockPolicyClient(lambda req, turn: MockTurnScript(text="ok"))
    tasks = [TaskSpec(task_id=d, domain=d, prompt=[{"role": "user", "content": "hi"}]) for d in ("a", "b")]
    report = await evaluate_from_config(lego, tasks, client)
    assert [len(r.group.trajectories) for r in report.group_results] == [1, 2]
    assert all(t.reward == 1.0 for r in report.group_results for t in r.group.trajectories)
    with pytest.raises(KeyError, match="unknown"):
        await evaluate_from_config(lego, [*tasks, TaskSpec(task_id="x", domain="unknown", prompt=[])], client)


async def test_eval_custom_converter_and_owned_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use monkeypatch to track provider ownership across a custom conversion and evaluation."""
    from unittest.mock import AsyncMock

    from lego_rl.sandbox import LocalSubprocessSandboxProvider, SandboxProvider

    provider = LocalSubprocessSandboxProvider()
    provider.aclose = AsyncMock()

    def quiz_with_workspace(sandbox_provider: SandboxProvider) -> ToolEnvironment:
        """Check the injected sandbox_provider identity and return a quiz."""
        assert sandbox_provider is provider
        return make_quiz()

    monkeypatch.setattr(f"{__name__}.make_provider", lambda: provider, raising=False)
    monkeypatch.setattr(f"{__name__}.quiz_with_workspace", quiz_with_workspace, raising=False)
    cfg = {
        "environment": {"domain": "quiz", "factory": f"{__name__}:quiz_with_workspace"},
        "sandbox": {"provider": "custom", "factory": f"{__name__}:make_provider"},
        "task_spec_converter": f"{__name__}:question_to_task",
    }
    policy = MockPolicyClient(lambda req, turn: MockTurnScript(text="ANSWER: 4"))
    report = await evaluate_from_config(cfg, [{"id": "case_1", "question": "2+2?"}], policy)
    assert report.valid_groups == 1
    assert report.group_results[0].group.trajectories[0].meta.task_id == "case_1"
    provider.aclose.assert_awaited_once()
