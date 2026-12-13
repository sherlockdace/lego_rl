"""Environment-only composition and data checks, independent of trainer adapters."""

from __future__ import annotations

import asyncio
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


async def test_standalone_hermes_tool_call() -> None:
    """Complete a calculator task using a textual tool call and default sampling parameters."""
    cfg = {
        "environment": {"factory": "examples.environments.calculator_math.env:create_env"},
        "tool_parser": "hermes",
        "rollout": {"temperature": None, "top_k": None},
    }
    call = '<tool_call>{"name":"calculate","arguments":{"expression":"2+2"}}</tool_call>'
    policy = MockPolicyClient(lambda req, turn: MockTurnScript(text=call if turn == 0 else "ANSWER: 4"))
    report = await evaluate_from_config(cfg, [{"prompt": "2+2?", "ground_truth": {"answer": 4}}], policy)
    assert report.avg_turns == 2 and report.metrics["reward/mean"] == 1


async def test_eval_custom_converter_and_owned_cleanup(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Track a provider via monkeypatch in evaluation and preflight of data from tmp_path."""
    from unittest.mock import AsyncMock

    from lego_rl.bridge.environment_config import build_env_registry_from_lego_config
    from lego_rl.cli import check_datasets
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

    # A later domain fails after the quiz's shared provider has been opened.
    cfg["environments"] = {"bad": {"factory": f"{__name__}:missing_factory"}}
    provider.aclose.reset_mock()
    with pytest.raises(ValueError, match="bad"):
        await evaluate_from_config(cfg, [], policy)
    provider.aclose.assert_awaited_once()
    provider.aclose.reset_mock()
    with pytest.raises(ValueError, match="bad"):
        build_env_registry_from_lego_config(cfg)
    await asyncio.sleep(0)
    provider.aclose.assert_awaited_once()
    provider.aclose.reset_mock()
    path = tmp_path / "questions.jsonl"
    path.write_text('{"id":"case_1","question":"2+2?"}', encoding="utf-8")
    check = await check_datasets([path], config={"lego_rl": cfg})
    assert [error.code for error in check.errors] == ["invalid_env_config"]
    provider.aclose.assert_awaited_once()


async def test_preflight_and_eval_use_same_native_route(tmp_path: Path) -> None:
    """Use legacy-looking metadata in tmp_path and check routing before and during evaluation."""
    from lego_rl.cli import check_datasets

    cfg = {"environments": {"math": {"factory": f"{__name__}:make_quiz"}}}
    row = {"task_id": "case_1", "prompt": "2+2?", "data_source": "math"}
    path = tmp_path / "data.jsonl"
    path.write_text(json.dumps(row), encoding="utf-8")
    policy = MockPolicyClient(lambda request, turn: MockTurnScript(text="4"))
    check = await check_datasets([path], config={"lego_rl": cfg})
    assert [error.code for error in check.errors] == ["unregistered_domain"]
    with pytest.raises(KeyError, match="default"):
        await evaluate_from_config(cfg, [row], policy)

    row.update(domain="math", uid="metadata_1", extra_info={"domain": "other"})
    path.write_text(json.dumps(row), encoding="utf-8")
    check = await check_datasets([path], config={"lego_rl": cfg})
    assert check.ok and check.domain_counts == {"math": 1}
    report = await evaluate_from_config(cfg, [row], policy)
    assert report.group_results[0].group.task_id == "case_1"


async def test_mixed_harness_and_step_workflows_share_eval(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Preflight rows in tmp_path and let the Harness registered via monkeypatch load its own question."""
    import httpx

    from lego_rl.bridge import AgentHarness, HarnessContext
    from lego_rl.cli import check_datasets

    questions = {"sum": "2+2?"}

    class QuizHarness(AgentHarness):
        async def run(self, ctx: HarnessContext) -> RewardResult:
            """Drive two model calls via ctx and return the final answer's score."""
            messages = [{"role": "user", "content": questions[ctx.task.task_id]}]
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=ctx.asgi_app), base_url=ctx.base_url
            ) as client:
                for _ in range(2):
                    response = await client.post("chat/completions", json={"messages": messages})
                    response.raise_for_status()
                    answer = response.json()["choices"][0]["message"]
                    messages.extend([answer, {"role": "user", "content": "check"}])
            return RewardResult(reward=float(answer["content"] == "4"))

    monkeypatch.setattr(f"{__name__}.quiz_harness", QuizHarness, raising=False)
    cfg = {
        "environments": {
            "step": {"factory": f"{__name__}:make_quiz"},
            "agent": {"harness": f"{__name__}:quiz_harness", "use_tcp_server": False},
        }
    }
    policy = MockPolicyClient(lambda req, turn: MockTurnScript(text="4"))
    rows = [{"domain": "step", "prompt": "2+2?"}, {"domain": "agent", "task_id": "sum"}]
    path = tmp_path / "mixed.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    check = await check_datasets([path], config={"lego_rl": cfg})
    assert check.ok and check.domain_counts == {"step": 1, "agent": 1}
    report = await evaluate_from_config(cfg, rows, policy)
    assert report.valid_groups == 2
    assert report.metrics["domain/step/reward/mean"] == report.metrics["domain/agent/reward/mean"] == 1
    assert [len(group.group.trajectories[0].turns) for group in report.group_results] == [1, 2]


async def test_step_environment_requires_a_policy() -> None:
    """Report the configuration error directly instead of retrying the episode."""
    cfg = {"environment": {"factory": f"{__name__}:make_quiz"}}
    with pytest.raises(ValueError, match="policy_client"):
        await evaluate_from_config(cfg, [{"task_id": "one"}])


@pytest.mark.parametrize("with_proxy", [False, True])
async def test_external_harness_can_return_a_score_without_model_calls(
    monkeypatch: pytest.MonkeyPatch, with_proxy: bool
) -> None:
    """Register an external agent via monkeypatch and optionally offer a proxy via with_proxy."""
    from lego_rl.bridge import AgentHarness, HarnessContext

    class ExternalAgent(AgentHarness):
        async def run(self, ctx: HarnessContext) -> RewardResult:
            """Use the task from ctx and return an independently verified score."""
            assert (ctx.base_url is not None) == (ctx.asgi_app is not None) == with_proxy
            return RewardResult(reward=0.75, success=True)

    monkeypatch.setattr(f"{__name__}.external", ExternalAgent, raising=False)
    cfg = {"environment": {"harness": f"{__name__}:external", "use_tcp_server": False}}
    kwargs = {"policy_client": MockPolicyClient(lambda *_: pytest.fail("unexpected sampling"))} if with_proxy else {}
    report = await evaluate_from_config(cfg, [{"task_id": "opaque"}], **kwargs)
    assert report.valid_groups == 1 and report.dropped_infra_errors == 0
    (traj,) = report.group_results[0].group.trajectories
    assert traj.reward == 0.75 and traj.success
    assert not traj.meta.trainable and not traj.turns
