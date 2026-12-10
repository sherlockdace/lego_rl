"""Pure-CPU regression tests for bugs surfaced during real GPU/verl validation."""

from __future__ import annotations

import base64
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from lego_rl.adapters.verl.factory import build_rollout_configs_from_verl_config
from lego_rl.adapters.verl.llm_client import VerlPolicyClient
from lego_rl.adapters.verl.manager import LegoRolloutWorker
from lego_rl.adapters.verl.tq_backend import InMemoryTransferQueueBackend
from lego_rl.bridge.coordinator import GroupRolloutCoordinator, RolloutConfig
from lego_rl.bridge.episode import EpisodeRunConfig, EpisodeRunner
from lego_rl.bridge.policy_client import MockPolicyClient, MockTurnScript, SamplingRequest
from lego_rl.bridge.token_builder import SimpleUTF8TokenBuilder
from lego_rl.env.protocol import (
    Action,
    DefaultEnvGroupBuilder,
    Environment,
    Observation,
    RewardResult,
    StepResult,
    StepStatus,
    TaskSpec,
    ToolCall,
    ToolSchema,
    TrajectorySummary,
    VerifyStatus,
)
from lego_rl.provenance.records import TrajectoryStatus
from lego_rl.provenance.store import MemoryProvenanceStore
from lego_rl.sandbox.clean_room import CleanRoomCodingEnvironment
from lego_rl.sandbox.harbor import HarborTaskEnvironment
from lego_rl.sandbox.spi import LocalSubprocessSandboxProvider


def _b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


async def test_clean_room_skips_parquet_none_padded_files(tmp_path: Path) -> None:
    """Parquet union-schemas heterogeneous dicts with None; CleanRoom must ignore None entries."""
    provider = LocalSubprocessSandboxProvider(base_dir=tmp_path)
    env = CleanRoomCodingEnvironment(provider)

    task = TaskSpec(
        task_id="bugfix-parquet-none",
        domain="python_bugfix",
        prompt=[{"role": "user", "content": "Fix app.py"}],
        ground_truth={
            "hidden_tests": {
                "tests/test_hidden.py": _b64("import app\nassert app.add(2, 3) == 5\n"),
                "tests/other_task_test.py": None,
            },
            "test_command": "PYTHONPATH=. python3 tests/test_hidden.py",
        },
        metadata={
            "initial_files": {
                "app.py": "def add(a, b):\n    return a - b\n",
                "other_task.py": None,
                "conftest.py": None,  # Absent in this row -> MUST NOT whitelist conftest.py!
            },
            "setup_command": (
                "git init -q && git config user.email a@b.c && git config user.name a "
                "&& git add -A && git commit -q -m init"
            ),
        },
    )

    try:
        await env.reset(task)
        # Normal fix works even with None entries in initial_files & hidden_tests.
        step_res = await env.step(
            Action(
                raw_text="fix",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="bash",
                        arguments={"command": "python3 -c \"open('app.py','w').write('def add(a, b):\\n    return a + b\\n')\""},
                    )
                ],
                stop_reason="tool_calls",
            )
        )
        assert step_res.status == StepStatus.OK
        reward = await env.verify(TrajectorySummary(task_id=task.task_id))
        assert reward.status == VerifyStatus.OK
        assert reward.reward == 1.0
        assert reward.success is True
    finally:
        await env.close()

    # None-padded conftest.py in initial_files MUST NOT allow a patch creating conftest.py.
    env2 = CleanRoomCodingEnvironment(provider)
    try:
        await env2.reset(task)
        await env2.step(
            Action(
                raw_text="hijack",
                tool_calls=[
                    ToolCall(
                        id="c2",
                        name="bash",
                        arguments={"command": "echo 'x=1' > conftest.py && git add conftest.py"},
                    )
                ],
                stop_reason="tool_calls",
            )
        )
        # Use CleanRoomArtifactVerifier.verify_patch directly with a conftest.py diff
        bad_patch = (
            b"diff --git a/conftest.py b/conftest.py\n"
            b"new file mode 100644\n"
            b"--- /dev/null\n"
            b"+++ b/conftest.py\n"
            b"@@ -0,0 +1 @@\n"
            b"+x = 1\n"
        )
        res = await env2._verifier.verify_patch(task=task, patch_bytes=bad_patch)
        assert res.status == VerifyStatus.OK
        assert res.reward == 0.0
        assert res.diagnostics.get("stage") == "patch_policy"
    finally:
        await env2.close()


async def test_harbor_task_skips_parquet_none_hidden_tests(tmp_path: Path) -> None:
    provider = LocalSubprocessSandboxProvider(base_dir=tmp_path)
    env = HarborTaskEnvironment(provider)
    task = TaskSpec(
        task_id="harbor-none-test",
        domain="terminal_bench",
        prompt=[{"role": "user", "content": "Create answer.txt"}],
        ground_truth={
            "hidden_tests": {
                "tests/check.sh": _b64("grep -q '^42$' answer.txt\n"),
                "tests/absent_for_this_row.sh": None,
            },
            "test_command": "bash tests/check.sh",
        },
    )
    try:
        await env.reset(task)
        await env.step(
            Action(
                raw_text="write",
                tool_calls=[ToolCall(id="c1", name="bash", arguments={"command": "echo 42 > answer.txt"})],
                stop_reason="tool_calls",
            )
        )
        res = await env.verify(TrajectorySummary(task_id=task.task_id))
        assert res.status == VerifyStatus.OK
        assert res.reward == 1.0
    finally:
        await env.close()


@dataclass
class _FakeTokenOutput:
    token_ids: list[int]
    log_probs: list[float] | None = None
    stop_reason: str | None = "completed"
    extra_fields: dict[str, Any] = field(default_factory=dict)


class _AbortedLLMClient:
    def __init__(self, fail_times: int) -> None:
        self.calls = 0
        self.fail_times = fail_times

    async def generate(self, *, request_id: str, prompt_ids: list[int], sampling_params: dict[str, Any]):
        del request_id, prompt_ids, sampling_params
        self.calls += 1
        if self.calls <= self.fail_times:
            return _FakeTokenOutput(token_ids=[65, 66], log_probs=[-0.1, -0.2], stop_reason="aborted")
        return _FakeTokenOutput(token_ids=[65, 66], log_probs=[-0.1, -0.2], stop_reason="completed")


class _SimpleOkEnv(Environment):
    async def reset(self, task: TaskSpec, seed: int | None = None):
        del seed
        return Observation(messages=list(task.prompt)), []

    async def step(self, action: Action) -> StepResult:
        del action
        return StepResult(observation=Observation(messages=[]), done=True, status=StepStatus.OK)

    async def verify(self, trajectory_summary: TrajectorySummary) -> RewardResult:
        del trajectory_summary
        return RewardResult(reward=1.0, success=True, status=VerifyStatus.OK)

    async def close(self) -> None:
        pass


async def test_verl_policy_client_aborted_generation_becomes_infra_error_and_retries() -> None:
    tok = SimpleUTF8TokenBuilder()
    llm = _AbortedLLMClient(fail_times=1)
    client = VerlPolicyClient(llm, tok)

    # Direct call raises so EpisodeRunner classifies it as INFRA_ERROR (never reward=0.0).
    with pytest.raises(RuntimeError, match="aborted"):
        await client.sample_turn(SamplingRequest(request_id="r1", prompt_token_ids=[1, 2]), turn_index=0)

    # Full episode retry recovers cleanly once server stops aborting.
    llm2 = _AbortedLLMClient(fail_times=1)
    client2 = VerlPolicyClient(llm2, tok)
    store = MemoryProvenanceStore()
    runner = EpisodeRunner(client2, tok, provenance_store=store)
    task = TaskSpec(task_id="t-abort", prompt=[{"role": "user", "content": "hi"}])
    traj, _, reward = await runner.run_with_retries(
        initial_env=_SimpleOkEnv(),
        retry_env_supplier=lambda: _async_env(),
        task=task,
        config=EpisodeRunConfig(max_turns=2, infra_error_retries=1),
        group_id="g1",
        seed=0,
    )
    assert llm2.calls == 2
    assert traj.meta.status == TrajectoryStatus.COMPLETED
    assert reward is not None and reward.reward == 1.0


async def _async_env() -> Environment:
    return _SimpleOkEnv()


class _MultiTurnLoopEnv(Environment):
    async def reset(self, task: TaskSpec, seed: int | None = None):
        del seed
        return Observation(messages=list(task.prompt)), []

    async def step(self, action: Action) -> StepResult:
        del action
        return StepResult(
            observation=Observation(messages=[{"role": "user", "content": "next observation"}]),
            done=False,
            status=StepStatus.OK,
        )

    async def verify(self, trajectory_summary: TrajectorySummary) -> RewardResult:
        del trajectory_summary
        return RewardResult(reward=1.0, success=True, status=VerifyStatus.OK)

    async def close(self) -> None:
        pass


async def test_episode_runner_enforces_prompt_and_response_token_budgets() -> None:
    tok = SimpleUTF8TokenBuilder()
    seen_prompt_lens: list[int] = []

    def responder(req: SamplingRequest, turn: int) -> MockTurnScript:
        del turn
        seen_prompt_lens.append(len(req.prompt_token_ids))
        return MockTurnScript(text="0123456789")  # 10 bytes

    policy = MockPolicyClient(responder, tokenizer=tok)
    runner = EpisodeRunner(policy, tok)
    task = TaskSpec(task_id="t-budget", prompt=[{"role": "user", "content": "x" * 200}])

    traj, _, _ = await runner.run_once(
        env=_MultiTurnLoopEnv(),
        task=task,
        config=EpisodeRunConfig(
            max_turns=10,
            max_prompt_tokens=32,
            prompt_truncation="left",
            max_response_tokens=20,
        ),
        group_id="g-budget",
        seed=0,
    )
    assert seen_prompt_lens[0] == 32
    # Turn 0 generates 10 bytes + >10 obs bytes >= 20 -> stops immediately after turn 0!
    assert len(traj.turns) == 1
    assert traj.meta.status == TrajectoryStatus.TRUNCATED_LENGTH


class _AlwaysFailResetEnv(Environment):
    async def reset(self, task: TaskSpec, seed: int | None = None):
        del task, seed
        raise RuntimeError("boom-reset-parquet-none")

    async def step(self, action: Action) -> StepResult:
        raise AssertionError("unreachable")

    async def verify(self, trajectory_summary: TrajectorySummary) -> RewardResult:
        raise AssertionError("unreachable")

    async def close(self) -> None:
        pass


async def test_worker_logs_infra_error_details_on_prompt_failure(caplog: pytest.LogCaptureFixture) -> None:
    tok = SimpleUTF8TokenBuilder()
    policy = MockPolicyClient(lambda req, turn: MockTurnScript(text="ok"), tokenizer=tok)
    tq = InMemoryTransferQueueBackend()
    worker = LegoRolloutWorker(
        policy_client=policy,
        tokenizer=tok,
        tq_backend=tq,
        rollout_config=RolloutConfig(group_size=2, min_group_size=2, infra_error_retries=0),
        default_group_builder=DefaultEnvGroupBuilder(_AlwaysFailResetEnv),
    )

    with caplog.at_level(logging.WARNING, logger="lego_rl.adapters.verl.manager"):
        await worker.generate_sequences(
            [{"uid": "u-fail", "raw_prompt": [{"role": "user", "content": "hi"}], "global_steps": 0}]
        )
        await worker.wait_all()

    assert tq.tags["train"]["u-fail"]["status"] == "failure"
    assert any("boom-reset-parquet-none" in rec.message for rec in caplog.records)


async def test_worker_skips_empty_response_trajectories() -> None:
    tok = SimpleUTF8TokenBuilder()
    policy = MockPolicyClient(lambda req, turn: MockTurnScript(text=""), tokenizer=tok)
    tq = InMemoryTransferQueueBackend()
    worker = LegoRolloutWorker(
        policy_client=policy,
        tokenizer=tok,
        tq_backend=tq,
        rollout_config=RolloutConfig(group_size=1, min_group_size=1, max_turns=1),
        default_group_builder=DefaultEnvGroupBuilder(_SimpleOkEnv),
    )
    await worker.generate_sequences(
        [{"uid": "u-empty", "raw_prompt": [{"role": "user", "content": "hi"}], "global_steps": 0}]
    )
    await worker.wait_all()

    # Empty response must never be written without rm_scores; group becomes PROMPT_FAILURE.
    assert tq.tags["train"]["u-empty"]["status"] == "failure"
    assert "u-empty_0_0" not in tq.fields.get("train", {})


def test_factory_wires_token_budgets_and_val_logprobs_flags() -> None:
    cfg = {
        "data": {"max_prompt_length": 1536, "max_response_length": 2048, "truncation": "right"},
        "actor_rollout_ref": {
            "rollout": {
                "n": 4,
                "prompt_length": 1024,
                "response_length": 512,
                "temperature": 1.0,
                "val_kwargs": {"n": 1, "temperature": 0.0},
            }
        },
        "lego_rl": {"rollout": {"max_turns": 6}},
    }
    train_cfg, val_cfg = build_rollout_configs_from_verl_config(cfg)
    assert train_cfg.max_prompt_tokens == 1024
    assert train_cfg.max_response_tokens == 512
    assert train_cfg.prompt_truncation == "right"
    assert train_cfg.record_rollout_logprobs is True
    assert val_cfg.record_rollout_logprobs is False
    assert val_cfg.record_sampling_logprobs is False
    assert val_cfg.record_stability_info is False


async def test_local_sandbox_timeout_kills_process_group_without_pipe_deadlock(tmp_path: Path) -> None:
    """Child processes spawned by a timed-out shell command must not deadlock communicate()."""
    import time
    from lego_rl.sandbox.spi import SandboxSpec

    provider = LocalSubprocessSandboxProvider(base_dir=tmp_path)
    handle = await provider.acquire(SandboxSpec())
    try:
        t0 = time.monotonic()
        res = await provider.exec(handle, "sleep 30 & sleep 30", timeout_s=0.3)
        elapsed = time.monotonic() - t0
        assert res.timed_out is True
        assert elapsed < 3.0, f"exec() deadlocked on orphan child pipe ({elapsed:.2f}s)"
    finally:
        await provider.release(handle)


async def test_verl_policy_client_ignores_empty_logprobs_when_unrequested() -> None:
    """verl PartialRolloutLLMServerClient returns log_probs=[] when logprobs=False (e.g. val in separate_async)."""
    from types import SimpleNamespace
    from lego_rl.bridge.policy_client import SamplingRequest

    seen_params: list[dict[str, Any]] = []

    class _PartialRolloutFakeClient:
        async def generate(self, *, request_id: str, prompt_ids: list[int], sampling_params: dict[str, Any]) -> Any:
            del request_id, prompt_ids
            seen_params.append(dict(sampling_params))
            return SimpleNamespace(
                token_ids=[10, 20, 30],
                log_probs=[],  # PartialRolloutLLMServerClient initializes TokenOutput(log_probs=[])
                stop_reason="stop",
                extra_fields={"global_steps": 1, "min_global_steps": 1, "max_global_steps": 1},
            )

    class _FakeTok:
        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            del skip_special_tokens
            return f"toks:{ids}"

    client = VerlPolicyClient(_PartialRolloutFakeClient(), _FakeTok())
    out = await client.sample_turn(
        SamplingRequest(
            request_id="val-1",
            prompt_token_ids=[1, 2],
            record_rollout_logprobs=False,
            record_sampling_logprobs=False,
        ),
        turn_index=0,
    )
    assert out.record.rollout_logprobs is None
    assert out.record.gen_token_ids == [10, 20, 30]
    assert "logprobs" not in seen_params[0]


def _make_dummy_group_builder() -> Any:
    from lego_rl.env import CalculatorMathEnv, DefaultEnvGroupBuilder

    return DefaultEnvGroupBuilder(CalculatorMathEnv)


def test_factory_supports_custom_group_builder_type() -> None:
    """lego_rl.environment.type=custom_group resolves a custom EnvGroupBuilder factory."""
    from lego_rl.adapters.verl.factory import build_env_registry_from_lego_config
    from lego_rl.env import EnvGroupBuilder, TaskSpec

    registry, default_name = build_env_registry_from_lego_config(
        {
            "environment": {
                "type": "custom_group",
                "domain": "custom_grp",
                "factory": "tests.test_gpu_readiness_fixes._make_dummy_group_builder",
            }
        }
    )
    assert default_name == "custom_grp"
    builder = registry.resolve_group_builder(
        TaskSpec(task_id="t1", domain="custom_grp", prompt=[{"role": "user", "content": "hi"}])
    )
    assert isinstance(builder, EnvGroupBuilder)
