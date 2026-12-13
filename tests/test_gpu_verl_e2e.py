"""Lean real-GPU smoke tests for ``lego-rl`` + SGLang/vLLM + ``verl`` V1.

Follows the lightweight GPU testing pyramid of ``NeMo-Gym`` and ``uni-agent``:
all scheduling, TITO alignment, sandbox isolation, and ``tq_schema`` contracts
are verified in seconds by the pure-CPU unit suite, while this opt-in GPU smoke
suite runs in ~3-4 minutes to verify real SGLang / FSDP2 / ``TransferQueue`` wiring:

1. ``test_gpu_live_sglang_rollout_harness_and_judge``:
   Starts 1 standalone SGLang OpenAI server and exercises ``EvalRunner`` +
   ``OpenAIPolicyClient`` (multi-turn ``ToolEnvironment``), ``LocalHarnessProxy``
   (SSE streaming ``AgentHarness``), and ``LLMJudgeVerifier``.
2. ``test_gpu_verl_v1_multi_domain_smoke``:
   Runs a 2-step ``verl`` V1 ``separate_async`` GRPO smoke check mixing a
   multi-turn tool-using domain (``calculator_math``, ``max_turns=3``) and a
   single-turn tool-less domain (``deepcoder``, ``max_turns=1``) in the same
   batch, verifying TITO logprob alignment, ``TransferQueue`` delivery and a
   nonzero actor gradient on at least one step.

Opt-in invocation:
    LEGO_RL_RUN_GPU_TESTS=1 \\
    LEGO_RL_GPU_MODEL_PATH=/mdata/llm/models/Qwen3.5-2B \\
    pytest tests/test_gpu_verl_e2e.py -v -s
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

RUN_GPU = os.environ.get("LEGO_RL_RUN_GPU_TESTS") == "1"
pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not RUN_GPU, reason="Set LEGO_RL_RUN_GPU_TESTS=1 on a GPU node to run GPU smoke tests."),
]

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = os.environ.get("LEGO_RL_GPU_MODEL_PATH", "/mdata/llm/models/Qwen3.5-2B")
N_GPUS = int(os.environ.get("LEGO_RL_GPU_N_GPUS", "2"))
TRAINER_MODE = os.environ.get("LEGO_RL_GPU_TRAINER_MODE", "separate_async")
ACTOR_GPUS = int(os.environ.get("LEGO_RL_GPU_ACTOR_GPUS", str(max(1, N_GPUS // 2))))
ROLLOUT_GPUS = int(os.environ.get("LEGO_RL_GPU_ROLLOUT_GPUS", str(max(1, N_GPUS - ACTOR_GPUS))))
TRAIN_BATCH_SIZE = int(
    os.environ.get("LEGO_RL_GPU_TRAIN_BATCH_SIZE", "4" if (TRAINER_MODE == "separate_async" and ACTOR_GPUS == 1) else "8")
)
ROLLOUT_NAME = os.environ.get("LEGO_RL_GPU_ROLLOUT_NAME", "sglang")
TOOL_PARSER = os.environ.get("LEGO_RL_GPU_TOOL_PARSER", "qwen3_coder")
CASE_TIMEOUT_S = float(os.environ.get("LEGO_RL_GPU_TIMEOUT_S", "600"))

_STEP_LINE_RE = re.compile(r"\bstep:(\d+)\s+-\s+(.*)$")
_METRIC_KV_RE = re.compile(
    r"([a-zA-Z0-9_/@.-]+):(?:np\.(?:float|int)\d+\()?(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?|nan|inf|-inf)\)?",
    re.IGNORECASE,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _write_parquet(rows: list[dict[str, Any]], path: Path) -> Path:
    import pyarrow as pa
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), str(path))
    return path


def _parse_step_metrics(log_text: str) -> dict[int, dict[str, float]]:
    parsed: dict[int, dict[str, float]] = {}
    for line in log_text.splitlines():
        m = _STEP_LINE_RE.search(line)
        if not m:
            continue
        step = int(m.group(1))
        metrics: dict[str, float] = {}
        for km in _METRIC_KV_RE.finditer(m.group(2)):
            try:
                metrics[km.group(1)] = float(km.group(2))
            except ValueError:
                pass
        parsed.setdefault(step, {}).update(metrics)
    return parsed


def _assert_training_numerical_health(
    step_metrics: dict[int, dict[str, float]],
    *,
    expect_steps: tuple[int, ...] = (1, 2),
) -> None:
    """Check alignment and actor metrics in step_metrics for every step in expect_steps.

    Fail if all expected steps have zero gradient, even when losses are finite.
    """
    for step in expect_steps:
        assert step in step_metrics, f"Missing metrics for step {step}; parsed={sorted(step_metrics)}"
        m = step_metrics[step]
        staleness = m.get("training/off_policy/trajectory_staleness/mean", 0.0)
        pearson = m["training/rollout_actor_probs_pearson_corr"]
        probs_diff_mean = m["training/rollout_probs_diff_mean"]
        kl = m["rollout_corr/kl"]
        ppl_ratio = m["rollout_corr/ppl_ratio"]

        if staleness <= 0.0:
            assert probs_diff_mean < 0.02, f"step {step}: on-policy mean prob diff too high: {probs_diff_mean}"
            assert pearson >= 0.99 or (pearson >= 0.95 and probs_diff_mean < 0.005), (
                f"step {step}: on-policy pearson corr too low: {pearson} (diff={probs_diff_mean})"
            )
            assert abs(kl) < 0.05, f"step {step}: on-policy KL mismatch too high: {kl}"
            assert 0.98 <= ppl_ratio <= 1.02, f"step {step}: on-policy ppl_ratio drifted: {ppl_ratio}"
        else:
            assert probs_diff_mean < 0.05, f"step {step}: off-policy mean prob diff too high: {probs_diff_mean}"
            assert pearson >= 0.90 or (probs_diff_mean < 0.005 and abs(kl) < 0.01), (
                f"step {step}: off-policy pearson corr too low: {pearson} (diff={probs_diff_mean}, kl={kl})"
            )
            assert abs(kl) < 0.15, f"step {step}: off-policy KL drift too high: {kl}"
            assert 0.90 <= ppl_ratio <= 1.10, f"step {step}: off-policy ppl_ratio drifted: {ppl_ratio}"

        assert m.get("response/aborted_ratio", 0.0) == 0.0, f"step {step}: unexpected aborted responses"
        assert math.isfinite(m["actor/loss"]), f"step {step}: non-finite actor/loss"
        assert math.isfinite(m["actor/grad_norm"]), f"step {step}: non-finite actor/grad_norm"

    assert any(step_metrics[step]["actor/grad_norm"] > 0 for step in expect_steps), (
        "All actor gradients were zero. Check within-group reward variation and response masks."
    )


def test_gpu_live_sglang_rollout_harness_and_judge(tmp_path: Path) -> None:
    """Smoke 1: Standalone SGLang server exercising EvalRunner + LocalHarnessProxy + LLMJudgeVerifier."""
    from examples.environments.calculator_math.env import create_env as create_calc_env
    from examples.verifiers.llm_judge import LLMJudgeVerifier
    from lego_rl.bridge import (
        EvalRunner,
        GroupRolloutCoordinator,
        HarnessContext,
        HarnessEnvironment,
        OpenAIPolicyClient,
        RolloutConfig,
        SimpleUTF8TokenBuilder,
    )
    from lego_rl.env import (
        DefaultEnvGroupBuilder,
        RewardResult,
        TaskSpec,
        TrajectorySummary,
        VerifyContext,
        VerifyStatus,
    )

    port = _free_port()
    base_url = f"http://127.0.0.1:{port}/v1"
    health_url = f"http://127.0.0.1:{port}/health"
    log_path = tmp_path / "sglang_smoke.log"

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = "0"
    cmd = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        MODEL_PATH,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--mem-fraction-static",
        "0.6",
        "--tool-call-parser",
        TOOL_PARSER,
    ]
    with log_path.open("w", encoding="utf-8") as log_fh:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            deadline = time.monotonic() + 240.0
            ready = False
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-80:])
                    pytest.fail(f"SGLang server exited early (code={proc.returncode}):\n{tail}")
                try:
                    if httpx.get(health_url, timeout=2.0).status_code == 200:
                        ready = True
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(1.0)
            if not ready:
                tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-80:])
                pytest.fail(f"SGLang server did not become healthy in time:\n{tail}")

            async def _exercise_live_endpoints() -> tuple[Any, Any, Any, Any]:
                tokenizer = SimpleUTF8TokenBuilder()
                client = OpenAIPolicyClient(
                    model=MODEL_PATH,
                    api_key="EMPTY",
                    base_url=base_url,
                    default_sampling_params={"temperature": 0.0, "max_tokens": 512},
                )
                try:
                    coord = GroupRolloutCoordinator(policy_client=client, tokenizer=tokenizer)

                    # 1. Multi-turn ToolEnvironment rollout via EvalRunner
                    eval_runner = EvalRunner(coord, default_group_builder=DefaultEnvGroupBuilder(create_calc_env))
                    report = await eval_runner.evaluate(
                        [
                            TaskSpec(
                                task_id="calc-1",
                                domain="calculator_math",
                                prompt=[
                                    {
                                        "role": "user",
                                        "content": (
                                            "Use the `calculate` tool to compute 19 * 13, "
                                            "then reply with `ANSWER: <number>`."
                                        ),
                                    }
                                ],
                                ground_truth={"answer": 247},
                            )
                        ],
                        RolloutConfig(
                            group_size=1,
                            min_group_size=1,
                            max_turns=4,
                            record_rollout_logprobs=False,
                            record_sampling_logprobs=False,
                        ),
                    )

                    # 2. External AgentHarness speaking SSE over LocalHarnessProxy
                    class _SseHarness:
                        async def run(self, ctx: HarnessContext) -> RewardResult:
                            assert ctx.asgi_app is not None
                            transport = httpx.ASGITransport(app=ctx.asgi_app)
                            async with httpx.AsyncClient(transport=transport, base_url="http://harness.local") as http:
                                r = await http.post(
                                    f"/sessions/{ctx.session_id}/v1/chat/completions",
                                    json={
                                        "model": MODEL_PATH,
                                        "messages": list(ctx.task.prompt),
                                        "stream": True,
                                        "stream_options": {"include_usage": True},
                                        "tool_choice": "none",
                                    },
                                )
                                assert r.status_code == 200
                                chunks = [
                                    json.loads(ln[6:])
                                    for ln in r.text.splitlines()
                                    if ln.startswith("data: ") and ln[6:] != "[DONE]"
                                ]
                                text = "".join(
                                    (c["choices"][0]["delta"].get("content") or "")
                                    for c in chunks
                                    if c.get("choices")
                                )
                            ok = "42" in text
                            return RewardResult(reward=1.0 if ok else 0.0, success=ok)

                    harness_group = await coord.run_group(
                        TaskSpec(
                            task_id="harness-1",
                            domain="harness",
                            prompt=[{"role": "user", "content": "What is 6 * 7? Reply briefly with the number."}],
                        ),
                        DefaultEnvGroupBuilder(lambda: HarnessEnvironment(_SseHarness(), use_tcp_server=False)),
                        RolloutConfig(
                            group_size=1,
                            min_group_size=1,
                            max_turns=2,
                            record_rollout_logprobs=False,
                            record_sampling_logprobs=False,
                        ),
                    )
                finally:
                    await client.aclose()

                # 3. LLMJudgeVerifier (from examples.verifiers.llm_judge)
                async with LLMJudgeVerifier(
                    model=MODEL_PATH,
                    api_key="EMPTY",
                    base_url=base_url,
                    rubric=(
                        "Score 1.0 (passed=true) if the candidate's final numeric answer equals 247; "
                        "score 0.0 (passed=false) otherwise."
                    ),
                    temperature=0.0,
                    max_tokens=1024,
                ) as judge:
                    j_task = TaskSpec(
                        task_id="j-1",
                        prompt=[{"role": "user", "content": "What is 19 * 13?"}],
                        ground_truth={"answer": 247},
                    )
                    good = await judge.verify(
                        VerifyContext(
                            task=j_task,
                            summary=TrajectorySummary(task_id="j-1", final_text="ANSWER: 247", num_turns=1),
                        )
                    )
                    bad = await judge.verify(
                        VerifyContext(
                            task=j_task,
                            summary=TrajectorySummary(task_id="j-1", final_text="ANSWER: 999", num_turns=1),
                        )
                    )
                return report, harness_group, good, bad

            report, harness_group, good, bad = asyncio.run(_exercise_live_endpoints())
        finally:
            for sig, wait_s in ((signal.SIGTERM, 15), (signal.SIGKILL, 10)):
                if proc.poll() is not None:
                    break
                try:
                    os.killpg(proc.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    proc.wait(timeout=wait_s)
                except subprocess.TimeoutExpired:
                    continue

    assert report.valid_groups == 1 and report.dropped_infra_errors == 0
    assert report.avg_turns > 1.0, f"Expected multi-turn tool use, got avg_turns={report.avg_turns}"
    assert report.metrics.get("reward/mean", 0.0) == 1.0

    assert harness_group.is_valid_group is True
    assert harness_group.group.trajectories[0].reward == 1.0

    assert good.status == VerifyStatus.OK and good.reward >= 0.7 and good.success is True
    assert bad.status == VerifyStatus.OK and bad.reward <= 0.4 and bad.success is False


def test_gpu_verl_v1_multi_domain_smoke(tmp_path: Path) -> None:
    """Run two mixed-domain GRPO steps and check the training log saved under tmp_path."""
    base_rows = [
        {
            "data_source": "calculator_math",
            "prompt": [
                {
                    "role": "user",
                    "content": (
                        "Use the `calculate` tool to evaluate `(29 * 17) + 11`, "
                        "then respond with `ANSWER: <number>`."
                    ),
                }
            ],
            "reward_model": {"ground_truth": {"answer": 504}},
            "extra_info": {"task_id": "calc-0"},
        },
        {
            "data_source": "deepcoder",
            "prompt": [
                {
                    "role": "user",
                    "content": (
                        "Write a Python 3 program that reads two space-separated integers `a` and `b` "
                        "from standard input and prints `a + b`. Wrap your solution in a ```python ... ``` block."
                    ),
                }
            ],
            "reward_model": {
                "ground_truth": {
                    "tests_json": json.dumps(
                        {
                            "mode": "stdio",
                            "cases": [
                                {"input": "3 5\n", "output": "8\n"},
                                {"input": "-10 25\n", "output": "15\n"},
                            ],
                        }
                    ),
                }
            },
            "extra_info": {"task_id": "dc-0"},
        },
    ]
    train_rows = []
    for idx in range(TRAIN_BATCH_SIZE * 2):
        row = dict(base_rows[idx % len(base_rows)])
        row["extra_info"] = {"task_id": f"train-{idx:03d}"}
        train_rows.append(row)

    train_pq = _write_parquet(train_rows, tmp_path / "train.parquet")
    val_pq = _write_parquet(base_rows, tmp_path / "val.parquet")

    py = sys.executable
    env = dict(os.environ)
    env.pop("MASTER_PORT", None)
    env["RAY_USAGE_STATS_ENABLED"] = "0"
    env["HYDRA_FULL_ERROR"] = "1"
    pythonpath_parts = [str(tmp_path), str(REPO_ROOT / "src"), str(REPO_ROOT), str(REPO_ROOT / "tests")]
    if env.get("PYTHONPATH"):
        pythonpath_parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = ":".join(pythonpath_parts)

    if TRAINER_MODE == "separate_async":
        mode_overrides = [
            "actor_rollout_ref.hybrid_engine=False",
            "actor_rollout_ref.rollout.mode=async",
            "actor_rollout_ref.rollout.nnodes=1",
            f"actor_rollout_ref.rollout.n_gpus_per_node={ROLLOUT_GPUS}",
            "actor_rollout_ref.rollout.gpu_memory_utilization=0.70",
            "actor_rollout_ref.rollout.checkpoint_engine.backend=nccl",
            "data.gen_batch_size=1",
            "trainer.use_v1=True",
            "trainer.v1.trainer_mode=separate_async",
            "trainer.v1.separate_async.parameter_sync_step=1",
            "trainer.v1.separate_async.watermark_batches=1",
            "trainer.v1.separate_async.max_outstanding_batches=2",
            "trainer.v1.separate_async.hybrid_rollout.enable_switch=False",
            f"trainer.n_gpus_per_node={ACTOR_GPUS}",
        ]
        if ACTOR_GPUS <= 2:
            mode_overrides.append("actor_rollout_ref.actor.fsdp_config.offload_policy=True")
    else:
        mode_overrides = [
            "actor_rollout_ref.rollout.gpu_memory_utilization=0.45",
            f"trainer.n_gpus_per_node={N_GPUS}",
        ]

    cmd = [
        py,
        "-m",
        "verl.trainer.main_ppo",
        "algorithm.adv_estimator=grpo",
        "algorithm.use_kl_in_reward=False",
        f"data.train_files=['{train_pq}']",
        f"data.val_files=['{val_pq}']",
        f"data.train_batch_size={TRAIN_BATCH_SIZE}",
        "data.max_prompt_length=1024",
        "data.max_response_length=1024",
        "data.return_raw_chat=True",
        "data.truncation=left",
        "data.dataloader_num_workers=0",
        f"actor_rollout_ref.model.path={MODEL_PATH}",
        "actor_rollout_ref.model.use_remove_padding=True",
        "actor_rollout_ref.model.enable_gradient_checkpointing=True",
        "actor_rollout_ref.actor.strategy=fsdp2",
        "actor_rollout_ref.actor.use_torch_compile=False",
        "actor_rollout_ref.actor.optim.lr=1e-6",
        f"actor_rollout_ref.actor.ppo_mini_batch_size={TRAIN_BATCH_SIZE}",
        "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1",
        "actor_rollout_ref.actor.use_dynamic_bsz=False",
        "actor_rollout_ref.actor.fsdp_config.param_offload=True",
        "actor_rollout_ref.actor.fsdp_config.optimizer_offload=True",
        "actor_rollout_ref.actor.fsdp_config.reshard_after_forward=True",
        f"actor_rollout_ref.rollout.name={ROLLOUT_NAME}",
        "actor_rollout_ref.rollout.tensor_model_parallel_size=1",
        "actor_rollout_ref.rollout.n=2",
        "actor_rollout_ref.rollout.prompt_length=1024",
        "actor_rollout_ref.rollout.response_length=1024",
        "actor_rollout_ref.rollout.max_model_len=2048",
        "actor_rollout_ref.rollout.temperature=1.0",
        "actor_rollout_ref.rollout.top_p=1.0",
        "actor_rollout_ref.rollout.top_k=-1",
        "actor_rollout_ref.rollout.calculate_log_probs=True",
        "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=False",
        "actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1",
        "actor_rollout_ref.rollout.val_kwargs.n=1",
        "actor_rollout_ref.rollout.val_kwargs.temperature=0.0",
        "actor_rollout_ref.rollout.agent.num_workers=2",
        "++actor_rollout_ref.rollout.agent.agent_loop_manager_class=lego_rl.adapters.verl.manager.LegoAgentLoopManager",
        "transfer_queue.enable=True",
        "transfer_queue.backend.SimpleStorage.total_storage_size=100000",
        f"ray_kwargs.ray_init.runtime_env.py_executable={py}",
        f"++ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH={env['PYTHONPATH']}",
        f"++ray_kwargs.ray_init.runtime_env.env_vars.LD_LIBRARY_PATH={env.get('LD_LIBRARY_PATH', '')}",
        '++ray_kwargs.ray_init.runtime_env.env_vars.TVM_FFI_DISABLE_TORCH_C_DLPACK="1"',
        "trainer.nnodes=1",
        "trainer.total_epochs=1",
        "trainer.val_before_train=True",
        "trainer.test_freq=2",
        "trainer.save_freq=-1",
        'trainer.logger=["console"]',
        "trainer.project_name=lego_rl_gpu_smoke",
        "trainer.experiment_name=verl_v1_multi_domain_smoke",
        f"++lego_rl.tool_parser={TOOL_PARSER}",
        "++lego_rl.rollout.max_turns=3",
        "++lego_rl.environments.calculator_math.factory=examples.environments.calculator_math.env:create_env",
        "++lego_rl.environments.calculator_math.rollout.max_turns=3",
        "++lego_rl.environments.deepcoder.factory=gpu_smoke_env:ConciseDeepCoder",
        "++lego_rl.environments.deepcoder.rollout.max_turns=1",
        *mode_overrides,
    ]

    log_path = tmp_path / "verl_v1_multi_domain_smoke.log"
    try:
        with log_path.open("w", encoding="utf-8") as log_fh:
            proc = subprocess.run(
                cmd,
                cwd=str(tmp_path),
                env=env,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                timeout=CASE_TIMEOUT_S,
                check=False,
            )
    finally:
        subprocess.run(
            [py, "-m", "ray.scripts.scripts", "stop", "--force"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )

    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        tail = "\n".join(log_text.splitlines()[-100:])
        pytest.fail(f"verl_v1_multi_domain_smoke failed (exit {proc.returncode}, log {log_path}):\n{tail}")

    step_metrics = _parse_step_metrics(log_text)
    _assert_training_numerical_health(step_metrics, expect_steps=(1, 2))
    assert any(step_metrics[s].get("num_turns/mean", 1.0) > 1.0 for s in (1, 2)), (
        f"Expected multi-turn tool rollouts on calculator_math, got {step_metrics}"
    )
    assert "val-core/calculator_math/reward/mean@1" in log_text
    assert "val-core/deepcoder/reward/mean@1" in log_text
