"""End-to-end GPU integration tests against real ``verl`` V1 + SGLang/vLLM + FSDP2.

Opt-in only (skipped during default pure-CPU ``uv run pytest``):
    LEGO_RL_RUN_GPU_TESTS=1 \\
    LEGO_RL_GPU_MODEL_PATH=/mdata/llm/models/Qwen3.5-2B \\
    pytest tests/test_gpu_verl_e2e.py -v -s

Environment variables:
    LEGO_RL_RUN_GPU_TESTS     : Set to "1" to enable GPU tests.
    LEGO_RL_GPU_MODEL_PATH    : Local HF model directory (default: /mdata/llm/models/Qwen3.5-2B).
    LEGO_RL_GPU_N_GPUS        : Total GPUs available on node (default: 2).
    LEGO_RL_GPU_TRAINER_MODE  : "separate_async" (default) or "sync".
    LEGO_RL_GPU_ACTOR_GPUS    : Actor GPUs in separate_async mode (default: N_GPUS // 2).
    LEGO_RL_GPU_ROLLOUT_GPUS  : Rollout GPUs in separate_async mode (default: N_GPUS - ACTOR_GPUS).
    LEGO_RL_GPU_ROLLOUT_NAME  : "sglang" (default) or "vllm".
    LEGO_RL_GPU_TOOL_PARSER   : verl ToolParser name (default: qwen3_coder).
    LEGO_RL_GPU_TIMEOUT_S     : Per-case subprocess timeout seconds (default: 600).
"""

from __future__ import annotations

import base64
import json
import math
import os
import re
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest

RUN_GPU = os.environ.get("LEGO_RL_RUN_GPU_TESTS") == "1"
pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not RUN_GPU, reason="Set LEGO_RL_RUN_GPU_TESTS=1 on a GPU node to run verl GPU e2e tests."),
]

REPO_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = os.environ.get("LEGO_RL_GPU_MODEL_PATH", "/mdata/llm/models/Qwen3.5-2B")
_DEFAULT_MEGATRON_MODEL = "/mdata/llm/models/Qwen3-1.7B"
MEGATRON_MODEL_PATH = os.environ.get(
    "LEGO_RL_GPU_MEGATRON_MODEL_PATH",
    _DEFAULT_MEGATRON_MODEL if Path(_DEFAULT_MEGATRON_MODEL).exists() else MODEL_PATH,
)
N_GPUS = int(os.environ.get("LEGO_RL_GPU_N_GPUS", "2"))
TRAINER_MODE = os.environ.get("LEGO_RL_GPU_TRAINER_MODE", "separate_async")
ACTOR_GPUS = int(os.environ.get("LEGO_RL_GPU_ACTOR_GPUS", str(max(1, N_GPUS // 2))))
ROLLOUT_GPUS = int(os.environ.get("LEGO_RL_GPU_ROLLOUT_GPUS", str(max(1, N_GPUS - ACTOR_GPUS))))
TRAIN_BATCH_SIZE = int(
    os.environ.get("LEGO_RL_GPU_TRAIN_BATCH_SIZE", "4" if (TRAINER_MODE == "separate_async" and ACTOR_GPUS == 1) else "8")
)
TRAIN_ROWS = TRAIN_BATCH_SIZE * 2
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


def _repeat_rows(rows: list[dict[str, Any]], count: int, *, prefix: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idx in range(count):
        base = rows[idx % len(rows)]
        item = {**base}
        extra = dict(base.get("extra_info") or {})
        extra["task_id"] = f"{prefix}-{idx:03d}"
        item["extra_info"] = extra
        out.append(item)
    return out


def _parse_step_metrics(log_text: str) -> dict[int, dict[str, float]]:
    parsed: dict[int, dict[str, float]] = {}
    for line in log_text.splitlines():
        m = _STEP_LINE_RE.search(line)
        if not m:
            continue
        step = int(m.group(1))
        metrics: dict[str, float] = {}
        for km in _METRIC_KV_RE.finditer(m.group(2)):
            key, val_s = km.group(1), km.group(2)
            try:
                metrics[key] = float(val_s)
            except ValueError:
                pass
        parsed.setdefault(step, {}).update(metrics)
    return parsed


def _assert_training_numerical_health(
    step_metrics: dict[int, dict[str, float]],
    *,
    expect_steps: tuple[int, ...] = (1, 2),
    expect_multi_turn: bool = False,
) -> None:
    """Verify training-correctness invariants (TITO logprob alignment, masks, loss/grad finiteness)."""
    for step in expect_steps:
        assert step in step_metrics, f"Missing metrics for step {step}; parsed steps={sorted(step_metrics)}"
        m = step_metrics[step]

        # 1. Exact TITO + response_mask + rollout_log_probs numerical alignment with FSDP2 learner.
        # On staleness == 0 (on-policy), rollout and learner share identical weights so bounds are tight.
        # On staleness > 0 (separate_async off-policy after a real gradient update), allow bounded policy drift.
        staleness = m.get("training/off_policy/trajectory_staleness/mean", 0.0)
        pearson = m["training/rollout_actor_probs_pearson_corr"]
        probs_diff_mean = m["training/rollout_probs_diff_mean"]
        kl = m["rollout_corr/kl"]
        ppl_ratio = m["rollout_corr/ppl_ratio"]
        if staleness <= 0.0:
            assert probs_diff_mean < 0.02, f"step {step}: on-policy mean prob diff too high: {probs_diff_mean}"
            # On near-deterministic low-entropy batches (e.g. entropy < 0.01, ppl ~ 1.0005),
            # Var(p) in Pearson's denominator is tiny so bf16 noise ~1e-4 can slightly lower r;
            # require r >= 0.99 normally, or r >= 0.95 when mean prob diff is already < 0.005.
            assert pearson >= 0.99 or (pearson >= 0.95 and probs_diff_mean < 0.005), (
                f"step {step}: on-policy prob pearson corr too low: {pearson} "
                f"(probs_diff_mean={probs_diff_mean})"
            )
            assert abs(kl) < 0.05, f"step {step}: on-policy KL mismatch too high: {kl}"
            assert 0.98 <= ppl_ratio <= 1.02, f"step {step}: on-policy ppl_ratio drifted: {ppl_ratio}"
        else:
            assert probs_diff_mean < 0.05, f"step {step}: off-policy mean prob diff too high: {probs_diff_mean}"
            # On near-deterministic off-policy batches (e.g. entropy < 0.005, training_ppl ~ 1.0001),
            # Var(p_train) is ~1e-7 so tiny off-policy updates lower Pearson r even when probs match to <0.1%.
            assert pearson >= 0.90 or (probs_diff_mean < 0.005 and abs(kl) < 0.01), (
                f"step {step}: off-policy prob pearson corr too low: {pearson} "
                f"(probs_diff_mean={probs_diff_mean}, kl={kl})"
            )
            assert abs(kl) < 0.15, f"step {step}: off-policy KL drift too high: {kl}"
            assert 0.90 <= ppl_ratio <= 1.10, f"step {step}: off-policy ppl_ratio drifted: {ppl_ratio}"
        assert m.get("response/aborted_ratio", 0.0) == 0.0, f"step {step}: unexpected aborted responses"

        # 2. Training loss and gradient norms must be finite.
        assert math.isfinite(m["actor/loss"]), f"step {step}: non-finite actor/loss={m['actor/loss']}"
        assert math.isfinite(m["actor/grad_norm"]), f"step {step}: non-finite actor/grad_norm={m['actor/grad_norm']}"

        # 3. Policy-version span & multi-turn verification.
        spans = m["training/off_policy/trajectory_spans/mean"]
        if TRAINER_MODE == "sync":
            assert spans == pytest.approx(1.0), (
                f"step {step}: unexpected policy-version span in sync mode (trajectory_spans={spans})"
            )
        else:
            assert spans >= 1.0, f"step {step}: invalid trajectory_spans={spans}"
        if expect_multi_turn:
            assert m["num_turns/mean"] > 1.0, f"step {step}: expected multi-turn rollout, got num_turns={m['num_turns/mean']}"


def _run_verl_case(
    tmp_path: Path,
    *,
    name: str,
    train_parquet: Path,
    val_parquet: Path,
    extra_overrides: list[str],
    max_prompt_length: int = 1024,
    max_response_length: int = 1024,
    max_model_len: int = 2048,
    train_batch_size: int = TRAIN_BATCH_SIZE,
    group_size: int = 4,
    val_before_train: bool = True,
    model_engine: str = "fsdp2",
    model_path: str = MODEL_PATH,
) -> tuple[dict[int, dict[str, float]], str]:
    py = sys.executable
    env = dict(os.environ)
    env.pop("MASTER_PORT", None)
    env["RAY_USAGE_STATS_ENABLED"] = "0"
    env["HYDRA_FULL_ERROR"] = "1"
    pythonpath_parts = [str(tmp_path), str(REPO_ROOT / "src"), str(REPO_ROOT)]
    if env.get("PYTHONPATH"):
        pythonpath_parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = ":".join(pythonpath_parts)

    mode_overrides: list[str]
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
        if model_engine == "fsdp2" and ACTOR_GPUS <= 2:
            # 1-2x 32GB Actor GPU holding unsharded 2B fp32 AdamW states needs FSDP2 CPUOffloadPolicy.
            # Keep use_dynamic_bsz=False + micro_batch_size_per_gpu=1 so Qwen3.5 GatedDeltaNet stays
            # exact even on verl commits prior to supports_packed_cu_seqlens().
            mode_overrides.append("actor_rollout_ref.actor.fsdp_config.offload_policy=True")
    else:
        mode_overrides = [
            "actor_rollout_ref.rollout.gpu_memory_utilization=0.45",
            f"trainer.n_gpus_per_node={N_GPUS}",
        ]

    if model_engine == "megatron":
        engine_prefix = ["model_engine=megatron"]
        engine_overrides = [
            "actor_rollout_ref.actor.strategy=megatron",
            "actor_rollout_ref.actor.use_torch_compile=False",
            "actor_rollout_ref.actor.optim.lr=1e-6",
            f"actor_rollout_ref.actor.ppo_mini_batch_size={train_batch_size}",
            "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1",
            "actor_rollout_ref.actor.use_dynamic_bsz=False",
            "actor_rollout_ref.actor.megatron.tensor_model_parallel_size=1",
            "actor_rollout_ref.actor.megatron.pipeline_model_parallel_size=1",
            "actor_rollout_ref.actor.megatron.context_parallel_size=1",
            "actor_rollout_ref.actor.megatron.expert_model_parallel_size=1",
            "actor_rollout_ref.actor.megatron.sequence_parallel=False",
            "actor_rollout_ref.actor.megatron.use_mbridge=True",
            "actor_rollout_ref.actor.megatron.use_distributed_optimizer=True",
            "actor_rollout_ref.actor.megatron.param_offload=True",
            "actor_rollout_ref.actor.megatron.optimizer_offload=True",
            "actor_rollout_ref.actor.megatron.override_transformer_config.attention_backend=flash",
            "actor_rollout_ref.actor.megatron.override_transformer_config.recompute_granularity=full",
            "actor_rollout_ref.actor.megatron.override_transformer_config.recompute_method=uniform",
            "actor_rollout_ref.actor.megatron.override_transformer_config.recompute_num_layers=1",
            '++ray_kwargs.ray_init.runtime_env.env_vars.NVTE_FLASH_ATTN="1"',
            '++ray_kwargs.ray_init.runtime_env.env_vars.NVTE_FUSED_ATTN="0"',
            '++ray_kwargs.ray_init.runtime_env.env_vars.NVTE_UNFUSED_ATTN="0"',
        ]
        if ACTOR_GPUS <= 2:
            # 1-2x 32GB Actor GPU holding unsharded 1.7B Megatron fp32 Adam states is ~48 MiB over 31.3 GiB;
            # use Megatron's native precision-aware optimizer (bf16 moments + main grads) to save ~10 GiB.
            engine_overrides.extend(
                [
                    "actor_rollout_ref.actor.optim.use_precision_aware_optimizer=True",
                    "actor_rollout_ref.actor.optim.main_grads_dtype=bf16",
                    "actor_rollout_ref.actor.optim.exp_avg_dtype=bf16",
                    "actor_rollout_ref.actor.optim.exp_avg_sq_dtype=bf16",
                ]
            )
    else:
        engine_prefix = []
        engine_overrides = [
            "actor_rollout_ref.model.use_remove_padding=True",
            "actor_rollout_ref.model.enable_gradient_checkpointing=True",
            "actor_rollout_ref.actor.strategy=fsdp2",
            "actor_rollout_ref.actor.use_torch_compile=False",
            "actor_rollout_ref.actor.optim.lr=1e-6",
            f"actor_rollout_ref.actor.ppo_mini_batch_size={train_batch_size}",
            "actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1",
            "actor_rollout_ref.actor.use_dynamic_bsz=False",
            "actor_rollout_ref.actor.fsdp_config.param_offload=True",
            "actor_rollout_ref.actor.fsdp_config.optimizer_offload=True",
            "actor_rollout_ref.actor.fsdp_config.reshard_after_forward=True",
        ]

    cmd = [
        py,
        "-m",
        "verl.trainer.main_ppo",
        *engine_prefix,
        "algorithm.adv_estimator=grpo",
        "algorithm.use_kl_in_reward=False",
        f"data.train_files=['{train_parquet}']",
        f"data.val_files=['{val_parquet}']",
        f"data.train_batch_size={train_batch_size}",
        f"data.max_prompt_length={max_prompt_length}",
        f"data.max_response_length={max_response_length}",
        "data.return_raw_chat=True",
        "data.truncation=left",
        "data.dataloader_num_workers=0",
        f"actor_rollout_ref.model.path={model_path}",
        *engine_overrides,
        f"actor_rollout_ref.rollout.name={ROLLOUT_NAME}",
        "actor_rollout_ref.rollout.tensor_model_parallel_size=1",
        f"actor_rollout_ref.rollout.n={group_size}",
        f"actor_rollout_ref.rollout.prompt_length={max_prompt_length}",
        f"actor_rollout_ref.rollout.response_length={max_response_length}",
        f"actor_rollout_ref.rollout.max_model_len={max_model_len}",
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
        f"trainer.val_before_train={'True' if val_before_train else 'False'}",
        "trainer.test_freq=2",
        "trainer.save_freq=-1",
        'trainer.logger=["console"]',
        "trainer.project_name=lego_rl_gpu_pytest",
        f"trainer.experiment_name={name}",
        *mode_overrides,
        *extra_overrides,
    ]

    log_path = tmp_path / f"{name}.log"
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
        pytest.fail(f"{name} failed with exit code {proc.returncode} (log: {log_path}):\n{tail}")
    return _parse_step_metrics(log_text), log_text


@contextmanager
def _background_http_server(
    tmp_path: Path,
    *,
    script_code: str,
    health_url: str,
    startup_timeout_s: float = 30.0,
) -> Iterator[subprocess.Popen[str]]:
    script_path = tmp_path / f"srv_{_free_port()}.py"
    script_path.write_text(script_code, encoding="utf-8")
    env = dict(os.environ)
    pythonpath_parts = [str(tmp_path), str(REPO_ROOT / "src"), str(REPO_ROOT)]
    if env.get("PYTHONPATH"):
        pythonpath_parts.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = ":".join(pythonpath_parts)
    log_path = script_path.with_suffix(".log")
    log_fh = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, str(script_path)],
        env=env,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        deadline = time.monotonic() + startup_timeout_s
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                log_fh.close()
                raise RuntimeError(f"Background server exited early:\n{log_path.read_text()}")
            try:
                resp = httpx.get(health_url, timeout=2.0)
                if resp.status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(0.3)
        else:
            raise TimeoutError(f"Server at {health_url} did not become ready within {startup_timeout_s}s.")
        yield proc
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)
        log_fh.close()


def _bugfix_heterogeneous_rows() -> list[dict[str, Any]]:
    from examples.environments.python_bugfix.env import load_tasks as load_bugfix_tasks

    rows: list[dict[str, Any]] = []
    for task in load_bugfix_tasks():
        rows.append(
            {
                "data_source": task.domain,
                "prompt": list(task.prompt),
                "ability": "code",
                "reward_model": {"style": "rule", "ground_truth": dict(task.ground_truth)},
                "extra_info": {"task_id": task.task_id, "domain": task.domain, **dict(task.metadata)},
            }
        )
    return rows


def test_gpu_deepcoder_single_turn_local(tmp_path: Path) -> None:
    """Case 1: Single-turn custom DeepCoderEnv + local sandbox + real reward/gradient updates."""
    from examples.environments.deepcoder.prepare_data import _smoke_rows

    base = _smoke_rows()
    train_pq = _write_parquet(_repeat_rows(base, TRAIN_ROWS, prefix="dc-tr"), tmp_path / "dc_train.parquet")
    val_pq = _write_parquet(_repeat_rows(base, 4, prefix="dc-va"), tmp_path / "dc_val.parquet")

    metrics, _ = _run_verl_case(
        tmp_path,
        name="gpu_deepcoder_local",
        train_parquet=train_pq,
        val_parquet=val_pq,
        extra_overrides=[
            "+lego_rl.tool_parser=null",
            "+lego_rl.environment.type=custom",
            "+lego_rl.environment.domain=deepcoder",
            "+lego_rl.environment.factory=examples.environments.deepcoder.env.create_env",
            "+lego_rl.sandbox.provider=local",
            "+lego_rl.rollout.group_size=4",
            "+lego_rl.rollout.min_group_size=2",
            "+lego_rl.rollout.max_turns=1",
        ],
    )
    _assert_training_numerical_health(metrics, expect_steps=(1, 2), expect_multi_turn=False)
    assert metrics[0]["val-core/deepcoder/reward/mean@1"] > 0.0
    assert metrics[1]["critic/score/mean"] > 0.0


def test_gpu_clean_room_bugfix_heterogeneous_parquet(tmp_path: Path) -> None:
    """Case 2: Multi-turn CleanRoomCodingEnvironment on heterogeneous 3-task Parquet (None-padded structs)."""
    base = _bugfix_heterogeneous_rows()
    train_pq = _write_parquet(_repeat_rows(base, TRAIN_ROWS, prefix="bf-tr"), tmp_path / "bf_train.parquet")
    val_pq = _write_parquet(_repeat_rows(base, 3, prefix="bf-va"), tmp_path / "bf_val.parquet")

    metrics, _ = _run_verl_case(
        tmp_path,
        name="gpu_clean_room_heterogeneous",
        train_parquet=train_pq,
        val_parquet=val_pq,
        max_prompt_length=1536,
        max_response_length=2048,
        max_model_len=4096,
        extra_overrides=[
            f"+lego_rl.tool_parser={TOOL_PARSER}",
            "+lego_rl.environment.type=clean_room_coding",
            "+lego_rl.environment.domain=python_bugfix",
            "+lego_rl.environment.exec_timeout_s=20.0",
            "+lego_rl.sandbox.provider=local",
            "+lego_rl.rollout.group_size=4",
            "+lego_rl.rollout.min_group_size=2",
            "+lego_rl.rollout.max_turns=4",
        ],
    )
    _assert_training_numerical_health(metrics, expect_steps=(1, 2), expect_multi_turn=True)
    assert metrics[0]["val-aux/python_bugfix/patch_apply/mean@1"] == pytest.approx(1.0)


def test_gpu_harbor_task_post_rollout_injection(tmp_path: Path) -> None:
    """Case 3: Multi-turn HarborTaskEnvironment (Post-Rollout Test Injection) + local sandbox."""
    b64_check = base64.b64encode(b"grep -q 'hello-harbor' result.txt\n").decode("ascii")
    b64_check2 = base64.b64encode(b"grep -q '42' answer.txt\n").decode("ascii")
    rows = [
        {
            "data_source": "terminal_bench",
            "prompt": [
                {
                    "role": "user",
                    "content": (
                        "Use the `bash` tool to create a file named `result.txt` containing the exact "
                        "string `hello-harbor`, verify it with `cat result.txt`, then reply `Done.` without tool calls."
                    ),
                }
            ],
            "ability": "terminal",
            "reward_model": {
                "style": "rule",
                "ground_truth": {
                    "hidden_tests": {"tests/check_hello.sh": b64_check},
                    "test_command": "bash tests/check_hello.sh",
                },
            },
            "extra_info": {"task_id": "harbor-hello", "domain": "terminal_bench"},
        },
        {
            "data_source": "terminal_bench",
            "prompt": [
                {
                    "role": "user",
                    "content": (
                        "Use the `bash` tool to write `42` into `answer.txt`, verify it, "
                        "then reply `Done.` without tool calls."
                    ),
                }
            ],
            "ability": "terminal",
            "reward_model": {
                "style": "rule",
                "ground_truth": {
                    "hidden_tests": {"tests/check_42.sh": b64_check2},
                    "test_command": "bash tests/check_42.sh",
                },
            },
            "extra_info": {"task_id": "harbor-42", "domain": "terminal_bench"},
        },
    ]
    train_pq = _write_parquet(_repeat_rows(rows, TRAIN_ROWS, prefix="hb-tr"), tmp_path / "hb_train.parquet")
    val_pq = _write_parquet(_repeat_rows(rows, 4, prefix="hb-va"), tmp_path / "hb_val.parquet")

    metrics, _ = _run_verl_case(
        tmp_path,
        name="gpu_harbor_task",
        train_parquet=train_pq,
        val_parquet=val_pq,
        max_prompt_length=1024,
        max_response_length=1536,
        max_model_len=3072,
        extra_overrides=[
            f"+lego_rl.tool_parser={TOOL_PARSER}",
            "+lego_rl.environment.type=harbor_task",
            "+lego_rl.environment.domain=terminal_bench",
            "+lego_rl.environment.exec_timeout_s=20.0",
            "+lego_rl.environment.verify_timeout_s=30.0",
            "+lego_rl.sandbox.provider=local",
            "+lego_rl.rollout.group_size=4",
            "+lego_rl.rollout.min_group_size=2",
            "+lego_rl.rollout.max_turns=4",
        ],
    )
    _assert_training_numerical_health(metrics, expect_steps=(1, 2), expect_multi_turn=True)
    assert metrics[0]["val-core/terminal_bench/reward/mean@1"] > 0.0
    assert metrics[1]["critic/score/mean"] > 0.0


def test_gpu_external_harness_sse_clean_room(tmp_path: Path) -> None:
    """Case 4: External black-box Agent Harness (type=harness + LocalHarnessProxy TCP SSE + Clean-Room)."""
    base = _bugfix_heterogeneous_rows()
    for row in base:
        row["data_source"] = "harness_coding"
        row["extra_info"]["domain"] = "harness_coding"
    train_pq = _write_parquet(_repeat_rows(base, TRAIN_ROWS, prefix="hr-tr"), tmp_path / "hr_train.parquet")
    val_pq = _write_parquet(_repeat_rows(base, 3, prefix="hr-va"), tmp_path / "hr_val.parquet")

    metrics, _ = _run_verl_case(
        tmp_path,
        name="gpu_external_harness_sse",
        train_parquet=train_pq,
        val_parquet=val_pq,
        max_prompt_length=1536,
        max_response_length=2048,
        max_model_len=4096,
        extra_overrides=[
            f"+lego_rl.tool_parser={TOOL_PARSER}",
            "+lego_rl.environment.type=harness",
            "+lego_rl.environment.domain=harness_coding",
            "+lego_rl.environment.harness=examples.environments.harness_coding.harness.create_harness",
            "+lego_rl.environment.enforce_sampling_params=true",
            "+lego_rl.environment.use_tcp_server=true",
            "+lego_rl.sandbox.provider=local",
            "+lego_rl.rollout.group_size=4",
            "+lego_rl.rollout.min_group_size=2",
            "+lego_rl.rollout.max_turns=4",
        ],
    )
    _assert_training_numerical_health(metrics, expect_steps=(1, 2), expect_multi_turn=True)


def test_gpu_remote_http_env_server(tmp_path: Path) -> None:
    """Case 5: Decoupled HTTP RemoteEnvServer (type=remote_http, use_task_id_only=True)."""
    port = _free_port()
    tasks_payload = [
        {"task_id": "calc-1", "expr": "17 * 23 + 9", "answer": 400},
        {"task_id": "calc-2", "expr": "125 * 8 - 42", "answer": 958},
    ]
    tasks_file = tmp_path / "remote_tasks.json"
    tasks_file.write_text(json.dumps(tasks_payload), encoding="utf-8")

    server_script = f"""
import json
from pathlib import Path
import uvicorn
from lego_rl.env import CalculatorMathEnv, RemoteEnvServer, TaskSpec

raw = json.loads(Path({str(tasks_file)!r}).read_text())
STORE = {{}}
for item in raw:
    STORE[item["task_id"]] = TaskSpec(
        task_id=item["task_id"],
        domain="remote_math",
        prompt=[{{
            "role": "user",
            "content": (
                f"Use the `calculate` tool to evaluate `{{item['expr']}}`, "
                "then output the final answer strictly as `ANSWER: <number>`."
            ),
        }}],
        ground_truth={{"answer": item["answer"]}},
    )

server = RemoteEnvServer(CalculatorMathEnv, task_loader=lambda tid: STORE[tid], max_sessions=256)
uvicorn.run(server.app, host="127.0.0.1", port={port}, log_level="warning")
"""
    # Notice ground_truth carries only a placeholder (Parquet forbids empty structs);
    # real answers stay strictly on RemoteEnvServer because use_task_id_only=true!
    rows = [
        {
            "data_source": "remote_math",
            "prompt": [{"role": "user", "content": f"Compute {item['expr']}"}],
            "ability": "math",
            "reward_model": {"style": "remote", "ground_truth": {"remote": True}},
            "extra_info": {"task_id": item["task_id"], "domain": "remote_math"},
        }
        for item in tasks_payload
    ]
    train_pq = _write_parquet([rows[i % len(rows)] for i in range(TRAIN_ROWS)], tmp_path / "rm_train.parquet")
    val_pq = _write_parquet([rows[i % len(rows)] for i in range(4)], tmp_path / "rm_val.parquet")

    with _background_http_server(
        tmp_path,
        script_code=server_script,
        health_url=f"http://127.0.0.1:{port}/v1/health",
    ):
        metrics, _ = _run_verl_case(
            tmp_path,
            name="gpu_remote_http_env",
            train_parquet=train_pq,
            val_parquet=val_pq,
            max_prompt_length=1024,
            max_response_length=1024,
            max_model_len=2048,
            extra_overrides=[
                f"+lego_rl.tool_parser={TOOL_PARSER}",
                "+lego_rl.environment.type=remote_http",
                "+lego_rl.environment.domain=remote_math",
                f"+lego_rl.environment.endpoint=http://127.0.0.1:{port}",
                "+lego_rl.environment.use_task_id_only=true",
                "+lego_rl.rollout.group_size=4",
                "+lego_rl.rollout.min_group_size=2",
                "+lego_rl.rollout.max_turns=4",
            ],
        )
        health = httpx.get(f"http://127.0.0.1:{port}/v1/health", timeout=5.0).json()
        assert health["active_sessions"] == 0, f"Leaked remote sessions after run: {health}"

    _assert_training_numerical_health(metrics, expect_steps=(1, 2), expect_multi_turn=True)
    assert metrics[0]["val-core/remote_math/reward/mean@1"] > 0.0


def test_gpu_warm_pool_sandbox_and_multi_domain(tmp_path: Path) -> None:
    """Case 6: Live WarmPoolBroker HTTP sandbox + multi-domain routing (deepcoder + math in one batch)."""
    from examples.environments.deepcoder.prepare_data import _smoke_rows

    port = _free_port()
    sbx_dir = tmp_path / "warm_sandboxes"
    broker_script = f"""
import uvicorn
from lego_rl.sandbox import LocalSubprocessSandboxProvider, WarmPoolBroker

provider = LocalSubprocessSandboxProvider(base_dir={str(sbx_dir)!r})
broker = WarmPoolBroker(provider, warm_pool_targets={{"local": 4}}, max_active_sandboxes=128)
uvicorn.run(broker.app, host="127.0.0.1", port={port}, log_level="warning")
"""

    dc_rows = _smoke_rows()
    math_rows = [
        {
            "data_source": "math",
            "prompt": [
                {
                    "role": "user",
                    "content": (
                        "Use the `calculate` tool to evaluate `19 * 21`, "
                        "then output strictly `ANSWER: <number>`."
                    ),
                }
            ],
            "ability": "math",
            "reward_model": {"style": "rule", "ground_truth": {"answer": 399}},
            "extra_info": {"task_id": "math-1", "domain": "math"},
        }
    ]
    # Interleave deepcoder and math rows in the same Parquet batch (heterogeneous reward_model.ground_truth!).
    mixed_base = [dc_rows[0], math_rows[0], dc_rows[1], math_rows[0]]
    train_pq = _write_parquet(_repeat_rows(mixed_base, TRAIN_ROWS, prefix="mix-tr"), tmp_path / "mix_train.parquet")
    val_pq = _write_parquet(_repeat_rows(mixed_base, 4, prefix="mix-va"), tmp_path / "mix_val.parquet")

    with _background_http_server(
        tmp_path,
        script_code=broker_script,
        health_url=f"http://127.0.0.1:{port}/v1/health",
    ):
        metrics, _ = _run_verl_case(
            tmp_path,
            name="gpu_warm_pool_multi_domain",
            train_parquet=train_pq,
            val_parquet=val_pq,
            max_prompt_length=1024,
            max_response_length=1024,
            max_model_len=2048,
            extra_overrides=[
                f"+lego_rl.tool_parser={TOOL_PARSER}",
                "+lego_rl.environments.deepcoder.type=custom",
                "+lego_rl.environments.deepcoder.factory=examples.environments.deepcoder.env.create_env",
                "+lego_rl.environments.deepcoder.sandbox.provider=warm_pool",
                f"+lego_rl.environments.deepcoder.sandbox.endpoint=http://127.0.0.1:{port}",
                "+lego_rl.environments.math.type=calculator_math",
                "+lego_rl.rollout.group_size=4",
                "+lego_rl.rollout.min_group_size=2",
                "+lego_rl.rollout.max_turns=3",
            ],
        )
        prom_metrics = httpx.get(f"http://127.0.0.1:{port}/metrics", timeout=5.0).text
        assert "lego_sandbox_acquire_total " in prom_metrics
        m_acq = re.search(r"lego_sandbox_acquire_total (\d+)", prom_metrics)
        assert m_acq is not None and int(m_acq.group(1)) > 0
        m_active = re.search(r"lego_sandbox_active (\d+)", prom_metrics)
        assert m_active is not None and int(m_active.group(1)) == 0, f"Leaked warm_pool sandboxes:\n{prom_metrics}"

    _assert_training_numerical_health(metrics, expect_steps=(1, 2), expect_multi_turn=False)
    assert metrics[0]["val-core/deepcoder/reward/mean@1"] > 0.0
    assert metrics[0]["val-core/math/reward/mean@1"] > 0.0


def create_compacting_math_harness() -> Any:
    """Two-turn harness that compacts/rewrites history on turn 2 to exercise SubTrajectory splitting."""
    from lego_rl.bridge import AgentHarness, HarnessContext
    from lego_rl.env.protocol import RewardResult, VerifyStatus

    class _CompactingMathHarness(AgentHarness):
        async def run(self, ctx: HarnessContext) -> RewardResult:
            use_asgi = ctx.asgi_app is not None and ctx.base_url.startswith("http://harness.local")
            client_kwargs: dict[str, Any] = (
                {"transport": httpx.ASGITransport(app=ctx.asgi_app), "base_url": ctx.base_url}
                if use_asgi
                else {"base_url": ctx.base_url, "timeout": 120.0}
            )
            headers = {"Authorization": f"Bearer {ctx.api_key}"}
            async with httpx.AsyncClient(**client_kwargs) as client:
                r1 = await client.post(
                    "/chat/completions",
                    headers=headers,
                    json={"model": ctx.model, "messages": list(ctx.task.prompt), "stream": False},
                )
                r1.raise_for_status()
                step1_text = str(r1.json()["choices"][0]["message"].get("content") or "")

                # Intentionally rewrite history (prefix break) -> forces Context Compaction split.
                compacted_messages = [
                    {
                        "role": "user",
                        "content": (
                            f"Original question: {ctx.task.prompt[-1]['content']}\n"
                            f"Compacted draft from step 1:\n{step1_text[:400]}\n\n"
                            "Now output ONLY the final numeric answer strictly as `ANSWER: <number>`."
                        ),
                    }
                ]
                r2 = await client.post(
                    "/chat/completions",
                    headers=headers,
                    json={"model": ctx.model, "messages": compacted_messages, "stream": False},
                )
                r2.raise_for_status()
                step2_text = str(r2.json()["choices"][0]["message"].get("content") or "")

            expected = float(ctx.task.ground_truth["answer"])
            m = re.search(r"ANSWER:\s*(-?\d+(?:\.\d+)?)", step2_text)
            correct = m is not None and abs(float(m.group(1)) - expected) < 1e-6
            return RewardResult(
                reward=1.0 if correct else 0.0,
                success=correct,
                components={"format": 1.0 if m is not None else 0.0, "accuracy": 1.0 if correct else 0.0},
                status=VerifyStatus.OK,
            )

    return _CompactingMathHarness()


def test_gpu_context_compaction_and_rollout_is(tmp_path: Path) -> None:
    """Case 7: Context Compaction (2 SubTrajectories per session) + verl Rollout IS weights."""
    problems = [
        ("comp-1", "Compute 12 + 15, then write `ANSWER: <number>`.", 27),
        ("comp-2", "Compute 20 + 18, then write `ANSWER: <number>`.", 38),
        ("comp-3", "Compute 35 - 11, then write `ANSWER: <number>`.", 24),
        ("comp-4", "Compute 9 * 7, then write `ANSWER: <number>`.", 63),
    ]
    base = [
        {
            "data_source": "compacting_math",
            "prompt": [{"role": "user", "content": q}],
            "ability": "math",
            "reward_model": {"style": "rule", "ground_truth": {"answer": ans}},
            "extra_info": {"task_id": tid, "domain": "compacting_math"},
        }
        for tid, q, ans in problems
    ]
    train_pq = _write_parquet(_repeat_rows(base, TRAIN_ROWS, prefix="cmp-tr"), tmp_path / "cmp_train.parquet")
    val_pq = _write_parquet(_repeat_rows(base, 4, prefix="cmp-va"), tmp_path / "cmp_val.parquet")

    harness_mod = tmp_path / "compacting_math_harness_mod.py"
    harness_mod.write_text(
        """
import re
from typing import Any
import httpx
from lego_rl.bridge import AgentHarness, HarnessContext
from lego_rl.env.protocol import RewardResult, VerifyStatus


def create_compacting_math_harness() -> AgentHarness:
    class _CompactingMathHarness(AgentHarness):
        async def run(self, ctx: HarnessContext) -> RewardResult:
            use_asgi = ctx.asgi_app is not None and ctx.base_url.startswith("http://harness.local")
            client_kwargs: dict[str, Any] = (
                {"transport": httpx.ASGITransport(app=ctx.asgi_app), "base_url": ctx.base_url}
                if use_asgi
                else {"base_url": ctx.base_url, "timeout": 120.0}
            )
            headers = {"Authorization": f"Bearer {ctx.api_key}"}
            async with httpx.AsyncClient(**client_kwargs) as client:
                r1 = await client.post(
                    "/chat/completions",
                    headers=headers,
                    json={"model": ctx.model, "messages": list(ctx.task.prompt), "stream": False},
                )
                r1.raise_for_status()
                step1_text = str(r1.json()["choices"][0]["message"].get("content") or "")

                compacted_messages = [
                    {
                        "role": "user",
                        "content": (
                            f"Original question: {ctx.task.prompt[-1]['content']}\\n"
                            f"Compacted draft from step 1:\\n{step1_text[-400:]}\\n\\n"
                            "Now output ONLY the final numeric answer strictly as `ANSWER: <number>`."
                        ),
                    }
                ]
                r2 = await client.post(
                    "/chat/completions",
                    headers=headers,
                    json={"model": ctx.model, "messages": compacted_messages, "stream": False},
                )
                r2.raise_for_status()
                step2_text = str(r2.json()["choices"][0]["message"].get("content") or "")

            expected = float(ctx.task.ground_truth["answer"])
            m = re.search(r"ANSWER:\\s*(-?\\d+(?:\\.\\d+)?)", step2_text)
            correct = m is not None and abs(float(m.group(1)) - expected) < 1e-6
            return RewardResult(
                reward=1.0 if correct else 0.0,
                success=correct,
                components={"format": 1.0 if m is not None else 0.0, "accuracy": 1.0 if correct else 0.0},
                status=VerifyStatus.OK,
            )

    return _CompactingMathHarness()
""".lstrip(),
        encoding="utf-8",
    )

    metrics, _ = _run_verl_case(
        tmp_path,
        name="gpu_compaction_rollout_is",
        train_parquet=train_pq,
        val_parquet=val_pq,
        max_prompt_length=1024,
        max_response_length=1024,
        max_model_len=2048,
        extra_overrides=[
            "+lego_rl.tool_parser=null",
            "+lego_rl.environment.type=harness",
            "+lego_rl.environment.domain=compacting_math",
            "+lego_rl.environment.harness=compacting_math_harness_mod.create_compacting_math_harness",
            "+lego_rl.environment.enforce_sampling_params=true",
            "+lego_rl.environment.use_tcp_server=true",
            "+lego_rl.rollout.group_size=4",
            "+lego_rl.rollout.min_group_size=2",
            "+lego_rl.rollout.max_turns=2",
            # Enable verl's native token-level Rollout Importance Sampling on lego_rl's rollout_log_probs.
            "algorithm.rollout_correction.rollout_is=token",
            "algorithm.rollout_correction.rollout_is_threshold=2.0",
        ],
    )
    _assert_training_numerical_health(metrics, expect_steps=(1, 2), expect_multi_turn=False)
    for step in (1, 2):
        is_mean = metrics[step]["rollout_corr/rollout_is_mean"]
        assert 0.95 <= is_mean <= 1.05, f"step {step}: unexpected rollout_is_mean={is_mean}"
        # Confirm both sub-trajectories (short original prompt + longer compacted prompt) entered the batch.
        assert metrics[step]["prompt_length/max"] > metrics[step]["prompt_length/min"] + 20.0
    assert metrics[0]["val-aux/compacting_math/format/mean@1"] > 0.0
    assert max(metrics[0]["val-core/compacting_math/reward/mean@1"], metrics[2]["val-core/compacting_math/reward/mean@1"]) > 0.0


def test_gpu_megatron_separate_async_grpo_tis(tmp_path: Path) -> None:
    """Case 8: Megatron-Core Actor + SGLang Rollout + lego_rl DeepCoder + GRPO + token-level TIS."""
    from examples.environments.deepcoder.prepare_data import _smoke_rows

    base = _smoke_rows()
    train_pq = _write_parquet(_repeat_rows(base, TRAIN_ROWS, prefix="mc-tr"), tmp_path / "mc_train.parquet")
    val_pq = _write_parquet(_repeat_rows(base, 4, prefix="mc-va"), tmp_path / "mc_val.parquet")

    metrics, _ = _run_verl_case(
        tmp_path,
        name="gpu_megatron_grpo_tis",
        train_parquet=train_pq,
        val_parquet=val_pq,
        max_prompt_length=1024,
        max_response_length=1024,
        max_model_len=2048,
        model_engine="megatron",
        model_path=MEGATRON_MODEL_PATH,
        extra_overrides=[
            "+lego_rl.tool_parser=null",
            "+lego_rl.environment.type=custom",
            "+lego_rl.environment.domain=deepcoder",
            "+lego_rl.environment.factory=examples.environments.deepcoder.env.create_env",
            "+lego_rl.sandbox.provider=local",
            "+lego_rl.rollout.group_size=4",
            "+lego_rl.rollout.min_group_size=2",
            "+lego_rl.rollout.max_turns=1",
            "algorithm.rollout_correction.rollout_is=token",
            "algorithm.rollout_correction.rollout_is_threshold=2.0",
        ],
    )
    _assert_training_numerical_health(metrics, expect_steps=(1, 2), expect_multi_turn=False)
    for step in (1, 2):
        is_mean = metrics[step]["rollout_corr/rollout_is_mean"]
        assert 0.95 <= is_mean <= 1.05, f"step {step}: unexpected Megatron rollout_is_mean={is_mean}"
    assert max(metrics[0]["val-core/deepcoder/reward/mean@1"], metrics[2]["val-core/deepcoder/reward/mean@1"]) > 0.0
    assert max(metrics[1]["critic/score/mean"], metrics[2]["critic/score/mean"]) > 0.0


def test_gpu_subprocess_cli_harness_sse(tmp_path: Path) -> None:
    """Case 9: Real black-box external CLI subprocess (SubprocessAgentHarness) over loopback TCP SSE."""
    problems = [
        ("cli-1", "Use the `calculate` tool to compute 17 * 23 + 11, then reply with `ANSWER: <number>`.", 402),
        ("cli-2", "Use the `calculate` tool to compute (48 + 32) * 9, then reply with `ANSWER: <number>`.", 720),
        ("cli-3", "Use the `calculate` tool to compute 999 - 347 + 28, then reply with `ANSWER: <number>`.", 680),
        ("cli-4", "Use the `calculate` tool to compute 125 * 8 - 175, then reply with `ANSWER: <number>`.", 825),
    ]
    base = [
        {
            "data_source": "subprocess_cli_math",
            "prompt": [{"role": "user", "content": q}],
            "ability": "math",
            "reward_model": {"style": "rule", "ground_truth": {"answer": ans}},
            "extra_info": {"task_id": tid, "domain": "subprocess_cli_math"},
        }
        for tid, q, ans in problems
    ]
    train_pq = _write_parquet(_repeat_rows(base, TRAIN_ROWS, prefix="cli-tr"), tmp_path / "cli_train.parquet")
    val_pq = _write_parquet(_repeat_rows(base, 4, prefix="cli-va"), tmp_path / "cli_val.parquet")

    # Standalone external CLI agent: imports ONLY stdlib + httpx (zero lego_rl imports).
    cli_agent = tmp_path / "cli_math_agent.py"
    cli_agent.write_text(
        '''
import argparse
import ast
import json
import operator
import os
import sys
import httpx

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def safe_eval(expr: str) -> float:
    tree = ast.parse(expr, mode="eval")

    def _ev(node):
        if isinstance(node, ast.Expression):
            return _ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            return _BIN_OPS[type(node.op)](_ev(node.left), _ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_ev(node.operand))
        raise ValueError(f"Unsupported expr: {expr}")

    return _ev(tree)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", required=True)
    args = parser.parse_args()

    base_url = os.environ["OPENAI_BASE_URL"].rstrip("/")
    api_key = os.environ["OPENAI_API_KEY"]
    model = os.environ["OPENAI_MODEL"]
    assert base_url.startswith("http://127.0.0.1:") and "/sessions/" in base_url, f"Bad base_url: {base_url}"
    assert os.environ.get("LEGO_SESSION_ID"), "Missing LEGO_SESSION_ID"
    assert os.environ.get("LEGO_TASK_ID"), "Missing LEGO_TASK_ID"

    tools = [
        {
            "type": "function",
            "function": {
                "name": "calculate",
                "description": "Evaluate a basic arithmetic expression.",
                "parameters": {
                    "type": "object",
                    "properties": {"expression": {"type": "string"}},
                    "required": ["expression"],
                },
            },
        }
    ]
    messages = [{"role": "user", "content": args.prompt}]
    total_sse_chunks = 0
    saw_done = False
    saw_usage = False
    tool_calls_executed = 0
    final_text = ""

    headers = {"Authorization": f"Bearer {api_key}"}
    with httpx.Client(timeout=120.0) as client:
        for _turn in range(3):
            content_parts = []
            tc_accum = {}
            with client.stream(
                "POST",
                f"{base_url}/chat/completions",
                headers=headers,
                json={
                    "model": model,
                    "messages": messages,
                    "tools": tools,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    data = line[6:].strip()
                    if data == "[DONE]":
                        saw_done = True
                        break
                    chunk = json.loads(data)
                    total_sse_chunks += 1
                    if chunk.get("usage"):
                        saw_usage = True
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    if delta.get("content"):
                        content_parts.append(delta["content"])
                    for tc_delta in delta.get("tool_calls") or []:
                        idx = int(tc_delta.get("index", 0))
                        entry = tc_accum.setdefault(
                            idx,
                            {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                        )
                        if tc_delta.get("id"):
                            entry["id"] = tc_delta["id"]
                        fn = tc_delta.get("function") or {}
                        if fn.get("name"):
                            entry["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            entry["function"]["arguments"] += fn["arguments"]

            final_text = "".join(content_parts)
            assistant_msg = {"role": "assistant", "content": final_text}
            ordered_tcs = [tc_accum[i] for i in sorted(tc_accum)]
            if ordered_tcs:
                assistant_msg["tool_calls"] = ordered_tcs
            messages.append(assistant_msg)
            if not ordered_tcs:
                break

            for tc in ordered_tcs:
                tool_calls_executed += 1
                try:
                    fn_args = json.loads(tc["function"]["arguments"] or "{}")
                    val = safe_eval(str(fn_args.get("expression", "")))
                    result_str = str(int(val) if val.is_integer() else val)
                except Exception as exc:
                    result_str = f"Error: {exc}"
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": tc["function"]["name"],
                        "content": result_str,
                    }
                )

    print(
        json.dumps(
            {
                "final_text": final_text,
                "sse_chunks": total_sse_chunks,
                "saw_done": saw_done,
                "saw_usage": saw_usage,
                "tool_calls_executed": tool_calls_executed,
            }
        )
    )


if __name__ == "__main__":
    main()
'''.lstrip(),
        encoding="utf-8",
    )

    harness_mod = tmp_path / "subprocess_harness_mod.py"
    harness_mod.write_text(
        f"""
import json
import re
import sys
from lego_rl.bridge import AgentHarness, HarnessContext, SubprocessAgentHarness
from lego_rl.env.protocol import RewardResult, VerifyStatus

_CLI_SCRIPT = {str(cli_agent)!r}


async def _verify_cli(ctx: HarnessContext) -> RewardResult:
    raw = str(ctx.metadata.get("subprocess_stdout") or "").strip()
    lines = [ln for ln in raw.splitlines() if ln.strip()]
    if not lines:
        return RewardResult(reward=0.0, status=VerifyStatus.INFRA_ERROR, diagnostics={{"error": "empty stdout"}})
    payload = json.loads(lines[-1])
    sse_ok = bool(payload.get("saw_done")) and bool(payload.get("saw_usage")) and int(payload.get("sse_chunks", 0)) >= 2
    final_text = str(payload.get("final_text") or "")
    expected = float(ctx.task.ground_truth["answer"])
    m = re.search(r"ANSWER:\\s*(-?\\d+(?:\\.\\d+)?)", final_text)
    correct = m is not None and abs(float(m.group(1)) - expected) < 1e-6
    return RewardResult(
        reward=1.0 if (correct and sse_ok) else 0.0,
        success=correct and sse_ok,
        components={{
            "accuracy": 1.0 if correct else 0.0,
            "sse_ok": 1.0 if sse_ok else 0.0,
            "used_tool": 1.0 if int(payload.get("tool_calls_executed", 0)) > 0 else 0.0,
        }},
        status=VerifyStatus.OK,
    )


def create_subprocess_cli_harness() -> AgentHarness:
    return SubprocessAgentHarness(
        command=lambda ctx: [sys.executable, _CLI_SCRIPT, "--prompt", str(ctx.task.prompt[-1]["content"])],
        verifier=_verify_cli,
        timeout_s=180.0,
        fail_on_nonzero_exit=True,
    )
""".lstrip(),
        encoding="utf-8",
    )

    metrics, _ = _run_verl_case(
        tmp_path,
        name="gpu_subprocess_cli_harness_sse",
        train_parquet=train_pq,
        val_parquet=val_pq,
        max_prompt_length=1024,
        max_response_length=1024,
        max_model_len=2048,
        extra_overrides=[
            f"+lego_rl.tool_parser={TOOL_PARSER}",
            "+lego_rl.environment.type=harness",
            "+lego_rl.environment.domain=subprocess_cli_math",
            "+lego_rl.environment.harness=subprocess_harness_mod.create_subprocess_cli_harness",
            "+lego_rl.environment.enforce_sampling_params=true",
            "+lego_rl.environment.use_tcp_server=true",
            "+lego_rl.rollout.group_size=4",
            "+lego_rl.rollout.min_group_size=2",
            "+lego_rl.rollout.max_turns=3",
        ],
    )
    _assert_training_numerical_health(metrics, expect_steps=(1, 2), expect_multi_turn=True)
    assert metrics[0]["val-aux/subprocess_cli_math/sse_ok/mean@1"] == pytest.approx(1.0)
    assert metrics[2]["val-aux/subprocess_cli_math/sse_ok/mean@1"] == pytest.approx(1.0)
    assert max(metrics[0]["val-core/subprocess_cli_math/reward/mean@1"], metrics[2]["val-core/subprocess_cli_math/reward/mean@1"]) > 0.0
    assert max(metrics[1]["critic/score/mean"], metrics[2]["critic/score/mean"]) > 0.0


def test_gpu_fault_injection_straggler_and_score_group(tmp_path: Path) -> None:
    """Case 10: Live INFRA_ERROR retry + oversample straggler cancellation + EnvGroupBuilder.compute_group_rewards."""
    problems = [
        ("flt-1", "Use the `calculate` tool to compute 24 * 15, then output `ANSWER: <number>`.", 360),
        ("flt-2", "Use the `calculate` tool to compute 144 + 256, then output `ANSWER: <number>`.", 400),
        ("flt-3", "Use the `calculate` tool to compute 75 * 12, then output `ANSWER: <number>`.", 900),
        ("flt-4", "Use the `calculate` tool to compute 512 - 187, then output `ANSWER: <number>`.", 325),
    ]
    base = [
        {
            "data_source": "fault_resilient",
            "prompt": [{"role": "user", "content": q}],
            "ability": "math",
            "reward_model": {"style": "rule", "ground_truth": {"answer": ans}},
            "extra_info": {"task_id": tid, "domain": "fault_resilient"},
        }
        for tid, q, ans in problems
    ]
    train_pq = _write_parquet(_repeat_rows(base, TRAIN_ROWS, prefix="flt-tr"), tmp_path / "flt_train.parquet")
    val_pq = _write_parquet(_repeat_rows(base, 4, prefix="flt-va"), tmp_path / "flt_val.parquet")
    stats_path = tmp_path / "fault_stats.jsonl"

    fault_mod = tmp_path / "fault_group_mod.py"
    fault_mod.write_text(
        f"""
import asyncio
import json
import os
from collections.abc import Sequence
from pathlib import Path
from lego_rl.env.examples import CalculatorMathEnv
from lego_rl.env.protocol import (
    EnvGroupBuilder,
    Environment,
    Observation,
    RewardResult,
    TaskSpec,
    ToolSchema,
    TrajectorySummary,
)

_STATS_PATH = Path({str(stats_path)!r})


def _record(event: str, **extra) -> None:
    line = json.dumps({{"event": event, **extra}}) + "\\n"
    with _STATS_PATH.open("a", encoding="utf-8") as fh:
        fh.write(line)


class _FailOnceInfraEnv(CalculatorMathEnv):
    async def reset(self, task: TaskSpec, seed: int | None = None) -> tuple[Observation, list[ToolSchema]]:
        _record("injected_infra_error", task_id=task.task_id)
        raise RuntimeError("injected_transient_infra_error")


class _SlowStragglerEnv(CalculatorMathEnv):
    async def reset(self, task: TaskSpec, seed: int | None = None) -> tuple[Observation, list[ToolSchema]]:
        try:
            await asyncio.sleep(30.0)
        except asyncio.CancelledError:
            _record("straggler_cancelled", task_id=task.task_id)
            raise
        return await super().reset(task, seed=seed)


class _FaultResilientGroupBuilder(EnvGroupBuilder):
    async def make_envs(self, task: TaskSpec, group_size: int) -> list[Environment]:
        if group_size <= 1:
            return [CalculatorMathEnv()]
        envs: list[Environment] = [_FailOnceInfraEnv()]
        for _ in range(group_size - 2):
            envs.append(CalculatorMathEnv())
        envs.append(_SlowStragglerEnv())
        return envs

    async def compute_group_rewards(
        self,
        task: TaskSpec,
        rewards: Sequence[RewardResult],
        summaries: Sequence[TrajectorySummary],
    ) -> list[RewardResult]:
        _record("compute_group_rewards", task_id=task.task_id, group_len=len(rewards))
        return [
            r.model_copy(update={{"components": {{**r.components, "group_scored": 1.0}}}})
            for r in rewards
        ]


def create_fault_resilient_group_builder() -> EnvGroupBuilder:
    return _FaultResilientGroupBuilder()
""".lstrip(),
        encoding="utf-8",
    )

    metrics, _ = _run_verl_case(
        tmp_path,
        name="gpu_fault_straggler_score_group",
        train_parquet=train_pq,
        val_parquet=val_pq,
        max_prompt_length=1024,
        max_response_length=1024,
        max_model_len=2048,
        group_size=3,
        extra_overrides=[
            f"+lego_rl.tool_parser={TOOL_PARSER}",
            "+lego_rl.environment.type=custom_group",
            "+lego_rl.environment.factory=fault_group_mod.create_fault_resilient_group_builder",
            "+lego_rl.rollout.group_size=3",
            "+lego_rl.rollout.oversample_size=4",
            "+lego_rl.rollout.min_group_size=3",
            "+lego_rl.rollout.max_turns=3",
            "+lego_rl.rollout.infra_error_retries=1",
            "+lego_rl.rollout.infra_retry_backoff_s=0.05",
        ],
    )
    _assert_training_numerical_health(metrics, expect_steps=(1, 2), expect_multi_turn=True)
    assert metrics[0]["val-aux/fault_resilient/group_scored/mean@1"] == pytest.approx(1.0)
    assert metrics[2]["val-aux/fault_resilient/group_scored/mean@1"] == pytest.approx(1.0)
    assert max(metrics[1]["critic/score/mean"], metrics[2]["critic/score/mean"]) > 0.0

    assert stats_path.exists(), "Expected fault_stats.jsonl to be populated by custom_group workers"
    events = [json.loads(ln) for ln in stats_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    counts: dict[str, int] = {}
    for ev in events:
        counts[ev["event"]] = counts.get(ev["event"], 0) + 1
    assert counts.get("injected_infra_error", 0) >= TRAIN_ROWS, f"Too few INFRA_ERROR retries: {counts}"
    assert counts.get("straggler_cancelled", 0) >= TRAIN_ROWS, f"Too few straggler cancellations: {counts}"
    assert counts.get("compute_group_rewards", 0) >= TRAIN_ROWS, f"Too few compute_group_rewards calls: {counts}"


def test_gpu_eval_runner_and_llm_judge_live_sglang(tmp_path: Path) -> None:
    """Case 11: Standalone SGLang OpenAI server exercising EvalRunner + OpenAIPolicyClient + LLMJudgeVerifier."""
    import asyncio
    import signal
    from lego_rl.bridge import (
        EvalRunner,
        GroupRolloutCoordinator,
        OpenAIPolicyClient,
        RolloutConfig,
        SimpleUTF8TokenBuilder,
    )
    from lego_rl.env.examples import CalculatorMathEnv
    from lego_rl.env.judge import LLMJudgeVerifier
    from lego_rl.env.protocol import DefaultEnvGroupBuilder, TaskSpec, TrajectorySummary, VerifyStatus

    port = _free_port()
    base_url = f"http://127.0.0.1:{port}/v1"
    health_url = f"http://127.0.0.1:{port}/health"
    log_path = tmp_path / "sglang_eval_server.log"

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
                    r = httpx.get(health_url, timeout=2.0)
                    if r.status_code == 200:
                        ready = True
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(1.0)
            if not ready:
                tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-80:])
                pytest.fail(f"SGLang server did not become healthy in time:\n{tail}")

            async def _run_eval_and_judge() -> tuple[Any, Any, Any]:
                client = OpenAIPolicyClient(
                    model=MODEL_PATH,
                    api_key="EMPTY",
                    base_url=base_url,
                    default_sampling_params={"temperature": 0.0, "max_tokens": 512},
                )
                try:
                    coordinator = GroupRolloutCoordinator(
                        policy_client=client,
                        tokenizer=SimpleUTF8TokenBuilder(),
                    )
                    runner = EvalRunner(
                        coordinator,
                        default_group_builder=DefaultEnvGroupBuilder(CalculatorMathEnv),
                    )
                    tasks = [
                        TaskSpec(
                            task_id="eval-1",
                            domain="calc_math",
                            prompt=[
                                {
                                    "role": "user",
                                    "content": "Use the `calculate` tool to compute 19 * 13, then reply with `ANSWER: <number>`.",
                                }
                            ],
                            ground_truth={"answer": 247},
                        ),
                        TaskSpec(
                            task_id="eval-2",
                            domain="calc_math",
                            prompt=[
                                {
                                    "role": "user",
                                    "content": "Use the `calculate` tool to compute (45 + 55) * 7, then reply with `ANSWER: <number>`.",
                                }
                            ],
                            ground_truth={"answer": 700},
                        ),
                    ]
                    report = await runner.evaluate(
                        tasks,
                        RolloutConfig(
                            group_size=1,
                            min_group_size=1,
                            max_turns=4,
                            record_rollout_logprobs=False,
                            record_sampling_logprobs=False,
                        ),
                        max_concurrency=2,
                    )
                finally:
                    await client.aclose()

                async with LLMJudgeVerifier(
                    model=MODEL_PATH,
                    api_key="EMPTY",
                    base_url=base_url,
                    rubric="Score 1.0 (passed=true) if the candidate's final numeric answer equals the reference answer 247; score 0.0 (passed=false) if it is wrong.",
                    temperature=0.0,
                    max_tokens=1024,
                ) as judge:
                    judge_task = TaskSpec(
                        task_id="judge-1",
                        domain="judge_math",
                        prompt=[{"role": "user", "content": "What is 19 * 13?"}],
                        ground_truth={"answer": 247},
                    )
                    good_res = await judge.verify(
                        judge_task,
                        TrajectorySummary(task_id="judge-1", final_text="19 * 13 = 247. ANSWER: 247", num_turns=1),
                    )
                    bad_res = await judge.verify(
                        judge_task,
                        TrajectorySummary(task_id="judge-1", final_text="19 * 13 = 999. ANSWER: 999", num_turns=1),
                    )
                return report, good_res, bad_res

            report, good_res, bad_res = asyncio.run(_run_eval_and_judge())
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=10)

    assert report.total_tasks == 2
    assert report.valid_groups == 2
    assert report.dropped_infra_errors == 0
    assert report.avg_turns > 1.0, f"Expected multi-turn tool use in EvalRunner, got avg_turns={report.avg_turns}"
    assert report.metrics.get("reward/mean", 0.0) > 0.0, f"Unexpected EvalRunner metrics: {report.metrics}"

    assert good_res.status == VerifyStatus.OK, f"Judge failed on good trajectory: {good_res}"
    assert good_res.reward >= 0.7 and good_res.success is True, f"Judge underscored good trajectory: {good_res}"
    assert bad_res.status == VerifyStatus.OK, f"Judge failed on bad trajectory: {bad_res}"
    assert bad_res.reward <= 0.4 and bad_res.success is False, f"Judge overscored bad trajectory: {bad_res}"
