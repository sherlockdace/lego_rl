#!/usr/bin/env bash
# Launch upstream `verl` V1 GRPO + Score Centering (arXiv 2609.20807) on:
#   - Model:   Qwen/Qwen3-4B-Instruct-2507 (LiveCodeBench v6 baseline: ~35.1%)
#   - Train:   agentica-org/DeepCoder-Preview-Dataset (taco + primeintellect + lcbv5 train)
#   - Val:     LiveCodeBench v5 test (lcbv5 test)
#
# All RL training code (GRPO, Score Centering, FSDP2, vLLM) lives in upstream `verl`.
# This script plugs `lego-rl`'s `LegoAgentLoopManager` + `DeepCoderEnv` into `verl`.
#
# Step 1 (once): Prepare Parquet datasets
#   uv run --with datasets --with pyarrow python examples/environments/deepcoder/prepare_data.py
#
# Step 2 (dev smoke test with local subprocess sandbox):
#   bash examples/environments/deepcoder/train.sh
#
# Step 2 (production GPU cluster with SandboxFusion `code_pool` — recommended):
#   SANDBOX_PROVIDER=code_pool SANDBOX_ENDPOINT=http://127.0.0.1:8080 \
#     bash examples/environments/deepcoder/train.sh

set -xeuo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen3-4B-Instruct-2507}"
TRAIN_FILE="${TRAIN_FILE:-${REPO_ROOT}/examples/environments/deepcoder/data/train.parquet}"
VAL_FILE="${VAL_FILE:-${REPO_ROOT}/examples/environments/deepcoder/data/val.parquet}"

# Sandbox backend (zero code changes to env.py):
#   local     : quick dev bring-up (host subprocess; NOT OS-isolated)
#   code_pool : SandboxFusion HTTP pool (recommended for real GPU RL runs)
#   harbor    : Docker / Modal / Daytona container isolation
SANDBOX_PROVIDER="${SANDBOX_PROVIDER:-local}"
SANDBOX_ENDPOINT="${SANDBOX_ENDPOINT:-http://127.0.0.1:8080}"

N_GPUS="${N_GPUS:-4}"
ROLLOUT_TP_SIZE="${ROLLOUT_TP_SIZE:-1}"
GROUP_SIZE="${GROUP_SIZE:-8}"
TOPK_LOG_PROBS="${TOPK_LOG_PROBS:-128}"

SANDBOX_ARGS=(
  "+lego_rl.sandbox.provider=${SANDBOX_PROVIDER}"
)
if [[ "${SANDBOX_PROVIDER}" == "code_pool" || "${SANDBOX_PROVIDER}" == "warm_pool" ]]; then
  SANDBOX_ARGS+=("+lego_rl.sandbox.endpoint=${SANDBOX_ENDPOINT}")
fi

python3 -m verl.trainer.main_ppo \
  data.train_files="${TRAIN_FILE}" \
  data.val_files="${VAL_FILE}" \
  data.train_batch_size=32 \
  data.max_prompt_length=2048 \
  data.max_response_length=4096 \
  data.return_raw_chat=True \
  data.truncation=left \
  algorithm.adv_estimator=grpo \
  algorithm.gamma=1.0 \
  algorithm.rollout_correction.bypass_mode=True \
  algorithm.rollout_correction.loss_type=reinforce \
  algorithm.rollout_correction.rollout_is=token \
  algorithm.rollout_correction.rollout_is_threshold=2.0 \
  algorithm.rollout_correction.rollout_is_batch_normalize=False \
  algorithm.rollout_correction.rollout_rs=null \
  algorithm.rollout_correction.rollout_rs_threshold=null \
  algorithm.rollout_correction.score_centering=True \
  actor_rollout_ref.model.path="${MODEL_PATH}" \
  actor_rollout_ref.model.use_fused_kernels=False \
  actor_rollout_ref.actor.strategy=fsdp2 \
  actor_rollout_ref.actor.optim.lr=1e-6 \
  actor_rollout_ref.actor.ppo_mini_batch_size=32 \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=2 \
  actor_rollout_ref.actor.ppo_epochs=1 \
  actor_rollout_ref.actor.policy_loss.loss_mode=bypass_mode \
  +actor_rollout_ref.actor.policy_loss.rollout_correction.bypass_mode=True \
  +actor_rollout_ref.actor.policy_loss.rollout_correction.loss_type=reinforce \
  +actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is=token \
  +actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is_threshold=2.0 \
  +actor_rollout_ref.actor.policy_loss.rollout_correction.rollout_is_batch_normalize=False \
  +actor_rollout_ref.actor.policy_loss.rollout_correction.score_centering=True \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.tensor_model_parallel_size="${ROLLOUT_TP_SIZE}" \
  actor_rollout_ref.rollout.n="${GROUP_SIZE}" \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=1.0 \
  actor_rollout_ref.rollout.top_k=-1 \
  actor_rollout_ref.rollout.calculate_log_probs=True \
  actor_rollout_ref.rollout.logprobs_mode=processed_logprobs \
  actor_rollout_ref.rollout.topk_log_probs="${TOPK_LOG_PROBS}" \
  actor_rollout_ref.rollout.response_length=4096 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.55 \
  actor_rollout_ref.rollout.val_kwargs.n=1 \
  actor_rollout_ref.rollout.val_kwargs.temperature=0.0 \
  actor_rollout_ref.rollout.agent.num_workers=4 \
  ++actor_rollout_ref.rollout.agent.agent_loop_manager_class=lego_rl.adapters.verl.manager.LegoAgentLoopManager \
  transfer_queue.enable=True \
  ++ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH="${PYTHONPATH}" \
  trainer.project_name=lego_rl_deepcoder_sc \
  trainer.experiment_name=qwen3_4b_instruct_2507_deepcoder_sc \
  trainer.n_gpus_per_node="${N_GPUS}" \
  trainer.nnodes=1 \
  trainer.total_epochs=10 \
  trainer.test_freq=10 \
  trainer.save_freq=50 \
  +lego_rl.tool_parser=null \
  +lego_rl.environment.type=custom \
  +lego_rl.environment.domain=deepcoder \
  +lego_rl.environment.factory=examples.environments.deepcoder.env.create_env \
  "${SANDBOX_ARGS[@]}" \
  +lego_rl.rollout.group_size="${GROUP_SIZE}" \
  +lego_rl.rollout.min_group_size=6 \
  +lego_rl.rollout.max_turns=1 \
  "$@"
