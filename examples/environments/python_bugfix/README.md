# `python_bugfix` — Clean-Room 防作弊 Python 代码修复环境

本示例展示如何基于 `lego-rl` 的通用积木（`SandboxEnvironment` + 策略无关的 `CleanRoomVerifier`）构建一个**多轮代码修复环境**，并无缝复用 `EvalRunner`、`RemoteEnvServer` 与 `verl` V1 适配器。

---

## 工作原理（Clean-Room Artifact Verification）

```text
Rollout 沙箱（不含隐藏测试）                 Clean-Room 验证沙箱（全新隔离）
─────────────────────────                   ──────────────────────────────
1. 写入 initial_files + git init
2. 模型多轮调用 bash 查看代码、修改文件、
   运行 tests/test_public.py
3. 提取纯 git diff 补丁 ──────────────────► 4. 立即释放 Rollout 沙箱
                                            5. 写入干净 initial_files + git apply 补丁
                                            6. 注入 hidden_tests/test_hidden.py
                                            7. 运行 unittest -> 输出 reward (0.0 / 1.0)
```

干净工作区只接收通过路径检查的补丁。隐藏测试在交互结束后写入。补丁仍包含可执行代码，部署时需要隔离两套工作区。本地后端仅供可信样例使用。

---

## 目录内容

| 文件 | 作用 |
| :--- | :--- |
| [`data/example.jsonl`](data/example.jsonl) | 3 条真实 Python Bug 修复任务：`bugfix-lru-cache-ttl`、`bugfix-semver-sorter`、`bugfix-rate-limiter` |
| [`env.py`](env.py) | `load_tasks()`、`create_env()`、`create_remote_server()` 以及 `--mode eval` / `--mode serve` CLI |
| [`configs/eval.yaml`](configs/eval.yaml) | 独立评测与数据预检共用的配置。`--group-size` 和 `--max-turns` 可覆盖评测默认值 |
| [`configs/verl_grpo.yaml`](configs/verl_grpo.yaml) | 接入上游 `verl` V1 GRPO 的参考配置（支持 `local` / `harbor` / `warm_pool` / `k8s` 一键切换） |
| [`test_env.py`](test_env.py) | 纯 CPU 单元测试：正向修复拿分、未修复 0 分、篡改测试/沙箱投毒防作弊验证、`RemoteEnvServer` 端到端 |

---

## 运行方式

### 1. 纯 CPU 单元测试（无需 GPU / API Key）

```bash
uv run pytest examples/environments/python_bugfix/test_env.py -v
```

### 2. 离线真实模型 API 评测（DeepSeek / OpenAI / 本地 vLLM）

```bash
export DEEPSEEK_API_KEY="sk-..."

# 评测全部 3 条任务
uv run python examples/environments/python_bugfix/env.py --mode eval

# 只跑单条任务，或切换 OpenAI / 本地 vLLM
uv run python examples/environments/python_bugfix/env.py \
  --mode eval \
  --task-id bugfix-lru-cache-ttl \
  --base-url https://api.deepseek.com/v1 \
  --model deepseek-chat \
  --group-size 2
```

### 3. 启动为独立 `RemoteEnvServer`（隐藏测试严格留在服务端）

```bash
uv run python examples/environments/python_bugfix/env.py --mode serve --port 8100
```

训练侧或评测侧只需配置 `type: remote_http` + `use_task_id_only: true`，训练样本仅传 `task_id` 与 `prompt`，`hidden_tests` 永不离开环境服务端。

### 4. 接入 `verl` V1 GRPO + Score Centering 训练

[`configs/verl_grpo.yaml`](configs/verl_grpo.yaml) 已按上游 `verl 0.11.0.dev` 的原生 **Score Centering** 校验规则配齐（`bypass_mode + reinforce + token-TIS + score_centering=true`、`rollout.logprobs_mode=processed_logprobs`、`rollout.topk_log_probs=128`，且同步镜像到 `algorithm.rollout_correction` 与 `actor_rollout_ref.actor.policy_loss.rollout_correction`）。

- **默认训练模型**：`Qwen/Qwen2.5-Coder-3B-Instruct`（单卡快速联调可换 `Qwen/Qwen2.5-0.5B-Instruct`）。
- **关于数据集**：[`data/example.jsonl`](data/example.jsonl) 仅包含 3 条用于 CI / API 冒烟验证的轻量样本，**并非真实训练集/测试集**；真实训练需准备 `data.train_files` / `data.val_files`（Parquet 格式，含 `prompt`、`data_source`、`reward_model`、`extra_info`）。
