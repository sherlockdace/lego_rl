# `lego-rl` Examples

参考 NeMo-Gym 的按环境自治管理方式，`examples/` 目录采用 **「具体环境」与「通用启动配方」分离** 的两层结构，确保随着环境数量增加依然保持清晰整洁：

```text
examples/
├── README.md                                  # 本导航文档
├── environments/                              # 具体任务环境（每个环境一个独立自包含目录）
│   ├── calculator_math/                       # 纯 Python 多轮工具数学环境（@tool + ToolEnvironment）
│   │   ├── configs/env_defaults.yaml          # 工具描述与算术表达式安全阈值配置
│   │   ├── env.py                             # AST 安全算术求值 + @tool calculate + ANSWER:<n> 打分
│   │   └── test_env.py                        # 纯 CPU 单元测试
│   ├── deepcoder/                             # Qwen3-4B-Instruct-2507 + DeepCoder/LCBv5 + Score Centering
│   │   ├── README.md                          # 模型/数据集选型与 3 步开训说明
│   │   ├── configs/env_defaults.yaml          # 提示词模板、判题超时与数据集参数配置
│   │   ├── prepare_data.py                    # 从 HuggingFace 导出 DeepCoder (train) + LCBv5 (val) Parquet
│   │   ├── env.py                             # 代码块提取 + 沙箱判题（兼容 stdio & functional 竞赛题）
│   │   ├── train.sh                           # 上游 verl V1 GRPO + Score Centering 启动脚本
│   │   └── test_env.py                        # 纯 CPU 单元测试
│   ├── harness_coding/                        # 外部黑盒 Agent Harness（SSE 流式 + CleanRoomVerifier + type=harness）
│   │   ├── README.md                          # 外部 Harness 接入说明与 verl 配置片段
│   │   ├── configs/env_defaults.yaml          # HTTP / 沙箱命令执行超时配置
│   │   ├── harness.py                         # OpenAI stream=True 外部 Coding Agent + SandboxedAgentHarness
│   │   └── test_harness.py                    # 纯 CPU 端到端单测
│   ├── python_bugfix/                         # Clean-Room 防作弊 Python 代码修复环境（SandboxEnvironment + CleanRoomVerifier）
│   │   ├── README.md                          # 环境说明、数据结构与运行方式
│   │   ├── env.py                             # 沙箱准备、Python 补丁风控、Clean-Room 打分 & RemoteEnvServer CLI
│   │   ├── data/example.jsonl                 # 轻量烟雾测试数据集（3 条真实 Bug 修复任务）
│   │   ├── configs/env_defaults.yaml          # 补丁黑名单、默认测试命令与超时配置
│   │   ├── configs/verl_grpo.yaml             # 该环境的 verl V1 GRPO 配置
│   │   └── test_env.py                        # 纯 CPU 单元测试（自动被 uv run pytest 纳入 CI）
│   └── terminal_bench/                        # Harbor / Terminal-Bench 2.0 终端评测适配环境（SandboxEnvironment）
│       ├── README.md                          # Harbor 数据集导出 Parquet、防刷分判分与训练指南
│       ├── env.py                             # Harbor 任务/缓存加载、大夹具懒加载 + Post-Rollout reward.{txt,json} 验证
│       ├── configs/env_defaults.yaml          # 默认测试命令、内联字节阈值与判分配置
│       ├── configs/verl_grpo.yaml             # Harbor + 无偏首轮前重试 verl V1 GRPO 配置
│       └── test_env.py                        # 纯 CPU 单元测试
├── verifiers/                                 # 可复用的任务侧 Verifier 示例
│   ├── configs/llm_judge.yaml                 # Judge 系统提示词与评分阈值配置
│   └── llm_judge.py                           # OpenAI 兼容 API LLM-as-a-Judge Verifier（支持 CoT 提取与故障隔离）
└── recipes/                                   # 跨环境的通用评测 / 多域训练 / 集群安全模板
    ├── eval_openai_api.py                     # 通用 OpenAI 兼容 API 多域离线评测脚本
    ├── eval_openai_api.yaml                   # 离线评测默认 API 参数与示例任务配置
    ├── k8s_sandbox_network_policy.yaml        # K8s 沙箱 Namespace、gVisor RuntimeClass 与 Default-Deny NetworkPolicy 清单
    └── verl_v1_grpo_multi_domain.yaml         # 多域混合 verl V1 GRPO 配置模板（含按域 rollout 覆盖）
```

---

## 环境索引（`examples/environments/`）

| 环境 | 领域 | 展示特性 | 沙箱 / 部署方式 | 入口 |
| :--- | :--- | :--- | :--- | :--- |
| [`calculator_math`](environments/calculator_math/) | Math + Tool Use | 最小 `@tool` + `ToolEnvironment` 多轮工具分发与自定义 `verify(ctx)` | 纯进程内（Tier 0） | [`environments/calculator_math/env.py`](environments/calculator_math/env.py) |
| [`deepcoder`](environments/deepcoder/) | Competitive Coding (DeepCoder / LCBv5) | 面向 `Qwen3-4B-Instruct-2507`（LCBv6 ~35.1%）、24K 真实竞赛题 Parquet 导出、`stdio`/`functional` 双判题、`verl` Score Centering 脚本 | `local` / `code_pool` / `harbor` / `k8s` | [`environments/deepcoder/README.md`](environments/deepcoder/README.md) |
| [`harness_coding`](environments/harness_coding/) | Coding (External Harness) | 外部黑盒 OpenAI Agent（URL 路由 + SSE `stream=True`）、`CleanRoomVerifier` 防作弊、一键 `lego_rl.environment.type=harness` | `local` / `harbor` / `warm_pool` / `k8s` | [`environments/harness_coding/README.md`](environments/harness_coding/README.md) |
| [`python_bugfix`](environments/python_bugfix/) | Coding / Debug | `SandboxEnvironment` 多轮 `bash`、`CleanRoomVerifier` 双沙箱补丁验证、Python 专属补丁风控、`RemoteEnvServer` | `local` / `harbor` / `warm_pool` / `k8s` | [`environments/python_bugfix/README.md`](environments/python_bugfix/README.md) |
| [`terminal_bench`](environments/terminal_bench/) | Terminal / Harbor | `HarborTaskAdapter`（`environment/Dockerfile` 构建上下文 + 大夹具懒加载）+ Post-Rollout 防刷分 `/logs/verifier/reward.{txt,json}` 判分 | `harbor` / `local` / `k8s` | [`environments/terminal_bench/README.md`](environments/terminal_bench/README.md) |

## 通用启动配方（`examples/recipes/`）

| 文件 | 用途 |
| :--- | :--- |
| [`recipes/eval_openai_api.py`](recipes/eval_openai_api.py) | 使用 DeepSeek / OpenAI / 本地 vLLM 等 OpenAI 兼容 API 跑多域离线多轮评测（数学 + 终端，配置位于 [`eval_openai_api.yaml`](recipes/eval_openai_api.yaml)） |
| [`recipes/verl_v1_grpo_multi_domain.yaml`](recipes/verl_v1_grpo_multi_domain.yaml) | 将多个环境通过 `LegoAgentLoopManager` 接入上游 `verl` V1 GRPO 训练的参考 Hydra 配置 |
| [`recipes/k8s_sandbox_network_policy.yaml`](recipes/k8s_sandbox_network_policy.yaml) | 生产 K8s 沙箱集群的 `Namespace`、`gvisor` `RuntimeClass` 与 Default-Deny / Egress-Proxy `NetworkPolicy` 清单 |

---

## 快速体验

```bash
# 1. 运行核心与所有示例环境的纯 CPU 单元测试（无需 GPU / API Key）
uv run pytest -v

# 2. 单独运行 python_bugfix 环境测试（含 Clean-Room 防作弊与 RemoteEnvServer 测试）
uv run pytest examples/environments/python_bugfix/test_env.py -v

# 3. 使用真实 OpenAI 兼容 API 运行 python_bugfix 离线评测
export DEEPSEEK_API_KEY="sk-..."
uv run python examples/environments/python_bugfix/env.py --mode eval

# 4. 将 python_bugfix 启动为独立 HTTP RemoteEnvServer（隐藏测试严格留在服务端）
uv run python examples/environments/python_bugfix/env.py --mode serve --port 8100

# 5. 运行跨多域通用离线评测脚本
uv run python examples/recipes/eval_openai_api.py

# 6. 上 GPU 训练前 1 秒静态预检数据集、配置与 env.reset() 干跑
uv run lego-rl check-data examples/environments/python_bugfix/data/example.jsonl \
  --config examples/environments/python_bugfix/configs/verl_grpo.yaml
```

---

## 如何新增一个示例环境

每新增一个环境，在 `examples/environments/<env_name>/` 下遵循统一骨架即可：

1. `README.md`：任务说明、数据 schema、评测与训练命令；
2. `env.py`：`load_tasks()` + 环境工厂 + 可选 CLI（`--mode eval` / `--mode serve`）；
3. `data/example.jsonl`：3–5 条轻量真实样本，保证开箱可跑且可用于 CI 回归；
4. `configs/verl_grpo.yaml`：对应的 `verl` V1 训练配置覆盖；
5. `test_env.py`：至少包含正向通过、失败归零及关键边界/防作弊的纯 CPU 单测（`uv run pytest` 会自动发现并运行）。

> **依赖管理约定**：轻量示例直接复用仓库根 `pyproject.toml`；仅当某个环境确实存在重型或冲突第三方依赖、需独立镜像部署时，才在该环境目录内按需添加独立的 `pyproject.toml`。
