# 环境与评测示例

从仓库根目录运行命令。环境目录包含任务实现与测试，跨任务配置在 [recipes](recipes/) 中。首次使用可从[快速上手](../docs/guides/quickstart-and-env-guide.md)开始。

## 环境索引（`examples/environments/`）

| 环境 | 领域 | 展示特性 | 沙箱 / 部署方式 | 入口 |
| :--- | :--- | :--- | :--- | :--- |
| [`calculator_math`](environments/calculator_math/) | Math + Tool Use | 最小 `@tool` + `ToolEnvironment` 多轮工具分发与自定义 `verify(ctx)` | 纯进程内（Tier 0） | [`environments/calculator_math/env.py`](environments/calculator_math/env.py) |
| [`deepcoder`](environments/deepcoder/) | Competitive Coding (DeepCoder / LCBv5) | 竞赛题 Parquet 导出、`stdio`/`functional` 双判题、`verl` Score Centering 脚本 | `local` / `code_pool` / `harbor` / `k8s` | [`environments/deepcoder/README.md`](environments/deepcoder/README.md) |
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

代码示例可能使用宿主机子进程。请只在隔离的测试环境中运行可信任务。多域脚本的 API 地址与模型可通过 `--base-url` 和 `--model` 指定。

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
uv run python -m examples.recipes.eval_openai_api

# 6. 用原始 JSONL 对应的转换器预检数据集并干跑 env.reset()
uv run lego-rl check-data examples/environments/python_bugfix/data/example.jsonl \
  --adapter native --config examples/environments/python_bugfix/configs/eval.yaml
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
