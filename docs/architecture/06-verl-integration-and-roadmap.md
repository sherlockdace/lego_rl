# 06. 可选的 verl 适配器与升级策略

独立运行环境和评测见[使用示例](../../README_CN.md)。本页只描述 `lego_rl.adapters.verl`。它消费现有任务、交互和轨迹协议，所有训练计算由上游执行。

## 1. 对接基线

可选依赖固定为 [verl 0.11.0.dev0 的 da2978ea1dff19a50f3e19606c31db41f785eb78](https://github.com/verl-project/verl/commit/da2978ea1dff19a50f3e19606c31db41f785eb78) 和 `TransferQueue==0.1.12`。固定开发版的提交可以复现所需的 [V1 队列协议](https://github.com/verl-project/verl/blob/da2978ea1dff19a50f3e19606c31db41f785eb78/verl/trainer/ppo/v1/tq_schema.py)。之前锁定的 0.10.0 缺少该模块。版本限制仅作用于可选依赖，Python 3.12 使用 `uv sync --locked --extra verl`，Python 3.13+ 会跳过该扩展的依赖。

升级时同步检查上游 Python 范围、TransferQueue 版本、管理器签名、采样返回值、队列键与张量对齐。更新 `pyproject.toml` 及 `uv.lock` 后运行独立评测和适配器契约测试，再在配有模型与推理引擎的主机上执行 GPU 冒烟测试。CPU 测试无法确认真实分布式运行时兼容性。

## 2. 接入路径

先跑通独立环境，再按[适配器配置](../guides/configuration-reference.md)接入。配置模板见[多域示例](../../examples/recipes/verl_v1_grpo_multi_domain.yaml)。算法、优化器、模型并行与权重同步由上游负责。

| 边界 | 实现与排查点 |
| --- | --- |
| 批次派发 | [LegoAgentLoopManager](../../src/lego_rl/adapters/verl/manager.py) 挂载在 `actor_rollout_ref.rollout.agent.agent_loop_manager_class`。保留上游 `generate_sequences(prompts) -> None` 调用形式，按组分发给 Worker。 |
| 资源初始化 | [factory](../../src/lego_rl/adapters/verl/factory.py) 组装本地或 Ray Worker。环境注册与按域路由复用独立评测逻辑。调用 `aclose()` 等待在途工作并关闭持有的资源。 |
| 输入 | [dataset](../../src/lego_rl/adapters/verl/dataset.py) 处理队列 UID、原始消息与业务字段。队列键限制只适用于 UID，原生任务 ID 可以包含下划线。 |
| 配置 | [rollout_config](../../src/lego_rl/adapters/verl/rollout_config.py) 区分训练和验证设置。验证的采样和组大小来自上游 `val_kwargs`。预检和默认启动路径共用 Worker 工厂、并发数和侧车租期的[配置校验](../guides/configuration-reference.md)。 |
| 采样 | [VerlPolicyClient 与 VerlContinuousTokenBuilder](../../src/lego_rl/adapters/verl/llm_client.py) 按每轮[剩余预算](04-sampling-provenance-and-algorithms.md)请求生成，处理实际 token、工具调用、模型版本和可选采样信息。 |
| 交付 | [converter](../../src/lego_rl/adapters/verl/converter.py) 转换[对齐后的轨迹](04-sampling-provenance-and-algorithms.md)，[tq_backend](../../src/lego_rl/adapters/verl/tq_backend.py) 写入原生队列。组无效时标记失败，基础设施错误不产生零分样本。 |

训练和验证分区都需要真实策略采样。Worker 在写入第一条会话前，按该分区的 `min_group_size` 检查打包后仍含可训练 token 的主轨迹数。一条主轨迹即使切成多段也只计一次。探针和仅有评分的结果不计入。数量不足时只写入 `PROMPT_FAILURE`，可在独立评测中查看有效评分。

工具返回后可能因轮数或长度限制直接结束。此时 `rm_scores` 中的终止奖励落在最后一个模型生成的 token 上，尾部观察仍保留在上下文中，掩码和奖励均为零。这样 GAE 跳过观察位置时仍能读到终止奖励。逐步奖励的分配见 [`place_step_rewards`](../guides/configuration-reference.md)。

本地和 Ray 派发都会立即返回。调用 `await manager.wait_all()` 等待派发和 Worker 内的评测全部结束。无效组沿用队列中的 `PROMPT_FAILURE` 标记。对于队列写入失败等后台任务未处理的异常，管理器和 Worker 各自保留首个未报告的异常，在后续提交、等待或关闭时向调用方抛出。关闭时即使发生异常也会执行资源清理。

## 3. 验证与升级

```bash
uv run pytest tests/test_environment_config.py tests/test_verl_adapter.py
```

CPU 契约测试可在没有训练框架的机器上执行。真实集群还需匹配的模型、推理引擎和 GPU。按 [GPU 测试](../../tests/test_gpu_verl_e2e.py) 配置后运行，保留可选依赖。

```bash
LEGO_RL_RUN_GPU_TESTS=1 LEGO_RL_GPU_MODEL_PATH=/path/to/model \
  uv run --locked --extra verl pytest tests/test_gpu_verl_e2e.py -v -s
```

双卡训练测试保留 DeepCoder 原有的正确性检查，并用[测试专用环境](../../tests/gpu_smoke_env.py)给通过的回答按长度加分，让不同的正确回答也能产生组内分差。两步训练的梯度范数都应有限，至少一步必须为正。如果两步都为零，先检查同组采样是否全部同分，再排查掩码和训练数据交付。

升级时在独立分支验证本地 Worker、Ray 派发、验证集隔离和两种上游运行模式。兄弟仓库联调及依赖锁定规则见 [AGENTS.md](../../AGENTS.md)。增加其他训练框架时直接适配其批次与采样接口，无需沿用此处的队列约定。
