# 01. 环境、评测与训练框架的边界

设计目标是让同一任务能被独立智能体、离线评测器和不同训练框架调用。当前保留一个仓库，按依赖方向和运行入口拆分。跨进程隔离是部署选项，只有需要隔离资源、隐藏判分数据或复用其他语言的服务时才引入 HTTP。

## 各项目解决什么问题

| 一手资料 | 值得复用的思路 | 在 lego-rl 中的取舍 |
| --- | --- | --- |
| Thinking Machines [Tinker Cookbook](https://tinker-docs.thinkingmachines.ai/tutorials/cookbook-abstractions/env-and-envgroupbuilder/) | 单个环境维护一次交互的状态，组构建器创建同题的多个环境并支持组级判分 | 常规任务只写环境工厂。需要共享题目生成、组内比较时使用 `custom_group`。训练客户端留给调用方。 |
| [Google ADK 评测标准](https://github.com/google/adk-docs/blob/main/docs/evaluate/criteria.md) | 工具调用轨迹、最终回答可以分别评价 | 验证器通过 `VerifyContext` 读取动作与最终输出，分项记录在 `RewardResult.components`。只在任务确实要求固定顺序时检查工具序列，避免误判其他正确路径。 |
| [NVIDIA NeMo Gym](https://github.com/NVIDIA-NeMo/Gym) | 资源服务封装任务工具、会话和验证 | 轻量任务用 `ToolEnvironment`，重型验证交给远程服务或独立 CPU 沙箱。简单任务省去服务编排。 |
| [Uni-Agent Gateway](https://github.com/verl-project/uni-agent/blob/main/docs/source/concepts/gateway-and-trajectories.md) | 普通模型 API 评测与需要逐 token 轨迹的执行有不同的数据要求 | 常规评测直接注入策略客户端，已有外部智能体按需使用 Harness 和本地代理。只有训练适配器理解队列格式。 |
| [Harbor 任务配置](https://github.com/harbor-framework/harbor/blob/main/docs-mintlify/tasks/configuration.mdx)及[后端](https://github.com/harbor-framework/harbor/blob/main/src/harbor/models/environment_type.py) | 任务目录、环境镜像与运行平台可以分别选择 | 目录解析留在 Terminal-Bench 示例，核心提供可选执行后端。详见[沙箱组合](05-sandbox-management.md)。 |

## 换任务或换运行框架时改哪里

1. **任务定义**由 `TaskSpec`、`Environment`、`Verifier` 表达。自有循环可以直接驱动环境，结束后在 `finally` 调用 `close()`。环境不接触策略版本、token、队列键或训练参数。
2. **独立运行**由 `bridge.evaluate_from_config` 处理配置、域路由、并发和资源释放。只需传 `lego_rl` 配置、任务和策略客户端。自定义数据通过 `task_spec_converter` 转换，可以使用自己的主键和输入字段。外部 API 的文本与本地字节计数只适用于评测，无法还原引擎实际采样的 token 及概率。
3. **训练接入**是独立的可选消费者。自带循环的框架可以直接驱动环境。需复用调度的框架在自己的适配器中将批次转为 `TaskSpec`，实现 `AbstractPolicyClient` 和对应的 token 构建器，调用 `GroupRolloutCoordinator.run_group()`，检查有效组并将轨迹转为它的原生格式。新适配器无需实现 verl 的 Worker、UID 或 TransferQueue 协议。
4. **验证边界**见[隔离测试](../../tests/test_import_boundaries.py)和[独立运行测试](../../tests/test_environment_config.py)。每次升级训练框架时，保留同一份原生环境配置和评测结果作为回归基准。只有一个已落地的训练后端，暂不引入所有框架必须继承的训练基类。

跨任务共享代码应能单独测试，且有明确的复用场景。评测规则、文件布局、问题生成和隐藏测试处理放在各自的任务包。训练算法、优化器、优势计算、权重同步和训练参数检查交给外部框架。
