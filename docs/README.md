# `lego-rl` 文档导航

文档按读者角色分为 **「使用指南（`guides/`）」** 与 **「架构设计规范（`architecture/`）」** 两个子目录：

---

## 使用指南（`docs/guides/`）— 新手与日常使用必读

| 文档 | 内容 |
| :--- | :--- |
| [`guides/quickstart-and-env-guide.md`](guides/quickstart-and-env-guide.md) | **1. 入门必读**：5 分钟纯 CPU 上手、4 种常见环境接入概览、接入 `verl` V1 基本步骤与新手避坑清单 |
| [`guides/custom-integration-guide.md`](guides/custom-integration-guide.md) | **2. 自定义适配实战**：适配自己的 `Environment` / `EnvGroupBuilder`（`custom_group`）、非 Python 远程服务 5 端点协议、外部 CLI/SDK Agent Harness（`LocalHarnessProxy` 原理与 `SubprocessAgentHarness`）、私有云沙箱 `SandboxProvider` SPI + `WarmPoolBroker` 及内部 Judge 服务 |
| [`guides/configuration-reference.md`](guides/configuration-reference.md) | **3. 全量参数手册**：`RemoteEnvServer`/`Environment`/`Sandbox` 三层并发图解、`lego_rl.*` 与 `verl` V1（GRPO+TIS / Megatron / Score Centering）配置字典、Parquet 列契约 |

---

## 架构设计规范（`docs/architecture/`）— 原理深挖与贡献者参考

| 文档 | 内容 |
| :--- | :--- |
| [`architecture/01-research-and-landscape.md`](architecture/01-research-and-landscape.md) | 业界方案调研（`verl` / `uni-agent` / `NeMo-Gym` / `Tinker` / `MAI-2 Rocket` / `Harbor`）与 Borrow-vs-Skip 边界 |
| [`architecture/02-system-architecture.md`](architecture/02-system-architecture.md) | 三权分立总体架构、多轮 Rollout 时序图、包结构与依赖隔离红线、拖尾与 `INFRA_ERROR` 治理 |
| [`architecture/03-environment-and-reward-protocol.md`](architecture/03-environment-and-reward-protocol.md) | `Environment`、`EnvGroupBuilder`、`RemoteEnvServer` 协议与可组合 `Verifier` / 防作弊验证模式 |
| [`architecture/04-sampling-provenance-and-algorithms.md`](architecture/04-sampling-provenance-and-algorithms.md) | 采样元数据无损直通 `TransferQueue` 边界、TITO 连续性校验与 Context Compaction 切分 |
| [`architecture/05-sandbox-management.md`](architecture/05-sandbox-management.md) | Tier 0/1/2 分级执行模型、Harbor 评估、`SandboxProvider` SPI、大规模 K8s WarmPool 与实操部署速查 |
| [`architecture/06-verl-integration-and-roadmap.md`](architecture/06-verl-integration-and-roadmap.md) | 新版 `verl` V1 挂载点、`LocalHarnessProxy` 兼容方案、组合式配置与 Phase 0–3 演进状态 |

---

## 其他入口

- 示例环境与启动配方：[`examples/README.md`](../examples/README.md)
- 贡献者与 AI Agent 架构红线：[`AGENTS.md`](../AGENTS.md)
