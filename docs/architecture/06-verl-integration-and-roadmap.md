# 06. 新版 `verl` 集成方案与分阶段演进路线

本文档说明 `lego-rl` 如何以**零侵入、薄适配**的方式接入新版 `verl` 包，避免重蹈“绑定旧版代理导致无法升级”的覆辙，并给出清晰的工程实施路线图与验收标准。

---

## 1. 新版 `verl`（`0.11.0.dev` 实测核对）统一集成架构（`LegoAgentLoopManager`）

以下挂载点已对照本地克隆的上游 `verl`（`0.11.0.dev`）V1 源码（`agent_loop.py`、`agent_loop_tq.py`、`tq_schema.py`、`streaming_dataloader.py`）核对确认。`lego-rl` **统一采用 `LegoAgentLoopManager`（通过 `verl` 官方 `agent_loop_manager_class` 插件口接入）**，不维护受限的单轨 `AgentLoopBase` 分叉路径，且完全不修改 `verl` 源码。

### 1.1 架构决策：为什么选 `LegoAgentLoopManager` 而不选单轨 `AgentLoopBase`？

对比 `verl 0.11.0.dev` 提供的两种官方扩展口：

| 对比维度 | 仅继承 `AgentLoopBase`（已弃选） | 实现 `LegoAgentLoopManager` via `agent_loop_manager_class` **【唯一选定方案】** |
| :--- | :--- | :--- |
| **可见视野** | 仅可见**单条轨迹**（外层 `AgentLoopWorkerTQ._run_prompt` 循环起 $n$ 个孤立 session） | 拥有**完整 Prompt Group 全局视野**（掌控 `EnvGroupBuilder` 全生命周期与全部并发 session） |
| **故障容错** | 上游 `AgentLoopWorkerTQ` 中任意 1 条 session 报错即标记整组 `PROMPT_FAILURE`，整组算力浪费 | 原生支持单条重试、组超时截断与 **Partial-Group Fallback**（有效样本数达标即成组提交） |
| **外部黑盒 Harness** | 极难操控外部 Agent 生命周期与会话隔离 | 原生掌控外部 Harness（Claude Code / SWE-agent 等）全生命周期与本地 Token-Tracking Proxy |
| **高级算法支持** | 无法做组级 Pairwise Judge、`BASELINE_PROBE` 额外采样与跨轨迹快照分叉；且上游 `AgentLoopOutput.as_dict()` 限制 `topk_log_probs` 仅支持单轮 | 完整覆盖所有高级场景，并直接绕开单轮限制；**同时 100% 向下兼容最简单的单轮/多轮环境** |

> **核心结论**：`LegoAgentLoopManager` 在能力上是单轨 `AgentLoopBase` 的**严格超集**，而其对 `verl` 的契约边界极其精简（仅需实现 `create()`、`generate_sequences(prompts: TensorDict) -> None`，以及 77 行的 `tq_schema` 协议）。统一走这一条路径既避免维护两套适配代码，又能真正支撑复杂 Harness 与大规模生产级 RL。

### 1.2 新版 `verl 0.11.0.dev` 精确挂载点清单

| 新版 `verl` 扩展面 | `lego-rl` 对应实现 | 职责与数据契约 |
| :--- | :--- | :--- |
| **`agent_loop_manager_class` + `TransferQueue` (`tq_schema`)** (`verl.trainer.ppo.v1.streaming_dataloader` / `tq_schema`) | `LegoAgentLoopManager` (`lego_rl.adapters.verl.manager`) | 配置 `actor_rollout_ref.rollout.agent.agent_loop_manager_class` 即可零侵入挂载；实现 `create()` 与非阻塞 `generate_sequences(prompts: TensorDict) -> None`，驱动 `GroupRolloutCoordinator` 与 Ray Workers 执行全组调度、Harness 编排与 Partial-Group Fallback，并严格按 `tq_schema`（`{uid}` / `{uid}_{session_id}` / `{uid}_{session_id}_{index}`）向 `TransferQueue` 写入变长 `TensorDict` 与 staleness 标签（`min_global_steps` / `max_global_steps`）。 |
| **`LLMServerClient` & `TokenOutput`** (`verl.workers.rollout.llm_server` / `replica`) | `VerlPolicyClient` (`lego_rl.adapters.verl.llm_client`) | 封装 `llm_client.generate(request_id, prompt_ids=..., sampling_params=...) -> TokenOutput`，利用 sticky session 共享 KV prefix cache，从 `TokenOutput.extra_fields["global_steps"]` 精确提取权重版本 `policy_version`，采集 `log_probs`、`routed_experts` 及 top-k/stability 元数据。 |
| **`Continuous Token Builder` & `TransferQueue` TensorDict 契约** (`verl.utils.tokenizer.continuous_token_wiring` / `tq_schema`) | `VerlContinuousTokenBuilder` & `VerlTrajectoryConverter` (`lego_rl.adapters.verl`) | 封装 `verl` 原生 `ContinuousTokenBuilder`（`build_initial_tokens` / `merge_assistant_tokens` / `merge_context_tokens`，含模型特定边界 token 裁剪对齐）实现 `ConversationTokenBuilder` 协议；将对齐后的 `PackedSubTrajectory` 直接打包为符合 `verl` V1 `TransferQueue` 契约的变长 `TensorDict`（`prompts`, `responses`, `response_mask`, `loss_mask`, `input_ids`, `position_ids`, `rollout_log_probs`, `routed_experts`, `rollout_topk_*`, `rm_scores`, 以及含 `turn_provenance_refs` 的 `extra_fields`）与 `tq_schema` tags（`min_global_steps` / `max_global_steps`）。 |
| **Worker 装配与 `verl` 工具解析复用** (`verl.experimental.agent_loop.tool_parser` / Hydra) | `factory.py` (`lego_rl.adapters.verl.factory`) | 默认 Hydra Worker 装配器，负责拉起 Ray/本地 `LegoRolloutWorker`、复用 `verl` 内置多家族 `ToolParser`，并直接把 `rollout_log_probs` 及 `verl` 原生多轮采样字段对齐写入 `TransferQueue`；**所有 RL 算法（Rollout IS/RS、Score Centering、PPO/GRPO/StableReinforce Loss 与 Advantage）100% 留给上游 `verl`，`lego-rl` 不实现 `loss_hooks`**。 |

可选的 `lego_rl.task_spec_converter` 指向一个接收行字典并返回 `TaskSpec` 的同步函数，预检与 Worker 在环境路由前调用。默认保留标准行映射。转换器应只做轻量字段映射，将判分数据放入 `ground_truth`。

环境装配由 `bridge.environment_config` 负责，`adapters.verl.rollout_config` 负责合并和校验全局、单环境和多域参数。原 `adapters.verl.factory` 的公开导入路径保持可用。Worker 与离线评测使用同一个已解析域名选择构建器和分域参数，原始 `TaskSpec.domain` 保持不变。默认工厂创建的 Worker 关闭时会释放注册表资源。手动传入注册表时默认由调用方关闭，可通过 `owns_env_registry=True` 转移给 Worker。

> **关键依赖兼容性提示（实测发现）**：上游 `verl 0.11.0.dev` 在 `verl/pyproject.toml` 中声明了 `requires-python = ">=3.10,<3.13"`（受 PyTorch / vLLM / SGLang 原生 wheel 栈约束）。`Remote Env Server` 等独立服务可以使用任意 Python 版本（如 3.13+），但 `lego-rl` 包本身需要能装进 `verl` 的 `.venv`（供 `adapters/verl` 被 import），因此 `lego-rl` 已在 `pyproject.toml` 中声明 `requires-python = ">=3.12"`（`.python-version = 3.12`，同时兼容 3.12 与 3.13+）。

---

## 2. 外部黑盒 Agent Harness 的可选兼容方案

虽然 `lego-rl` 的主力范式是 **“通用解耦 Environment + Bridge 掌控 TITO 采样”**，但实际业务中偶尔仍需要接入黑盒外部 Agent（如 Claude Code / SWE-agent / OpenHands CLI，它们内部自己写死了多轮逻辑，只认 OpenAI/Anthropic HTTP API）。

`lego-rl` 通过 **[`bridge/harness_proxy.py`](../../src/lego_rl/bridge/harness_proxy.py)**（`LocalHarnessProxy`）与 **[`bridge/harness_runner.py`](../../src/lego_rl/bridge/harness_runner.py)**（`AgentHarness` / `SandboxedAgentHarness` / `SubprocessAgentHarness` / `HarnessEnvironment`）完整兼容外部黑盒 Harness，并已通过 `lego_rl.environment.type: harness` 接入 `factory.py` 与 `LegoRolloutWorker`，同时保住核心架构底线：
1. **紧贴训练侧启动本地回环代理**：`EpisodeRunner` 在 Worker 本机按需拉起共享 `LocalHarnessProxy`（随机端口 `127.0.0.1:0`），通过 URL 路由 `/sessions/{sid}/v1/chat/completions`（支持 `stream: true` SSE）直接转发给 `VerlPolicyClient`（走 `LLMServerClient` TITO），并支持强制以训练侧采样参数（含 `topk_log_probs`）覆盖外部 Agent 默认值。
2. **语义前缀连续性与自动切分**：按语义规范化比对历史消息（兼容 OpenAI SDK 对 `content: null/""`、`tool_calls.index`、JSON 空白的微调），仅在发生真实 Context Compaction / 改写历史时触发 `TrajectoryPacker` 切分 `SubTrajectory`。
3. **统一编排与洁净室验证**：通过 `SandboxedAgentHarness` 无缝衔接 `SandboxProvider` + 策略无关的 `CleanRoomVerifier`（或任意自定义 `Verifier`），完整复用 `GroupRolloutCoordinator` 的 Partial-Group Fallback、超时与 `INFRA_ERROR` 重试。完整示例见 [`examples/environments/harness_coding/`](../../examples/environments/harness_coding/)。

---

## 3. 配置驱动的组合式设计（“乐高积木”理念）

`lego-rl` 的名字源于其像乐高一样自由组合四个正交维度，互不耦合：

```yaml
# 实际可用的 Hydra 配置结构（对应 src/lego_rl/adapters/verl/factory.py 与 examples/recipes/verl_v1_grpo_multi_domain.yaml）
# 通过 verl CLI 传入时，顶层新增节点使用 `+lego_rl...` 覆盖语法：
actor_rollout_ref:
  rollout:
    agent:
      num_workers: 4
      agent_loop_manager_class: lego_rl.adapters.verl.manager.LegoAgentLoopManager

lego_rl:
  tool_parser: "hermes"                 # 复用 verl 原生 ToolParser（无工具环境自动跳过解析，多域零冲突）
  environment:
    type: "remote_http"                 # 4 种通用接入模式: "custom" | "custom_group" | "remote_http" | "harness"
    endpoint: "http://env-server:8080"
    use_task_id_only: true
  sandbox:
    provider: "harbor"                  # "local" | "harbor" | "code_pool" | "warm_pool" | "k8s"
    backend: "modal"                    # harbor: docker | modal | daytona | e2b | kata
    max_concurrent_acquires: 16         # 限制瞬时容器冷启动/构建并发峰值
  rollout:
    group_size: 8
    min_group_size: 6                   # Partial-Group Fallback 阈值
    max_turns: 30
    reset_timeout_s: 60.0
    step_timeout_s: 30.0
    verify_timeout_s: 120.0
    episode_timeout_s: 900.0
    max_staleness: 4                    # 半异步陈旧度上限
    infra_error_retries: 2              # infra_error 自动重试，严禁当 0 分
    retry_after_first_turn: false       # 容器任务推荐：仅重试首轮前启动故障，防 GRPO 采样偏置
  provenance:
    record_rollout_logprobs: true
    record_sampling_logprobs: true
    record_stability_info: false        # 仅在需要 TransferQueue 之外的外部侧车存储时开启
    ttl_s: 1800.0
  debug:
    dump_jsonl_dir: null                # 填目录路径即可开启无锁抽样 + 错误 100% 轨迹 JSONL 落盘
    sample_rate: 0.05
    always_log_errors: true
```

只要更换配置中的任意一块积木（例如把 `sandbox.provider` 从 `local` / `harbor` 换成 `warm_pool` / `k8s`，或把 `environment.type` 从 `custom` 换成 `remote_http` / `harness`），其余三层代码**零修改**。每个配置项的精确类型、默认值及 `verl` V1 Score Centering 必配清单见 [**`docs/guides/configuration-reference.md`**](../guides/configuration-reference.md)。

---

## 4. 仓库协作、上游升级与 `uv` 原生工作流

### 4.1 为什么这套设计能抗住 `verl` 上游快速演进？

`verl` 社区迭代非常快，保持长期可维护性的关键在于将 `verl` API 接触面严格压缩在 `src/lego_rl/adapters/verl/` 这一个薄适配目录下：
- **所有环境、Verifier、沙箱适配、Provenance 契约与编排逻辑 100% 在适配层之外**；
- 当 `verl` 升级新版本（例如 `tq_schema` / `TransferQueue` 契约或 `LLMServerClient` API 演进）时，只需要更新 `adapters/verl/` 中极少数适配文件并通过契约集成测试，即可完成全栈升级。

### 4.2 `verl` 仓库管理与 `uv` 原生开发规范（严禁 `git submodule`）

- **不将 `verl` 作为 `git submodule` 嵌入 `lego_rl`**，避免破坏 `lego_rl.env` 的轻量化依赖边界与制造 detached HEAD / 指针冲突。
- **采用两级渐进协作策略**：
  - **Level 0（默认部署与日常开发）**：仅维护 `lego_rl` 单仓库，`verl` 作为 `[project.optional-dependencies]` 由 `pyproject.toml` + `uv.lock` 精确锁定版本；使用或上集群部署只需拉取 `lego_rl` 并执行 `uv sync --extra verl`。
  - **Level 1（需修改 `verl` 源码打补丁时）**：在兄弟目录 `../verl` 独立克隆维护（`upstream` 指向上游 `verl-project/verl`，`origin` 指向私有镜像仓或公开 fork）。本地联调通过原生 `uv` 命令切换 editable 源（如 `uv add --optional verl --editable ../verl` 或临时配置 `[tool.uv.sources]`），补丁验证通过后在 `pyproject.toml` 锁死目标 `rev` 并保持定期 `git rebase upstream/main`。
- **全流程使用原生 `uv` 命令**：依赖增删用 `uv add` / `uv remove`，环境同步用 `uv sync`，运行脚本与测试用 `uv run -m <module>` / `uv run pytest`。

---

## 5. 分阶段演进路线图与完成状态（Phased Roadmap）

以下四个阶段的核心架构与代码实现均已完成落地并通过契约测试：

### Phase 0（已完成）：契约落地与最小闭环（纯 CPU 可验证，不依赖 GPU 集群）
- **交付物**：
  - `lego_rl.env`（`Environment`, `ToolEnvironment` + `@tool`, `EnvGroupBuilder`, `VerifyContext`, `Verifier`, `TaskSpec`, `RewardResult`, `RemoteEnvServer/Client`, `RemoteEnvGroupBuilder`）；
  - `lego_rl.provenance`（`TurnSamplingRecord`, `MemoryProvenanceStore`, `PluginTensorRegistry`）；
  - `lego_rl.bridge`（`EpisodeRunner`, `GroupRolloutCoordinator`, `ConversationTokenBuilder`, `TrajectoryPacker` + Prefix Continuity Check + `infra_error` 隔离）；
  - 自包含示例环境（[`examples/environments/calculator_math/`](../../examples/environments/calculator_math/)）+ Mock Policy Client + 完整单元/契约测试（验证零 `verl`/`torch` 依赖）。

### Phase 1（已完成）：新版 `verl` V1 适配（`LegoAgentLoopManager`）、Harbor 沙箱与离线评测
- **交付物**：
  - `lego_rl.adapters.verl`：
    - `LegoAgentLoopManager` & `LegoRolloutWorker`（对接 `agent_loop_manager_class` 与 `TransferQueue` `tq_schema`，统一覆盖简单单轨、复杂多轮、多任务分域路由与按域 `rollout` 覆盖、组级调度与 Partial-Group Fallback）；
    - `VerlPolicyClient`（封装 `LLMServerClient` + 精确提取 `global_steps` + 按环境是否声明工具自动门控 `verl` `ToolParser`）、`VerlContinuousTokenBuilder`、`VerlTrajectoryConverter` 与 4 种通用模式 Hydra Worker `factory`；
  - `lego_rl.sandbox`（`SandboxProvider` SPI + `LocalSubprocessSandboxProvider` + `HarborSandboxProvider` + `SandboxEnvironment`，配合 [`examples/environments/terminal_bench/`](../../examples/environments/terminal_bench/) 示范 Post-Rollout Test Injection）；
  - `lego_rl.bridge.eval_runner`（离线批量 Eval 与分域指标汇总）、`OpenAIPolicyClient`、`LocalHarnessProxy`（本地 Token-Tracking Proxy）、`RolloutJsonlLogger`（`lego_rl.debug` 抽样与错误轨迹落盘）以及 `lego_rl.cli`（`uv run lego-rl check-data` 训练前静态预检 CLI）。

### Phase 2（已完成）：`verl` 原生多轮张量直通与可组合验证积木（纯本职收口，不越界写算法）
- **已交付**：
  - **原生多轮张量直通 `TransferQueue`**：在 `TurnSamplingRecord` / `TrajectoryPacker` / `VerlTrajectoryConverter` 中补齐 `verl` 原生 `routed_experts` 与多轮 `rollout_topk_ids` / `rollout_topk_log_probs` / `rollout_support_complete` 的对齐透传（精确对齐 `prompt_length - 1` 预测位偏移，零算法代码，直接交由上游 `verl` 的 `score_centering.py` 与 Router Replay 消费）；
  - **防作弊模式 2（策略无关双阶段 `CleanRoomVerifier` 积木）**：[`CleanRoomVerifier`](../../src/lego_rl/sandbox/clean_room.py) 提取纯产物后立刻释放 rollout 沙箱，并在全新洁净室沙箱中执行验证后交由可插拔 `scorer(outcome, ctx)` 自由打分（Python 修复示例见 [`examples/environments/python_bugfix/`](../../examples/environments/python_bugfix/)）；
  - **异步 Model-Based Judge 示例**：[`examples/verifiers/llm_judge.py`](../../examples/verifiers/llm_judge.py)（独立异步 Judge Endpoint，严格隔离 `INFRA_ERROR`）。
- **按需可选项**：`TreeRolloutCoordinator`（纯 rollout 侧树状分叉调度器，按实际算法需求再实现）。

### Phase 3（已完成）：超大规模沙箱治理（千级~万级并发生产级）
- **已交付**：
  - [`StatelessCodePoolProvider`](../../src/lego_rl/sandbox/code_pool.py)：Tier 1 无状态轻量代码执行池适配（兼容 SandboxFusion `/run_code`，同时提供直调 `run_code()` 与 `SandboxProvider` SPI）；
  - [`WarmPoolBroker` & `WarmPoolSandboxProvider`](../../src/lego_rl/sandbox/warm_pool.py)：独立温池 Broker 参考服务与客户端（按镜像预热温池、`prefetch_images` 批量预取、`503` 背压限流、锁保护 Lease Reaper 孤儿回收、Prometheus `/metrics` 指标暴露）；
  - [`K8sSandboxProvider`](../../src/lego_rl/sandbox/k8s.py)：加固型 Kubernetes Pod 后端（默认 `runtimeClassName="gvisor"`、Default-Deny Egress 标签、CPU/内存/临时磁盘硬限与禁用 ServiceAccount token 挂载，配套 [`examples/recipes/k8s_sandbox_network_policy.yaml`](../../examples/recipes/k8s_sandbox_network_policy.yaml)），可与 `WarmPoolBroker` 自由组合。

### 当前状态与后续实测事项

- **已验证（纯 CPU + 真实 GPU）**：
  - **全量纯 CPU 契约与单元测试套件**（`uv run pytest`，<7 秒）：覆盖 Phase 0–3 全部核心模块、包依赖隔离红线（`tests/test_import_boundaries.py`）与 5 个自包含示例环境；
  - **真实 GPU 轻量冒烟测试**（[`tests/test_gpu_verl_e2e.py`](../../tests/test_gpu_verl_e2e.py)，通过 `LEGO_RL_RUN_GPU_TESTS=1 uv run pytest tests/test_gpu_verl_e2e.py -v -s` 触发）：对标 `NeMo-Gym` 与 `uni-agent` 的轻量测试金字塔，在 ~3–4 分钟内验证独立 SGLang `EvalRunner` + SSE `LocalHarnessProxy` + `LLMJudgeVerifier` 链路，以及多域混合（有工具多轮 + 无工具单轮）`verl` V1 `separate_async` GRPO + `TransferQueue` 数值对齐健康度。
- **待按集群环境实测**：vLLM + Score Centering（`topk_log_probs`）实机训练，以及外部基础设施依赖的真实 SandboxFusion / Docker·Modal Harbor / 生产 K8s gVisor 集群联调。

---

## 6. 核心风险与缓解措施

| 风险 | 潜在影响 | 缓解策略 |
| :--- | :--- | :--- |
| **`verl` 上游 `TransferQueue` / `tq_schema` / `LLMServerClient` 接口变动** | 适配层报错 | 将 `verl` 依赖死锁在 `adapters/verl/` 单目录，CI 中固定测试矩阵并维护契约测试。 |
| **采样引擎（vLLM/SGLang）不直接返回截断后 `sampling_logprobs`** | 截断采样下缺少归一化采样分布 | `VerlPolicyClient` 优先读取引擎提供的 `extra_fields["sampling_log_probs"]`；在未截断温度采样（`top_p >= 1.0` 且 `top_k <= 0`）下自动精确复用 `rollout_logprobs`；截断采样且引擎未提供时置为 `None`，直接配合上游 `verl` 的 `rollout_is` / Score Centering (`topk_log_probs`) 使用。 |
| **长尾沙箱拖垮 GRPO 吞吐** | GPU 利用率暴跌、staleness 飙升 | 强制配置 `step_timeout_s` / `episode_timeout_s` + Partial-Group Fallback + Oversampling 早停（监控截断分布偏差）。 |
| **恶意或 Bug 代码逃逸/耗尽宿主机资源** | 影响共享集群稳定性 | 严格禁止在 GPU 节点跑沙箱；Tier 2 强制使用 gVisor/Kata/MicroVM + 默认断网 + Lease Reaper。 |
