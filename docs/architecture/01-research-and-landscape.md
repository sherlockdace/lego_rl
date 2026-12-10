# 01. 调研分析、原始想法验证与设计边界

本文档对大规模 Agentic RL 训练框架的业界主流方案进行系统调研，逐条审视项目立项时的核心想法，并明确 **`lego-rl`** 的定位、借鉴边界与非目标（Non-Goals）。

---

## 1. 对原始想法的逐条验证

在正式设计前，我们对立项提出的四个核心直觉进行逐条评估：

| 原始想法 | 评估结论 | 核心原因与关键修正 |
| :--- | :--- | :--- |
| **1. 以新版 `verl` 作为底层训练底座，不从零重写训练框架** | **完全正确** | `verl` 已具备生产级 HybridFlow 调度、FSDP/Megatron-LM 训练、vLLM/SGLang 异步推理、Token-In-Token-Out (TITO) `AgentLoop`、`TransferQueue` 数据面解耦以及 `rollout_is` / `routed_experts` 支持。**关键修正**：绝不 fork 或魔改 `verl` 内部训练内核，而是通过 `verl` 官方扩展面做“薄适配层 + 独立环境层”，确保可平滑跟随上游升级。 |
| **2. 不用 `uni-agent`，想要类似 `NeMo-Gym` 的通用环境与打分框架** | **方向正确，但需规避代理陷阱** | `uni-agent` 定位偏向外部黑盒 Agent Harness（如 SWE-agent / Claude Code）接入网关，对通用 RL 环境建模（状态机、多环境组合、细粒度 Reward、独立单测与离线 Eval）偏重且与 `verl` 运行时耦合较深。**关键修正**：借鉴 `NeMo-Gym` 的 **Resources Server（状态 + 工具 + Verifier 解耦）**，但**绝不借鉴其把 Model Server（LLM 采样代理）放入环境侧的做法**——推理采样必须留在训练框架一侧，否则会破坏 TITO 与算法采样元数据回传。 |
| **3. 环境与训练框架完全解耦，同时支持 `StableReinforce` / Score Centering 等需额外采样/概率信息的算法** | **最核心的架构张力，必须显式解开** | 一旦把环境做成纯 HTTP 代理并包住模型推理，额外概率信息（如 `rollout_log_probs`、采样器 top-k 分布 `rollout_topk_*`、MoE `routed_experts`）就会在网络序列化与重分词中丢失或失真。**解法**：采用 **控制面-推理面-环境面三权分立** + **原生对齐直通 `verl` `TransferQueue`**（辅以按需可选的 `ProvenanceStore` 侧车），使环境层对概率和算法 **100% 无感知**，采样元数据在训练侧无损闭环传导。 |
| **4. 参考 MAI-2 (`Rocket`) / Thinking Machines (`Tinker`)，但保持克制；决定 Sandbox 是否使用 `Harbor`** | **非常清醒，决定权已落地** | `lego-rl` 的核心价值是**“把 Environment & Sandbox 优雅地与 `verl` 融合”**，而非重造多租户算力平台或万卡弹性集群控制器。**Sandbox 明确决策**：核心层抽象极简 `SandboxProvider` SPI；**阶段一默认集成 Harbor** 快速承接 Terminal-Bench / Docker / Modal / Daytona 生态；**中大规模通过独立 Warm Pool Broker + K8s/gVisor 替换后端**，环境代码零修改。 |

---

## 2. 业界框架横向深度调研

### 2.1 `verl`（新版架构）与 `uni-agent`

- **`verl` 新版（`0.11.0.dev` / V1）核心演进**：
  1. **`LLMServerClient` + Continuous Token (TITO)**：基于 Ray Actor 与 `asyncio` 的多轮异步推理架构，支持 sticky session KV cache 复用与原生 Continuous Token 校验，避免多轮对话与 `<think>` / tool call 特殊 token 的二次分词（retokenization）漂移。
  2. **可替换的 `agent_loop_manager_class` + `TransferQueue` (`tq_schema`)**：V1 训练器将控制流与数据流彻底解耦，允许通过配置项 `agent_loop_manager_class` 整体替换 rollout 调度管理器，并按极简的 `tq_schema`（`{uid}` / `{uid}_{session_id}` / `{uid}_{session_id}_{index}`）直接写入无 padding 的变长 `TensorDict`（原生支持多子轨迹、`SESSION_FAILURE` 与 `min_global_steps`/`max_global_steps` staleness 过滤）。
  3. **Rollout Correction (`rollout_is` / `rollout_rs`) 与 MoE `routed_experts`**：原生支持基于 `rollout_log_probs` 的重要性采样修正、离群拒绝采样与 MoE 路由回放。
- **`uni-agent` 的定位与局限**：
  - 强项：通过 OpenAI/Anthropic 兼容 Gateway 将黑盒外部编码代理接入 `verl`，把聊天流翻译为 token 轨迹。
  - 局限：依赖 `verl` 生态运行，缺少“环境即独立一等公民”的轻量级本地开发/评测体验；对需要高度定制状态转移、组合式 Reward Rubric、以及需要额外算法采样原语的场景灵活性不足。

### 2.2 NVIDIA `NeMo-Gym`

- **核心架构**：彻底的微服务拆分——`HeadServer`（生命周期与路由）、`AgentServer`（编排循环）、`ModelServer`（推理代理，负责抓 `token_ids` 与 `logprobs`）、`ResourcesServer`（任务数据、工具执行、Cookie Session 状态隔离与 `POST /verify` 验证器）。
- **值得吸收的精华**：
  - `ResourcesServer` 的职责划分极度清晰：**Session 级状态隔离 + 工具集合 + 独立 `/verify` 打分接口 + 结构化指标聚合**。
  - 环境与训练器完全通过网络协议隔离，不依赖具体训练框架。
- **不能直接接入新版 `verl` 的根本原因**：
  1. **强绑定特定推理代理**：现有 `verl` 集成 recipe 深度依赖特定版本的 vLLM Responses API Proxy（`responses_api_models/vllm_model`），难以直接兼容新版 `verl` 的 Ray-native `LLMServerClient`、SGLang 后端及权重热同步机制。
  2. **四层 HTTP 服务运维过重**：在纯训练集群内引入全量 HTTP 中转推理流，在长上下文 + top-k logprobs / `routed_experts` 场景下会产生巨大的序列化与带宽开销。
  3. **采样权倒置**：将 Model Server 放在环境侧，意味着每次训练算法需要新的采样信息（如 `StableReinforce` stability info），都要修改环境框架的推理代理。

### 2.3 Thinking Machines Lab：`Tinker` & `Tinker Cookbook`

- **核心哲学**：控制逻辑归用户（本地轻量 Python 写 Env、Reward、Loss 编排），分布式 GPU 算力归后端（仅暴露 `sample()`、`forward_backward()`、`optim_step()`、`save_state()` 四个极简原语）。
- **最值得 `lego-rl` 借鉴的两大设计**：
  1. **四级 RL 抽象（`Env` -> `EnvGroupBuilder` -> `Transition` / `Trajectory` -> `TrajectoryGroup`）**：
     - 相比传统单条轨迹的 Gym 接口，`EnvGroupBuilder` 原生为一题多采（GRPO / RLOO，同题 $G$ 个环境实例共享任务配置、组内计算相对优势）而生，极其干净。
  2. **`StableReinforce` 的 Provenance 引用机制（`record_stability_info` + `sequence_id`）**：
     - 采样客户端开启 `record_stability_info=True` 后，采样引擎在服务端 session 级缓存稳定化所需概率元数据，并只向调用方返回一个轻量 **`sequence_id`**；训练侧在提交 loss 计算时凭 `sequence_id` 关联回原始采样概率，且数据自带超时过期（TTL）。
     - 这一设计完美解答了“重型采样元数据该放哪里、如何不污染环境层”的难题。

### 2.4 Microsoft MAI-2：`Rocket` 异步 RL 基础设施

- **背景**：为 2.8T MoE 基础模型（MAI Base 2）做免蒸馏、长周期（数周至数月）大规模 RL 爬坡而建，基于 Ray Actor + 定制 SGLang Sampler Fleet + 独立 Learner 集群 + 沙箱执行环境（SEEs）。
- **最值得 `lego-rl` 借鉴的三条工程铁律**：
  1. **Staleness 与组级拖尾治理（Group Straggler Control）**：在 GRPO 中，同组内 1 个卡死或极慢的沙箱会拖垮整组样本的时效性，造成严重 off-policy drift。协调层必须支持组级超时、部分完成策略和最大陈旧度（`max_staleness`）淘汰。
  2. **故障隔离（Fault Isolation）**：容器 OOM、网络超时、镜像拉取失败等基础设施异常必须与“模型做错题”严格区分，标记为 `infra_error` 并重试或剔除，**严禁当作 `reward = 0` 污染梯度**。
  3. **采样-训练数值一致性通道**：在长程多轮训练中，微小采样-训练分布偏差会被不断放大，框架层必须保障 TITO 与采样概率的无损传递。

### 2.5 `Harbor`（Terminal-Bench 官方执行框架）

- **定位**：将 Agent 任务清晰拆分为 **Task（指令 + Dockerfile + Verifier）**、**Agent Harness**、**Sandbox Backend（Docker / Modal / Daytona / E2B 等）**，已与 `SkyRL` 等 RL 框架集成。
- **优势**：极快的冷启动研发速度、标准化的任务打包规范、丰富的现成 Benchmark（Terminal-Bench 2.0/3.0 等）与多云沙箱后端。
- **局限**：原生抽象偏向评测/Trial 维度，在数千至上万并发自建集群 RL 训练下，缺乏专用的 **Warm Pool（容器温池）管理、同题多 rollout 快照复用、K8s etcd 削峰调度**，且不覆盖纯函数/轻量代码执行等无需重型 OS 容器的场景。

---

## 3. 综合对比矩阵

| 维度 | `verl` + `uni-agent` | `NeMo-Gym` | `Tinker Cookbook` | `MAI-2 Rocket` | **`lego-rl`（本设计）** |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **核心定位** | 训练引擎 + 黑盒 Agent 网关 | 微服务环境/验证器平台 | 托管算力 API + 极简 RL 抽象 | 万卡级自研全栈异步 RL | **`verl` 与通用环境/沙箱的解耦融合层** |
| **环境与训练解耦度** | 低~中（绑在 verl 生态） | 极高（HTTP 微服务） | 高（纯 Python `Env`） | 中~高（Ray 内部抽象） | **极高（零 `verl`/`torch` 依赖，支持进程内与远程服务双形态）** |
| **采样控制权归属** | 训练侧（`LLMServerClient`） | 环境侧代理（`ModelServer`） | 后端服务（`sample()`） | 独立 Sampler Fleet | **训练侧（直连 `verl`，保证 TITO 与零损耗元数据）** |
| **算法扩展元数据（Score Centering / Router Replay / TIS）** | 通过 `AgentLoopOutput.extra_fields`（部分特性仅限单轮） | 易受 HTTP 代理与序列化限制 | `sequence_id` + 服务端缓存 | 内核级定制一致性 | **多轮原生对齐直通 `TransferQueue` + 可选 `ProvenanceStore(sequence_id)`** |
| **沙箱管理策略** | 绑定 FaaS / SWE-ReX | 各 ResourcesServer 自管 | 用户自接 Modal/本地 | Azure Container Apps / SEE | **`SandboxProvider` SPI：阶段一用 Harbor，大规模切 WarmPool/K8s** |
| **工程复杂度** | 中 | 中~高（4层服务部署） | 低（用户侧）/ 极高（平台侧） | 极高 | **低~中（克制聚焦，只做融合层）** |

---

## 4. `lego-rl` 的设计原则与明确非目标（Borrow vs. Skip）

### 4.1 明确目标（In-Scope）
1. **环境一等公民化**：提供完全独立于 `verl` 与 `torch` 的环境、工具与 Verifier 协议，一次编写，同时支持单元测试、离线 Eval 与大规模 RL 训练。
2. **与新版 `verl` 无缝低侵入融合**：以 `verl` V1 官方 `agent_loop_manager_class` 插件面（`LegoAgentLoopManager` + `TransferQueue` `tq_schema`）为唯一统一入口，零魔改接入 `verl` 的训练引擎、推理池与 Rollout Correction 管线，完整覆盖从简单任务到复杂外部 Harness 与组级调度的全部场景。
3. **算法扩展信息一等支持**：为 `StableReinforce`、Rollout IS/RS、MoE Router Replay、额外采样等算法提供无损、防 OOM、严格对齐的 Provenance 存储与传导管道。
4. **可扩展的沙箱治理**：通过 `SandboxProvider` SPI 统一纳管轻量执行池、Harbor 生态与大规模自建 K8s 温池。

### 4.2 明确非目标（Non-Goals / Out-of-Scope）
为了防止系统膨胀成另一个难以维护的巨无霸，以下内容明确**不做**：
- **不实现任何 RL 训练算法、Loss 函数或 Advantage 估计器**：PPO / GRPO / RLOO / Rollout IS & RS / Score Centering 等训练侧数学逻辑 100% 归属上游 `verl`，`lego-rl` 绝不实现 `loss_hooks`。
- **不重写分布式训练后端**：FSDP / Megatron-LM / 参数同步 / 权重切分全部交给 `verl`。
- **不维护定制推理引擎 Fork**：直接使用 `verl` 管理的 vLLM / SGLang，不自行魔改推理算子。
- **不做多租户 SaaS 托管平台**：不复刻 Tinker 的云端多租户 LoRA 池化调度服务。
- **不做超大规模集群底层运维控制器**：万卡级硬件故障热替换留给底层 Ray / Kubernetes 基础设施，不在 `lego-rl` 内重造轮子。
