# 04. 算法扩展信息与 Sampling Provenance 传导设计（StableReinforce 等）

本文档专门解答大规模 RL 中最容易踩坑、但对算法正确性生死攸关的问题：

> **核心职责分工红线（什么活归什么模块）**：
> - **所有 RL 训练算法**（PPO / GRPO / RLOO / Rollout IS & RS / Score Centering / `StableReinforce` / Advantage 与 Loss 计算）**100% 归属上游 `verl`**（`core_algos.py`、`rollout_corr_helper.py`、`score_centering.py`）。`lego-rl` **严禁**实现任何算法 Loss 或 Advantage 计算逻辑。
> - **`lego-rl` 只负责“无损数据管道（Lossless Passthrough）”**：在保持环境对采样零感知的前提下，精确采集推理引擎 `TokenOutput` 输出的采样元数据，按多轮 `response_mask` 严格对齐后直通写入 `verl` V1 的 `TransferQueue` `TensorDict`。

---

## 1. 为什么传统环境代理框架在这里会翻车？

当算法从简单的同步 PPO/GRPO 演进到现代大规模异步/稳定化算法时，训练侧不再只需要 `(prompt_ids, response_ids, response_mask, reward)`，而是强依赖**采样时刻的精确分布与溯源信息（Sampling Provenance）**：

| 算法 / 特性 | 所需的额外采样或概率信息 | 数据体量特征 |
| :--- | :--- | :--- |
| **Rollout IS / RS (`verl rollout_is`)** | 采样引擎真实计算的 `rollout_logprobs` ($\log \pi_{\text{sampler}}$) | 轻量：逐 token 标量 `[L]`（float32） |
| **`StableReinforce`（Tinker / 异步稳定化 REINFORCE）** | 1) 精确的采样分布概率（含 top-p/top-k/temp 截断后归一化概率，防止 support mismatch）；<br>2) 序列溯源 ID (`sequence_id`) 与 `stability_info`；<br>3) 每轮生成时的 `policy_version`（衡量 staleness） | 轻量标量 `[L]` + 可选中等/重型 stability 摘要张量 |
| **MoE Router Replay** | 采样时每层每个 token 实际选中的专家索引 `routed_experts` | **极重**：`[L, num_layers, top_k]`（如 32k 序列 × 60 层 × 8 专家 ≈ 数十 MB/条） |
| **On-Policy Distillation / Entropy 正则** | Top-K 词表概率分布 `topk_token_ids` + `topk_logprobs`，或 `token_entropy` | 中~重：`[L, K]`（如 $K=16\sim 64$） |
| **Extra Sampling / Baseline Probes / Prefix Branching** | 额外采样的辅助轨迹（如方差缩减 baseline 采样、同一前缀分叉采样），可能只需提供 reward/baseline 而无需反传梯度 | 轨迹级/组级图结构（`group_id`, `parent_id`, `sample_role`） |

**如果采用全代理架构（Environment / AgentServer 包住推理请求，经由 HTTP JSON 传回文本）会造成三大灾难**：
1. **重分词漂移（Retokenization Mismatch）**：文本经工具/模板重新 encode 后，token 边界变化，采样 logprobs 彻底失效，Importance Sampling 比率爆炸。
2. **协议脆弱耦合**：每支持一种新算法（如 `StableReinforce` 或 `routed_experts`），就要同时改 Env 协议、HTTP Proxy、序列化格式。
3. **控制面 OOM 与带宽打满**：把 `[L, 60, 8]` 的 `routed_experts` 或 `[L, 64]` 的 top-k 概率塞进 JSON 或经由单控制器（Single-Controller）汇聚，集群会立刻因为序列化 CPU 与内存拷贝崩溃。

---

## 2. 核心解决方案：环境零感知 + 三级分级存储 + 精确对齐传导

`lego-rl` 吸收 **Thinking Machines Tinker (`record_stability_info` + `sequence_id`)** 与 **`verl` (`TransferQueue` 数据控制面分离)** 的双重精华，建立如下黄金法则：

> **法则 1（边界隔离）**：所有采样概率、专家路由、版本号、额外采样关系**严禁进入 `Environment` / `Sandbox`**。环境只收发语义级的 `Action` 和 `Observation`。
>
> **法则 2（原生零拷贝优先 + 可选侧车）**：所有 `verl` 原生采样张量（`rollout_log_probs`、`routed_experts`、`rollout_topk_ids`、`rollout_topk_log_probs`、`rollout_support_complete`）对齐后直通写入 `verl` 零拷贝 `TransferQueue`；可选的 `ProvenanceStore` 侧车仅保留给 `TransferQueue` 之外的非 `verl` 自定义调试/大对象。
>
> **法则 3（Token-In-Token-Out 严格对齐）**：所有多轮轨迹在 `TrajectoryPacker` 阶段以 `response_ids` 为唯一时间轴基准进行对齐、mask、切片与断言校验。

### 2.1 三级数据保存位置与生命周期

```mermaid
flowchart LR
    subgraph S1["Stage 1: 采样瞬间 (VerlPolicyClient)"]
        Gen["vLLM / SGLang generate()\nTokenOutput (ids, logprobs, routed_experts, topk, global_steps)"]
        Rec["TurnSamplingRecord\n(保留精确 token_ids + 采样元数据)"]
    end

    subgraph S2["Stage 2: 轨迹对齐打包 (TrajectoryPacker + VerlTrajectoryConverter)"]
        Pack["对齐拼接多轮 Turns\nEnv tokens: mask=0, 填安全哨兵值\nModel tokens: mask=1, 填精确采样值"]
        Out["verl V1 TransferQueue TensorDict (tq_schema)\n- prompts / responses / response_mask / loss_mask\n- rollout_log_probs / routed_experts / rollout_topk_* / rm_scores\n- extra_fields + min_global_steps / max_global_steps tags"]
    end

    subgraph S3["Stage 3: 算法训练消费（完全归属上游 verl）"]
        DP["TransferQueue -> Trainer Batch"]
        Algo["verl 原生算法引擎\n(core_algos / rollout_corr_helper / score_centering)"]
    end

    Gen --> Rec --> Pack --> Out --> DP --> Algo
```

#### 第一层：Rollout 内存态 — `TurnSamplingRecord`（位于 `lego_rl.provenance`）
每一轮调用 `AbstractPolicyClient.sample_turn()`（如 `VerlPolicyClient`）时，客户端为本次生成分配全局唯一 **`sequence_id`**，并记录：

```python
class TurnSamplingRecord(BaseModel):
    sequence_id: str                        # 全局唯一采样事件 ID（类 Tinker sequence_id）
    turn_index: int                         # 本轨迹第几轮
    policy_version: int                     # 生成本轮时的模型权重版本 step
    min_policy_version: int | None = None   # 跨步异步生成时的最小权重版本
    max_policy_version: int | None = None   # 跨步异步生成时的最大权重版本
    prompt_token_ids: list[int]             # 输入给推理引擎的精确 token IDs
    gen_token_ids: list[int]                # 推理引擎输出的精确 token IDs
    rollout_logprobs: list[float] | None = None   # 原始模型 log π_sampler(y_t | y_<t)
    sampling_logprobs: list[float] | None = None  # 经截断后的采样分布概率（若引擎提供或未截断）
    scalar_extras: dict[str, list[float]] = {}    # 其他轻量逐 token 标量，如 {"token_entropy": [...]}
    routed_experts: Any | None = None       # MoE Router Replay 专家索引（多轮增量保留前缀）
    topk_ids: Any | None = None             # Score Centering 采样器 top-k token IDs [n_gen, K]
    topk_logprobs: Any | None = None        # Score Centering 采样器 top-k logprobs [n_gen, K]
    support_complete: Any | None = None     # top-k 是否已覆盖完整截断支撑集 [n_gen]
    provenance_ref: ProvenanceRef | None = None   # 指向可选 Sidecar 外部对象的轻量引用
    finish_reason: str = "stop"
```

#### 第二层：`verl` 原生零拷贝数据面（`TransferQueue`）与可选 `ProvenanceStore`
- **默认生产路径（首选）：直通写入 `verl` V1 `TransferQueue` 专属列**
  - 上游 `verl` V1 的 `TransferQueue` 本身即为分布式零拷贝数据面，且上游训练器（`rollout_corr_helper.py`、`score_centering.py`、MoE Router Replay）直接从 `TransferQueue` `TensorDict` 读取 `rollout_log_probs`、`routed_experts`、`rollout_topk_ids`、`rollout_topk_log_probs`、`rollout_support_complete`。
  - 因此 `lego-rl` 不应再另起一套自定义 Ray ObjectStore Sidecar 与 `TransferQueue` 竞争，而是由 `VerlTrajectoryConverter` 将多轮张量按 `verl` 原生格式直接对齐写入 `TransferQueue`。
- **可选侧车：`ProvenanceStore`（仅用于非 `verl` / 用户自定义外部大对象）**
  - 当离线分析、自定义实验或非 `verl` 消费者需要在 `TransferQueue` 之外暂存自定义大对象时，可使用可选的 `ProvenanceStore`（带 UTC `time.time()` TTL 与显式 `delete` / `gc_expired` / `gc_older_than` 回收机制，彻底防内存泄漏）。

#### 第三层：进入 `verl` V1 Trainer — `TransferQueue` (`tq_schema` TensorDict) 与 Plugin Tensor Registry
当一条轨迹结束后，`TrajectoryPacker` 将所有轮次的 `TurnSamplingRecord` 与环境返回的 observation tokens 合并打包，`VerlTrajectoryConverter` 直接将其转换为符合 `verl` V1 `tq_schema` 契约的变长 `TensorDict` 写入 `TransferQueue`：
1. **原生一等字段直接映射**（零适配损耗）：
   - `prompts` ← 初始 prompt token IDs
   - `responses` ← 完整多轮 token 序列（Model tokens + Env observation tokens）
   - `response_mask` / `loss_mask` ← Model tokens 为 `1`，Env/Tool observation tokens 为 `0`
   - `rollout_log_probs` ← 对齐后的 `rollout_logprobs`（Env token 位置填 `0.0`）
   - `routed_experts` ← 若开启 MoE Router Replay 且走原生路径，则按总序列长度对齐透传
   - `rollout_topk_ids` / `rollout_topk_log_probs` / `rollout_support_complete` ← 若开启 `topk_log_probs > 0`（如 Score Centering），按 `[prompt_len + response_len, K]` 在预测位偏移 `prompt_len - 1` 处严格对齐填充直通
   - `rm_scores` ← 奖励分值张量（与 `responses` 等长，默认落于末位有效 token）
2. **声明式扩展字段注册表（`PluginTensorRegistry`）**：
   - 任何需要随响应逐 token 对齐的轻量扩展字段只需注册 `FieldSpec`，无需修改 `TrajectoryPacker` 核心代码：
     ```python
     FieldSpec(name="sampling_logprobs", align="response", dtype="float32", pad_value=0.0, mask_zero_fill=0.0)
     FieldSpec(name="token_policy_versions", align="response", dtype="int32", pad_value=-1, mask_zero_fill=-1)
     ```
   - 轻量逐 token 扩展张量直接作为 `TensorDict` 字段写入 `TransferQueue`（随训练 batch 自动对齐切分 micro-batch）；`min_global_steps` / `max_global_steps` 写入 `tq_schema` tags 供 `verl` 原生陈旧度过滤与算法直接消费。

---

## 3. 端到端数据透传闭环（`lego-rl` 止步于 `TransferQueue`）

为了明确职责边界，下面追踪一条多轮轨迹在 `lego-rl` 与 `verl` 之间的交接点：

1. **采样采集（`VerlPolicyClient`）**：调用 `LLMServerClient.generate()` 获取 `TokenOutput`，提取 `token_ids`、`log_probs`、`extra_fields["global_steps"]`（精确 `policy_version`）以及可选的 `routed_experts` / `response_topk_*`。
2. **环境交互（完全隔离）**：仅将语义级 `Action` 发给 `Environment.step()`；环境返回的 `Observation` 由 `ConversationTokenBuilder` 做增量编码追加到上下文，环境全程不接触 token 或概率。
3. **对齐打包（`TrajectoryPacker` + `VerlTrajectoryConverter`）**：
   - `response_ids = [turn1_gen, turn1_obs, turn2_gen, turn2_obs, ...]`
   - `response_mask = [1...1, 0...0, 1...1, 0...0, ...]`
   - `rollout_log_probs` / `sampling_logprobs` / `token_policy_versions` 及 `verl` 原生 `routed_experts` / `rollout_topk_*` 严格对齐后直接写入 `TransferQueue`。
4. **交由 `verl` 消费**：后续的 Advantage 估计、PPO / GRPO / Rollout IS & RS / Score Centering / 自定义 Loss 全部由上游 `verl` Trainer 独立完成，`lego-rl` 不介入任何训练期算法计算。

---

## 4. 两个高危边界场景的防错设计

### 4.1 场景 A：多轮截断与上下文压缩（Context Compaction）
在长程 Coding/Terminal Agent 中，对话很容易触及 32k/64k 上下文上限，触发上下文压缩（Summarization / 丢弃早期工具输出）。
- **常见错误**：强行把压缩前后的 token 拼在同一条 `response_ids` 里——这会导致压缩后的 token 在训练前向传播时看到的 prefix 与采样时的 prefix 完全不同，**重要性采样数学前提彻底崩塌**！
- **`lego-rl` 强制规则**：
  1. `ConversationTokenBuilder.append_turn()` 始终保留历史精确 `token_ids`（绝不对过去模型输出做二次重分词），仅对新到达的环境观察做增量 delta 编码；如果模型自身模板（如剥离旧 `<think>`）或 `ContextCompactor` 改写了历史前缀，则返回更新后的 `next_prompt_ids`。
  2. `TrajectoryPacker` 在打包前校验 `new_prompt_ids` 是否严格等于 `prev_prompt_ids + prev_gen_ids + prev_obs_ids`（Prefix Continuity Check）；一旦检测到 prefix 断裂，**立即切分为一条新的 `SubTrajectory`**！
  3. 同一 episode 产生的多条 `SubTrajectory` 共享同一个 `session_id`（以及 `extra_fields["episode_id"]`），按 `tq_schema.trajectory_key(uid, session_id, i)` 批量写入 `TransferQueue`。**与上游 `verl` V1 的配合说明**：上游 `verl` V1 的 GRPO 多子轨迹路径（`verl/trainer/ppo/v1/utils.py`）原生按 `(uid, session_id)` 聚合：仅取该 session 最后一段子轨迹的分数参与组内 baseline 归一化，再将算出的 Advantage 广播回同一 session 下的所有 `SubTrajectory`（因此开启 Context Compaction 多子轨迹拆分时，推荐使用 `adv_estimator: grpo`；若使用自定义估计器，亦可直接依据 `session_id` 或 `extra_fields["episode_id"]` 做 Episode 级去重）。
  4. `PackedSubTrajectory` 保留每轮的 `TurnSpan(turn_index, start_idx, end_idx, step_reward)` 与 `parent_episode_id` / `branch_turn_index`，当触发长度截断时对所有 `align="response"` 张量、`provenance_spans` 与 `turn_spans` 执行**原子同步切片**并强制断言长度一致。

### 4.2 场景 B：额外采样（Extra Sampling / Baseline Probes / Tree Branching）
某些算法除了正常参与梯度更新的主轨迹外，还需要在同一状态或同一题目下做**额外采样**（例如：为了估计更低方差的 baseline 额外采 $K$ 条短轨迹、在关键工具步骤分叉进行 MCTS/Tree-GRPO 搜索、或者为校准采样分布做辅助探测）：

`lego-rl` 在 `TrajectoryGroup` 层通过显式图结构建模，而不需要破坏底层 `Environment`：

```python
class TrajectoryRole(str, Enum):
    PRIMARY = "primary"               # 正常参与优势计算与策略梯度反传
    BASELINE_PROBE = "baseline_probe" # 仅用于估计 baseline / 价值均值，梯度掩码为 0
    BRANCH_CHILD = "branch_child"     # 从父轨迹某一步分叉（共享 prefix / sandbox snapshot）

class TrajectoryMeta(BaseModel):
    episode_id: str
    group_id: str
    task_id: str
    role: TrajectoryRole = TrajectoryRole.PRIMARY
    parent_episode_id: str | None = None
    branch_turn_index: int | None = None
    trainable: bool = True            # role=BASELINE_PROBE 时自动默认设为 False
    status: TrajectoryStatus = TrajectoryStatus.COMPLETED
    error_detail: str | None = None
```

- **传导方式**：
  1. 额外的 `BASELINE_PROBE` 轨迹与 `PRIMARY` 轨迹在同一个 `TrajectoryGroup` 中完成 reward 收集与组级统计（如计算更精准的 baseline $b$ 或方差 $\sigma$）；
  2. 在进入 `verl` Trainer 前，可选择：**模式 A**（在 Bridge/Advantage 预处理阶段算完 baseline 后直接过滤掉 `trainable=False` 的轨迹，节省训练前向/反向 GPU 算力）；或 **模式 B**（保留入 batch 供 Trainer 内部自定义 `AdvantageEstimator` 消费，但将其 `response_mask` 整体置 0 以免污染梯度）。
  3. **Tree-Structured Rollout（树状分叉采样）与 `verl` 训练边界说明**：
     - **Rollout 与 Token 层面**：每个根节点到叶节点的路径天然是一条合法的 TITO token 序列（共享完全一致的 `prefix_token_ids`），推理侧借助 vLLM/SGLang Prefix Caching（RadixAttention）可自动零成本复用共享前缀 KV Cache；环境状态分叉依赖可选的 `SandboxProvider.snapshot()`，血缘通过 `parent_episode_id` / `branch_turn_index` 与 `TurnSpan` 记录。
     - **`verl` 训练支持边界**：上游 `verl` V1（`TransferQueue` + varlen FlashAttention sequence packing）原生支持**展平后的根-叶轨迹（Flattened Leaf Trajectories）**，因此可以在 Bridge / Advantage 层按树节点计算 Tree-GRPO / step-level advantage，并对共享前缀 token 做**去重掩码或按叶数 $1/k$ 降权**（防止共享前缀在策略梯度中被重复放大）后直接交给 `verl` 训练；但上游 `verl` 目前**不原生支持单次前向的 2D Tree-Attention Mask 压缩计算**（展平后各叶子会分别前向计算共享前缀）。
