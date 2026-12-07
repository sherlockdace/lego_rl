# 04. 算法扩展信息与 Sampling Provenance 传导设计（StableReinforce 等）

本文档专门解答大规模 RL 中最容易踩坑、但对算法正确性生死攸关的问题：

> **对于 `StableReinforce`、Rollout Importance Sampling (IS/RS)、MoE Router Replay、On-Policy Distillation 或需要额外采样（Extra Sampling / Probe Rollouts）的算法，这些额外的采样数据与概率信息应该保存在哪里？如何在保持“环境与训练完全解耦”的前提下，无损、高效地传导至 `verl` Trainer？**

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
> **法则 2（分级存储）**：按张量体积分为 **Inline 标量层** 与 **Sidecar 引用层（`ProvenanceStore`）**，重张量绝不走控制面拷贝。
>
> **法则 3（Token-In-Token-Out 严格对齐）**：所有多轮轨迹在 `TrajectoryPacker` 阶段以 `response_ids` 为唯一时间轴基准进行对齐、mask、切片与断言校验。

### 2.1 三级数据保存位置与生命周期

```mermaid
flowchart LR
    subgraph S1["Stage 1: 采样瞬间 (PolicySamplingClient)"]
        Gen["vLLM / SGLang generate()\nTITO + logprobs + extra"]
        Rec["TurnSamplingRecord\n(内存中保存轻量标量 + sequence_id)"]
        Sidecar[("ProvenanceStore Sidecar\n(Ray ObjectStore / TQ / Plasma)\n存重张量: stability_info / routed_experts / topk")]
    end

    subgraph S2["Stage 2: 轨迹打包 (TrajectoryPacker)"]
        Pack["对齐拼接多轮 Turns\nEnv tokens: mask=0, prob=0.0\nModel tokens: mask=1, 填精确值"]
        Out["verl V1 TransferQueue TensorDict (tq_schema)\n- prompts / responses / response_mask / loss_mask\n- rollout_log_probs / routed_experts / rm_scores\n- extra_fields (轻量扩展张量 + provenance_refs)"]
    end

    subgraph S3["Stage 3: 训练消费 (verl Trainer / Loss Worker)"]
        DP["TransferQueue -> Trainer Batch"]
        Hydrate["Loss Hydration Hook\n按 sequence_id 批量拉取重张量\n计算 StableReinforce / IS / Distillation Loss"]
        GC["Step 完成或 TTL 到期\n自动 GC 释放 Sidecar 内存"]
    end

    Gen -->|"Inline: token_ids, rollout_logprobs,\nsampling_logprobs, policy_version"| Rec
    Gen -->|"Heavy Tensors (by ref)"| Sidecar
    Sidecar -->|"返回轻量 ProvenanceRef(sequence_id)"| Rec
    Rec --> Pack
    Pack --> Out
    Out --> DP
    DP --> Hydrate
    Sidecar -.->|"按需零拷贝读取"| Hydrate
    Hydrate --> GC
```

#### 第一层：Rollout 内存态 — `TurnSamplingRecord`（位于 `lego_rl.provenance`）
每一轮调用 `PolicySamplingClient.sample_turn()` 时，客户端为本次生成分配全局唯一 **`sequence_id`**，并记录：

```python
class TurnSamplingRecord(BaseModel):
    sequence_id: str                        # 全局唯一采样事件 ID（类 Tinker sequence_id）
    turn_index: int                         # 本轨迹第几轮
    policy_version: int                     # 生成本轮时的模型权重版本 step
    prompt_token_ids: list[int]             # 输入给推理引擎的精确 token IDs
    gen_token_ids: list[int]                # 推理引擎输出的精确 token IDs
    rollout_logprobs: list[float] | None    # 原始模型 log π_sampler(y_t | y_<t)
    sampling_logprobs: list[float] | None   # 经 temp/top-p/top-k 截断后的真实采样分布概率
    scalar_extras: dict[str, list[float]]   # 其他轻量逐 token 标量，如 {"token_entropy": [...]}
    provenance_ref: ProvenanceRef | None    # 指向 Sidecar 重张量的轻量引用
    finish_reason: str
```

#### 第二层：重型张量侧车 — `ProvenanceStore`（基于 `sequence_id` 引用）
借鉴 Tinker 的 `record_stability_info=True` 机制（session-scoped + TTL 过期），但在自建 `verl` 集群中实现为插拔式 **`ProvenanceStore`**：
- **默认生产实现：`TransferQueue` 专属列（首选）或带显式 Owner 的分片 Sidecar Store**
  - 在 `verl` V1 路径下，优先将重张量直接写入 `TransferQueue` 零拷贝数据面专属字段、由 Trainer 按需拉取，避免绕开 Ray `ObjectRef` 的 Ownership/GC 模型导致 `ObjectLostError`；
  - 若确需跨 step 独立侧车存储，由常驻分片 Ray Actor 或外部 KV Store 显式持有对象生命周期；`ProvenanceRef.expires_at_ts` 统一采用 **UTC Unix 时间戳（`time.time()`）**，确保跨节点可比。
  - 控制面只传递一个几十字节的引用对象：
    ```python
    class ProvenanceRef(BaseModel):
        sequence_id: str
        backend: str              # "ray_obj" | "transfer_queue" | "memory"
        object_key: str           # 序列化后的 ObjectRef ID 或 TQ Slot Key
        schema_name: str          # 如 "stable_reinforce_v1" / "topk_logprobs_k16"
        policy_version: int
        expires_at_ts: float      # TTL 时间戳，防止丢弃轨迹导致内存泄漏
    ```
- **防泄漏机制（极关键）**：
  - 如果某条轨迹在执行中因 `INFRA_ERROR` 或超时被丢弃，`GroupRolloutCoordinator` 立即调用 `provenance_store.delete(sequence_ids)`；
  - 即使 Worker 进程意外崩溃，每个 `ProvenanceRef` 也有明确的 `ttl_s`（或按 `current_step - policy_version > max_staleness + 2` 批量淘汰），彻底杜绝长周期训练下的内存缓慢泄漏。

#### 第三层：进入 `verl` V1 Trainer — `TransferQueue` (`tq_schema` TensorDict) 与 Plugin Tensor Registry
当一条轨迹结束后，`TrajectoryPacker` 将所有轮次的 `TurnSamplingRecord` 与环境返回的 observation tokens 合并打包，`VerlTrajectoryConverter` 直接将其转换为符合 `verl` V1 `tq_schema` 契约的变长 `TensorDict` 写入 `TransferQueue`：
1. **原生一等字段直接映射**（零适配损耗）：
   - `prompts` ← 初始 prompt token IDs
   - `responses` ← 完整多轮 token 序列（Model tokens + Env observation tokens）
   - `response_mask` / `loss_mask` ← Model tokens 为 `1`，Env/Tool observation tokens 为 `0`
   - `rollout_log_probs` ← 对齐后的 `rollout_logprobs`（Env token 位置填 `0.0`）
   - `routed_experts` ← 若开启 MoE Router Replay 且走原生路径，则按总序列长度对齐透传
   - `rm_scores` ← 奖励分值张量（与 `responses` 等长，默认落于末位有效 token）
2. **声明式扩展字段注册表（`PluginTensorRegistry`）**：
   - 任何新算法只需注册其扩展字段的元数据规则，无需修改 `TrajectoryPacker` 核心代码：
     ```python
     # 示例：为 StableReinforce 注册扩展字段
     FieldSpec(name="sampling_logprobs", align="response", dtype="float32", pad_value=0.0, mask_zero_fill=0.0)
     FieldSpec(name="token_policy_versions", align="response", dtype="int32", pad_value=-1, mask_zero_fill=-1)
     FieldSpec(name="turn_provenance_refs", align="non_tensor", hydrate_in_loss=True)
     ```
   - 轻量逐 token 扩展张量直接作为 `TensorDict` 字段写入 `TransferQueue`（随训练 batch 自动对齐切分 micro-batch）；
   - `turn_provenance_refs` 与 staleness 标签（`min_global_steps` / `max_global_steps`）写入 `extra_fields` / `tq_schema` tags；在 `verl` Trainer 真正运行自定义 Loss（例如 `compute_stable_reinforce_loss`）时，通过 `LossHydrationHook` 按 `sequence_id` 就近从本地/分布式 `ProvenanceStore` 拉取重张量，计算完毕立即释放引用！

---

## 3. 详细传导案例：以 `StableReinforce` 为例

为了验证整套机制的闭环性，我们追踪一条 `StableReinforce` 轨迹的完整数据流：

1. **采样配置开启**：训练配置指定 `algorithm.loss_fn = "stable_reinforce"`，`provenance.record_stability_info = True`。
2. **Turn 采样**：`VerlPolicyClient` 调用 `LLMServerClient.generate()` 时透传 `return_logprobs=True` 及所需的截断/稳定性采样参数；获取：
   - `rollout_logprobs`（原始分布 logprob）
   - `sampling_logprobs`（若使用 top-p/top-k，计算截断重归一化后的真实行为策略 $\pi_{\text{behavior}}$ 概率，防止 support violation）
   - 若算法需要额外分布统计（如 top-k 概率质量或自定义 stability tensor），写入 `ProvenanceStore` 并拿到 `ProvenanceRef(sequence_id=...)`。
3. **环境交互（完全隔离）**：仅将 `decode(gen_token_ids)` 及解析出的 `tool_calls` 封装为 `Action` 发给 `Environment.step()`；环境返回的 `Observation` 在 `Bridge` 层用同一份 Tokenizer 编码为 `obs_token_ids` 追加到上下文。
4. **轨迹对齐打包**：
   - `response_ids = [turn1_gen, turn1_obs, turn2_gen, turn2_obs, ...]`
   - `response_mask = [1...1, 0...0, 1...1, 0...0, ...]`
   - `sampling_logprobs = [turn1_s_lp, 0...0, turn2_s_lp, 0...0, ...]`
   - `token_policy_versions = [v1...v1, -1...-1, v2...v2, -1...-1, ...]`
   - `turn_provenance_refs = [ref_turn1, ref_turn2, ...]`（附带每个 ref 对应的 `[start_idx, end_idx)` token 区间偏移量！）
5. **Trainer 端消费**：
   - `verl` 计算当前训练策略 $\log \pi_\theta$；
   - `StableReinforce` Loss 函数直接读取训练 batch 中的 `sampling_logprobs`（及必要时按 `turn_provenance_refs` 水合出的 stability tensors），在 `float32` 下计算安全裁剪后的重要性采样比：
     $$\rho_t = \exp\Big(\text{clamp}(\log \pi_\theta(y_t) - \log \pi_{\text{behavior}}(y_t), -C, C)\Big)$$
   - 对 `response_mask == 0` 的环境观察 token 自动掩码归零；对超过 `max_staleness` 或越出 trust-region 边界的 token 应用掩码过滤。

---

## 4. 两个高危边界场景的防错设计

### 4.1 场景 A：多轮截断与上下文压缩（Context Compaction）
在长程 Coding/Terminal Agent 中，对话很容易触及 32k/64k 上下文上限，触发上下文压缩（Summarization / 丢弃早期工具输出）。
- **常见错误**：强行把压缩前后的 token 拼在同一条 `response_ids` 里——这会导致压缩后的 token 在训练前向传播时看到的 prefix 与采样时的 prefix 完全不同，**重要性采样数学前提彻底崩塌**！
- **`lego-rl` 强制规则**：
  1. `ConversationTokenBuilder.append_turn()` 始终保留历史精确 `token_ids`（绝不对过去模型输出做二次重分词），仅对新到达的环境观察做增量 delta 编码；如果模型自身模板（如剥离旧 `<think>`）或 `ContextCompactor` 改写了历史前缀，则返回更新后的 `next_prompt_ids`。
  2. `TrajectoryPacker` 在打包前校验 `new_prompt_ids` 是否严格等于 `prev_prompt_ids + prev_gen_ids + prev_obs_ids`（Prefix Continuity Check）；一旦检测到 prefix 断裂，**立即切分为一条新的 `SubTrajectory`**！
  3. 同一 episode 产生的多条 `SubTrajectory` 共享同一个 `episode_id`，按 `tq_schema.trajectory_key(uid, session_id, i)` 批量写入 `TransferQueue`（`verl` V1 原生支持单 session 下挂载多条子轨迹）。**关键防偏差约束**：在 GRPO/RLOO 组内归一化时，Advantage **必须先按 `episode_id` 去重在 Episode 级计算一次**，再广播到同一 episode 下的各 `SubTrajectory`，防止被拆分为多段的轨迹在组内 baseline 中被重复加权。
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
    role: TrajectoryRole = TrajectoryRole.PRIMARY
    parent_episode_id: str | None = None
    branch_turn_index: int | None = None
    trainable: bool = True            # BASELINE_PROBE 默认设为 False
```

- **传导方式**：
  1. 额外的 `BASELINE_PROBE` 轨迹与 `PRIMARY` 轨迹在同一个 `TrajectoryGroup` 中完成 reward 收集与组级统计（如计算更精准的 baseline $b$ 或方差 $\sigma$）；
  2. 在进入 `verl` Trainer 前，可选择：**模式 A**（在 Bridge/Advantage 预处理阶段算完 baseline 后直接过滤掉 `trainable=False` 的轨迹，节省训练前向/反向 GPU 算力）；或 **模式 B**（保留入 batch 供 Trainer 内部自定义 `AdvantageEstimator` 消费，但将其 `response_mask` 整体置 0 以免污染梯度）。
  3. **Tree-Structured Rollout（树状分叉采样）与 `verl` 训练边界说明**：
     - **Rollout 与 Token 层面**：每个根节点到叶节点的路径天然是一条合法的 TITO token 序列（共享完全一致的 `prefix_token_ids`），推理侧借助 vLLM/SGLang Prefix Caching（RadixAttention）可自动零成本复用共享前缀 KV Cache；环境状态分叉依赖可选的 `SandboxProvider.snapshot()`，血缘通过 `parent_episode_id` / `branch_turn_index` 与 `TurnSpan` 记录。
     - **`verl` 训练支持边界**：上游 `verl` V1（`TransferQueue` + varlen FlashAttention sequence packing）原生支持**展平后的根-叶轨迹（Flattened Leaf Trajectories）**，因此可以在 Bridge / Advantage 层按树节点计算 Tree-GRPO / step-level advantage，并对共享前缀 token 做**去重掩码或按叶数 $1/k$ 降权**（防止共享前缀在策略梯度中被重复放大）后直接交给 `verl` 训练；但上游 `verl` 目前**不原生支持单次前向的 2D Tree-Attention Mask 压缩计算**（展平后各叶子会分别前向计算共享前缀）。
