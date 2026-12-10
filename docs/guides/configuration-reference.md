# 配置参数完整手册与核心运行时概念

本文档把 `lego-rl` 的**所有配置参数**、默认值、适用场景以及最容易混淆的**远程环境 / 并发 / 沙箱 / Harness 概念**一次性讲透。所有参数均严格对应源码 [`src/lego_rl/adapters/verl/factory.py`](../../src/lego_rl/adapters/verl/factory.py) 与 [`src/lego_rl/adapters/verl/manager.py`](../../src/lego_rl/adapters/verl/manager.py)。

---

## 1. 先搞懂 3 个核心概念（一图看清并发与隔离）

很多人第一次用 `lego-rl` 时容易把 **远程环境服务**、**Environment 会话** 和 **Sandbox 沙箱** 混在一起。它们是三个完全不同粒度的概念：

```mermaid
flowchart LR
    subgraph Train["verl 训练侧 (LegoRolloutWorker)"]
        T1["任务 A (GRPO group_size=8)"]
        T2["任务 B (GRPO group_size=8)"]
    end

    subgraph Remote["1 个远程 RemoteEnvServer 进程 (max_sessions=1024)"]
        S1["session-a1 (Env 实例)"]
        S2["session-a2 (Env 实例)"]
        S3["session-b1 (Env 实例)"]
    end

    subgraph Sandbox["底层沙箱执行层 (SandboxProvider)"]
        SB1["有状态任务: 每条 session 独占 1 个容器/Pod"]
        SB2["无状态任务: 所有 session 共享 SandboxFusion 代码池"]
    end

    T1 --> S1 & S2
    T2 --> S3
    S1 & S2 --> SB1
    S3 --> SB2
```

| 概念 | 它是什么 | 数量 / 并发关系 |
| :--- | :--- | :--- |
| **`RemoteEnvServer`**（远程环境服务） | 一个常驻 FastAPI HTTP 进程，部署在远程机器或 K8s Service 上 | **1 个远程服务可以同时跑几百~上千个不同任务、不同 rollout**（默认 `max_sessions=1024`）。**不需要**“一个任务起一个远程服务”。 |
| **`Environment`**（单条 rollout 会话对象） | 代码里的一个 Python 实例，保存某一次解题的轮次与状态 | **1 条 rollout = 1 个 `Environment` 实例（在远程服务里就是 1 个 `session_id`）**。同一道题做 GRPO `group_size=8`，会并发开 8 个互不干扰的 session。 |
| **`Sandbox`**（隔离执行体） | 真正跑不可信 shell / Python 代码的容器、Pod 或子进程 | **按任务是否有状态决定**：<br>• **有状态多轮任务**（如 SWE / 终端改文件 / Agent Harness）：**必须 1 条 rollout 独占 1 个沙箱**，防止 8 条 rollout 互相覆盖文件系统。<br>• **无状态任务**（如 DeepCoder 算法判题、数学验证、纯 API 工具）：**不需要独占常驻沙箱**，所有任务共享同一个 `code_pool`（如 SandboxFusion），只在 `verify()` 判分那几秒借用即还。 |

> **常见疑问：如果我只有一个远程环境，能同时训练多个不同任务吗？**  
> **可以。** 只要远程 `RemoteEnvServer` 的 `task_loader(task_id)`（或直接由训练侧传入完整 `TaskSpec`）能按 `task_id` 加载不同题目，几百条来自**不同任务、不同 GRPO 组**的 rollout 都会通过各自独立的 `session_id` 在这同一个远程服务内异步并发执行，互不干扰；且每个 session 都有 `lease_ttl_s` 租约，训练侧意外崩溃后服务端会自动回收孤儿 session 与底层沙箱。

---

## 2. `lego_rl` 全量配置参数参考

在 `verl` V1 中，`lego_rl` 作为顶层配置节点使用（命令行覆盖时需带 Hydra `+` 前缀，如 `+lego_rl.rollout.max_turns=8`）。

### 2.1 顶层参数

| 参数 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `lego_rl.worker_factory` | `str` | `lego_rl.adapters.verl.factory.create_verl_workers` | 创建 Ray/本地 `LegoRolloutWorker` 的工厂函数全限定路径，通常无需修改。 |
| `lego_rl.tool_parser` | `str \| null` | 未设置时回退到 `actor_rollout_ref.rollout.multi_turn.format` | 复用 `verl` 内置的 ToolParser 名称（如 `hermes`、`qwen`、`deepseek`、`gemma4`）。**如果环境不使用 JSON tool calling（例如 DeepCoder 直接提取 ```` ```python ``` ```` 代码块），必须显式设为 `null`**（`+lego_rl.tool_parser=null`），防止回退成 `hermes`。 |

---

### 2.2 环境配置：`lego_rl.environment` 与 `lego_rl.environments`

- **单环境训练**：配单数 `lego_rl.environment`，所有样本默认进入该环境。
- **多任务混合训练**：配复数 `lego_rl.environments.<domain_name>`，训练时按数据集中每条样本的 `domain` / `data_source` 自动路由到对应环境。**每个 `<domain_name>` 下面还可以单独写一个 `sandbox:` 覆盖全局 `lego_rl.sandbox`**。

#### `type` 支持的 7 种取值及专属子参数

| `type` | 作用与适用场景 | 专属子参数（类型 / 默认值 / 含义） |
| :--- | :--- | :--- |
| `calculator_math` | 内置纯 CPU 多轮计算器环境，仅用于快速验证框架链路。 | • `domain` (`str`, 默认 `"default"`)：注册的域名。 |
| `remote_http` | 连接外部独立部署的 `RemoteEnvServer` HTTP 服务（或任意语言实现同协议的 REST 微服务）；训练侧零环境依赖。 | • `endpoint` (`str`, **必填**)：远程服务地址，如 `http://env-server:8100`<br>• `lease_ttl_s` (`float`, 默认 `600.0`)：单条 session 租约秒数，超时服务端自动回收<br>• `timeout_s` (`float`, 默认 `60.0`)：单次 HTTP 请求超时秒数<br>• `use_task_id_only` (`bool`, 默认 `false`)：设为 `true` 时，客户端只传 `task_id`，隐藏测试集与 `ground_truth` 永远留在远程服务端 |
| `harbor_task` | 多轮 `bash` 终端环境 + **Post-Rollout 注入隐藏测试**（rollout 结束后才把隐藏测试上传进沙箱评分，适合 Terminal-Bench / Harbor 任务）。 | • `exec_timeout_s` (`float`, 默认 `30.0`)：单次 `bash` 工具执行超时<br>• `verify_timeout_s` (`float`, 默认 `120.0`)：最终隐藏测试执行超时<br>• `sandbox` (可选)：覆盖全局 `lego_rl.sandbox` |
| `clean_room_coding` | 多轮 `bash` 改代码 + **Clean-Room 净室验证**（只提取纯 `git diff` 补丁、立刻销毁 rollout 沙箱、再开全新干净沙箱打补丁跑隐藏测试，并拦截越界/劫持路径；防作弊最强）。 | • `exec_timeout_s` (`float`, 默认 `30.0`)：单次 `bash` 工具执行超时<br>• `verify_sandbox` (可选)：单独指定验证阶段使用的沙箱 provider（不填则复用 rollout 的 `sandbox`）<br>• `sandbox` (可选)：覆盖全局 `lego_rl.sandbox` |
| `harness` | 接入任意**外部黑盒 Agent Harness**（SWE-agent / OpenHands / Codex CLI / OpenAI SDK 循环），通过 Worker 本机 `LocalHarnessProxy` 自动保留 TITO、强覆盖训练侧采样参数并支持 SSE `stream=True`。 | • `harness` (`str`, **必填**)：返回 `AgentHarness` 的工厂路径（支持自动注入 `sandbox_provider` 与 `verify_provider`），如 `examples.environments.harness_coding.harness.create_harness`<br>• `enforce_sampling_params` (`bool`, 默认 `true`)：强制以训练侧 `temperature`/`top_p`/`topk_log_probs` 覆盖外部 Agent 默认值（Score Centering 必开）<br>• `use_tcp_server` (`bool`, 默认 `true`)：自动在 Worker 本机监听 `proxy_host:proxy_port`（默认 `127.0.0.1:0` 随机端口）<br>• `proxy_host` / `proxy_port` / `model_name` / `verify_sandbox`（均可选） |
| `custom` | 加载你自定义的任何 `Environment` 类/工厂函数。 | • `factory` (`str`, **必填**)：无参（或接收 `sandbox_provider` 参数）工厂函数路径，如 `examples.environments.deepcoder.env.create_env`。<br>• **自动注入**：如果你的 `factory` 函数签名包含 `sandbox_provider` 参数且配置了 `lego_rl.sandbox`，框架会自动构建并注入对应的 `SandboxProvider` 实例。 |
| `custom_group` | 加载你自定义的 `EnvGroupBuilder`（支持自定义组级批量初始化 `make_envs()` 与组级相对打分 `compute_group_rewards()`）。 | • `factory` (`str`, **必填**)：返回 `EnvGroupBuilder` 实例的工厂函数路径（函数签名含 `sandbox_provider` 且配置了 `lego_rl.sandbox` 时同样自动注入）。 |

**多域混合配置示例**：

```yaml
lego_rl:
  tool_parser: hermes
  environments:
    deepcoder:
      type: custom
      factory: examples.environments.deepcoder.env.create_env
      sandbox:
        provider: code_pool
        endpoint: http://sandboxfusion:8080
    swe_bugfix:
      type: clean_room_coding
      exec_timeout_s: 30.0
      sandbox:
        provider: warm_pool
        endpoint: http://warm-pool-broker:8090
    my_remote_benchmark:
      type: remote_http
      endpoint: http://env-cluster:8100
      use_task_id_only: true
```

---

### 2.3 沙箱配置：`lego_rl.sandbox`

`lego_rl.sandbox` 决定不可信代码/命令到底在哪个底层隔离后端执行。**切换 `provider` 无需修改任何环境代码。**

| `provider` | 底层实现 | 适用场景 | 专属子参数（类型 / 默认值 / 含义） |
| :--- | :--- | :--- | :--- |
| `local`（默认） | `LocalSubprocessSandboxProvider`（宿主机临时目录 + 子进程） | 开发机/单卡快速跑通联调（**无 OS 级安全隔离，不建议上多卡正式集群**） | • `base_dir` (`str \| null`, 默认系统临时目录)：沙箱临时工作目录根路径 |
| `code_pool` | `StatelessCodePoolProvider`（兼容 SandboxFusion `/run_code`） | **算法竞赛 / 函数判题高并发首选**（如 DeepCoder、MBPP） | • `endpoint` (`str`, **必填**)：代码池 HTTP 地址，如 `http://127.0.0.1:8080`<br>• `run_endpoint` (`str`, 默认 `"/run_code"`)：执行接口路径<br>• `default_language` (`str`, 默认 `"bash"`)：默认执行语言<br>• `timeout_s` (`float`, 默认 `30.0`)：HTTP 客户端基础超时（实际请求会自动取 `max(timeout_s, exec_timeout + 10s)` 防止误报 `INFRA_ERROR`） |
| `harbor` | `HarborSandboxProvider`（Harbor SDK） | 中小规模容器隔离、Terminal-Bench 兼容 | • `backend` (`str`, 默认 `"docker"`)：Harbor 后端类型，如 `docker`、`modal`、`daytona` |
| `warm_pool` | `WarmPoolSandboxProvider`（连接 `WarmPoolBroker`） | **大规模多轮容器训练**（提前按镜像预热容器，秒级分配 + 背压 + 租约回收） | • `endpoint` (`str`, **必填**)：`WarmPoolBroker` HTTP 地址<br>• `timeout_s` (`float`, 默认 `60.0`)：申请/执行 HTTP 超时 |
| `k8s` | `K8sSandboxProvider`（直接操作 Kubernetes Pod） | 自建 K8s 集群强隔离生产环境 | • `namespace` (`str`, 默认 `"lego-rl-sandboxes"`)：K8s 命名空间<br>• `runtime_class_name` (`str`, 默认 `"gvisor"`)：容器运行时隔离层（`gvisor` / `kata`）<br>• `in_cluster` (`bool`, 默认 `false`)：在集群内 Pod 运行时设为 `true`，本地 kubeconfig 设为 `false` |

---

### 2.4 Rollout 调度与容错：`lego_rl.rollout`

| 参数 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `group_size` | `int` | 继承 `actor_rollout_ref.rollout.n`（默认 `1`） | 每道题并发采样多少条轨迹（GRPO 的 `G`）。 |
| `min_group_size` | `int \| null` | `group_size` | **Partial-Group Fallback 阈值**：若同组中部分轨迹发生 `INFRA_ERROR` 被剔除，只要剩余有效轨迹 `>= min_group_size`，该组依然进入训练，不浪费其余已跑完的算力；否则整组丢弃。 |
| `oversample_size` | `int \| null` | `null`（关闭） | **组内超采 + 早停**：例如 `group_size=8, oversample_size=10` 时，先同时启动 10 条 rollout，一旦凑满 8 条有效轨迹立刻取消剩余 2 条长尾（straggler）并回收其沙箱。 |
| `baseline_probe_count` | `int` | `0`（关闭） | 每组额外启动多少条 `role=BASELINE_PROBE` 的探针轨迹（不计入梯度更新，用于基线方差缩减或额外采样观测）。 |
| `max_turns` | `int` | `16` | 单条轨迹最多允许与环境交互多少轮。单轮代码生成设为 `1`；多轮工具/终端 Agent 一般设 `8~30`。 |
| `reset_timeout_s` | `float` | `60.0` | `env.reset()` 超时秒数（常包含拉起/申请沙箱耗时）。超时记为 `INFRA_ERROR` 并触发重试。 |
| `step_timeout_s` | `float` | `30.0` | 单轮 `env.step()` 超时秒数。 |
| `verify_timeout_s` | `float` | `120.0` | `env.verify()` 最终打分超时秒数。 |
| `episode_timeout_s` | `float` | `300.0` | 整条 episode 的总软超时秒数。到点后会立即停止继续交互，直接进入 `verify()` 结算当前成果（不误判为 `INFRA_ERROR`）。 |
| `infra_error_retries` | `int` | `2` | 单条轨迹遇到 `INFRA_ERROR`（沙箱 OOM、网络断连、Verifier 5xx）时自动重试的最大次数。重试耗尽仍失败则丢弃该条，**绝不当成 `reward=0.0`**。 |
| `infra_retry_backoff_s` | `float` | `0.5` | `INFRA_ERROR` 指数退避重试的基础等待秒数。 |
| `max_staleness` | `int \| null` | `null`（关闭） | 异步训练陈旧度过滤上限：若轨迹采样时的 `policy_version` 落后当前步数超过该阈值，则自动过滤丢弃。 |

> **验证集自动覆盖**：当 `verl` 进入验证阶段（`validate=True`）时，框架自动使用 `actor_rollout_ref.rollout.val_kwargs`（默认 `n=1, temperature=0.0, logprobs=False`）且不采集 `topk_log_probs`。

---

### 2.5 元数据与侧车配置：`lego_rl.provenance`

| 参数 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `record_rollout_logprobs` | `bool` | `true` | 是否逐 token 记录推理引擎返回的 `rollout_log_probs` 并对齐写入 `TransferQueue`。 |
| `record_sampling_logprobs` | `bool` | `true` | 是否记录采样分布概率（若引擎提供）。 |
| `record_stability_info` | `bool` | `false` | 是否启用 `MemoryProvenanceStore` 侧车缓存（仅在需要保存 `TransferQueue` 之外的自定义重型调试负载时开启；`verl` 原生 `rollout_topk_*` 和 `routed_experts` 走零拷贝直通，**无需开启此项**）。 |
| `ttl_s` | `float` | `1800.0` | `MemoryProvenanceStore` 侧车对象的过期自动清理时间（秒）。 |

---

## 3. 数据集 Parquet 列契约（训练数据怎么准备）

`verl` 读取 `data.train_files` / `data.val_files`（Parquet 格式）后，[`prompt_dict_to_task_spec`](../../src/lego_rl/adapters/verl/manager.py#L76-L111) 会按以下字段自动转换成 `TaskSpec`：

| Parquet 列名 | 必填 | 格式示例 | 映射到 `TaskSpec` 的含义 |
| :--- | :---: | :--- | :--- |
| `prompt` | 是 | `[{"role": "user", "content": "..."}]` | 对话消息列表（须在 `verl` 中设 `data.return_raw_chat=True`）。 |
| `data_source` | 推荐 | `"deepcoder"` | 自动映射为 `task.domain`，用于 `lego_rl.environments` 多域路由与 `verl` 分域指标聚合。 |
| `reward_model` | 推荐 | `{"style": "rule", "ground_truth": {"tests_json": "..."}}` | `reward_model.ground_truth` 自动映射为 `task.ground_truth`（隐藏测试/标准答案）。 |
| `extra_info` | 可选 | `{"task_id": "taco-001", "sandbox_spec": {...}}` | `task_id`、`domain`、`sandbox_spec` 会提取到对应顶层属性；其余键值全部进入 `task.metadata`。 |

> **关键约束**：`verl` V1 的 `tq_schema.uid_of()` 会按第一个下划线 `_` 拆分键名，因此数据行或生成器的 `uid` **严禁包含下划线 `_`**（用连字符 `-` 或纯十六进制即可）。

---

## 4. 上游 `verl` V1 必配参数清单（GRPO + TIS / Megatron / Score Centering）

`lego-rl` 不实现任何 RL 算法，所有训练算法均由上游 `verl` 执行。以下参数直接决定能否正常启动（已核对 `verl 0.11.0.dev` 源码并实机验证）：

### 4.1 所有模式通用必配项

| 上游 `verl` 参数 | 推荐值 / 要求 | 为什么必须这样配 |
| :--- | :--- | :--- |
| `++actor_rollout_ref.rollout.agent.agent_loop_manager_class` | `lego_rl.adapters.verl.manager.LegoAgentLoopManager` | 把 `lego-rl` 零侵入挂载进 `verl` V1（命令行覆盖须带 `++`）。 |
| `transfer_queue.enable` | `True` | 启用 `verl` V1 `TransferQueue` 数据通道。 |
| `data.return_raw_chat` | `True` | 确保 `raw_prompt` 保留原始对话消息列表给 `LegoAgentLoopManager`。 |
| `actor_rollout_ref.rollout.calculate_log_probs` | `True` | GRPO + Token-TIS / Score Centering / 数值对齐监控必开。 |
| `++ray_kwargs.ray_init.runtime_env.env_vars.PYTHONPATH` | 你的代码目录与 `lego_rl` 排在 `verl` 之前 | 确保 Ray Worker 可导入自定义环境/Harness 且不被 `verl/examples` 遮蔽。 |

### 4.2 GRPO + Token-level TIS（SGLang / vLLM，FSDP2 / Megatron，`separate_async`）

| 上游 `verl` 参数 | 推荐值 | 说明 |
| :--- | :--- | :--- |
| `actor_rollout_ref.rollout.name` | `sglang` 或 `vllm` | GRPO + Token-level TIS 同时兼容 SGLang 与 vLLM。 |
| `algorithm.rollout_correction.rollout_is` / `rollout_is_threshold` | `token` / `2.0` | 开启 `verl` 原生 token 级截断重要性采样（TIS）。 |
| `model_engine=megatron` + `actor_rollout_ref.actor.strategy=megatron` | 可选（替代默认 `fsdp2`） | 切换 Megatron-Core 训练引擎（将 `model_engine=megatron` 作为首个 Hydra 覆盖项，按 `verl` Megatron 文档配置 TP/PP/CP 与 `megatron.*` 参数）。 |
| `trainer.use_v1=True` + `trainer.v1.trainer_mode=separate_async` | 异步拆分训练 | 配合 `actor_rollout_ref.hybrid_engine=False`、`actor_rollout_ref.rollout.mode=async`、`checkpoint_engine.backend=nccl`、`watermark_batches=1`、`max_outstanding_batches=2`、`parameter_sync_step=1` 实现 Actor/Rollout 物理拆分。 |

### 4.3 开启 Score Centering 时的专属必配项（vLLM）

| 上游 `verl` 参数 | 推荐值 / 要求 | 为什么必须这样配 |
| :--- | :--- | :--- |
| `actor_rollout_ref.model.use_fused_kernels` | `False` | **注意在 `model` 下而不在 `actor` 下**：`model` 默认为 `True`，`actor` 会自动继承它；FSDP2 下 Score Centering 需关闭不支持返回 top-k logprobs 的 fused kernel。 |
| `actor_rollout_ref.rollout.name` | `vllm` | `verl` 的 `topk_log_probs` 与 Score Centering 目前仅支持 vLLM rollout。 |
| `actor_rollout_ref.rollout.logprobs_mode` | `processed_logprobs` | `verl` 硬性校验：`topk_log_probs > 0` 时必须是 `processed_logprobs`。 |
| `actor_rollout_ref.rollout.topk_log_probs` | `128`（省显存可设 `32`） | 记录每个 token 的采样器 top-k 分布，供 Score Centering 计算期望梯度修正。 |
| `actor_rollout_ref.rollout.temperature` | `1.0`（必须 `> 0`） | Score Centering 要求随机采样，不能为 `0`。 |
| `actor_rollout_ref.actor.policy_loss.loss_mode` | `bypass_mode` | 开启 Score Centering 必配。 |
| `algorithm.rollout_correction.*` **与** `actor_rollout_ref.actor.policy_loss.rollout_correction.*` | **两处必须完全镜像一致**：<br>`score_centering=True`<br>`bypass_mode=True`<br>`loss_type=reinforce`<br>`rollout_is=token`（或 `null`）<br>`rollout_is_threshold=2.0`<br>`rollout_is_batch_normalize=False` | `verl` 启动校验 `_validate_score_centering_config` 强制要求两处字段完全一致，否则直接报 `ValueError`。 |

完整可抄用的启动脚本见 [`examples/environments/deepcoder/train.sh`](../../examples/environments/deepcoder/train.sh) 与 [`examples/recipes/verl_v1_grpo_multi_domain.yaml`](../../examples/recipes/verl_v1_grpo_multi_domain.yaml)。自定义环境/远程服务/沙箱/Harness 详细适配示例见 [`docs/guides/custom-integration-guide.md`](custom-integration-guide.md)。

---

## 5. 外部 Agent Harness 训练支持（已全链路打通）

如果你的真实场景是把 **OpenHands / SWE-agent / Claude Code / Codex CLI / 自定义 OpenAI SDK Agent** 接进 RL 训练，现在已通过以下三层实现**完整端到端接入**：

1. **[`LocalHarnessProxy`](../../src/lego_rl/bridge/harness_proxy.py)**（Worker 本机回环代理）：
   - 支持 URL 级零改造路由 `POST /sessions/{sid}/v1/chat/completions` 与 `/sessions/{sid}/v1/models`（只需给外部 Agent 设 `OPENAI_BASE_URL=http://127.0.0.1:<port>/sessions/{sid}/v1`，无需自定义 Header）；
   - 原生支持 SSE 流式响应（`stream: true`）与非流式响应；
   - 支持 `enforce_sampling_params=True`，强制以训练侧 `temperature` / `top_p` / `topk_log_probs` 覆盖外部 Harness 的贪心默认值，保障 GRPO 多样性与 Score Centering；
   - 按语义规范化比对消息前缀（容忍 `content: null/""`、`tool_calls.index`、JSON 空白差异），避免误切 `SubTrajectory`，仅在真正 Context Compaction / 改写历史时切分。
2. **[`AgentHarness` / `SandboxedAgentHarness` / `SubprocessAgentHarness`](../../src/lego_rl/bridge/harness_runner.py)**：
   - `SandboxedAgentHarness` 自动管理沙箱 `acquire/prepare/release` 并衔接 `CleanRoomArtifactVerifier` 防作弊打分；
   - `SubprocessAgentHarness` 直接拉起外部 CLI 进程，自动注入 `OPENAI_BASE_URL` / `OPENAI_API_KEY` / `OPENAI_MODEL` / `LEGO_SESSION_ID` / `LEGO_SANDBOX_ID`，超时或被早停取消时自动强杀子进程。
3. **`verl` V1 一键配置（`lego_rl.environment.type: harness`）**：
   - 自动复用 `GroupRolloutCoordinator` 全套组调度、Partial-Group Fallback、超采早停、`INFRA_ERROR` 重试与 `TransferQueue` 多轮 `rollout_topk_*` / `routed_experts` 透传。完整示范见 [`examples/environments/harness_coding/`](../../examples/environments/harness_coding/)。
