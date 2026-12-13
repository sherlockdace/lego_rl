# 配置参数完整手册与核心运行时概念

环境和沙箱由 [environment_config.py](../../src/lego_rl/bridge/environment_config.py) 装配，[rollout_config.py](../../src/lego_rl/adapters/verl/rollout_config.py) 将训练与验证配置转换成 `RolloutConfig`，[factory.py](../../src/lego_rl/adapters/verl/factory.py) 负责创建 Worker。预检与训练复用前两部分。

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
| `lego_rl.task_spec_converter` | `str \| null` | `null` | 可选的同步转换函数路径。预检和 Worker 均以一个行字典调用它，返回 `TaskSpec` 后再路由。适用于自定义数据字段。 |
| `lego_rl.worker_factory` | `str` | `lego_rl.adapters.verl.factory.create_verl_workers` | 创建 Ray/本地 `LegoRolloutWorker` 的工厂函数全限定路径，通常无需修改。 |
| `lego_rl.tool_parser` | `str \| null` | 未设置时回退到 `actor_rollout_ref.rollout.multi_turn.format` | 复用 `verl` 内置的 ToolParser 名称（如 `hermes`、`qwen3_coder`、`deepseek`）。**多域自适应门控**：当某个具体环境在 `reset()` 时返回空工具列表 `tools=[]`（或 `LocalHarnessProxy` 收到 `tool_choice="none"`）时，`EpisodeRunner` 与 `VerlPolicyClient` 会**自动在本轮跳过 `stop_token_ids` 注入与工具解析**，因此有工具环境（如 SWE / 工具数学）与无工具环境（如纯数学 CoT / DeepCoder）可零冲突共用同一个 Worker；若整场训练完全不用 tool calling，亦可直接设为 `null`。 |

---

### 2.2 环境配置：`lego_rl.environment` 与 `lego_rl.environments`

最小的单环境配置只需一个可导入的工厂。下面的配置可直接保存为 `bugfix.yaml`，在仓库根目录用示例数据预检。

```yaml
lego_rl:
  task_spec_converter: examples.environments.python_bugfix.env:row_to_task_spec  # 将示例 JSONL 顶层隐藏测试转入 ground_truth
  environment:
    factory: examples.environments.python_bugfix.env:create_env  # 每条轨迹调用一次，返回独立环境
    domain: python_bugfix  # 与数据集的 domain 或 data_source 对应，省略时为 default
    rollout:
      max_turns: 5  # 每条轨迹最多交互的轮数，必须为正整数
  sandbox:
    provider: local  # 只用于可信的本地测试，不提供操作系统级隔离
```

```bash
uv run lego-rl check-data examples/environments/python_bugfix/data/example.jsonl --config bugfix.yaml
```

- **数据转换**对整个配置生效。标准 `verl` 数据可省略 `task_spec_converter`。示例中的转换器只适用于该原始 JSONL 格式。混合多种格式时，可先统一为标准数据，或让同一个转换函数按行分派。预检仍要求 `prompt` 或 `raw_prompt`，缺少 `uid` 时会临时生成。训练时转换函数只能访问上游实际传入的列，建议把业务字段放入 `extra_info` 和 `reward_model`，在接入前确认列名。
- **扩展到多个环境**时，把 `environment` 下的内容移入 `environments.python_bugfix`，移除内部 `domain`，再增加同级域。无需改注册表或 Worker。工厂所在的 Python 包须在预检机和每个 Worker 上可导入。
- **路由**按样本的 `domain`、`extra_info.domain`、`data_source`、`"default"` 依次取值。匹配不到时，显式 `environment` 作为回退，预检报告 `fallback_domain` 警告。只配 `environments` 时，预检把未知域视作错误，防止拼写错误进入训练。为兼容旧配置，跳过预检时 Worker 仍回退到首个域。回退后使用目标环境的参数，保留原始任务域和数据来源。
- **配置约束**要求至少一个环境。单数与复数可以同时使用，域名不可重复。`factory`、`endpoint`、`harness` 三选一，对应默认类型 `custom`、`remote_http`、`harness`。`custom_group` 需显式指定。远程地址须为完整 HTTP(S) URL。工厂须同步返回实例，自定义参数放在 `kwargs` 内。预检会按签名检查缺失和多余的关键字，接收 `**kwargs` 的工厂自行校验其内容。
- **参数优先级**从低到高为上游 `verl` 参数、`lego_rl.rollout`、`environment.rollout` 或 `environments.<域>.rollout`。同一层内 `sampling_params` 中的同名键优先于 `temperature`、`top_p`、`top_k`。训练的组大小、探针和采样设置不覆盖验证集的 `val_kwargs`。轮数、超时和重试设置对训练与验证都生效。`place_step_rewards` 仅在全局配置。
- **覆盖校验**会检查所有已声明环境，包括本次数据未覆盖的域。未知 `rollout` 键会报错。若全局设置 `min_group_size: 3`，某个域需要 `group_size: 1`，请在该域同时设置 `min_group_size: 1` 或 `null`。如需关闭继承的超采，设置 `oversample_size: null`。

#### `type` 支持的 4 种通用接入模式（核心零硬编码特定任务）

| `type` | 作用与适用场景 | 专属子参数（类型 / 默认值 / 含义） |
| :--- | :--- | :--- |
| `custom` | 加载你自定义的任何 `Environment` 类或工厂函数（支持 `pkg.mod.fn` 或 `pkg.mod:fn` 写法，包括 `ToolEnvironment`、`SandboxEnvironment` 等所有任务）。 | • `factory` (`str`, **必填**)：环境工厂路径，如 `examples.environments.python_bugfix.env:create_env`<br>• `kwargs` (`dict`, 可选)：透传给 `factory` 的自定义关键字参数<br>• **自动依赖注入**：若 `factory` 签名包含 `sandbox_provider` 或 `verify_provider`，框架自动按本域（或全局）`sandbox` / `verify_sandbox` 构建并注入对应 `SandboxProvider`<br>• `sandbox` / `verify_sandbox` / `rollout` (可选)：按域覆盖全局沙箱与 rollout 超参 |
| `custom_group` | 加载你自定义的 `EnvGroupBuilder`（支持自定义组级批量初始化 `make_envs()` 与组级相对打分 `compute_group_rewards()`）。 | • `factory` (`str`, **必填**)：返回 `EnvGroupBuilder` 实例的工厂路径（同样支持 `kwargs` 与 `sandbox_provider` / `verify_provider` 自动注入）<br>• `sandbox` / `verify_sandbox` / `rollout` (可选)：按域覆盖 |
| `remote_http` | 连接外部独立部署的 `RemoteEnvServer` HTTP 服务（或任意语言实现同协议的 5 端点 REST 微服务）；训练侧零环境依赖。 | • `endpoint` (`str`, **必填**)：远程服务地址，如 `http://env-server:8100`<br>• `lease_ttl_s` (`float`, 默认 `600.0`)：单条 session 租约秒数，超时服务端自动回收<br>• `timeout_s` (`float`, 默认 `60.0`)：单次 HTTP 请求超时秒数<br>• `use_task_id_only` (`bool`, 默认 `false`)：设为 `true` 时客户端只传 `task_id`，隐藏测试集与 `ground_truth` 永不离开远程服务端<br>• `rollout` (可选)：按域覆盖全局 `lego_rl.rollout` |
| `harness` | 接入任意**外部黑盒 Agent Harness**（SWE-agent / OpenHands / Codex CLI / OpenAI SDK 循环），通过 Worker 本机 `LocalHarnessProxy` 自动保留 TITO、强覆盖训练侧采样参数并支持 SSE `stream=True`。 | • `harness` (`str`, **必填**)：返回 `AgentHarness` 的工厂路径（支持 `kwargs` 与 `sandbox_provider` / `verify_provider` 自动注入），如 `examples.environments.harness_coding.harness:create_harness`<br>• `enforce_sampling_params` (`bool`, 默认 `true`)：强制以训练侧 `temperature`/`top_p`/`topk_log_probs` 覆盖外部 Agent 默认值（Score Centering 必开）<br>• `use_tcp_server` (`bool`, 默认 `true`)：自动在 Worker 本机监听 `proxy_host:proxy_port`<br>• `proxy_host` (`str`, 默认 `"127.0.0.1"`) / `proxy_port` (`int`, 默认 `0` 随机端口)<br>• `model_name` (`str`, 默认 `"lego-rl-policy"`)：注入给 `HarnessContext.model` / `OPENAI_MODEL`<br>• `sandbox` / `verify_sandbox` / `rollout` (可选)：按域覆盖 |

**多域混合配置示例（含按域独立沙箱与按域 `rollout` 超参）**：

```yaml
lego_rl:
  tool_parser: qwen3_coder
  environments:
    math_with_calc:
      factory: examples.environments.calculator_math.env:create_env
      rollout:
        max_turns: 4
        episode_timeout_s: 60.0
    deepcoder:
      factory: examples.environments.deepcoder.env:create_env
      sandbox:
        provider: code_pool
        endpoint: http://sandboxfusion:8080
      rollout:
        max_turns: 1
    swe_bugfix:
      factory: examples.environments.python_bugfix.env:create_env
      sandbox:
        provider: warm_pool
        endpoint: http://warm-pool-broker:8090
      rollout:
        max_turns: 30
        episode_timeout_s: 900.0
    my_remote_benchmark:
      endpoint: http://env-cluster:8100
      use_task_id_only: true
```

---

### 2.3 沙箱配置：`lego_rl.sandbox` 与 `lego_rl.verify_sandbox`

`lego_rl.sandbox` 决定不可信代码/命令到底在哪个底层隔离后端执行；可选的 `lego_rl.verify_sandbox`（支持完全相同的参数表）用于为使用 `CleanRoomVerifier` 的环境单独指定洁净室验证沙箱池（未配置时自动回退复用 `lego_rl.sandbox`）。**切换 `provider` 无需修改任何环境代码。**

| `provider` | 底层实现 | 适用场景 | 专属子参数（类型 / 默认值 / 含义） |
| :--- | :--- | :--- | :--- |
| `local`（默认） | `LocalSubprocessSandboxProvider`（宿主机临时目录 + 子进程） | 开发机/单卡快速跑通联调（**无 OS 级安全隔离，不建议上多卡正式集群**） | • `base_dir` (`str \| null`, 默认系统临时目录)：沙箱临时工作目录根路径<br>• `scrub_host_env` (`bool`, 默认 `true`)：自动过滤宿主机 `*_API_KEY`、`*_TOKEN`、`*_SECRET`、`KUBECONFIG`、`SSH_AUTH_SOCK` 等敏感环境变量防调试泄密 |
| `custom` | 自定义 `SandboxProvider` 子类或同步工厂 | 私有执行平台，可用于 `sandbox` 和 `verify_sandbox` | `factory` 为必填 Python 路径，`kwargs` 为可选关键字参数映射。见[接入示例](custom-integration-guide.md#42-通过配置接入自定义-sandboxprovider)。 |
| `code_pool` | `StatelessCodePoolProvider`（兼容 SandboxFusion `/run_code`） | **算法竞赛 / 函数判题高并发首选**（如 DeepCoder、MBPP；注意每次 `/run_code` 无状态，远端磁盘修改不会跨多次 `exec()` 保留） | • `endpoint` (`str`, **必填**)：代码池 HTTP 地址，如 `http://127.0.0.1:8080`<br>• `run_endpoint` (`str`, 默认 `"/run_code"`)：执行接口路径<br>• `default_language` (`str`, 默认 `"bash"`)：默认执行语言（`"bash"`/`"sh"` 时自动注入 `cwd` 与 `env`）<br>• `timeout_s` (`float`, 默认 `30.0`)：HTTP 客户端基础超时（实际请求自动取 `max(timeout_s, exec_timeout + 10s)` 防止误报 `INFRA_ERROR`） |
| `harbor` | `HarborSandboxProvider`（Harbor SDK `>=0.26`） | 中小规模容器隔离、Terminal-Bench 2.0 / Harbor `environment/Dockerfile` 构建上下文兼容 | • `backend` (`str`, 默认 `"docker"`)：Harbor 后端类型，如 `docker`、`modal`、`daytona`、`e2b`、`kata`<br>• `max_concurrent_acquires` (`int \| null`, 默认 `null`)：并发冷启动/构建限流信号量（防瞬时容器创建打爆 Docker / 云 API）<br>• `trials_dir` (`str \| null`, 默认系统临时目录)：Harbor 临时 `TrialPaths` 挂载根目录（`release()` 时自动清理）<br>• `backend_kwargs` (`dict`, 默认 `{}`)：透传给 Harbor `EnvironmentFactory.create_environment` 的附加参数（如 `extra_docker_compose`） |
| `warm_pool` | `WarmPoolSandboxProvider`（连接 `WarmPoolBroker`） | **大规模多轮容器训练**（提前按镜像预热容器，秒级分配 + 背压 + 租约回收） | • `endpoint` (`str`, **必填**)：`WarmPoolBroker` HTTP 地址<br>• `timeout_s` (`float`, 默认 `60.0`)：基础 HTTP 超时（长耗时 `exec`/`acquire` 自动按 `max(timeout_s, req_timeout + 10s)` 延展） |
| `k8s` | `K8sSandboxProvider`（直接操作 Kubernetes Pod） | 自建 K8s 集群强隔离生产环境（需先 `kubectl apply -f examples/recipes/k8s_sandbox_network_policy.yaml` 部署匹配 `lego-rl.io/network-mode` 标签的 `NetworkPolicy`） | • `namespace` (`str`, 默认 `"lego-rl-sandboxes"`)：K8s 命名空间<br>• `runtime_class_name` (`str`, 默认 `"gvisor"`)：容器运行时隔离层（`gvisor` / `kata`）<br>• `node_selector` (`dict[str, str]`, 默认 `{"lego-rl.io/pool": "cpu-sandbox"}`)：物理隔离 CPU 沙箱节点选择器（单池测试集群可显式设为 `{}` 关闭）<br>• `in_cluster` (`bool`, 默认 `false`)：在集群内 Pod 运行时设为 `true`，本地 kubeconfig 设为 `false` |

---

### 2.4 Rollout 调度与容错：`lego_rl.rollout`

| 参数 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `group_size` | `int` | 继承 `actor_rollout_ref.rollout.n`（默认 `1`；纯 Python 直调 `RolloutConfig()` 默认 `8`） | 每道题并发采样多少条轨迹（GRPO 的 `G`）。支持单样本通过 `__rollout_n__` 动态覆盖。 |
| `min_group_size` | `int \| null` | `group_size` | **Partial-Group Fallback 阈值**：若同组中部分轨迹发生 `INFRA_ERROR` 被剔除，只要剩余有效轨迹 `>= min_group_size`，该组依然进入训练，不浪费其余已跑完的算力；否则整组丢弃。 |
| `oversample_size` | `int \| null` | `null`（关闭） | **组内超采 + 早停**：例如 `group_size=8, oversample_size=10` 时，先同时启动 10 条 rollout，一旦凑满 8 条有效轨迹立刻取消剩余 2 条长尾（straggler）并回收其沙箱。 |
| `baseline_probe_count` | `int` | `0`（关闭） | 每组额外启动多少条 `role=BASELINE_PROBE` 的探针轨迹（不计入梯度更新，用于基线方差缩减或额外采样观测）。 |
| `max_turns` | `int` | `16` | 单条轨迹最多允许与环境交互多少轮。单轮代码生成设为 `1`；多轮工具/终端 Agent 一般设 `8~30`。 |
| `reset_timeout_s` | `float` | `60.0` | `env.reset()` 超时秒数（常包含拉起/申请沙箱耗时）。超时记为 `INFRA_ERROR` 并触发重试。 |
| `step_timeout_s` | `float` | `30.0` | 单轮 `env.step()` 超时秒数。 |
| `verify_timeout_s` | `float` | `120.0` | `env.verify()` 最终打分超时秒数。 |
| `episode_timeout_s` | `float` | `300.0` | 整条 episode 的总软超时秒数。到点后会立即停止继续交互，直接进入 `verify()` 结算当前成果（不误判为 `INFRA_ERROR`）。 |
| `infra_error_retries` | `int` | `2` | 单条轨迹遇到 `INFRA_ERROR`（沙箱 OOM、网络断连、Verifier 5xx）时自动重试的最大次数。重试耗尽仍失败则丢弃该条，**绝不当成 `reward=0.0`**。 |
| `infra_retry_backoff_s` | `float` | `0.5`（纯 Python 直调 `RolloutConfig()` 默认 `0.0`） | `INFRA_ERROR` 指数退避重试的基础等待秒数。 |
| `retry_after_first_turn` | `bool` | `true` | 是否在策略已采样至少 1 轮后仍对中途 `INFRA_ERROR` 重试。在容器/终端环境（如 Harbor / Terminal-Bench）建议设为 `false`：仅对**首轮前**沙箱启动/镜像拉取失败无偏重试，而对模型行动后引发的容器崩溃直接剔除（配合 `min_group_size`），避免引入 GRPO 组内正向采样偏置（Selection Bias）。 |
| `max_staleness` | `int \| null` | `null`（关闭） | 异步训练陈旧度过滤上限：若轨迹采样时的 `policy_version` 落后当前步数超过该阈值，则自动过滤丢弃。 |
| `place_step_rewards` | `bool` | `false` | 奖励位置策略：默认 `false` 将 `verify().reward + sum(step_rewards)` 汇总放在 `rm_scores[-1]`；设为 `true` 时按 `TurnSpan` 将每轮 `step_reward` 放在对应轮末位 token，终态残差放在最后一段子轨迹末位。 |

> **自动继承的上游 `verl` 参数与验证集覆盖**：
> - `actor_rollout_ref.rollout.prompt_length`（回退 `data.max_prompt_length`）与 `data.truncation`（`left` \| `right` \| `error`）自动映射为 `max_prompt_tokens` 与 `prompt_truncation`；
> - `actor_rollout_ref.rollout.response_length`（回退 `data.max_response_length`）自动映射为 `max_response_tokens` 与 `TrajectoryPacker` 截断上限；
> - `actor_rollout_ref.model.model_type` / `custom_chat_template` 与 `data.apply_chat_template_kwargs` 自动透传至 `VerlContinuousTokenBuilder`；
> - 当 `verl` 进入验证阶段（`validate=True`）或样本携带 `__do_sample__=False` 时，自动切换贪心采样（`temperature=0.0, top_p=1.0, top_k=-1`），验证集使用 `actor_rollout_ref.rollout.val_kwargs` 且不采集 `topk_log_probs`。

---

### 2.5 元数据与侧车配置：`lego_rl.provenance`

| 参数 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `record_rollout_logprobs` | `bool` | `true` | 是否逐 token 记录推理引擎返回的 `rollout_log_probs` 并对齐写入 `TransferQueue`。 |
| `record_sampling_logprobs` | `bool` | `true` | 是否记录采样分布概率（若引擎提供）。 |
| `record_stability_info` | `bool` | `false` | 是否启用 `MemoryProvenanceStore` 侧车缓存（仅在需要保存 `TransferQueue` 之外的自定义重型调试负载时开启；`verl` 原生 `rollout_topk_*` 和 `routed_experts` 走零拷贝直通，**无需开启此项**）。 |
| `ttl_s` | `float` | `1800.0` | `MemoryProvenanceStore` 侧车对象的过期自动清理时间（秒）。 |

---

### 2.6 轨迹抽样落盘调试器：`lego_rl.debug`

针对多轮 Agent RL 中最常见的“黑盒排错难”（工具报错、Clean-Room 拒收补丁、`response_mask` 是否混入观察 token），开启 `lego_rl.debug.dump_jsonl_dir` 即可在不阻塞 `asyncio` 事件循环的前提下，按 Worker 进程无锁追加写入 `<dump_jsonl_dir>/<partition>-pid<pid>.jsonl`：

| 参数 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `dump_jsonl_dir` | `str \| null` | `null`（关闭） | 轨迹 JSONL 落盘目录（多 Ray Worker 自动按 `<partition>-pid<pid>.jsonl` 分文件防锁竞争）。 |
| `file_path` | `str \| null` | `null` | 单进程离线评测时可直接指定单个 `.jsonl` 输出路径（优先于 `dump_jsonl_dir`）。 |
| `sample_rate` | `float` | `0.05` | 常规完成轨迹的抽样记录比例（`0.0 ~ 1.0`）。 |
| `always_log_errors` | `bool` | `true` | 遇到 `INFRA_ERROR`（含被剔除的沙箱故障）、`ENV_TASK_ERROR`、`TRUNCATED_TIMEOUT` 时**100% 强制落盘**（`log_reason="error"`）。 |
| `always_log_unsuccessful` | `bool` | `false` | 是否强制记录所有 `success=False`（或 `reward <= 0`）的轨迹（训练初期错题多，建议保持 `false` 防刷爆磁盘）。 |
| `include_messages` | `bool` | `true` | 是否在 JSONL 中保存完整多轮 `messages`（同时包含 `reward_components`、`diagnostics` 与 `token_stats` 掩码计数）。 |
| `max_message_chars` | `int` | `16384` | 单条消息与 `final_text` 的最大字符截断上限，防止超大工具输出撑爆日志。 |
| `max_records` | `int \| null` | `null`（无上限） | 单个 Worker 进程最多落盘多少条记录的保护上限。 |

---

## 3. 数据集 Parquet 列契约与训练前静态预检

### 3.1 训练前预检（`uv run lego-rl check-data`）

在拉起昂贵的 Ray + SGLang/vLLM 集群前，建议先跑一次内置预检 CLI——它会扫描数据集（`.parquet` / `.jsonl` / `.json`）与配置：校验 `uid` 是否违规含 `_`、`data_source` 是否全部在 `lego_rl.environments` 注册、`verl` V1 必配开关（`return_raw_chat` / `transfer_queue` / Score Centering 约束）是否正确，并抽样执行本地环境的 `reset()` 与 `close()`。远程环境与 Harness 跳过实际交互。即使关闭干跑，预检仍会导入工厂并构造所需的 Provider 与组级构建器，请只加载可信配置。

```bash
uv run lego-rl check-data data/train.parquet data/val.parquet \
  --config examples/recipes/verl_v1_grpo_multi_domain.yaml \
  --set +lego_rl.environments.deepcoder.factory=examples.environments.deepcoder.env:create_env
```

常用 CLI 选项（完整实现见 [`src/lego_rl/cli.py`](../../src/lego_rl/cli.py)）：
- 省略位置参数 `files` 时，自动从 `--config` 的 `data.train_files` 与 `data.val_files` 读取数据路径；
- `-c / --config`：指定 YAML/JSON 配置；`-s / --set KEY=VALUE`（可重复，亦支持直接在位置参数写 `+key=val`）注入 Hydra 风格覆盖；
- `--dry-run-reset N`：每个域抽样执行真实 `env.reset()` + `close()` 的样本数（默认 `1`，传 `0` 关闭干跑）；
- `--max-rows N`：限制每个文件最多扫描的行数（超大 Parquet 秒级抽检）；
- `--json`：输出机器可读的 JSON 校验报告（适合接入 CI）；`uv run lego-rl --version` 打印版本号。

### 3.2 Parquet 列映射契约与单样本 `SandboxSpec` 字段

`verl` 读取 `data.train_files` / `data.val_files`（Parquet 格式）后，[`prompt_dict_to_task_spec`](../../src/lego_rl/adapters/verl/manager.py) 会按以下字段自动转换成 `TaskSpec`：

| Parquet 列名 | 必填 | 格式示例 | 映射到 `TaskSpec` 的含义 |
| :--- | :---: | :--- | :--- |
| `prompt` | 是 | `[{"role": "user", "content": "..."}]` | 对话消息列表（须在 `verl` 中设 `data.return_raw_chat=True`）。 |
| `data_source` | 推荐 | `"deepcoder"` | 自动映射为 `task.domain`，用于 `lego_rl.environments` 多域路由与 `verl` 分域指标聚合。 |
| `reward_model` | 推荐 | `{"style": "rule", "ground_truth": {"tests_json": "..."}}` | `reward_model.ground_truth` 自动映射为 `task.ground_truth`（隐藏测试/标准答案）。 |
| `extra_info` | 可选 | `{"task_id": "taco-001", "sandbox_spec": {...}}` | `task_id`、`domain`、`sandbox_spec` 会提取到对应顶层属性；其余键值全部进入 `task.metadata`。 |

> **单样本 `extra_info.sandbox_spec` 可选字段（对应 [`SandboxSpec`](../../src/lego_rl/sandbox/spi.py)）**：
> `image`（默认 `"local"`）、`environment_dir`（默认 `null`，Harbor `environment/Dockerfile` 构建上下文目录）、`workdir`（默认 `null`，容器默认工作目录）、`cpu_cores`（默认 `1.0`）、`memory_mb`（默认 `2048`）、`disk_mb`（默认 `4096`）、`network_mode`（`"none"` \| `"egress_proxy"`，默认 `"none"`）、`lease_ttl_s`（默认 `600.0`）、`max_output_bytes`（默认 `65536`）、`env_vars`（`dict[str, str]`）、`labels`（`dict[str, str]`）。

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
   - 支持 URL 级零改造路由 `POST /sessions/{sid}/v1/chat/completions` 与 `/sessions/{sid}/v1/models`（只需给外部 Agent 设 `OPENAI_BASE_URL=http://127.0.0.1:<port>/sessions/{sid}/v1`，无需自定义 Header），同时也兼容 `POST /v1/chat/completions` + `X-Lego-Session-Id` 请求头（或 JSON 顶层 `session_id` / `extra_body.session_id`）；
   - 原生支持 SSE 流式响应（`stream: true`）与非流式响应；
   - 支持 `enforce_sampling_params=True`，强制以训练侧 `temperature` / `top_p` / `topk_log_probs` 覆盖外部 Harness 的贪心默认值，保障 GRPO 多样性与 Score Centering；
   - 按语义规范化比对消息前缀（容忍 `content: null/""`、`tool_calls.index`、JSON 空白差异），避免误切 `SubTrajectory`，仅在真正 Context Compaction / 改写历史时切分。
2. **[`AgentHarness` / `SandboxedAgentHarness` / `SubprocessAgentHarness`](../../src/lego_rl/bridge/harness_runner.py)**：
   - `SandboxedAgentHarness` 自动管理沙箱 `acquire/prepare/release` 并衔接策略无关的 `CleanRoomVerifier`（或任意自定义 `Verifier`）防作弊打分；
   - `SubprocessAgentHarness` 直接拉起外部 CLI 进程，自动注入 `OPENAI_BASE_URL` / `OPENAI_API_KEY` / `OPENAI_MODEL` / `LEGO_SESSION_ID` / `LEGO_SANDBOX_ID`，超时或被早停取消时自动强杀子进程。
3. **`verl` V1 一键配置（`lego_rl.environment.type: harness`）**：
   - 自动复用 `GroupRolloutCoordinator` 全套组调度、Partial-Group Fallback、超采早停、`INFRA_ERROR` 重试与 `TransferQueue` 多轮 `rollout_topk_*` / `routed_experts` 透传。完整示范见 [`examples/environments/harness_coding/`](../../examples/environments/harness_coding/)。
