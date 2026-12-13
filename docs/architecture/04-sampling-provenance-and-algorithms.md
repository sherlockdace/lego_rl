# 04. 采样信息与多轮轨迹对齐

## 数据从哪里来

策略端在每个生成回合返回 [TurnSamplingRecord](../../src/lego_rl/provenance/records.py)，携带本轮输入、生成序列、版本和可选逐 token 信息。环境只收到语义动作。`OpenAIPolicyClient` 通过文本 API 工作，默认的 UTF-8 编码适合离线计数，无法恢复服务端真实采样序列和概率。需要精确记录时由对应策略客户端和 token 构建器提供。

## 请求预算

逐步环境和 Harness 在采样前扣除已生成的 token 和追加的观察。自定义策略客户端可调用 `request.resolved_sampling_params(defaults)` 合并默认值与请求参数，并将 `max_tokens` 限制在剩余预算内。观察可能一次就耗尽余额，此时不会发起下一次采样。打包时仍裁剪过长的观察及其对齐字段。

- 直接使用 token 的客户端可按 `prompt_truncation` 裁剪首轮输入。裁剪后请求不再携带原始消息。verl 适配器若收到超过剩余预算的生成序列，会报告推理服务错误，避免用未记录的动作评分。
- 文本 API 需要完整消息。首轮超出 `max_prompt_tokens` 时请先精简消息或调高上限。远端按模型 token 执行 `max_tokens`，本地默认按 UTF-8 字节计数。超过本地余额的文本只保留完整字符，标记为长度截断并丢弃工具调用。只想限制远端单次生成时，设置 `sampling_params.max_tokens` 即可。

## 分段与掩码

[TrajectoryPacker](../../src/lego_rl/bridge/packer.py) 在拼接前检查下一轮输入是否延续上一轮的输入、生成及观察 token。历史重写、上下文压缩或截断导致前缀不一致时，新开一段 `PackedSubTrajectory`，用父 episode 标识关联各段。不要从拼接后的消息文本重新推算历史 token。

假设第一轮生成两个 token，工具观察占三个，第二轮生成一个。首轮提示单独存放。

| 字段 | 第一轮生成 | 观察 | 第二轮生成 |
| --- | --- | --- | --- |
| `response_ids` | 11, 12 | 21, 22, 23 | 13 |
| `response_mask` | 1, 1 | 0, 0, 0 | 1 |
| `rollout_logprobs`（若有） | 原值 | 0, 0, 0 | 原值 |

所有 response 对齐字段的长度均为 6。截断到前四个位置时，掩码、逐 token 附加值及对应跨度也要同步裁剪。路由专家张量按完整输入与回答长度对齐。可用 [PluginTensorRegistry](../../src/lego_rl/provenance/schema.py) 声明额外逐 token 标量与观察位置填充值。

## 外部记录的生命周期

- `ProvenanceRef` 只引用自定义外部数据。[MemoryProvenanceStore](../../src/lego_rl/provenance/store.py) 用有限 TTL 管理条目，读取过期项时失效，写入时按间隔清理，也可显式调用 `gc_expired()`。空闲期间没有独立清理线程。
- 被取消、过期、超采丢弃或判为基础设施故障的轨迹要释放记录。消费保留的轨迹后由持有方清理相应引用。需要额外基准采样时配置 `baseline_probe_count`，探针单独统计，不作为可训练主轨迹。
- [verl 转换器](../../src/lego_rl/adapters/verl/converter.py) 将原生字段交给 TransferQueue。对非空提示，回答的第 r 个 token 对应完整序列的预测位置 `prompt_length - 1 + r`。原生 top-k、支持集标记和路由张量不经过自定义存储。其他适配器可以采用自己的交付格式。

验证重点是前缀断开、末尾裁剪、观察掩码、探针排除及过期清理。参见[桥接测试](../../tests/test_bridge.py)和[适配器测试](../../tests/test_verl_adapter.py)。
