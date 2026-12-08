# `harness_coding` — 外部黑盒 Agent Harness + Clean-Room 防作弊 RL 训练示例

本示例展示如何将一个**只认 OpenAI `/v1/chat/completions`（含 `stream=True` SSE）的外部 Agent Harness**，通过 `lego_rl.environment.type=harness` 零侵入接入上游 `verl` V1（GRPO + Score Centering）：

- **零改造协议接入**：`LocalHarnessProxy` 为每条 rollout 分配独立 URL `http://127.0.0.1:<port>/sessions/{sid}/v1`；外部 Agent 只需配置 `OPENAI_BASE_URL` 即可自动完成 TITO token 追踪、采样参数强制对齐（防止贪心默认值破坏 GRPO/Score Centering）与语义前缀连续性校验。
- **Clean-Room 防作弊验证**：`SandboxedAgentHarness` 自动申请 rollout 沙箱，等外部 Agent 退出后仅提取纯 `git diff` 补丁、立刻销毁 rollout 沙箱，再在全新洁净室沙箱中运行隐藏测试。
- **任意外部 CLI Harness 复用**：把 `run_streaming_openai_coding_agent` 换成 `SubprocessAgentHarness(["codex", ...])` / SWE-agent / OpenHands 即可直接训练真实的外部 CLI Agent。

---

## 运行纯 CPU 端到端单测

```bash
uv run pytest examples/environments/harness_coding/test_harness.py -v
```

## 接入 `verl` V1 配置片段

只需在 `verl` V1（含 Score Centering）配置中将 `lego_rl.environment` 设为 `type: harness`：

```yaml
lego_rl:
  tool_parser: hermes
  environment:
    type: harness
    domain: harness_coding
    harness: examples.environments.harness_coding.harness.create_harness
    enforce_sampling_params: true    # 强制以训练侧 temperature / topk_log_probs 覆盖外部 Agent 默认值
    use_tcp_server: true             # 在 Worker 本机自动监听 127.0.0.1:<ephemeral_port>
  sandbox:
    provider: local                  # 集群可一行切换: harbor | warm_pool | k8s
```
