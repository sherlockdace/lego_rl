# lego-rl 文档

先用 [CPU 快速上手](guides/quickstart-and-env-guide.md) 跑通任务、工具调用和评分。运行环境和独立评测只需基础依赖。

| 我想做什么 | 入口 |
| --- | --- |
| 在现有任务中换环境、工具、外部智能体、沙箱或判分服务 | [自定义接入](guides/custom-integration-guide.md) · [可运行示例](../examples/README.md) |
| 配置多域、并发、重试、日志或校验数据 | [配置参考](guides/configuration-reference.md) |
| 理解与其他环境、智能体及训练框架的分工 | [开源项目调研](architecture/01-research-and-landscape.md) |
| 阅读异步执行路径，排查吞吐或资源问题 | [架构与并发](architecture/02-system-architecture.md) |
| 实现本地环境、HTTP 服务、组级判分与验证器 | [环境协议](architecture/03-environment-and-reward-protocol.md) |
| 检查多轮切分、掩码及采样信息 | [轨迹对齐](architecture/04-sampling-provenance-and-algorithms.md) |
| 选择执行后端、隔离运行时、租约与预热策略 | [沙箱部署](architecture/05-sandbox-management.md) |
| 将现有环境接入 verl 或升级适配器 | [可选适配器](architecture/06-verl-integration-and-roadmap.md) |

贡献代码前请阅读 [工程约定](../AGENTS.md)。
