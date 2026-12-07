"""Pure, framework-agnostic RL environment, verifier, and remote server package."""

from lego_rl.env.examples import CalculatorMathEnv
from lego_rl.env.judge import JudgePromptBuilder, LLMJudgeVerifier
from lego_rl.env.protocol import (
    Action,
    DefaultEnvGroupBuilder,
    EnvGroupBuilder,
    Environment,
    Observation,
    RewardResult,
    StepResult,
    StepStatus,
    TaskSpec,
    ToolCall,
    ToolSchema,
    TrajectorySummary,
    VerifyStatus,
    parse_tool_arguments,
    tools_to_openai,
)
from lego_rl.env.registry import EnvRegistry, default_env_registry
from lego_rl.env.server import RemoteEnvClient, RemoteEnvGroupBuilder, RemoteEnvServer
from lego_rl.env.verifier import (
    CallableVerifier,
    CompositeVerifier,
    Verifier,
    VerifierComponent,
    aggregate_metrics,
    aggregate_metrics_by_domain,
)

__all__ = [
    "Action",
    "CalculatorMathEnv",
    "CallableVerifier",
    "CompositeVerifier",
    "DefaultEnvGroupBuilder",
    "EnvGroupBuilder",
    "EnvRegistry",
    "Environment",
    "JudgePromptBuilder",
    "LLMJudgeVerifier",
    "Observation",
    "RemoteEnvClient",
    "RemoteEnvGroupBuilder",
    "RemoteEnvServer",
    "RewardResult",
    "StepResult",
    "StepStatus",
    "TaskSpec",
    "ToolCall",
    "ToolSchema",
    "TrajectorySummary",
    "Verifier",
    "VerifierComponent",
    "VerifyStatus",
    "aggregate_metrics",
    "aggregate_metrics_by_domain",
    "default_env_registry",
    "parse_tool_arguments",
    "tools_to_openai",
]
