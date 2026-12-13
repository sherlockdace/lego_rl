"""Rollout orchestration, TITO policy abstraction, and trajectory packing."""

from lego_rl.bridge.coordinator import (
    GroupRolloutCoordinator,
    GroupRolloutResult,
    RolloutConfig,
)
from lego_rl.bridge.episode import (
    ContextCompactor,
    EpisodeRunConfig,
    EpisodeRunner,
)
from lego_rl.bridge.eval_runner import EvalReport, EvalRunner, evaluate_from_config
from lego_rl.bridge.harness_proxy import LocalHarnessProxy
from lego_rl.bridge.harness_runner import (
    AgentHarness,
    HarnessContext,
    HarnessEnvironment,
    SandboxedAgentHarness,
    SubprocessAgentHarness,
)
from lego_rl.bridge.openai_client import OpenAIPolicyClient
from lego_rl.bridge.openai_protocol import ChatCompletionRequest
from lego_rl.bridge.packer import (
    PackedSubTrajectory,
    ProvenanceSpan,
    TrajectoryPacker,
    TurnSpan,
)
from lego_rl.bridge.policy_client import (
    AbstractPolicyClient,
    HermesToolParser,
    MockPolicyClient,
    MockTurnScript,
    SamplingOutput,
    SamplingRequest,
    ToolParser,
)
from lego_rl.bridge.rollout_logger import (
    RolloutDebugConfig,
    RolloutJsonlLogger,
)
from lego_rl.bridge.token_builder import (
    ConversationTokenBuilder,
    SimpleUTF8TokenBuilder,
    SimpleUTF8Tokenizer,
    TokenizerProtocol,
    TurnTokenUpdate,
    ensure_token_builder,
)

__all__ = [
    "AbstractPolicyClient",
    "AgentHarness",
    "ChatCompletionRequest",
    "ContextCompactor",
    "ConversationTokenBuilder",
    "EpisodeRunConfig",
    "EpisodeRunner",
    "EvalReport",
    "EvalRunner",
    "GroupRolloutCoordinator",
    "GroupRolloutResult",
    "HarnessContext",
    "HarnessEnvironment",
    "HermesToolParser",
    "LocalHarnessProxy",
    "MockPolicyClient",
    "MockTurnScript",
    "OpenAIPolicyClient",
    "PackedSubTrajectory",
    "ProvenanceSpan",
    "RolloutConfig",
    "RolloutDebugConfig",
    "RolloutJsonlLogger",
    "SamplingOutput",
    "SamplingRequest",
    "SandboxedAgentHarness",
    "SimpleUTF8TokenBuilder",
    "SimpleUTF8Tokenizer",
    "SubprocessAgentHarness",
    "TokenizerProtocol",
    "ToolParser",
    "TrajectoryPacker",
    "TurnSpan",
    "TurnTokenUpdate",
    "ensure_token_builder",
    "evaluate_from_config",
]
