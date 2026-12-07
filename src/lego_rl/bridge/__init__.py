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
from lego_rl.bridge.eval_runner import EvalReport, EvalRunner
from lego_rl.bridge.harness_proxy import ChatCompletionRequest, LocalHarnessProxy
from lego_rl.bridge.openai_client import OpenAIPolicyClient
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
    "ChatCompletionRequest",
    "ContextCompactor",
    "ConversationTokenBuilder",
    "EpisodeRunConfig",
    "EpisodeRunner",
    "EvalReport",
    "EvalRunner",
    "GroupRolloutCoordinator",
    "GroupRolloutResult",
    "HermesToolParser",
    "LocalHarnessProxy",
    "MockPolicyClient",
    "MockTurnScript",
    "OpenAIPolicyClient",
    "PackedSubTrajectory",
    "ProvenanceSpan",
    "RolloutConfig",
    "SamplingOutput",
    "SamplingRequest",
    "SimpleUTF8TokenBuilder",
    "SimpleUTF8Tokenizer",
    "TokenizerProtocol",
    "ToolParser",
    "TrajectoryPacker",
    "TurnSpan",
    "TurnTokenUpdate",
    "ensure_token_builder",
]
