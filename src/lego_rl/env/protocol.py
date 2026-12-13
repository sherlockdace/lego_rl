"""Framework-agnostic RL environment and verifier protocol definitions.

Architectural invariant: ``lego_rl.env`` MUST NOT import ``verl``, ``torch``,
``ray``, ``vllm``, ``sglang``, ``numpy``, or ``lego_rl.adapters``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import asyncio
from collections.abc import Callable, Sequence
from enum import Enum
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ToolCall(BaseModel):
    """Structured tool invocation parsed from a model's response."""

    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)

    def to_openai_dict(self) -> dict[str, Any]:
        """Serialize this tool call into OpenAI ``assistant.tool_calls`` wire format."""
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(self.arguments, ensure_ascii=False),
            },
        }


class ToolSchema(BaseModel):
    """JSON-Schema declaration of a tool exposed by an environment."""

    name: str
    description: str
    parameters: dict[str, Any] = Field(default_factory=dict)

    def to_openai_dict(self) -> dict[str, Any]:
        """Serialize this tool schema into OpenAI function-calling wire format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def tools_to_openai(tools: Sequence[ToolSchema] | None) -> list[dict[str, Any]] | None:
    """Convert ``ToolSchema`` items into OpenAI ``tools`` list (or ``None`` if empty)."""
    if not tools:
        return None
    return [t.to_openai_dict() for t in tools]


def parse_tool_arguments(raw_args: Any) -> dict[str, Any]:
    """Normalize raw JSON-string or mapping tool arguments into a plain ``dict``."""
    if raw_args is None:
        return {}
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return {}
        try:
            parsed: Any = json.loads(stripped)
        except json.JSONDecodeError:
            return {"raw": raw_args}
    else:
        parsed = raw_args
    if parsed is None:
        return {}
    return parsed if isinstance(parsed, dict) else {"value": parsed}


class TaskSpec(BaseModel):
    """Specification of a single RL task / problem instance."""

    task_id: str
    domain: str = "default"
    prompt: list[dict[str, Any]] = Field(default_factory=list)
    ground_truth: dict[str, Any] = Field(default_factory=dict)
    sandbox_spec: dict[str, Any] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Observation(BaseModel):
    """Environment feedback appended to the agent's conversation context."""

    messages: list[dict[str, Any]] = Field(default_factory=list)
    raw_content: str | None = None
    attachments: list[dict[str, Any]] = Field(default_factory=list)
    info: dict[str, Any] = Field(default_factory=dict)


class Action(BaseModel):
    """Semantic model action passed into an environment step.

    ``extra="forbid"`` enforces the architectural boundary that sampling/RL
    internals (``token_ids``, ``logprobs``, ``routed_experts``,
    ``policy_version``) can never leak into ``Environment``.
    """

    model_config = ConfigDict(extra="forbid")

    raw_text: str
    tool_calls: list[ToolCall] = Field(default_factory=list)
    stop_reason: Literal["stop", "tool_calls", "length"] = "stop"


class StepStatus(str, Enum):
    """Outcome classification of a single environment step.

    ``TIMEOUT`` represents an in-sandbox command/tool execution timeout caused
    by the model's action (e.g. an infinite loop), which is a model/task
    outcome rather than an infrastructure failure (``INFRA_ERROR``).
    """

    OK = "ok"
    TASK_ERROR = "task_error"
    TIMEOUT = "timeout"
    INFRA_ERROR = "infra_error"


class StepResult(BaseModel):
    """Return contract of ``Environment.step()``."""

    model_config = ConfigDict(allow_inf_nan=False)

    observation: Observation = Field(default_factory=Observation)
    step_reward: float = 0.0
    done: bool = False
    status: StepStatus = StepStatus.OK
    error_detail: str | None = None
    metrics: dict[str, float] = Field(default_factory=dict)


class VerifyStatus(str, Enum):
    """Outcome classification of terminal verification / reward scoring."""

    OK = "ok"
    INFRA_ERROR = "infra_error"
    TIMEOUT = "timeout"


class RewardResult(BaseModel):
    """Structured reward and diagnostic payload returned by ``verify()``."""

    model_config = ConfigDict(allow_inf_nan=False)

    reward: float
    success: bool | None = None
    components: dict[str, float] = Field(default_factory=dict)
    status: VerifyStatus = VerifyStatus.OK
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class TrajectorySummary(BaseModel):
    """Semantic summary of a finished episode passed to ``verify()``.

    Contains only business-level messages and rewards—never token IDs or
    sampling probabilities.
    """

    model_config = ConfigDict(extra="forbid")

    task_id: str
    messages: list[dict[str, Any]] = Field(default_factory=list)
    final_text: str = ""
    num_turns: int = 0
    step_rewards: list[float] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class Environment(ABC):
    """Stateful, single-episode RL environment abstraction."""

    @abstractmethod
    async def reset(
        self,
        task: TaskSpec,
        seed: int | None = None,
    ) -> tuple[Observation, list[ToolSchema]]:
        """Initialize the episode and return the initial observation and tools."""

    @abstractmethod
    async def step(self, action: Action) -> StepResult:
        """Advance the environment by one turn given a semantic model action."""

    @abstractmethod
    async def verify(self, trajectory_summary: TrajectorySummary) -> RewardResult:
        """Compute terminal verifiable reward after the rollout finishes."""

    async def close(self) -> None:
        """Idempotently release resources (sandboxes, sessions, temp files).

        Defaults to a no-op for stateless pure-Python environments.
        """
        return None


class EnvGroupBuilder(ABC):
    """Builds a group of ``G`` isolated environments for the same ``TaskSpec``."""

    @abstractmethod
    async def make_envs(self, task: TaskSpec, group_size: int) -> list[Environment]:
        """Return group_size isolated environments for task.

        On failure or cancellation, close any instances that have not been returned.
        """

    async def compute_group_rewards(
        self,
        task: TaskSpec,
        results: Sequence[RewardResult],
        summaries: Sequence[TrajectorySummary],
    ) -> list[RewardResult]:
        """Optional hook for group-level reward adjustments (e.g. pairwise judge)."""
        return list(results)


class DefaultEnvGroupBuilder(EnvGroupBuilder):
    """Default builder that creates ``group_size`` environments via a factory."""

    def __init__(self, env_factory: Callable[[], Environment]) -> None:
        self._env_factory = env_factory

    async def make_envs(self, task: TaskSpec, group_size: int) -> list[Environment]:
        """Return group_size fresh environments for task, closing partial batches on failure."""
        if group_size <= 0:
            raise ValueError(f"group_size must be positive, got {group_size}")
        envs = []
        try:
            for _ in range(group_size):
                envs.append(self._env_factory())
        except BaseException:
            await asyncio.gather(*(env.close() for env in envs), return_exceptions=True)
            raise
        return envs
