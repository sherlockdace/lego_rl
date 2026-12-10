"""Composable Tool & Resource Environment bricks (inspired by NeMo-Gym ``SimpleResourcesServer``).

Eliminates repetitive ``step()`` tool-call dispatch and OpenAI ``role="tool"`` message
formatting boilerplate while keeping ``Environment`` completely domain-agnostic:
- Single-turn tasks: ``ToolEnvironment(verifier=my_verifier)`` (no tools -> ends after 1 turn).
- Multi-turn tool tasks: ``ToolEnvironment(tools=[...], verifier=my_verifier)`` or subclass
  ``ToolEnvironment`` and override ``seed_session()`` / ``verify()``.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
import inspect
from typing import Any, Union, get_args, get_origin, get_type_hints

from lego_rl.env.protocol import (
    Action,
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
)
from lego_rl.env.verifier import Verifier, VerifierLike, VerifyContext, ensure_verifier


class ToolError(Exception):
    """Expected model-facing tool error (classified as ``StepStatus.TASK_ERROR``).

    Raise ``ToolError`` (or ``ValueError`` / ``TypeError``) inside a ``@tool`` function
    when the model passes invalid arguments or triggers an expected domain error so the
    error text is returned to the model as a tool observation rather than aborting the
    rollout as an ``INFRA_ERROR``.
    """


class ToolInfraError(RuntimeError):
    """Infrastructure failure inside a tool (classified as ``StepStatus.INFRA_ERROR``)."""


@dataclass
class ToolContext:
    """Per-call context optionally injected into a tool handler (when parameter ``ctx`` is declared)."""

    task: TaskSpec
    state: dict[str, Any]
    call: ToolCall


@dataclass(frozen=True)
class ToolDefinition:
    """Executable tool brick pairing a ``ToolSchema`` with a sync/async handler."""

    schema: ToolSchema
    handler: Callable[..., Any]
    inject_context: bool = False

    @property
    def name(self) -> str:
        return self.schema.name

    async def invoke(self, ctx: ToolContext) -> str:
        kwargs = dict(ctx.call.arguments)
        if self.inject_context:
            res = self.handler(ctx, **kwargs)
        else:
            res = self.handler(**kwargs)
        if inspect.isawaitable(res):
            res = await res
        return "" if res is None else str(res)


def _annotation_to_json_schema(ann: Any) -> dict[str, Any]:
    if ann is inspect.Parameter.empty or ann is Any:
        return {"type": "string"}
    origin = get_origin(ann)
    if origin is Union:
        non_none = [a for a in get_args(ann) if a is not type(None)]
        if len(non_none) == 1:
            return _annotation_to_json_schema(non_none[0])
    if ann is str:
        return {"type": "string"}
    if ann is int:
        return {"type": "integer"}
    if ann is float:
        return {"type": "number"}
    if ann is bool:
        return {"type": "boolean"}
    if ann is list or origin is list:
        args = get_args(ann)
        item_schema = _annotation_to_json_schema(args[0]) if args else {"type": "string"}
        return {"type": "array", "items": item_schema}
    if ann is dict or origin in (dict, Mapping):
        return {"type": "object"}
    return {"type": "string"}


def build_tool_definition(
    fn: Callable[..., Any],
    *,
    name: str | None = None,
    description: str | None = None,
    parameters: dict[str, Any] | None = None,
) -> ToolDefinition:
    """Build a ``ToolDefinition`` from a sync or async Python callable."""
    if isinstance(fn, ToolDefinition):
        return fn
    existing = getattr(fn, "__lego_tool_def__", None)
    if isinstance(existing, ToolDefinition) and name is None and description is None and parameters is None:
        return existing

    tool_name = name or getattr(fn, "__name__", "tool")
    raw_doc = inspect.getdoc(fn) or f"Execute {tool_name}."
    tool_desc = description or raw_doc.splitlines()[0].strip()

    sig = inspect.signature(fn)
    try:
        hints = get_type_hints(fn)
    except Exception:
        hints = {}

    props: dict[str, Any] = {}
    required: list[str] = []
    inject_ctx = False

    params = list(sig.parameters.values())
    for idx, param in enumerate(params):
        if idx == 0 and param.name == "self":
            continue
        ann = hints.get(param.name, param.annotation)
        if idx in (0, 1) and (param.name == "ctx" or ann is ToolContext):
            inject_ctx = True
            continue
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        props[param.name] = _annotation_to_json_schema(ann)
        if param.default is inspect.Parameter.empty:
            required.append(param.name)

    resolved_params = (
        parameters
        if parameters is not None
        else {
            "type": "object",
            "properties": props,
            **({"required": required} if required else {}),
        }
    )
    schema = ToolSchema(name=tool_name, description=tool_desc, parameters=resolved_params)
    return ToolDefinition(schema=schema, handler=fn, inject_context=inject_ctx)


def tool(
    fn: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    parameters: dict[str, Any] | None = None,
) -> Any:
    """Decorator turning a sync or async function into a ``ToolDefinition``-annotated callable."""

    def _wrap(target: Callable[..., Any]) -> Callable[..., Any]:
        defn = build_tool_definition(target, name=name, description=description, parameters=parameters)
        setattr(target, "__lego_tool_def__", defn)
        return target

    if fn is not None:
        return _wrap(fn)
    return _wrap


SetupHook = Callable[[TaskSpec, dict[str, Any]], Awaitable[None] | None]
TeardownHook = Callable[[dict[str, Any]], Awaitable[None] | None]


class ToolEnvironment(Environment):
    """Composable single- or multi-turn RL environment (in-process ``SimpleResourcesServer``).

    - Manages per-episode isolated ``self.state`` dictionary.
    - Auto-exposes ``ToolSchema`` definitions and dispatches ``action.tool_calls``.
    - Converts ``ToolError`` / ``ValueError`` / ``TypeError`` into ``StepStatus.TASK_ERROR``
      tool messages so the model can recover, while propagating ``ToolInfraError`` or
      unexpected runtime faults as ``StepStatus.INFRA_ERROR``.
    - Terminates automatically when the model emits no tool calls (or on turn 1 when
      ``tools`` is empty) and delegates terminal grading to ``verifier`` (or overridden
      ``verify_episode(ctx)``).
    """

    def __init__(
        self,
        *,
        tools: Sequence[ToolDefinition | Callable[..., Any]] = (),
        verifier: VerifierLike | None = None,
        setup: SetupHook | None = None,
        teardown: TeardownHook | None = None,
    ) -> None:
        discovered_methods: list[ToolDefinition] = []
        for cls in reversed(type(self).__mro__):
            if cls is object or cls is Environment or cls is ToolEnvironment:
                continue
            for attr_name, attr_val in cls.__dict__.items():
                raw_defn: ToolDefinition | None = getattr(attr_val, "__lego_tool_def__", None)
                if raw_defn is not None:
                    bound = getattr(self, attr_name)
                    discovered_methods.append(
                        ToolDefinition(
                            schema=raw_defn.schema,
                            handler=bound,
                            inject_context=raw_defn.inject_context,
                        )
                    )

        explicit_defs = [t if isinstance(t, ToolDefinition) else build_tool_definition(t) for t in tools]
        defs = [*discovered_methods, *explicit_defs]
        seen: set[str] = set()
        for d in defs:
            if d.name in seen:
                raise ValueError(f"Duplicate tool name in ToolEnvironment: {d.name!r}")
            seen.add(d.name)
        self._tools: dict[str, ToolDefinition] = {d.name: d for d in defs}
        self._tool_schemas: list[ToolSchema] = [d.schema for d in defs]
        self._verifier: Verifier | None = ensure_verifier(verifier) if verifier is not None else None
        self._setup_hook = setup
        self._teardown_hook = teardown

        self._task: TaskSpec | None = None
        self._state: dict[str, Any] = {}
        self._closed = False
        self._tool_calls_made = 0

    @property
    def state(self) -> dict[str, Any]:
        return self._state

    @property
    def task(self) -> TaskSpec | None:
        return self._task

    async def seed_session(self, task: TaskSpec, seed: int | None = None) -> None:
        """Optional subclass hook initializing ``self.state`` at the start of an episode."""
        del seed
        if self._setup_hook is not None:
            maybe = self._setup_hook(task, self._state)
            if inspect.isawaitable(maybe):
                await maybe

    async def verify_episode(self, ctx: VerifyContext) -> RewardResult:
        """Optional subclass hook computing ``RewardResult`` when no ``verifier`` was passed."""
        if self._verifier is None:
            raise NotImplementedError(
                f"{type(self).__name__} requires either a `verifier=` argument or overriding `verify_episode(ctx)`."
            )
        return await self._verifier.verify(ctx)

    async def reset(
        self,
        task: TaskSpec,
        seed: int | None = None,
    ) -> tuple[Observation, list[ToolSchema]]:
        if self._task is not None and not self._closed:
            await self.close()
        self._task = task
        self._state = {"seed": seed, "tool_calls_made": 0}
        self._closed = False
        self._tool_calls_made = 0
        await self.seed_session(task, seed=seed)
        obs = Observation(
            messages=list(task.prompt),
            info={"seed": seed, "task_id": task.task_id},
        )
        return obs, list(self._tool_schemas)

    async def step(self, action: Action) -> StepResult:
        if self._task is None or self._closed:
            raise RuntimeError(f"{type(self).__name__}.reset() must be called before step().")

        if not self._tools or not action.tool_calls:
            return StepResult(
                observation=Observation(messages=[]),
                step_reward=0.0,
                done=True,
                status=StepStatus.OK,
                metrics={"tool_calls_made": float(self._tool_calls_made)},
            )

        messages: list[dict[str, Any]] = []
        status = StepStatus.OK
        error_detail: str | None = None

        for call in action.tool_calls:
            self._tool_calls_made += 1
            self._state["tool_calls_made"] = self._tool_calls_made
            tool_def = self._tools.get(call.name)
            if tool_def is None:
                err_msg = f"Unknown tool: {call.name}"
                if status == StepStatus.OK:
                    status = StepStatus.TASK_ERROR
                    error_detail = err_msg
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "name": call.name,
                        "content": f"Error: {err_msg}",
                    }
                )
                continue

            t_ctx = ToolContext(task=self._task, state=self._state, call=call)
            try:
                content = await tool_def.invoke(t_ctx)
            except (ToolError, ValueError, TypeError) as exc:
                err_msg = f"{call.name}: {exc}"
                if status == StepStatus.OK:
                    status = StepStatus.TASK_ERROR
                    error_detail = err_msg
                content = f"Error: {exc}"
            except TimeoutError as exc:
                status = StepStatus.TIMEOUT
                error_detail = f"{call.name} timed out: {exc}"
                content = f"Error: {error_detail}"
            except Exception as exc:
                return StepResult(
                    status=StepStatus.INFRA_ERROR,
                    done=True,
                    error_detail=f"Tool '{call.name}' infrastructure error: {exc}",
                    metrics={"tool_calls_made": float(self._tool_calls_made)},
                )

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": call.name,
                    "content": content,
                }
            )

        return StepResult(
            observation=Observation(messages=messages),
            step_reward=0.0,
            done=False,
            status=status,
            error_detail=error_detail,
            metrics={"tool_calls_made": float(self._tool_calls_made)},
        )

    def _build_verify_context(self, trajectory_summary: TrajectorySummary) -> VerifyContext:
        return VerifyContext(
            task=self._task,  # type: ignore[arg-type]
            summary=trajectory_summary,
            state=self._state,
        )

    async def verify(self, trajectory_summary: TrajectorySummary) -> RewardResult:
        if self._task is None:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"error": "Environment was not reset."},
            )
        ctx = self._build_verify_context(trajectory_summary)
        return await self.verify_episode(ctx)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._teardown_hook is not None:
            maybe = self._teardown_hook(self._state)
            if inspect.isawaitable(maybe):
                await maybe
