"""Built-in pure-CPU example environments for local testing and demos."""

from __future__ import annotations

import ast
import operator
import re
from collections.abc import Callable
from typing import Any

from lego_rl.env.protocol import (
    Action,
    Environment,
    Observation,
    RewardResult,
    StepResult,
    StepStatus,
    TaskSpec,
    ToolSchema,
    TrajectorySummary,
    VerifyStatus,
)

_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_FINAL_ANSWER_RE = re.compile(r"ANSWER:\s*(-?\d+(?:\.\d+)?)", re.IGNORECASE)


def _safe_eval_arithmetic(expr: str) -> float:
    """Safely evaluate basic arithmetic expressions via Python AST."""
    tree = ast.parse(expr, mode="eval")

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            return _BIN_OPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_eval(node.operand))
        raise ValueError(f"Unsupported arithmetic node: {type(node).__name__}")

    return _eval(tree)


class CalculatorMathEnv(Environment):
    """Multi-turn arithmetic environment with a deterministic ``calculate`` tool.

    - Supports multi-turn tool calls (``name="calculate"``, ``arguments={"expression": "..."}``).
    - Ends when the model responds without tool calls or emits ``ANSWER: <number>``.
    - ``verify()`` compares the extracted answer against ``task.ground_truth["answer"]``.
    """

    def __init__(self, *, tolerance: float = 1e-6) -> None:
        self._tolerance = tolerance
        self._task: TaskSpec | None = None
        self._closed = False
        self._tool_calls_made = 0

    async def reset(
        self,
        task: TaskSpec,
        seed: int | None = None,
    ) -> tuple[Observation, list[ToolSchema]]:
        self._task = task
        self._closed = False
        self._tool_calls_made = 0

        tools = [
            ToolSchema(
                name="calculate",
                description="Evaluate a basic arithmetic expression (e.g. '12 * (3 + 4)').",
                parameters={
                    "type": "object",
                    "properties": {"expression": {"type": "string"}},
                    "required": ["expression"],
                },
            )
        ]
        obs = Observation(
            messages=list(task.prompt),
            info={"seed": seed, "task_id": task.task_id},
        )
        return obs, tools

    async def step(self, action: Action) -> StepResult:
        if self._task is None:
            raise RuntimeError("CalculatorMathEnv.reset() must be called before step().")

        if not action.tool_calls:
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
            if call.name != "calculate":
                status = StepStatus.TASK_ERROR
                error_detail = f"Unknown tool: {call.name}"
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "name": call.name,
                        "content": f"Error: {error_detail}",
                    }
                )
                continue

            expr = str(call.arguments.get("expression", ""))
            try:
                value = _safe_eval_arithmetic(expr)
                content = str(int(value) if value.is_integer() else value)
            except Exception as exc:
                status = StepStatus.TASK_ERROR
                error_detail = f"Invalid expression '{expr}': {exc}"
                content = f"Error: {error_detail}"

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

    async def verify(self, trajectory_summary: TrajectorySummary) -> RewardResult:
        if self._task is None:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"error": "Environment was not reset."},
            )

        expected_raw = self._task.ground_truth.get("answer")
        if expected_raw is None:
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"error": "Missing ground_truth['answer']."},
            )
        expected = float(expected_raw)

        match = _FINAL_ANSWER_RE.search(trajectory_summary.final_text)
        if not match:
            return RewardResult(
                reward=0.0,
                success=False,
                components={"format": 0.0, "accuracy": 0.0},
                diagnostics={"expected": expected, "parsed": None},
            )

        predicted = float(match.group(1))
        correct = abs(predicted - expected) <= self._tolerance
        return RewardResult(
            reward=1.0 if correct else 0.0,
            success=correct,
            components={"format": 1.0, "accuracy": 1.0 if correct else 0.0},
            diagnostics={
                "expected": expected,
                "predicted": predicted,
                "tool_calls_made": self._tool_calls_made,
            },
        )

    async def close(self) -> None:
        self._closed = True
