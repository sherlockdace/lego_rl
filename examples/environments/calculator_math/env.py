"""Multi-turn Arithmetic RL Environment built with ``ToolEnvironment`` & ``@tool``.

Demonstrates how a task-specific environment + reward rule is assembled in ~80 lines
out of ``lego_rl.env``'s generic ``ToolEnvironment``, ``@tool``, and ``VerifyContext``
building blocks without writing ``step()`` message-dispatch boilerplate.
"""

from __future__ import annotations

import ast
from collections.abc import Callable
import math
import operator
from pathlib import Path
import re
from typing import Any

import yaml

from lego_rl.env import (
    Environment,
    RewardResult,
    ToolEnvironment,
    ToolError,
    VerifyContext,
    VerifyStatus,
    tool,
)

_CFG: dict[str, Any] = (
    yaml.safe_load((Path(__file__).resolve().parent / "configs" / "env_defaults.yaml").read_text(encoding="utf-8"))
    or {}
)
DOMAIN: str = str(_CFG.get("domain", "calculator_math"))
_DEFAULT_TOLERANCE: float = float(_CFG.get("tolerance", 1e-6))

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
_FINAL_ANSWER_RE = re.compile(r"ANSWER:\s*([+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?)", re.IGNORECASE)
_MAX_ARITHMETIC_EXPR_LEN = int(_CFG.get("max_expr_len", 512))
_MAX_POW_EXPONENT = float(_CFG.get("max_pow_exponent", 1000.0))


def safe_eval_arithmetic(expr: str) -> float:
    """Safely evaluate basic arithmetic expressions via Python AST."""
    if len(expr) > _MAX_ARITHMETIC_EXPR_LEN:
        raise ToolError(f"Expression exceeds {_MAX_ARITHMETIC_EXPR_LEN} characters.")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise ToolError(f"Invalid arithmetic syntax: {exc}") from exc

    def _eval(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            val = float(node.value)
            if not math.isfinite(val):
                raise ToolError("Non-finite numeric constant.")
            return val
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > _MAX_POW_EXPONENT:
                raise ToolError(f"Exponent {right} exceeds safe bound ({_MAX_POW_EXPONENT}).")
            try:
                val = float(_BIN_OPS[type(node.op)](left, right))
            except ZeroDivisionError as exc:
                raise ToolError("Division by zero.") from exc
            if not math.isfinite(val):
                raise ToolError("Arithmetic expression overflowed to non-finite float.")
            return val
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_eval(node.operand))
        raise ToolError(f"Unsupported arithmetic node: {type(node).__name__}")

    return _eval(tree)


@tool(description=str(_CFG.get("tool_description", "Evaluate a basic arithmetic expression.")))
def calculate(expression: str) -> str:
    value = safe_eval_arithmetic(expression)
    return str(int(value) if value.is_integer() else value)


def make_math_verifier(*, tolerance: float = _DEFAULT_TOLERANCE) -> Callable[[VerifyContext], RewardResult]:
    """Create the task-specific ``ANSWER: <number>`` verifier for ``calculator_math``."""

    def _verify(ctx: VerifyContext) -> RewardResult:
        expected_raw = ctx.task.ground_truth.get("answer")
        if expected_raw is None or isinstance(expected_raw, bool):
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"error": "Missing ground_truth['answer']."},
            )
        try:
            expected = float(expected_raw)
        except (TypeError, ValueError):
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"error": f"Invalid ground_truth['answer']: {expected_raw!r}"},
            )
        if not math.isfinite(expected):
            return RewardResult(
                reward=0.0,
                status=VerifyStatus.INFRA_ERROR,
                diagnostics={"error": f"Non-finite ground_truth['answer']: {expected_raw!r}"},
            )

        matches = list(_FINAL_ANSWER_RE.finditer(ctx.summary.final_text))
        if not matches:
            return RewardResult(
                reward=0.0,
                success=False,
                components={"format": 0.0, "accuracy": 0.0},
                diagnostics={"expected": expected, "parsed": None},
            )

        try:
            predicted = float(matches[-1].group(1))
        except ValueError:
            predicted = float("nan")
        correct = math.isfinite(predicted) and abs(predicted - expected) <= tolerance
        return RewardResult(
            reward=1.0 if correct else 0.0,
            success=correct,
            components={"format": 1.0, "accuracy": 1.0 if correct else 0.0},
            diagnostics={
                "expected": expected,
                "predicted": predicted,
                "tool_calls_made": int(ctx.state.get("tool_calls_made", 0)),
            },
        )

    return _verify


class CalculatorMathEnv(ToolEnvironment):
    """Multi-turn arithmetic ``ToolEnvironment`` example."""

    def __init__(self, *, tolerance: float = _DEFAULT_TOLERANCE) -> None:
        super().__init__(
            tools=[calculate],
            verifier=make_math_verifier(tolerance=tolerance),
        )


def create_env(*, tolerance: float = _DEFAULT_TOLERANCE) -> Environment:
    """Factory entry point for ``lego_rl.environment.factory``."""
    return CalculatorMathEnv(tolerance=tolerance)
