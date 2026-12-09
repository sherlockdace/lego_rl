"""Shared shell/bash tool-execution and hidden-test upload helpers for sandbox environments."""

from __future__ import annotations

import base64
from typing import Any

from lego_rl.env.protocol import (
    Action,
    Observation,
    StepResult,
    StepStatus,
    ToolSchema,
)
from lego_rl.sandbox.spi import SandboxHandle, SandboxProvider

BASH_TOOL_SCHEMA = ToolSchema(
    name="bash",
    description="Execute a shell command in the isolated task sandbox.",
    parameters={
        "type": "object",
        "properties": {"command": {"type": "string"}},
        "required": ["command"],
    },
)


async def upload_hidden_tests(
    provider: SandboxProvider,
    handle: SandboxHandle,
    hidden_tests: dict[str, str | None],
) -> None:
    """Upload base64-encoded hidden test files into ``handle`` strictly during ``verify()``."""
    for rel_path, b64_content in hidden_tests.items():
        if b64_content is None:
            # Skip None entries padded by PyArrow/Parquet struct union schemas.
            continue
        await provider.upload_bytes(
            handle,
            rel_path,
            base64.b64decode(b64_content.encode("ascii")),
        )


async def execute_bash_tool_calls(
    provider: SandboxProvider,
    handle: SandboxHandle,
    action: Action,
    *,
    exec_timeout_s: float,
) -> StepResult:
    """Execute ``bash`` tool calls inside a sandbox with structured timeout/infra classification."""
    if not action.tool_calls:
        return StepResult(observation=Observation(messages=[]), done=True, status=StepStatus.OK)

    messages: list[dict[str, Any]] = []
    status = StepStatus.OK
    error_detail: str | None = None

    for call in action.tool_calls:
        if call.name != "bash":
            if status == StepStatus.OK:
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

        command = str(call.arguments.get("command", ""))
        try:
            exec_res = await provider.exec(
                handle,
                command,
                timeout_s=exec_timeout_s,
            )
        except Exception as exc:
            return StepResult(
                status=StepStatus.INFRA_ERROR,
                done=True,
                error_detail=f"Sandbox exec infrastructure failure: {exc}",
            )

        if exec_res.timed_out:
            status = StepStatus.TIMEOUT
            error_detail = f"Command timed out after {exec_timeout_s}s"
            content = f"{exec_res.stdout}\n{exec_res.stderr}\n[Error: {error_detail}]".strip()
        else:
            parts = []
            if exec_res.stdout:
                parts.append(exec_res.stdout)
            if exec_res.stderr:
                parts.append(f"[stderr]\n{exec_res.stderr}")
            parts.append(f"[exit_code={exec_res.exit_code}]")
            content = "\n".join(parts)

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
        done=False,
        status=status,
        error_detail=error_detail,
    )
