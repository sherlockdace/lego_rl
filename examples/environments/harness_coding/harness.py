"""External OpenAI-compatible Coding Agent Harness example for RL training.

Demonstrates plugging a black-box multi-turn coding agent (that talks ONLY to an
OpenAI-compatible ``/v1/chat/completions`` endpoint with ``stream=True``) into
``lego-rl`` + ``verl`` V1 via ``lego_rl.environment.type=harness``:
- Reuses the exact same ``CleanRoomVerifier`` and workspace setup hooks from
  ``examples.environments.python_bugfix.env`` inside ``SandboxedAgentHarness``!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import yaml

from examples.environments.python_bugfix.env import (
    create_clean_room_verifier,
    prepare_bugfix_workspace,
)
from lego_rl.bridge import AgentHarness, HarnessContext, SandboxedAgentHarness
from lego_rl.sandbox import (
    BASH_TOOL_SCHEMA,
    LocalSubprocessSandboxProvider,
    SandboxProvider,
    format_exec_observation,
)

_CFG: dict[str, Any] = (
    yaml.safe_load((Path(__file__).resolve().parent / "configs" / "env_defaults.yaml").read_text(encoding="utf-8"))
    or {}
)
_HTTP_TIMEOUT_S = float(_CFG.get("http_timeout_s", 120.0))
_EXEC_TIMEOUT_S = float(_CFG.get("exec_timeout_s", 30.0))


async def run_streaming_openai_coding_agent(ctx: HarnessContext) -> None:
    """Reference external coding agent using OpenAI ``/chat/completions`` with ``stream=True``."""
    assert ctx.sandbox_provider is not None and ctx.sandbox_handle is not None

    messages: list[dict[str, Any]] = list(ctx.task.prompt)
    tools = [BASH_TOOL_SCHEMA.to_openai_dict()]

    use_asgi = ctx.asgi_app is not None and ctx.base_url.startswith("http://harness.local")
    client_kwargs: dict[str, Any] = (
        {"transport": httpx.ASGITransport(app=ctx.asgi_app), "base_url": ctx.base_url}
        if use_asgi
        else {"base_url": ctx.base_url, "timeout": _HTTP_TIMEOUT_S}
    )

    async with httpx.AsyncClient(**client_kwargs) as client:
        for _ in range(ctx.max_turns):
            resp = await client.post(
                "/chat/completions",
                headers={"Authorization": f"Bearer {ctx.api_key}"},
                json={
                    "model": ctx.model,
                    "messages": messages,
                    "tools": tools,
                    "stream": True,
                },
            )
            resp.raise_for_status()

            content_parts: list[str] = []
            tool_calls_by_idx: dict[int, dict[str, Any]] = {}
            for line in resp.text.splitlines():
                if not line.startswith("data: "):
                    continue
                payload = line[6:].strip()
                if payload == "[DONE]":
                    break
                chunk = json.loads(payload)
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                if delta.get("content"):
                    content_parts.append(str(delta["content"]))
                for tc in delta.get("tool_calls") or ():
                    idx = int(tc.get("index", 0))
                    entry = tool_calls_by_idx.setdefault(
                        idx,
                        {"id": tc.get("id", f"call_{idx}"), "type": "function", "function": {"name": "", "arguments": ""}},
                    )
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["function"]["name"] += str(fn["name"])
                    if fn.get("arguments"):
                        entry["function"]["arguments"] += str(fn["arguments"])

            tool_calls = [tool_calls_by_idx[i] for i in sorted(tool_calls_by_idx)]
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": "".join(content_parts) or None}
            if tool_calls:
                assistant_msg["tool_calls"] = tool_calls
            messages.append(assistant_msg)

            if not tool_calls:
                break

            for tc in tool_calls:
                fn_name = str(tc.get("function", {}).get("name") or "")
                try:
                    args = json.loads(tc["function"]["arguments"] or "{}")
                except (json.JSONDecodeError, TypeError) as exc:
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "name": fn_name,
                            "content": f"Error: invalid JSON tool arguments: {exc}",
                        }
                    )
                    continue
                if not isinstance(args, dict):
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "name": fn_name,
                            "content": "Error: tool arguments must decode to a JSON object.",
                        }
                    )
                    continue
                cmd = str(args.get("command", ""))
                exec_res = await ctx.sandbox_provider.exec(ctx.sandbox_handle, cmd, timeout_s=_EXEC_TIMEOUT_S)
                tool_out = format_exec_observation(exec_res.stdout, exec_res.stderr, exec_res.exit_code)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": fn_name,
                        "content": tool_out,
                    }
                )


def create_harness(
    sandbox_provider: SandboxProvider | None = None,
    verify_provider: SandboxProvider | None = None,
) -> AgentHarness:
    """Factory plugged into ``verl`` V1 via ``lego_rl.environment.type=harness``."""
    provider = sandbox_provider or LocalSubprocessSandboxProvider()
    verifier = create_clean_room_verifier(verify_provider or provider)
    return SandboxedAgentHarness(
        provider,
        run_streaming_openai_coding_agent,
        verifier=verifier,
        prepare_rollout=prepare_bugfix_workspace,
    )
