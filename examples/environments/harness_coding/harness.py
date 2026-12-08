"""External OpenAI-compatible Coding Agent Harness example for RL training.

Demonstrates plugging a black-box multi-turn coding agent (that talks ONLY to an
OpenAI-compatible ``/v1/chat/completions`` endpoint with ``stream=True``) into
``lego-rl`` + ``verl`` V1 GRPO / Score Centering via ``lego_rl.environment.type=harness``:

- Uses ``SandboxedAgentHarness`` + ``CleanRoomArtifactVerifier`` (anti-hacking Mode 2).
- Works with any OpenAI-compatible external agent (OpenAI SDK, SWE-agent, OpenHands,
  Codex CLI, Claude Code proxy) via URL-scoped ``OPENAI_BASE_URL=.../sessions/{sid}/v1``.
"""

from __future__ import annotations

import json
from typing import Any

import httpx

from lego_rl.bridge import AgentHarness, HarnessContext, SandboxedAgentHarness
from lego_rl.sandbox import (
    BASH_TOOL_SCHEMA,
    LocalSubprocessSandboxProvider,
    SandboxProvider,
)


async def run_streaming_openai_coding_agent(ctx: HarnessContext) -> None:
    """Reference external coding agent using OpenAI ``/chat/completions`` with ``stream=True``."""
    assert ctx.sandbox_provider is not None and ctx.sandbox_handle is not None

    messages: list[dict[str, Any]] = list(ctx.task.prompt)
    tools = [BASH_TOOL_SCHEMA.to_openai_dict()]

    # Uses ASGI transport in pure-CPU tests when ctx.asgi_app is present and base_url
    # is virtual, or real HTTP loopback when LocalHarnessProxy TCP server is running.
    use_asgi = ctx.asgi_app is not None and ctx.base_url.startswith("http://harness.local")
    client_kwargs: dict[str, Any] = (
        {"transport": httpx.ASGITransport(app=ctx.asgi_app), "base_url": ctx.base_url}
        if use_asgi
        else {"base_url": ctx.base_url, "timeout": 120.0}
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
                delta = chunk["choices"][0].get("delta") or {}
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
                args = json.loads(tc["function"]["arguments"] or "{}")
                cmd = str(args.get("command", ""))
                exec_res = await ctx.sandbox_provider.exec(ctx.sandbox_handle, cmd, timeout_s=30.0)
                tool_out = f"{exec_res.stdout}\n{exec_res.stderr}\n[exit_code={exec_res.exit_code}]".strip()
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": tool_out,
                    }
                )


def create_harness(
    sandbox_provider: SandboxProvider | None = None,
    verify_provider: SandboxProvider | None = None,
) -> AgentHarness:
    """Factory plugged into ``verl`` V1 via ``lego_rl.environment.type=harness``."""
    provider = sandbox_provider or LocalSubprocessSandboxProvider()
    return SandboxedAgentHarness(
        provider,
        run_streaming_openai_coding_agent,
        verify_provider=verify_provider or provider,
    )
