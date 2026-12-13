"""Pure-CPU contract tests for ``lego_rl.env`` (protocol, tools, verifier, registry, server)."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from lego_rl.env import (
    Action,
    CallableVerifier,
    DefaultEnvGroupBuilder,
    EnvRegistry,
    RemoteEnvClient,
    RemoteEnvGroupBuilder,
    RemoteEnvServer,
    RewardResult,
    StepStatus,
    TaskSpec,
    ToolCall,
    ToolContext,
    ToolEnvironment,
    ToolError,
    ToolInfraError,
    TrajectorySummary,
    Verifier,
    VerifyContext,
    VerifyStatus,
    aggregate_metrics_by_domain,
    ensure_verifier,
    tool,
)


@pytest.mark.asyncio
async def test_tool_environment_single_and_multiturn_dispatch_and_fault_isolation() -> None:
    # 1. Single-turn ToolEnvironment (no tools -> terminates on turn 1)
    single_env = ToolEnvironment(
        verifier=lambda ctx: RewardResult(
            reward=1.0 if ctx.summary.final_text.strip() == str(ctx.task.ground_truth["ans"]) else 0.0,
            success=ctx.summary.final_text.strip() == str(ctx.task.ground_truth["ans"]),
        )
    )
    t_single = TaskSpec(task_id="s1", prompt=[{"role": "user", "content": "6*7"}], ground_truth={"ans": 42})
    obs, tools = await single_env.reset(t_single)
    assert len(obs.messages) == 1 and tools == []
    step_single = await single_env.step(Action(raw_text="42", stop_reason="stop"))
    assert step_single.done is True
    res_single = await single_env.verify(TrajectorySummary(task_id="s1", final_text="42", num_turns=1))
    assert res_single.reward == 1.0 and res_single.success is True
    await single_env.close()

    # 2. Multi-turn stateful ToolEnvironment with @tool & ToolContext
    @tool(description="Increment session counter by delta.")
    def add_counter(ctx: ToolContext, delta: int) -> str:
        if delta < 0:
            raise ToolError("delta must be non-negative")
        if delta == 999:
            raise ToolInfraError("backend counter DB unreachable")
        ctx.state["count"] = int(ctx.state.get("count", 0)) + delta
        return str(ctx.state["count"])

    multi_env = ToolEnvironment(
        tools=[add_counter],
        setup=lambda task, state: state.update({"count": int(task.metadata.get("init", 0))}),
        verifier=lambda ctx: RewardResult(
            reward=1.0 if ctx.state["count"] == ctx.task.ground_truth["target"] else 0.0,
            success=ctx.state["count"] == ctx.task.ground_truth["target"],
        ),
    )
    t_multi = TaskSpec(
        task_id="m1",
        prompt=[{"role": "user", "content": "reach 15"}],
        ground_truth={"target": 15},
        metadata={"init": 5},
    )
    _, schemas = await multi_env.reset(t_multi)
    assert len(schemas) == 1
    assert schemas[0].name == "add_counter"
    assert schemas[0].parameters["properties"]["delta"]["type"] == "integer"

    # Valid tool call updates state
    s1 = await multi_env.step(
        Action(
            raw_text="",
            tool_calls=[ToolCall(id="c1", name="add_counter", arguments={"delta": 10})],
            stop_reason="tool_calls",
        )
    )
    assert s1.status == StepStatus.OK and s1.done is False
    assert s1.observation.messages[0]["content"] == "15"

    # Expected ToolError maps to TASK_ERROR (not INFRA_ERROR)
    s_task_err = await multi_env.step(
        Action(
            raw_text="",
            tool_calls=[ToolCall(id="c2", name="add_counter", arguments={"delta": -1})],
            stop_reason="tool_calls",
        )
    )
    assert s_task_err.status == StepStatus.TASK_ERROR and s_task_err.done is False

    # Finish episode & verify against state
    s_done = await multi_env.step(Action(raw_text="Done", stop_reason="stop"))
    assert s_done.done is True
    ver = await multi_env.verify(TrajectorySummary(task_id="m1", final_text="Done", num_turns=3))
    assert ver.reward == 1.0

    # ToolInfraError maps strictly to INFRA_ERROR
    await multi_env.reset(t_multi)
    s_infra = await multi_env.step(
        Action(
            raw_text="",
            tool_calls=[ToolCall(id="c3", name="add_counter", arguments={"delta": 999})],
            stop_reason="tool_calls",
        )
    )
    assert s_infra.status == StepStatus.INFRA_ERROR and s_infra.done is True
    await multi_env.close()


@pytest.mark.asyncio
async def test_verifier_callable_adapters_metrics_and_registry() -> None:
    class _CustomVerifier(Verifier):
        async def verify(self, ctx: VerifyContext) -> RewardResult:
            return RewardResult(reward=float(ctx.state.get("bonus", 0.5)))

    v_cls = ensure_verifier(_CustomVerifier())
    v_one = CallableVerifier(lambda ctx: RewardResult(reward=1.0 if ctx.task.task_id == "t1" else 0.0))
    v_two = CallableVerifier(lambda task, summary: RewardResult(reward=float(len(summary.final_text) + len(task.task_id))))

    task = TaskSpec(task_id="t1", domain="d1", prompt=[{"role": "user", "content": "hi"}])
    summary = TrajectorySummary(task_id="t1", final_text="abc")
    ctx = VerifyContext(task=task, summary=summary, state={"bonus": 0.75})

    assert (await v_cls.verify(ctx)).reward == pytest.approx(0.75)
    assert (await v_one.verify(ctx)).reward == pytest.approx(1.0)
    assert (await v_two.verify(ctx)).reward == pytest.approx(5.0)

    # aggregate_metrics MUST exclude INFRA_ERROR from reward/mean
    agg = aggregate_metrics_by_domain(
        [
            ("math", RewardResult(reward=1.0, success=True, components={"acc": 1.0})),
            ("math", RewardResult(reward=0.0, success=False, components={"acc": 0.0})),
            ("math", RewardResult(reward=0.0, status=VerifyStatus.INFRA_ERROR)),
        ]
    )
    assert agg["valid_count"] == 2.0
    assert agg["infra_error_rate"] == pytest.approx(1.0 / 3.0)
    assert agg["reward/mean"] == pytest.approx(0.5)
    assert agg["domain/math/reward/mean"] == pytest.approx(0.5)

    # EnvRegistry prevents cross-map duplicate registration unless overwrite=True
    reg = EnvRegistry()
    reg.register_env("d1", lambda: ToolEnvironment(verifier=v_one))
    with pytest.raises(ValueError, match="already registered"):
        reg.register_group_builder("d1", lambda: DefaultEnvGroupBuilder(lambda: ToolEnvironment(verifier=v_one)))
    builder = reg.resolve_group_builder(task)
    envs = await builder.make_envs(task, 2)
    assert len(envs) == 2


async def test_remote_reset_cancellation_releases_environment() -> None:
    """Propagate a cancelled reset and close the environment before session registration."""
    from lego_rl.sandbox import LocalSubprocessSandboxProvider, SandboxSpec

    pool = LocalSubprocessSandboxProvider()
    started = asyncio.Event()

    class SlowReset(ToolEnvironment):
        async def reset(self, task: TaskSpec, seed: int | None = None):
            """Reserve a sandbox for task regardless of seed and wait for cancellation."""
            self.handle = await pool.acquire(SandboxSpec())
            started.set()
            await asyncio.Event().wait()

        async def close(self) -> None:
            """Return the lease even when reset did not finish."""
            await pool.release(self.handle)

    server = RemoteEnvServer(env_factory=SlowReset)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://env") as http:
        request = asyncio.create_task(http.post("/v1/sessions", json={"task": {"task_id": "cancel"}}))
        await asyncio.wait_for(started.wait(), timeout=2)
        assert pool.active_count == 1
        request.cancel()
        with pytest.raises(asyncio.CancelledError):
            await request
    assert pool.active_count == server.active_session_count == 0


async def test_remote_creation_and_shutdown_during_slow_expired_close() -> None:
    """Let new sessions proceed and finish the old close even when the first waiter is cancelled."""
    now = [0.0]
    closing, finish = asyncio.Event(), asyncio.Event()
    closed = []

    class SlowClose(ToolEnvironment):
        async def close(self) -> None:
            """Hold cleanup until released and record completed closes."""
            closing.set()
            await finish.wait()
            closed.append(self)

    server = RemoteEnvServer(env_factory=SlowClose, clock=lambda: now[0], max_sessions=2)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=server.app), base_url="http://env") as http:
        payload = {"task": {"task_id": "case"}, "lease_ttl_s": 10}
        first = await http.post("/v1/sessions", json=payload)
        now[0] += 11
        try:
            second = await asyncio.wait_for(http.post("/v1/sessions", json=payload), 1)
            assert second.status_code == 200
            delete = asyncio.create_task(http.delete("/v1/sessions/" + first.json()["session_id"]))
            await asyncio.wait_for(closing.wait(), 1)
            delete.cancel()
            with pytest.raises(asyncio.CancelledError):
                await delete
        finally:
            finish.set()
            await server.close_all_sessions()
    assert len(closed) == 2 and closed[0] is not closed[1]
    assert server.active_session_count == 0


@pytest.mark.asyncio
async def test_remote_env_server_lifecycle_idempotency_ttl_and_affinity() -> None:
    """Load the initial prompt by ID and exercise session affinity, retries and expiry."""
    clock = [1000.0]
    step_executions = 0

    @tool(description="Echo text.")
    def echo(msg: str) -> str:
        nonlocal step_executions
        step_executions += 1
        return f"echo:{msg}"

    store = {
        "secret-1": TaskSpec(
            task_id="secret-1",
            domain="remote",
            prompt=[{"role": "user", "content": "say ok"}],
            ground_truth={"secret": "server-only"},
        )
    }

    async def _loader(tid: str) -> TaskSpec:
        return store[tid]

    server = RemoteEnvServer(
        env_factory=lambda: ToolEnvironment(
            tools=[echo],
            verifier=lambda ctx: RewardResult(
                reward=1.0 if ctx.task.ground_truth.get("secret") == "server-only" else 0.0
            ),
        ),
        task_loader=_loader,
        default_lease_ttl_s=30.0,
        advertised_url="http://remote.local",
        clock=lambda: clock[0],
    )
    transport = httpx.ASGITransport(app=server.app)

    async with httpx.AsyncClient(transport=transport, base_url="http://remote.local") as http:
        client = RemoteEnvClient("http://remote.local", lease_ttl_s=30.0, use_task_id_only=True, http_client=http)
        client_task = TaskSpec(task_id="secret-1")
        observation, tools = await client.reset(client_task)
        assert observation.messages == store["secret-1"].prompt
        assert [t.name for t in tools] == ["echo"]

        # Duplicate network retry on same turn uses idempotent step cache
        act = Action(
            raw_text="",
            tool_calls=[ToolCall(id="c1", name="echo", arguments={"msg": "hi"})],
            stop_reason="tool_calls",
        )
        r1 = await http.post(f"/v1/sessions/{client._session_id}/step", json={"action": act.model_dump(), "turn_index": 0})
        r2 = await http.post(f"/v1/sessions/{client._session_id}/step", json={"action": act.model_dump(), "turn_index": 0})
        assert r1.status_code == 200 and r2.status_code == 200
        assert step_executions == 1

        ver = await client.verify(TrajectorySummary(task_id="secret-1", final_text="ok", num_turns=1))
        assert ver.reward == 1.0
        path = f"/v1/sessions/{client.session_id}/step"
        for index in (0, 1):
            blocked = await http.post(path, json={"action": act.model_dump(), "turn_index": index})
            assert blocked.status_code == 409
        repeated = await http.post(
            f"/v1/sessions/{client.session_id}/verify", json={"trajectory_summary": {"task_id": "secret-1"}}
        )
        assert repeated.status_code == 409
        assert step_executions == 1
        await client.close()

        await client.reset(client_task)
        path = f"/v1/sessions/{client.session_id}/step"
        terminal = {"action": {"raw_text": "finished"}, "turn_index": 0}
        assert (await http.post(path, json=terminal)).json()["done"]
        assert (await http.post(path, json=terminal)).status_code == 200
        assert (await http.post(path, json={**terminal, "turn_index": 1})).status_code == 409
        assert (await client.verify(TrajectorySummary(task_id="secret-1"))).reward == 1.0
        await client.close()

        # Re-resetting same RemoteEnvClient works cleanly, and TTL expiry returns 404 (lazy-reaped)
        await client.reset(client_task)
        await RemoteEnvClient("http://remote.local", lease_ttl_s=30.0, use_task_id_only=True, http_client=http).reset(
            client_task
        )
        clock[0] += 60.0
        expired_ver = await client.verify(TrajectorySummary(task_id="secret-1", final_text="ok", num_turns=1))
        assert expired_ver.status == VerifyStatus.INFRA_ERROR
        reaped = await server.reap_expired_sessions()
        assert reaped == 1

        # Shared-pool RemoteEnvGroupBuilder
        gb = RemoteEnvGroupBuilder("http://remote.local", use_task_id_only=True, http_client=http)
        group_envs = await gb.make_envs(client_task, 2)
        await asyncio.gather(*(e.reset(client_task) for e in group_envs))
        await asyncio.gather(*(e.close() for e in group_envs))

        # Regression: TTL expiry racing behind an in-flight `entry.lock` must NOT self-deadlock
        race_client = RemoteEnvClient("http://remote.local", lease_ttl_s=10.0, use_task_id_only=True, http_client=http)
        await race_client.reset(client_task)
        race_sid = race_client._session_id
        assert race_sid is not None
        race_entry = server._sessions[race_sid]
        async with race_entry.lock:
            waiter = asyncio.create_task(
                http.post(f"/v1/sessions/{race_sid}/verify", json={"trajectory_summary": {"task_id": "secret-1"}})
            )
            await asyncio.sleep(0.01)  # waiter passes pre-lock TTL check and blocks on race_entry.lock
            clock[0] += 20.0           # expire TTL while lock is held
        race_resp = await asyncio.wait_for(waiter, timeout=2.0)
        assert race_resp.status_code == 404
        assert server.active_session_count == 0
