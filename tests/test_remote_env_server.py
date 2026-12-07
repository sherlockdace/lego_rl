"""Contract tests for RemoteEnvServer and RemoteEnvClient over HTTP/ASGI."""

from __future__ import annotations

import httpx

from lego_rl.env import (
    Action,
    CalculatorMathEnv,
    Environment,
    Observation,
    RemoteEnvClient,
    RemoteEnvGroupBuilder,
    RemoteEnvServer,
    RewardResult,
    StepResult,
    StepStatus,
    TaskSpec,
    ToolCall,
    ToolSchema,
    TrajectorySummary,
    VerifyStatus,
)


class _CountingEnv(Environment):
    """Stateful test env tracking step executions and close calls."""

    def __init__(self, *, fail_verify: bool = False) -> None:
        self.step_calls = 0
        self.closed = False
        self._fail_verify = fail_verify

    async def reset(self, task: TaskSpec, seed: int | None = None) -> tuple[Observation, list[ToolSchema]]:
        return Observation(messages=list(task.prompt)), []

    async def step(self, action: Action) -> StepResult:
        self.step_calls += 1
        return StepResult(
            observation=Observation(messages=[{"role": "tool", "content": f"count={self.step_calls}"}]),
            done=action.raw_text == "DONE",
        )

    async def verify(self, trajectory_summary: TrajectorySummary) -> RewardResult:
        if self._fail_verify:
            raise RuntimeError("Verifier backend 500 crash")
        return RewardResult(reward=1.0, success=True)

    async def close(self) -> None:
        self.closed = True


async def test_remote_env_full_lifecycle_and_server_side_task_loader() -> None:
    secret_task = TaskSpec(
        task_id="secret-42",
        prompt=[{"role": "user", "content": "Compute 6 * 7"}],
        ground_truth={"answer": 42},
    )
    server = RemoteEnvServer(
        CalculatorMathEnv,
        task_loader=lambda tid: secret_task if tid == "secret-42" else secret_task,
    )
    transport = httpx.ASGITransport(app=server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://env.local") as http_client:
        client = RemoteEnvClient(
            "http://env.local",
            use_task_id_only=True,
            http_client=http_client,
        )
        # Client only sends task_id; ground_truth never leaves server!
        client_task = TaskSpec(task_id="secret-42", prompt=[{"role": "user", "content": "Compute 6 * 7"}])
        obs, tools = await client.reset(client_task, seed=1)
        assert obs.messages == secret_task.prompt
        assert [t.name for t in tools] == ["calculate"]
        assert server.active_session_count == 1

        step1 = await client.step(
            Action(
                raw_text="calc",
                tool_calls=[ToolCall(id="1", name="calculate", arguments={"expression": "6 * 7"})],
                stop_reason="tool_calls",
            )
        )
        assert step1.observation.messages[0]["content"] == "42"

        step2 = await client.step(Action(raw_text="ANSWER: 42"))
        assert step2.done is True

        reward = await client.verify(TrajectorySummary(task_id="secret-42", final_text="ANSWER: 42"))
        assert reward.status == VerifyStatus.OK
        assert reward.reward == 1.0
        assert reward.success is True

        health = (await http_client.get("/v1/health")).json()
        assert health["active_sessions"] == 1

        # Idempotent close
        await client.close()
        await client.close()
        assert server.active_session_count == 0


async def test_remote_env_idempotency_key_and_lease_reaper() -> None:
    now = [100.0]
    created_envs: list[_CountingEnv] = []

    def make_env() -> _CountingEnv:
        env = _CountingEnv()
        created_envs.append(env)
        return env

    server = RemoteEnvServer(make_env, default_lease_ttl_s=10.0, clock=lambda: now[0])
    transport = httpx.ASGITransport(app=server.app)

    async with httpx.AsyncClient(transport=transport, base_url="http://env.local") as http_client:
        client = RemoteEnvClient("http://env.local", lease_ttl_s=10.0, http_client=http_client)
        task = TaskSpec(task_id="t-idem", prompt=[{"role": "user", "content": "hi"}])
        await client.reset(task)

        # Duplicate step with identical turn_index=0 must replay cached result without side effects!
        r1 = await client.step_with_turn_index(Action(raw_text="go"), turn_index=0)
        r2 = await client.step_with_turn_index(Action(raw_text="go"), turn_index=0)
        assert r1.observation.messages == [{"role": "tool", "content": "count=1"}]
        assert r2.observation.messages == [{"role": "tool", "content": "count=1"}]
        assert created_envs[0].step_calls == 1

        # Advance clock past TTL and trigger reaper
        now[0] += 15.0
        reaped = await server.reap_expired_sessions()
        assert reaped == 1
        assert server.active_session_count == 0
        assert server.reaped_session_count == 1
        assert created_envs[0].closed is True

        # Subsequent step on expired session returns INFRA_ERROR (never silent reward=0)
        expired_step = await client.step_with_turn_index(Action(raw_text="late"), turn_index=1)
        assert expired_step.status == StepStatus.INFRA_ERROR


async def test_remote_env_verifier_500_maps_to_infra_error() -> None:
    server = RemoteEnvServer(lambda: _CountingEnv(fail_verify=True))
    transport = httpx.ASGITransport(app=server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://env.local") as http_client:
        client = RemoteEnvClient("http://env.local", http_client=http_client)
        await client.reset(TaskSpec(task_id="t-500", prompt=[{"role": "user", "content": "x"}]))
        res = await client.verify(TrajectorySummary(task_id="t-500", final_text="x"))
        assert res.status == VerifyStatus.INFRA_ERROR
        await client.close()


async def test_remote_env_worker_affinity_and_shared_pool_group_builder() -> None:
    import time

    server = RemoteEnvServer(
        _CountingEnv,
        advertised_url="http://replica-2.env.local",
    )
    observed_hosts: list[str] = []

    class _RecordingTransport(httpx.ASGITransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            observed_hosts.append(f"{request.url.scheme}://{request.url.host}{request.url.path}")
            return await super().handle_async_request(request)

    transport = _RecordingTransport(app=server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://lb.env.local") as shared_http:
        builder = RemoteEnvGroupBuilder("http://lb.env.local", http_client=shared_http)
        task = TaskSpec(task_id="t-aff", prompt=[{"role": "user", "content": "hi"}])
        envs = await builder.make_envs(task, group_size=2)
        assert len(envs) == 2

        before = time.time()
        c0 = envs[0]
        assert isinstance(c0, RemoteEnvClient)
        await c0.reset(task)
        assert c0.session_base_url == "http://replica-2.env.local"

        step_res = await c0.step(Action(raw_text="DONE"))
        assert step_res.done is True
        await c0.verify(TrajectorySummary(task_id="t-aff", final_text="DONE"))
        await c0.close()

        # Create went to LB, while step/verify/delete stuck to advertised replica URL!
        assert observed_hosts[0] == "http://lb.env.local/v1/sessions"
        assert all(u.startswith("http://replica-2.env.local/v1/sessions/") for u in observed_hosts[1:])

        # Default clock uses UTC wall-clock epoch seconds (cross-process comparable)
        resp = await shared_http.post(
            "http://lb.env.local/v1/sessions",
            json={"task": task.model_dump(), "lease_ttl_s": 60.0},
        )
        expires_at = resp.json()["lease_expires_at"]
        assert expires_at >= before + 55.0
        await shared_http.delete(f"http://lb.env.local/v1/sessions/{resp.json()['session_id']}")


async def test_remote_env_close_waits_for_inflight_step_and_bounds_step_cache() -> None:
    import asyncio

    events: list[str] = []
    step_entered = asyncio.Event()
    release_step = asyncio.Event()

    class _SlowStepEnv(Environment):
        def __init__(self) -> None:
            self._count = 0

        async def reset(self, task: TaskSpec, seed: int | None = None) -> tuple[Observation, list[ToolSchema]]:
            return Observation(messages=list(task.prompt)), []

        async def step(self, action: Action) -> StepResult:
            self._count += 1
            if action.raw_text == "BLOCK":
                events.append("step_start")
                step_entered.set()
                await release_step.wait()
                events.append("step_end")
            return StepResult(
                observation=Observation(messages=[{"role": "tool", "content": f"n={self._count}"}]),
                done=False,
            )

        async def verify(self, trajectory_summary: TrajectorySummary) -> RewardResult:
            return RewardResult(reward=1.0, success=True)

        async def close(self) -> None:
            events.append("close")

    server = RemoteEnvServer(_SlowStepEnv, max_step_cache_size=2)
    transport = httpx.ASGITransport(app=server.app)
    async with httpx.AsyncClient(transport=transport, base_url="http://env.local") as http_client:
        client = RemoteEnvClient("http://env.local", http_client=http_client)
        await client.reset(TaskSpec(task_id="race-cache", prompt=[{"role": "user", "content": "hi"}]))

        # Fill turns 0, 1, 2 -> cache keeps only latest 2 (turns 1 and 2)
        await client.step_with_turn_index(Action(raw_text="t0"), turn_index=0)
        await client.step_with_turn_index(Action(raw_text="t1"), turn_index=1)
        await client.step_with_turn_index(Action(raw_text="t2"), turn_index=2)
        assert client.session_id is not None
        assert list(server._sessions[client.session_id].step_cache.keys()) == [1, 2]

        # Concurrent close() must wait until the in-flight step finishes!
        step_task = asyncio.create_task(
            client.step_with_turn_index(Action(raw_text="BLOCK"), turn_index=3)
        )
        await step_entered.wait()
        close_task = asyncio.create_task(client.close())
        await asyncio.sleep(0.02)
        assert events == ["step_start"]  # close did NOT race ahead of in-flight step!

        release_step.set()
        await asyncio.gather(step_task, close_task)
        assert events == ["step_start", "step_end", "close"]
