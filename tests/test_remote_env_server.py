"""Contract tests for RemoteEnvServer and RemoteEnvClient over HTTP/ASGI."""

from __future__ import annotations

import httpx

from lego_rl.env import (
    Action,
    CalculatorMathEnv,
    Environment,
    Observation,
    RemoteEnvClient,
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
