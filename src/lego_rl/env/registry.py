"""Registry for named environments and ``EnvGroupBuilder`` factories."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack

from lego_rl.env.protocol import DefaultEnvGroupBuilder, EnvGroupBuilder, Environment, TaskSpec

EnvFactory = Callable[[], Environment]
GroupBuilderFactory = Callable[[], EnvGroupBuilder]


class EnvRegistry:
    """In-memory registry decoupling environment resolution from rollout loops."""

    def __init__(self) -> None:
        """Initialize an empty registry and its asynchronous cleanup stack."""
        self._cleanup = AsyncExitStack()
        self._env_factories: dict[str, EnvFactory] = {}
        self._group_builders: dict[str, GroupBuilderFactory] = {}

    def register_cleanup(self, callback: Callable[[], Awaitable[None]]) -> None:
        """Schedule the zero-argument async callback to release a registry-owned resource."""
        self._cleanup.push_async_callback(callback)

    async def aclose(self) -> None:
        """Run registered cleanup callbacks once in reverse construction order."""
        await self._cleanup.aclose()

    def register_env(self, name: str, factory: EnvFactory, *, overwrite: bool = False) -> None:
        if (name in self._env_factories or name in self._group_builders) and not overwrite:
            raise ValueError(f"Environment or group builder '{name}' is already registered.")
        if overwrite:
            self._group_builders.pop(name, None)
        self._env_factories[name] = factory

    def register_group_builder(
        self,
        name: str,
        factory: GroupBuilderFactory,
        *,
        overwrite: bool = False,
    ) -> None:
        if (name in self._group_builders or name in self._env_factories) and not overwrite:
            raise ValueError(f"EnvGroupBuilder or environment '{name}' is already registered.")
        if overwrite:
            self._env_factories.pop(name, None)
        self._group_builders[name] = factory

    def create_env(self, name: str) -> Environment:
        if name not in self._env_factories:
            raise KeyError(f"Unknown environment '{name}'. Registered: {sorted(self._env_factories)}")
        return self._env_factories[name]()

    def create_group_builder(self, name: str) -> EnvGroupBuilder:
        if name in self._group_builders:
            return self._group_builders[name]()
        if name in self._env_factories:
            return DefaultEnvGroupBuilder(self._env_factories[name])
        raise KeyError(
            f"Unknown environment or group builder '{name}'. "
            f"Registered envs: {sorted(self._env_factories)}, "
            f"builders: {sorted(self._group_builders)}"
        )

    def list_envs(self) -> list[str]:
        return sorted(self._env_factories)

    def list_group_builders(self) -> list[str]:
        return sorted(set(self._env_factories) | set(self._group_builders))

    def resolve_name(self, domain: str, *, default_name: str | None = None) -> str:
        """Return the registered name for domain or default_name, raising KeyError if neither matches."""
        for name in (domain, default_name):
            if name is not None and (name in self._group_builders or name in self._env_factories):
                return name
        raise KeyError(
            f"No environment or group builder registered for domain '{domain}'. "
            f"Registered: {self.list_group_builders()}"
        )

    def resolve_group_builder(
        self,
        task: TaskSpec,
        *,
        default_name: str | None = None,
    ) -> EnvGroupBuilder:
        """Return the builder for task.domain or default_name, raising KeyError if unresolved."""
        return self.create_group_builder(self.resolve_name(task.domain, default_name=default_name))


def resolve_task_environment(
    task: TaskSpec,
    registry: EnvRegistry | None,
    default_name: str | None,
    default_builder: EnvGroupBuilder | None,
) -> tuple[str, EnvGroupBuilder]:
    """Return the rollout config key and builder for task, preserving the original task domain.

    Use registry with fallback default_name when available, otherwise use
    default_builder. Raise ValueError if neither source is supplied.
    """
    if registry is not None:
        name = registry.resolve_name(task.domain, default_name=default_name)
        return name, registry.create_group_builder(name)
    if default_builder is None:
        raise ValueError("Provide either env_registry or default_group_builder.")
    return task.domain, default_builder


default_env_registry = EnvRegistry()
