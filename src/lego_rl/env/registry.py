"""Registry for named environments and ``EnvGroupBuilder`` factories."""

from __future__ import annotations

from collections.abc import Callable

from lego_rl.env.protocol import DefaultEnvGroupBuilder, EnvGroupBuilder, Environment, TaskSpec

EnvFactory = Callable[[], Environment]
GroupBuilderFactory = Callable[[], EnvGroupBuilder]


class EnvRegistry:
    """In-memory registry decoupling environment resolution from rollout loops."""

    def __init__(self) -> None:
        self._env_factories: dict[str, EnvFactory] = {}
        self._group_builders: dict[str, GroupBuilderFactory] = {}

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

    def resolve_group_builder(
        self,
        task: TaskSpec,
        *,
        default_name: str | None = None,
    ) -> EnvGroupBuilder:
        """Resolve a task's ``EnvGroupBuilder`` by ``task.domain`` (falling back to ``default_name``)."""
        if task.domain in self._group_builders or task.domain in self._env_factories:
            return self.create_group_builder(task.domain)
        if default_name is not None:
            return self.create_group_builder(default_name)
        raise KeyError(
            f"No environment or group builder registered for domain '{task.domain}'. "
            f"Registered: {self.list_group_builders()}"
        )


default_env_registry = EnvRegistry()
