"""Declarative plugin tensor schema registry for rollout-to-trainer alignment."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class FieldSpec(BaseModel):
    """Alignment and padding specification for an algorithmic extra field."""

    name: str
    align: Literal["response", "total", "non_tensor"] = "response"
    dtype: str = "float32"
    pad_value: float | int = 0.0
    mask_zero_fill: float | int = 0.0
    hydrate_in_loss: bool = False


class PluginTensorRegistry:
    """Registry declaring how algorithm-specific extra tensors align during packing."""

    def __init__(self) -> None:
        self._specs: dict[str, FieldSpec] = {}

    def register(self, spec: FieldSpec, *, overwrite: bool = False) -> None:
        if spec.name in self._specs and not overwrite:
            raise ValueError(f"FieldSpec '{spec.name}' is already registered.")
        self._specs[spec.name] = spec

    def get(self, name: str) -> FieldSpec | None:
        return self._specs.get(name)

    def all_specs(self) -> list[FieldSpec]:
        return list(self._specs.values())

    def response_aligned_specs(self) -> list[FieldSpec]:
        return [spec for spec in self._specs.values() if spec.align == "response"]


def create_default_registry() -> PluginTensorRegistry:
    """Create a registry pre-populated with standard StableReinforce & async RL fields."""
    registry = PluginTensorRegistry()
    registry.register(
        FieldSpec(
            name="sampling_logprobs",
            align="response",
            dtype="float32",
            pad_value=0.0,
            mask_zero_fill=0.0,
        )
    )
    registry.register(
        FieldSpec(
            name="token_policy_versions",
            align="response",
            dtype="int32",
            pad_value=-1,
            mask_zero_fill=-1,
        )
    )
    registry.register(
        FieldSpec(
            name="turn_provenance_refs",
            align="non_tensor",
            hydrate_in_loss=True,
        )
    )
    return registry
