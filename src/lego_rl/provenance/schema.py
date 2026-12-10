"""Declarative plugin tensor schema registry for rollout-to-trainer alignment."""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, model_validator


class FieldSpec(BaseModel):
    """Alignment and padding specification for a rollout provenance extra field."""

    name: str
    align: Literal["response", "total", "non_tensor"] = "response"
    dtype: str = "float32"
    pad_value: float | int = 0.0
    mask_zero_fill: float | int = 0.0

    @model_validator(mode="after")
    def _validate_spec(self) -> FieldSpec:
        if not self.name or not self.name.strip():
            raise ValueError("FieldSpec.name must be non-empty.")
        if self.align != "non_tensor":
            try:
                np.dtype(self.dtype)
            except TypeError as exc:
                raise ValueError(f"Invalid numpy dtype {self.dtype!r} for FieldSpec '{self.name}'.") from exc
        return self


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
    """Create a registry pre-populated with standard rollout provenance fields."""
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
        )
    )
    return registry
