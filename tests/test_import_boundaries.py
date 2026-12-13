"""Contract tests enforcing AGENTS.md architectural import boundaries."""

from __future__ import annotations

import ast
from importlib.util import resolve_name
from pathlib import Path

import pytest
from pydantic import ValidationError

from lego_rl.env.protocol import Action

SRC_ROOT = Path(__file__).resolve().parents[1] / "src" / "lego_rl"

FORBIDDEN_BY_PACKAGE: dict[str, set[str]] = {
    "env": {
        "verl",
        "torch",
        "ray",
        "vllm",
        "sglang",
        "numpy",
        "lego_rl.sandbox",
        "lego_rl.provenance",
        "lego_rl.bridge",
        "lego_rl.adapters",
    },
    "sandbox": {
        "verl",
        "torch",
        "ray",
        "vllm",
        "sglang",
        "lego_rl.provenance",
        "lego_rl.bridge",
        "lego_rl.adapters",
    },
    "provenance": {
        "verl",
        "torch",
        "ray",
        "vllm",
        "sglang",
        "lego_rl.bridge",
        "lego_rl.adapters",
    },
    "bridge": {
        "verl",
        "torch",
        "ray",
        "vllm",
        "sglang",
        "lego_rl.adapters",
    },
}


def _extract_imports(file_path: Path) -> set[str]:
    """Collect absolute names in file_path, resolving relative and package-level imports."""
    package = ".".join(file_path.parent.relative_to(SRC_ROOT.parent).parts)
    tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            imports.add(module)
            imports.update(f"{module}.{alias.name}" for alias in node.names)
    return imports


@pytest.mark.parametrize("package_name,forbidden", list(FORBIDDEN_BY_PACKAGE.items()))
def test_strict_unidirectional_import_boundaries(package_name: str, forbidden: set[str]) -> None:
    pkg_dir = SRC_ROOT / package_name
    py_files = sorted(pkg_dir.rglob("*.py"))
    assert py_files, f"Expected Python files under {pkg_dir}"

    violations: list[str] = []
    for py_file in py_files:
        for imported in _extract_imports(py_file):
            for banned in forbidden:
                if imported == banned or imported.startswith(f"{banned}."):
                    violations.append(f"{py_file.relative_to(SRC_ROOT)} imports forbidden '{imported}'")

    assert not violations, "Import boundary violations:\n" + "\n".join(violations)


@pytest.mark.parametrize(
    "forbidden_field,value",
    [
        ("token_ids", [1, 2, 3]),
        ("rollout_logprobs", [-0.1, -0.2]),
        ("sampling_logprobs", [-0.1, -0.2]),
        ("routed_experts", [[0, 1]]),
        ("policy_version", 42),
    ],
)
def test_action_forbids_sampling_metadata(forbidden_field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        Action(raw_text="hello", **{forbidden_field: value})  # type: ignore[arg-type]
