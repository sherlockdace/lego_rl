"""Shared access to plain Python and Hydra configuration nodes."""

from __future__ import annotations

import importlib
from collections.abc import Mapping
from typing import Any

_MISSING = object()


def cfg_get(obj: Any, key: str, default: Any = None, *, preserve_none: bool = False) -> Any:
    """Read key from mapping or attribute-based obj, returning default when absent.

    Explicit nulls also resolve to default unless preserve_none is set.
    """
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        val = obj.get(key, _MISSING)
    elif hasattr(obj, "get"):
        try:
            val = obj.get(key, _MISSING)
        except TypeError:
            val = getattr(obj, key, _MISSING)
    else:
        val = getattr(obj, key, _MISSING)
    if val is _MISSING:
        return default
    if val is None and not preserve_none:
        return default
    return val


def import_symbol(fqn: str) -> Any:
    """Import and return fqn in module:name or module.name form, propagating import errors."""
    if not isinstance(fqn, str) or not (":" in fqn or "." in fqn):
        raise ValueError("Expected a factory path in module:name or module.name form.")
    if ":" in fqn:
        module_path, attr_name = fqn.split(":", 1)
    else:
        module_path, attr_name = fqn.rsplit(".", 1)
    return getattr(importlib.import_module(module_path), attr_name)


def config_dict(node: Any, path: str) -> dict[str, Any]:
    """Copy node into a shallow dict, naming path in errors for malformed sections."""
    if hasattr(node, "items"):
        return dict(node.items())
    if hasattr(node, "__dict__") and not isinstance(node, type):
        return vars(node).copy()
    raise ValueError(f"{path} must be a mapping.")
