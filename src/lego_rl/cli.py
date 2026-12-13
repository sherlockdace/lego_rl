"""Command-line interface and pre-training dataset/config validator for ``lego-rl``.

Usage examples:
    # 1. Validate Parquet or JSONL dataset files standalone:
    uv run lego-rl check-data data/train.parquet data/val.parquet

    # 2. Validate datasets + Hydra YAML config + CLI overrides + live env.reset() dry-run:
    uv run lego-rl check-data data/train.parquet \\
        --config examples/recipes/verl_v1_grpo_multi_domain.yaml \\
        --set +lego_rl.environments.deepcoder.factory=examples.environments.deepcoder.env:create_env
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from lego_rl import __version__
from lego_rl.adapters.verl.manager import (
    TaskConverter,
    configured_task_converter,
    prompt_dict_to_task_spec,
)
from lego_rl.adapters.verl.rollout_config import (
    build_domain_rollout_configs_from_verl_config,
    build_rollout_configs_from_verl_config,
    build_rollout_debug_config_from_verl_config,
)
from lego_rl.bridge.environment_config import build_env_registry_from_lego_config
from lego_rl.bridge.harness_runner import HarnessEnvironment
from lego_rl.env.protocol import TaskSpec
from lego_rl.env.registry import EnvRegistry
from lego_rl.env.server import RemoteEnvClient
from lego_rl.sandbox.spi import SandboxSpec


@dataclass
class CheckIssue:
    """Single validation finding (``level`` is ``"error"`` or ``"warning"``)."""

    level: str
    code: str
    message: str
    file: str | None = None
    row: int | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"level": self.level, "code": self.code, "message": self.message}
        if self.file is not None:
            out["file"] = self.file
        if self.row is not None:
            out["row"] = self.row
        return out


@dataclass
class DatasetCheckReport:
    """Structured result returned by :func:`check_datasets`."""

    files_checked: list[str] = field(default_factory=list)
    total_rows: int = 0
    domain_counts: dict[str, int] = field(default_factory=dict)
    registered_domains: list[str] = field(default_factory=list)
    dry_run_domains: dict[str, list[str]] = field(default_factory=dict)
    issues: list[CheckIssue] = field(default_factory=list)

    @property
    def errors(self) -> list[CheckIssue]:
        return [i for i in self.issues if i.level == "error"]

    @property
    def warnings(self) -> list[CheckIssue]:
        return [i for i in self.issues if i.level == "warning"]

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "files_checked": list(self.files_checked),
            "total_rows": self.total_rows,
            "domain_counts": dict(self.domain_counts),
            "registered_domains": list(self.registered_domains),
            "dry_run_domains": dict(self.dry_run_domains),
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
            "issues": [i.to_dict() for i in self.issues],
        }


def _parse_scalar(raw: str) -> Any:
    val = raw.strip()
    if not val:
        return None
    try:
        parsed = yaml.safe_load(val)
    except yaml.YAMLError:
        return val
    # Guard unquoted strings containing ': ' (e.g. 'pkg.mod:fn' is already fine,
    # whereas 'foo: bar' without braces should remain a string scalar).
    if isinstance(parsed, dict) and not (val.startswith("{") and val.endswith("}")):
        return val
    return parsed


def load_config_file(path: str | Path) -> dict[str, Any]:
    """Load a YAML or JSON configuration file into a plain nested ``dict``."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    obj = json.loads(text) if p.suffix.lower() == ".json" else yaml.safe_load(text)
    if obj is None:
        return {}
    if not isinstance(obj, Mapping):
        raise ValueError(f"Configuration file {p} must decode to a dictionary, got {type(obj).__name__}.")
    return dict(obj)


def apply_dot_overrides(config: dict[str, Any], overrides: Sequence[str]) -> dict[str, Any]:
    """Apply Hydra-style ``+a.b.c=val`` or ``++a.b=val`` dot-path overrides in place."""
    for expr in overrides:
        if "=" not in expr:
            raise ValueError(f"Invalid override {expr!r}; expected KEY=VALUE.")
        raw_key, raw_val = expr.split("=", 1)
        clean_key = raw_key.strip().lstrip("+")
        if not clean_key:
            raise ValueError(f"Empty key in override {expr!r}.")
        parts = clean_key.split(".")
        cursor: dict[str, Any] = config
        for part in parts[:-1]:
            nxt = cursor.get(part)
            if not isinstance(nxt, dict):
                nxt = {}
                cursor[part] = nxt
            cursor = nxt
        cursor[parts[-1]] = _parse_scalar(raw_val)
    return config


def load_dataset_rows(path: str | Path, *, max_rows: int | None = None) -> list[dict[str, Any]]:
    """Load dataset rows from ``.parquet`` / ``.pq``, ``.jsonl`` / ``.ndjson``, or ``.json``."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset file not found: {p}")

    suffix = p.suffix.lower()
    if suffix in (".parquet", ".pq"):
        try:
            import pyarrow.parquet as pq  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                f"Reading Parquet file '{p}' requires `pyarrow` "
                "(included with `verl`, or install via `uv add --dev pyarrow`)."
            ) from exc
        table = pq.read_table(str(p))
        if max_rows is not None:
            table = table.slice(0, max_rows)
        return list(table.to_pylist())

    if suffix in (".jsonl", ".ndjson"):
        rows: list[dict[str, Any]] = []
        with p.open("r", encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                obj = json.loads(stripped)
                if not isinstance(obj, dict):
                    raise ValueError(f"{p}:{line_no}: expected JSON object per line.")
                rows.append(obj)
                if max_rows is not None and len(rows) >= max_rows:
                    break
        return rows

    if suffix == ".json":
        obj = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(obj, dict) and "data" in obj and isinstance(obj["data"], list):
            items = obj["data"]
        elif isinstance(obj, list):
            items = obj
        else:
            raise ValueError(f"{p}: expected top-level JSON list of row objects.")
        sliced = items[:max_rows] if max_rows is not None else items
        return [dict(x) for x in sliced]

    raise ValueError(f"Unsupported dataset file extension {suffix!r} for {p} (use .parquet, .jsonl, or .json).")


_TASK_SPEC_CORE_KEYS = frozenset({"task_id", "domain", "prompt", "ground_truth", "sandbox_spec", "metadata"})


def _row_to_task_spec(row: Mapping[str, Any], row_idx: int) -> TaskSpec:
    """Convert either a ``verl`` Parquet row or a ``TaskSpec`` JSONL row into ``TaskSpec``."""
    has_verl_shape = any(k in row for k in ("raw_prompt", "data_source", "reward_model", "extra_info", "uid"))
    if not has_verl_shape and "task_id" in row and "prompt" in row:
        base = {k: row[k] for k in _TASK_SPEC_CORE_KEYS if k in row}
        extra_meta = {k: v for k, v in row.items() if k not in _TASK_SPEC_CORE_KEYS}
        if extra_meta:
            merged_meta = dict(base.get("metadata") or {})
            merged_meta.update(extra_meta)
            base["metadata"] = merged_meta
        return TaskSpec.model_validate(base)
    prompt_dict = dict(row)
    prompt_dict.setdefault("uid", f"row-{row_idx}")
    return prompt_dict_to_task_spec(prompt_dict)


def _check_verl_config_flags(config: Mapping[str, Any], issues: list[CheckIssue]) -> None:
    data_cfg = config.get("data")
    if isinstance(data_cfg, Mapping) and data_cfg.get("return_raw_chat") is False:
        issues.append(
            CheckIssue(
                level="error",
                code="verl_return_raw_chat_false",
                message="`data.return_raw_chat` is False; `LegoAgentLoopManager` requires `data.return_raw_chat=True`.",
            )
        )

    tq_cfg = config.get("transfer_queue")
    if isinstance(tq_cfg, Mapping) and tq_cfg.get("enable") is False:
        issues.append(
            CheckIssue(
                level="error",
                code="verl_transfer_queue_disabled",
                message="`transfer_queue.enable` is False; `verl` V1 `LegoAgentLoopManager` requires `transfer_queue.enable=True`.",
            )
        )

    algo_rc = (config.get("algorithm") or {}).get("rollout_correction") if isinstance(config.get("algorithm"), Mapping) else None
    actor_ref = config.get("actor_rollout_ref") if isinstance(config.get("actor_rollout_ref"), Mapping) else {}
    rollout = actor_ref.get("rollout") if isinstance(actor_ref, Mapping) else {}
    if isinstance(algo_rc, Mapping) and algo_rc.get("score_centering") is True and isinstance(rollout, Mapping):
        if str(rollout.get("name", "vllm")) != "vllm":
            issues.append(
                CheckIssue(
                    level="error",
                    code="score_centering_requires_vllm",
                    message="Score Centering (`score_centering=True`) currently requires `actor_rollout_ref.rollout.name=vllm`.",
                )
            )
        if int(rollout.get("topk_log_probs") or 0) <= 0:
            issues.append(
                CheckIssue(
                    level="error",
                    code="score_centering_missing_topk",
                    message="Score Centering (`score_centering=True`) requires `actor_rollout_ref.rollout.topk_log_probs > 0`.",
                )
            )


def _resolve_dataset_paths(
    dataset_paths: Sequence[str | Path],
    cfg_dict: Mapping[str, Any],
) -> list[Path]:
    resolved = [Path(p) for p in dataset_paths]
    if not resolved and isinstance(cfg_dict.get("data"), Mapping):
        data_cfg = cfg_dict["data"]
        for key in ("train_files", "val_files"):
            raw_files = data_cfg.get(key)
            if isinstance(raw_files, str):
                resolved.append(Path(raw_files))
            elif isinstance(raw_files, Sequence):
                resolved.extend(Path(str(x)) for x in raw_files)
    return resolved


def _validate_config_and_registry(
    cfg_dict: Mapping[str, Any],
    report: DatasetCheckReport,
) -> tuple[EnvRegistry, str | None] | None:
    """Check cfg_dict into report and return the registry and preflight fallback if configured."""
    if not cfg_dict:
        return None
    _check_verl_config_flags(cfg_dict, report.issues)
    try:
        train_cfg, val_cfg = build_rollout_configs_from_verl_config(cfg_dict)
        build_domain_rollout_configs_from_verl_config(cfg_dict, train_cfg, val_cfg)
        build_rollout_debug_config_from_verl_config(cfg_dict)
    except Exception as exc:
        report.issues.append(
            CheckIssue(level="error", code="invalid_rollout_config", message=f"Invalid rollout config: {exc}")
        )

    if "lego_rl" not in cfg_dict or cfg_dict["lego_rl"] is None:
        return None
    try:
        registry, default = build_env_registry_from_lego_config(cfg_dict["lego_rl"])
        report.registered_domains = registry.list_group_builders()
        return registry, default if cfg_dict["lego_rl"].get("environment") is not None else None
    except Exception as exc:
        report.issues.append(
            CheckIssue(level="error", code="invalid_env_config", message=f"Invalid lego_rl environment config: {exc}")
        )
        return None


def _scan_dataset_file(
    path: Path,
    *,
    max_rows: int | None,
    dry_run_reset: int,
    report: DatasetCheckReport,
    domain_counter: Counter[str],
    empty_gt_counter: Counter[str],
    sample_tasks_by_domain: dict[str, list[TaskSpec]],
    task_converter: TaskConverter | None,
) -> None:
    """Scan path up to max_rows, adding validation findings to report.

    Apply task_converter when supplied. Update domain_counter and empty_gt_counter,
    retaining up to dry_run_reset tasks per domain in sample_tasks_by_domain.
    """
    file_str = str(path)
    report.files_checked.append(file_str)
    try:
        rows = load_dataset_rows(path, max_rows=max_rows)
    except Exception as exc:
        report.issues.append(CheckIssue(level="error", code="file_load_error", message=str(exc), file=file_str))
        return

    if not rows:
        report.issues.append(
            CheckIssue(level="error", code="empty_dataset", message="Dataset contains 0 rows.", file=file_str)
        )
        return

    seen_uids: set[str] = set()
    for idx, row in enumerate(rows):
        report.total_rows += 1
        if "uid" in row and row["uid"] is not None:
            uid_s = str(row["uid"])
            if "_" in uid_s:
                report.issues.append(
                    CheckIssue(
                        level="error",
                        code="uid_contains_underscore",
                        message=f"Row uid={uid_s!r} contains '_', which violates verl V1 tq_schema.uid_of().",
                        file=file_str,
                        row=idx,
                    )
                )
            if uid_s in seen_uids:
                report.issues.append(
                    CheckIssue(
                        level="error",
                        code="duplicate_uid",
                        message=f"Duplicate uid={uid_s!r} within dataset file.",
                        file=file_str,
                        row=idx,
                    )
                )
            seen_uids.add(uid_s)

        raw_prompt = row.get("raw_prompt") if row.get("raw_prompt") is not None else row.get("prompt")
        if raw_prompt is None or (isinstance(raw_prompt, (str, Sequence)) and len(raw_prompt) == 0):
            report.issues.append(
                CheckIssue(
                    level="error",
                    code="missing_prompt",
                    message="Row is missing non-empty `prompt` / `raw_prompt`.",
                    file=file_str,
                    row=idx,
                )
            )
            continue

        if not isinstance(raw_prompt, str):
            if not isinstance(raw_prompt, Sequence) or not all(
                isinstance(m, Mapping) and m.get("role") for m in raw_prompt
            ):
                report.issues.append(
                    CheckIssue(
                        level="error",
                        code="malformed_prompt_messages",
                        message="`prompt` must be a non-empty list of `{role, content}` message dicts (or a string).",
                        file=file_str,
                        row=idx,
                    )
                )
                continue

        try:
            if task_converter is None:
                task = _row_to_task_spec(row, idx)
            else:
                task = task_converter({"uid": f"row-{idx}", **row})
        except Exception as exc:
            report.issues.append(
                CheckIssue(
                    level="error",
                    code="task_spec_conversion_error",
                    message=f"Failed to convert row to TaskSpec: {exc}",
                    file=file_str,
                    row=idx,
                )
            )
            continue

        if "uid" not in row and "_" in task.task_id:
            report.issues.append(
                CheckIssue(
                    level="warning",
                    code="task_id_contains_underscore",
                    message=(
                        f"task_id={task.task_id!r} contains '_' (safe inside extra_info.task_id, "
                        "but never copy it directly into prompt `uid`)."
                    ),
                    file=file_str,
                    row=idx,
                )
            )

        if task.sandbox_spec is not None:
            try:
                SandboxSpec.model_validate(task.sandbox_spec)
            except Exception as exc:
                report.issues.append(
                    CheckIssue(
                        level="error",
                        code="invalid_sandbox_spec",
                        message=f"Invalid sandbox_spec: {exc}",
                        file=file_str,
                        row=idx,
                    )
                )

        domain_counter[task.domain] += 1
        if not task.ground_truth:
            empty_gt_counter[task.domain] += 1
        if dry_run_reset > 0:
            bucket = sample_tasks_by_domain.setdefault(task.domain, [])
            if len(bucket) < dry_run_reset:
                bucket.append(task)


async def _dry_run_registered_domains(
    registry: EnvRegistry,
    default_name: str | None,
    sample_tasks_by_domain: Mapping[str, Sequence[TaskSpec]],
    report: DatasetCheckReport,
) -> None:
    """Reset sample_tasks_by_domain using registry and default_name, recording results in report."""
    for dom, samples in sorted(sample_tasks_by_domain.items()):
        if default_name is None and dom not in report.registered_domains:
            continue
        for sample_idx, sample_task in enumerate(samples):
            envs = []
            try:
                builder = registry.resolve_group_builder(sample_task, default_name=default_name)
                envs = await builder.make_envs(sample_task, group_size=1)
                env = envs[0]
                if isinstance(env, RemoteEnvClient):
                    report.dry_run_domains.setdefault(dom, ["<remote_http: skipped offline reset>"])
                    continue
                if isinstance(env, HarnessEnvironment):
                    report.dry_run_domains.setdefault(dom, ["<harness>"])
                    continue
                _, tools = await env.reset(sample_task, seed=sample_idx)
                report.dry_run_domains[dom] = [t.name for t in tools]
            except Exception as exc:
                report.issues.append(
                    CheckIssue(
                        level="error",
                        code="dry_run_reset_failed",
                        message=f"Dry-run reset failed for domain {dom!r} (task_id={sample_task.task_id!r}): {exc}",
                    )
                )
            finally:
                for e in envs:
                    try:
                        await e.close()
                    except Exception:
                        pass


async def check_datasets(
    dataset_paths: Sequence[str | Path] = (),
    *,
    config: Mapping[str, Any] | None = None,
    dry_run_reset: int = 1,
    max_rows: int | None = None,
) -> DatasetCheckReport:
    """Return a validation report for dataset_paths or the paths in config.

    Read up to max_rows per file (None means all) and reset dry_run_reset
    samples per domain (zero disables resets). Close created environments and pools.
    """
    report = DatasetCheckReport()
    cfg_dict: dict[str, Any] = dict(config) if config is not None else {}
    resolved_paths = _resolve_dataset_paths(dataset_paths, cfg_dict)

    if not resolved_paths:
        report.issues.append(
            CheckIssue(
                level="error",
                code="no_dataset_files",
                message="No dataset files provided (pass file paths or configure `data.train_files` / `data.val_files`).",
            )
        )

    domain_counter: Counter[str] = Counter()
    empty_gt_counter: Counter[str] = Counter()
    sample_tasks_by_domain: dict[str, list[TaskSpec]] = {}

    try:
        task_converter = configured_task_converter(cfg_dict.get("lego_rl"))
    except Exception as exc:  # noqa: BLE001 - report plugin import errors in the CLI format
        report.issues.append(CheckIssue("error", "invalid_task_converter", f"Invalid task_spec_converter: {exc}"))
        return report

    for path in resolved_paths:
        _scan_dataset_file(
            path,
            max_rows=max_rows,
            dry_run_reset=dry_run_reset,
            report=report,
            domain_counter=domain_counter,
            empty_gt_counter=empty_gt_counter,
            sample_tasks_by_domain=sample_tasks_by_domain,
            task_converter=task_converter,
        )

    report.domain_counts = dict(domain_counter)
    for dom, empty_cnt in sorted(empty_gt_counter.items()):
        report.issues.append(
            CheckIssue(
                level="warning",
                code="empty_ground_truth",
                message=f"Domain {dom!r} has {empty_cnt}/{domain_counter[dom]} row(s) with empty `ground_truth`.",
            )
        )

    resolved = _validate_config_and_registry(cfg_dict, report)
    if resolved is not None:
        registry, default_name = resolved
        try:
            for dom in sorted(domain_counter.keys() - set(report.registered_domains)):
                if default_name is not None:
                    report.issues.append(
                        CheckIssue(
                            level="warning",
                            code="fallback_domain",
                            message=f"Dataset domain {dom!r} will use environment {default_name!r}.",
                        )
                    )
                else:
                    report.issues.append(
                        CheckIssue(
                            level="error",
                            code="unregistered_domain",
                            message=f"Dataset domain {dom!r} ({domain_counter[dom]} rows) is not registered "
                            f"in `lego_rl` environments {report.registered_domains}.",
                        )
                    )
            if dry_run_reset > 0:
                await _dry_run_registered_domains(registry, default_name, sample_tasks_by_domain, report)
        finally:
            try:
                await registry.aclose()
            except Exception as exc:  # noqa: BLE001 - report third-party cleanup errors
                report.issues.append(CheckIssue("error", "registry_close_failed", str(exc)))

    return report


def _format_human_report(report: DatasetCheckReport) -> str:
    status = "PASSED" if report.ok else "FAILED"
    lines = [
        f"lego-rl check-data: {status}",
        f"  Files checked      : {len(report.files_checked)} ({', '.join(report.files_checked) or 'none'})",
        f"  Total rows scanned : {report.total_rows}",
        f"  Dataset domains    : {report.domain_counts or {}}",
    ]
    if report.registered_domains:
        lines.append(f"  Registered domains : {report.registered_domains}")
    if report.dry_run_domains:
        lines.append(f"  Dry-run env tools  : {report.dry_run_domains}")
    for issue in report.issues:
        loc = ""
        if issue.file is not None:
            loc = f" [{issue.file}" + (f":{issue.row}]" if issue.row is not None else "]")
        tag = "ERROR" if issue.level == "error" else "WARN "
        lines.append(f"  [{tag}] ({issue.code}){loc} {issue.message}")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lego-rl",
        description="lego-rl CLI utilities (version diagnostics & pre-training dataset/config validation).",
    )
    parser.add_argument("--version", action="store_true", help="Print lego-rl version and exit.")
    subparsers = parser.add_subparsers(dest="command")

    check_p = subparsers.add_parser(
        "check-data",
        help="Validate Parquet/JSONL datasets, lego_rl domain routing, and dry-run env.reset() before GPU training.",
    )
    check_p.add_argument(
        "files",
        nargs="*",
        help="Dataset files (.parquet, .jsonl, .json). If omitted, reads data.train_files / data.val_files from --config.",
    )
    check_p.add_argument(
        "-c",
        "--config",
        default=None,
        help="Optional YAML/JSON verl + lego_rl config file to validate against.",
    )
    check_p.add_argument(
        "-s",
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="Hydra-style KEY=VALUE override (repeatable, e.g. --set +lego_rl.environments.math.factory=pkg.mod:fn).",
    )
    check_p.add_argument(
        "--dry-run-reset",
        type=int,
        default=1,
        help="Number of sample tasks per domain to dry-run env.reset()/close() against (0 to disable, default: 1).",
    )
    check_p.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional maximum number of rows to scan per file.",
    )
    check_p.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON report.",
    )
    return parser


async def async_main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.version or args.command is None:
        print(f"lego-rl {__version__}")
        return 0

    if args.command == "check-data":
        cwd = os.getcwd()
        if cwd not in sys.path:
            sys.path.insert(0, cwd)
        # Allow passing Hydra `+key=val` overrides directly among positional args for convenience.
        dataset_files: list[str] = []
        inline_overrides: list[str] = list(args.overrides or [])
        for item in args.files:
            if "=" in item and not Path(item).exists():
                inline_overrides.append(item)
            else:
                dataset_files.append(item)

        cfg: dict[str, Any] = {}
        if args.config:
            try:
                cfg = load_config_file(args.config)
            except Exception as exc:
                err_report = DatasetCheckReport(
                    issues=[CheckIssue(level="error", code="config_load_error", message=str(exc), file=args.config)]
                )
                print(json.dumps(err_report.to_dict(), indent=2) if args.json else _format_human_report(err_report))
                return 1

        if inline_overrides:
            try:
                apply_dot_overrides(cfg, inline_overrides)
            except Exception as exc:
                err_report = DatasetCheckReport(
                    issues=[CheckIssue(level="error", code="override_parse_error", message=str(exc))]
                )
                print(json.dumps(err_report.to_dict(), indent=2) if args.json else _format_human_report(err_report))
                return 1

        report = await check_datasets(
            dataset_files,
            config=cfg if cfg else None,
            dry_run_reset=max(0, int(args.dry_run_reset)),
            max_rows=args.max_rows,
        )
        if args.json:
            print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        else:
            print(_format_human_report(report))
        return 0 if report.ok else 1

    parser.print_help()
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    return asyncio.run(async_main(argv))


if __name__ == "__main__":
    sys.exit(main())
