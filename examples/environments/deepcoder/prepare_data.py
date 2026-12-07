"""Prepare DeepCoder (train) + LiveCodeBench v5 (val) Parquet datasets for verl V1.

Source dataset: ``agentica-org/DeepCoder-Preview-Dataset``
- ``train.parquet``: ``taco`` (train) + ``primeintellect`` (train) + ``lcbv5`` (train)
- ``val.parquet``:   ``lcbv5`` (test)

Normalizes all heterogeneous test formats (TACO, PrimeIntellect, LCBv5) into one
clean JSON structure stored in ``reward_model.ground_truth``:
    {
        "mode": "stdio" | "functional",
        "fn_name": "<optional function name>",
        "cases": [{"input": ..., "output": ...}, ...]
    }

Usage:
    # Real datasets from HuggingFace:
    uv run --with datasets --with pyarrow python examples/environments/deepcoder/prepare_data.py

    # Optional: start with a smaller subset (e.g. taco + lcbv5) for fast experiments:
    uv run --with datasets --with pyarrow python examples/environments/deepcoder/prepare_data.py \
        --train-subsets taco lcbv5

    # Offline smoke check (writes 2 built-in stdio/functional tasks to JSONL):
    uv run python examples/environments/deepcoder/prepare_data.py --smoke
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ENV_DIR = Path(__file__).resolve().parent
DEFAULT_OUT_DIR = ENV_DIR / "data"
DATASET_REPO = "agentica-org/DeepCoder-Preview-Dataset"
DOMAIN = "deepcoder"

SYSTEM_PROMPT = (
    "You are an expert competitive programmer. Think carefully about edge cases "
    "and time complexity, then provide your complete Python 3 solution inside a "
    "single ```python ... ``` code block."
)


def normalize_deepcoder_tests(
    raw_tests: Any,
    *,
    fn_name_hint: str | None = None,
    max_cases: int | None = None,
) -> dict[str, Any] | None:
    """Normalize heterogeneous DeepCoder/TACO/LCB test structures into a single schema."""
    if isinstance(raw_tests, str):
        raw_tests = raw_tests.strip()
        if not raw_tests:
            return None
        try:
            raw_tests = json.loads(raw_tests)
        except json.JSONDecodeError:
            return None

    mode: str = "stdio"
    fn_name: str | None = fn_name_hint or None
    cases: list[dict[str, Any]] = []

    if isinstance(raw_tests, dict):
        # TACO / LCB dict style: {"inputs": [...], "outputs": [...], "fn_name": "..."}
        if raw_tests.get("fn_name"):
            fn_name = str(raw_tests["fn_name"])
        inputs = raw_tests.get("inputs")
        outputs = raw_tests.get("outputs")
        if isinstance(inputs, list) and isinstance(outputs, list):
            if fn_name:
                mode = "functional"
            for inp, out in zip(inputs, outputs):
                cases.append({"input": inp, "output": out})
    elif isinstance(raw_tests, list):
        # PrimeIntellect / LCBv5 list style: [{"type": "stdin_stdout"|"function_call", "input": ..., "output": ...}]
        for item in raw_tests:
            if isinstance(item, str):
                try:
                    item = json.loads(item)
                except json.JSONDecodeError:
                    continue
            if not isinstance(item, dict):
                continue
            item_type = str(item.get("type") or item.get("testtype") or "").lower()
            if item.get("fn_name"):
                fn_name = str(item["fn_name"])
            if item_type in ("functional", "function_call") or fn_name:
                mode = "functional"
            inp = item.get("input", item.get("inputs"))
            out = item.get("output", item.get("outputs"))
            if inp is not None and out is not None:
                cases.append({"input": inp, "output": out})

    if not cases:
        return None
    if max_cases is not None and max_cases > 0:
        cases = cases[:max_cases]

    return {
        "mode": mode,
        "fn_name": fn_name,
        "cases": cases,
    }


def build_user_prompt(
    problem: str,
    *,
    mode: str,
    starter_code: str | None = None,
    fn_name: str | None = None,
) -> str:
    """Format a competitive programming prompt for Qwen3-4B-Instruct-2507."""
    parts = [problem.strip()]
    if starter_code and starter_code.strip():
        parts.extend(
            [
                "",
                "Use the following starter code template:",
                "```python",
                starter_code.strip(),
                "```",
            ]
        )
    elif mode == "functional" and fn_name:
        parts.append(f"\nImplement the function `{fn_name}` in Python 3.")
    else:
        parts.append(
            "\nWrite a complete standalone Python 3 program that reads from standard input "
            "and writes the answer to standard output."
        )
    parts.append("\nPut your final Python 3 code inside a single ```python ... ``` block.")
    return "\n".join(parts)


def build_verl_row(
    *,
    task_id: str,
    subset: str,
    split: str,
    problem: str,
    normalized_tests: dict[str, Any],
    starter_code: str | None = None,
) -> dict[str, Any]:
    """Build a Parquet row matching upstream ``verl`` V1 + ``LegoAgentLoopManager``."""
    return {
        "data_source": DOMAIN,
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": build_user_prompt(
                    problem,
                    mode=normalized_tests["mode"],
                    starter_code=starter_code,
                    fn_name=normalized_tests.get("fn_name"),
                ),
            },
        ],
        "ability": "code",
        "reward_model": {
            "style": "rule",
            # Store serialized JSON string so pyarrow never fails on mixed input/output types.
            "ground_truth": {
                "tests_json": json.dumps(normalized_tests, ensure_ascii=False),
            },
        },
        "extra_info": {
            "task_id": task_id,
            "domain": DOMAIN,
            "subset": subset,
            "split": split,
            "mode": normalized_tests["mode"],
        },
    }


def _smoke_rows() -> list[dict[str, Any]]:
    """Built-in offline smoke tasks covering both stdio and functional evaluation modes."""
    return [
        build_verl_row(
            task_id="deepcoder-smoke-stdio",
            subset="smoke",
            split="smoke",
            problem=(
                "Given an integer N on the first line followed by N integers on the second line, "
                "print the maximum sum of any non-empty contiguous subarray (Kadane's problem)."
            ),
            normalized_tests={
                "mode": "stdio",
                "fn_name": None,
                "cases": [
                    {"input": "5\n-2 1 -3 4 -1\n", "output": "4\n"},
                    {"input": "3\n-5 -2 -8\n", "output": "-2\n"},
                    {"input": "4\n1 2 3 4\n", "output": "10\n"},
                ],
            },
        ),
        build_verl_row(
            task_id="deepcoder-smoke-func",
            subset="smoke",
            split="smoke",
            problem=(
                "Given a sorted list of distinct integers `nums` and a target integer `target`, "
                "return the index of `target` if found, otherwise return `-1`."
            ),
            starter_code="class Solution:\n    def search(self, nums: list[int], target: int) -> int:\n        pass",
            normalized_tests={
                "mode": "functional",
                "fn_name": "search",
                "cases": [
                    {"input": "[[-1, 0, 3, 5, 9, 12], 9]", "output": "4"},
                    {"input": "[[-1, 0, 3, 5, 9, 12], 2]", "output": "-1"},
                ],
            },
        ),
    ]


def prepare_huggingface_splits(
    out_dir: Path,
    *,
    train_subsets: list[str],
    max_train_tests: int,
    max_val_tests: int | None,
) -> tuple[int, int]:
    """Download DeepCoder-Preview-Dataset subsets and export ``train.parquet`` & ``val.parquet``."""
    try:
        from datasets import Dataset, load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit(
            "Missing optional packages `datasets` / `pyarrow`. Run with:\n"
            "  uv run --with datasets --with pyarrow python examples/environments/deepcoder/prepare_data.py"
        ) from exc

    out_dir.mkdir(parents=True, exist_ok=True)

    def _collect(subset: str, split: str, max_cases: int | None) -> list[dict[str, Any]]:
        ds = load_dataset(DATASET_REPO, subset, split=split)
        rows: list[dict[str, Any]] = []
        for idx, item in enumerate(ds):
            problem = str(item.get("problem") or "").strip()
            if not problem:
                continue
            meta = item.get("metadata") or {}
            fn_hint = meta.get("func_name") if isinstance(meta, dict) else None
            normalized = normalize_deepcoder_tests(
                item.get("tests"),
                fn_name_hint=str(fn_hint) if fn_hint else None,
                max_cases=max_cases,
            )
            if normalized is None:
                continue
            rows.append(
                build_verl_row(
                    task_id=f"{subset}-{split}-{idx}",
                    subset=subset,
                    split=split,
                    problem=problem,
                    normalized_tests=normalized,
                    starter_code=item.get("starter_code"),
                )
            )
        return rows

    train_rows: list[dict[str, Any]] = []
    for subset in train_subsets:
        sub_rows = _collect(subset, "train", max_train_tests)
        print(f"Loaded {len(sub_rows):6d} train tasks from {DATASET_REPO}:{subset}")
        train_rows.extend(sub_rows)

    val_rows = _collect("lcbv5", "test", max_val_tests)
    print(f"Loaded {len(val_rows):6d} val tasks   from {DATASET_REPO}:lcbv5[test]")

    train_path = out_dir / "train.parquet"
    val_path = out_dir / "val.parquet"
    Dataset.from_list(train_rows).to_parquet(str(train_path))
    Dataset.from_list(val_rows).to_parquet(str(val_path))
    print(f"Saved -> {train_path}")
    print(f"Saved -> {val_path}")
    return len(train_rows), len(val_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare DeepCoder (train) + LiveCodeBench v5 (val) Parquet files.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--train-subsets",
        nargs="+",
        default=["taco", "primeintellect", "lcbv5"],
        choices=("taco", "primeintellect", "lcbv5"),
    )
    parser.add_argument("--max-train-tests", type=int, default=16, help="Cap test cases per train task.")
    parser.add_argument("--max-val-tests", type=int, default=None, help="Optional cap for validation test cases.")
    parser.add_argument("--smoke", action="store_true", help="Write 2 offline smoke tasks to JSONL.")
    args = parser.parse_args()

    if args.smoke:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        smoke_path = args.out_dir / "smoke.jsonl"
        rows = _smoke_rows()
        smoke_path.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {len(rows)} offline smoke tasks -> {smoke_path}")
        return

    prepare_huggingface_splits(
        args.out_dir,
        train_subsets=list(args.train_subsets),
        max_train_tests=args.max_train_tests,
        max_val_tests=args.max_val_tests,
    )


if __name__ == "__main__":
    main()
