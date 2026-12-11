"""IFBench and IFTrain splits, built once and read as JSON lines.

- ``test.jsonl``: all 300 prompts of ``allenai/IFBench_test`` (held out, unseen constraint types).
- ``feedback.jsonl``: 600 prompts drawn from ``allenai/IF_multi_constraints_upto5``.
- ``pareto.jsonl``: 300 further prompts from the same set, disjoint from D_feedback.
- ``noise.jsonl``: the first 90 of D_feedback, for the seed's noise measurement.
"""

from __future__ import annotations

import ast
import json
import random
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from gepagent.adapters.ifbench.verify import supported

FEEDBACK_SIZE = 600
PARETO_SIZE = 300
NOISE_SIZE = 90
SEED = 20261210

IFBENCH_TEST_URL = (
    "https://raw.githubusercontent.com/allenai/IFBench/main/ifbench/data/IFBench_test.jsonl"
)
IFTRAIN_PARQUET_API = (
    "https://huggingface.co/api/datasets/allenai/IF_multi_constraints_upto5/parquet/default/train"
)


@dataclass(frozen=True, slots=True)
class Sample:
    id: str
    source: str  # "iftrain" or "ifbench"
    prompt: str
    instruction_id_list: tuple[str, ...]
    kwargs: tuple[dict[str, Any], ...]

    @staticmethod
    def from_row(row: dict[str, Any]) -> Sample:
        return Sample(
            id=str(row["id"]),
            source=str(row["source"]),
            prompt=str(row["prompt"]),
            instruction_id_list=tuple(row["instruction_id_list"]),
            kwargs=tuple(kw or {} for kw in row["kwargs"]),
        )


def load(path: Path) -> list[Sample]:
    with path.open(encoding="utf-8") as source:
        return [Sample.from_row(json.loads(line)) for line in source if line.strip()]


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def _download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        urllib.request.urlretrieve(url, dest)
    return dest


def _build_test(raw: Path) -> list[dict[str, Any]]:
    path = _download(IFBENCH_TEST_URL, raw / "IFBench_test.jsonl")
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        iids = list(item["instruction_id_list"])
        if not supported("ifbench", iids):
            raise ValueError(f"Unsupported IFBench instruction IDs: {iids}")
        kwargs = [{k: v for k, v in (kw or {}).items() if v is not None} for kw in item["kwargs"]]
        rows.append(
            {
                "id": f"ifbench-{item['key']}",
                "source": "ifbench",
                "prompt": item["prompt"],
                "instruction_id_list": iids,
                "kwargs": kwargs,
            }
        )
    return rows


def _parse_iftrain_row(row: dict[str, Any]) -> dict[str, Any] | None:
    msgs = row.get("messages") or []
    user_msgs = [m["content"] for m in msgs if m.get("role") == "user" and m.get("content")]
    if len(user_msgs) != 1:
        return None
    gt_raw = row.get("ground_truth")
    if not gt_raw:
        return None
    try:
        parsed = ast.literal_eval(gt_raw) if isinstance(gt_raw, str) else gt_raw
    except ValueError, SyntaxError, TypeError, MemoryError, RecursionError:
        return None
    if not isinstance(parsed, list) or not parsed:
        return None
    entry = parsed[0]
    iids = list(entry.get("instruction_id") or [])
    raw_kw = list(entry.get("kwargs") or [])
    if len(iids) != len(raw_kw) or not supported("iftrain", iids):
        return None
    kwargs = [{k: v for k, v in (kw or {}).items() if v is not None} for kw in raw_kw]
    return {
        "id": str(row["key"]),
        "source": "iftrain",
        "prompt": str(user_msgs[0]),
        "instruction_id_list": iids,
        "kwargs": kwargs,
    }


def _build_train(raw: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    paths = sorted(raw.glob("iftrain-*.parquet"), key=lambda p: int(p.stem.split("-")[1]))
    if not paths:
        with urllib.request.urlopen(IFTRAIN_PARQUET_API) as response:
            urls = json.load(response)
        if not urls:
            raise RuntimeError("No parquet URLs returned for allenai/IF_multi_constraints_upto5")
        paths = [_download(u, raw / f"iftrain-{i}.parquet") for i, u in enumerate(urls)]
    candidates: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path in paths:
        table = pq.read_table(path, columns=["key", "messages", "ground_truth"])
        for row in table.to_pylist():
            parsed = _parse_iftrain_row(row)
            if parsed is None or parsed["id"] in seen:
                continue
            seen.add(parsed["id"])
            candidates.append(parsed)
    random.Random(SEED).shuffle(candidates)
    needed = FEEDBACK_SIZE + PARETO_SIZE
    if len(candidates) < needed:
        raise RuntimeError(f"Only {len(candidates)} valid IFTrain rows; need {needed}")
    return candidates[:FEEDBACK_SIZE], candidates[FEEDBACK_SIZE:needed]


def build(directory: Path, source: Path | None = None) -> dict[str, int]:
    """Download the source files into ``directory/raw`` (or read them from ``source``) and
    write the split."""

    raw = source or directory / "raw"
    test = _build_test(raw)
    feedback, pareto = _build_train(raw)
    parts = {"feedback": feedback, "pareto": pareto, "test": test, "noise": feedback[:NOISE_SIZE]}
    for name, rows in parts.items():
        _write(directory / f"{name}.jsonl", rows)
    return {name: len(rows) for name, rows in parts.items()}
