"""HoVer splits, built exactly as the GEPA paper's code builds them (gepa-ai/gepa-artifact,
``benchmarks/hover/hover_data.py`` and ``benchmarks/benchmark.py``):

1. read HoVer's train release in file order and keep the claims whose supporting facts span
   exactly 3 distinct Wikipedia articles (6,084 claims);
2. shuffle them with ``random.Random(0)``;
3. cut the first 40% as the test pool, the next 40% as the validation pool and the last 20% as
   the training pool;
4. draw 300, 300 and 150 from them with ``random.Random(1).sample``.

- ``feedback.jsonl``: GEPA's 150 training claims (D_feedback).
- ``pareto.jsonl``: GEPA's 300 validation claims (D_pareto).
- ``test.jsonl``: GEPA's 300 test claims (D_test).
"""

from __future__ import annotations

import json
import random
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TRAIN_URL = "https://raw.githubusercontent.com/hover-nlp/hover/main/data/hover/hover_train_release_v1.1.json"
TRAIN_FILE = "hover_train_release_v1.1.json"
HOPS = 3
SHUFFLE_SEED = 0
SAMPLE_SEED = 1
SIZES = {"test": 300, "pareto": 300, "feedback": 150}


@dataclass(frozen=True, slots=True)
class Sample:
    id: str  # HoVer's uid
    claim: str
    titles: tuple[str, ...]  # the gold Wikipedia articles, in order of first mention
    label: str  # SUPPORTED or NOT_SUPPORTED; not used by the score

    @staticmethod
    def from_row(row: dict[str, Any]) -> Sample:
        return Sample(
            id=str(row["id"]),
            claim=str(row["claim"]),
            titles=tuple(row["titles"]),
            label=str(row["label"]),
        )


def load(path: Path) -> list[Sample]:
    with path.open(encoding="utf-8") as source:
        return [Sample.from_row(json.loads(line)) for line in source if line.strip()]


def _titles(item: dict[str, Any]) -> list[str]:
    return list(dict.fromkeys(str(fact[0]) for fact in item["supporting_facts"]))


def _row(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": item["uid"],
        "claim": item["claim"],
        "titles": _titles(item),
        "label": item["label"],
    }


def split(items: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """GEPA's three splits of HoVer's train release (``items`` in file order)."""

    pool = [_row(item) for item in items if len(_titles(item)) == HOPS]
    random.Random(SHUFFLE_SEED).shuffle(pool)
    n = len(pool)
    parts = {
        "test": pool[: int(0.4 * n)],
        "pareto": pool[int(0.4 * n) : int(0.8 * n)],
        "feedback": pool[int(0.8 * n) :],
    }
    out: dict[str, list[dict[str, Any]]] = {}
    for name, rows in parts.items():
        size = SIZES[name]
        out[name] = rows if size >= len(rows) else random.Random(SAMPLE_SEED).sample(rows, size)
    return out


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def build(directory: Path, source: Path | None = None) -> dict[str, int]:
    """Download HoVer's train release into ``directory/raw`` (or read it from ``source``) and
    write the split."""

    raw = source or directory / "raw"
    path = raw / TRAIN_FILE
    if not path.exists():
        raw.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(TRAIN_URL, path)
    items = json.loads(path.read_text(encoding="utf-8"))
    parts = split(items)
    for name, rows in parts.items():
        _write(directory / f"{name}.jsonl", rows)
    return {name: len(rows) for name, rows in parts.items()}
