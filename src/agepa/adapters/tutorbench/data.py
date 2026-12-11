"""TutorBench instances: read from the Hugging Face parquet files and split into D_feedback,
D_pareto and D_test, kept as JSON lines.

An instance keeps its conversation fields, its image as a data URL, and its rubric. Criteria with
severity ``deleted`` are dropped. The split is drawn within each use case and modality: 25 for
D_pareto and 50 for D_test per pair, subjects taken in turn, the rest to D_feedback. Five
instances per (use case, subject) are first set aside for the noise study and only go to
D_feedback, as in the reported runs.
"""

from __future__ import annotations

import base64
import json
import random
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

DATASET_FILES = (
    "https://huggingface.co/datasets/ScaleAI/TutorBench/resolve/main/data/"
    "train-00000-of-00002.parquet",
    "https://huggingface.co/datasets/ScaleAI/TutorBench/resolve/main/data/"
    "train-00001-of-00002.parquet",
)
SEED = 20261209
PARETO_PER_PROMPT = 25  # per use case and modality, so 150 in all
TEST_PER_PROMPT = 50  # 300 in all
PER_CELL = 5  # noise-study instances per (use case, subject)
WEIGHTS = {"critical": 5, "not_critical": 1, "critical_negative": -5}


@dataclass(frozen=True, slots=True)
class Criterion:
    text: str
    weight: int


@dataclass(frozen=True, slots=True)
class Sample:
    id: str
    use_case: str  # USE_CASE_1, 2 or 3
    multimodal: bool
    subject: str
    prompt: str
    initial_explanation: str
    follow_up: str
    image: str | None  # a data URL
    criteria: tuple[Criterion, ...]

    @property
    def component(self) -> str:
        return f"{self.use_case}/{'image' if self.multimodal else 'text'}"

    @staticmethod
    def from_row(row: dict[str, Any]) -> Sample:
        return Sample(
            id=row["id"],
            use_case=row["use_case"],
            multimodal=row["multimodal"],
            subject=row["subject"],
            prompt=row["prompt"],
            initial_explanation=row["initial_explanation"],
            follow_up=row["follow_up"],
            image=row["image"],
            criteria=tuple(Criterion(**c) for c in row["criteria"]),
        )


def load(path: Path) -> list[Sample]:
    with path.open(encoding="utf-8") as source:
        return [Sample.from_row(json.loads(line)) for line in source if line.strip()]


def _sample(row: dict[str, Any]) -> dict[str, Any] | None:
    batch = row["BATCH"]
    multimodal = batch.endswith("MULTIMODAL")
    image = row.get("Image") or {}
    url = None
    if image.get("bytes"):
        suffix = Path(image.get("path") or "x.png").suffix.lstrip(".").lower() or "png"
        mime = "jpeg" if suffix in ("jpg", "jpeg") else suffix
        url = f"data:image/{mime};base64,{base64.b64encode(image['bytes']).decode()}"
    if multimodal and url is None:
        return None  # a few multimodal rows have no image
    criteria = [
        {"text": c["criteria"], "weight": WEIGHTS[c["attributes"]["severity"]]}
        for c in json.loads(row["RUBRICS"])
        if c["attributes"]["severity"] != "deleted"
    ]
    return {
        "id": row["TASK_ID"],
        "use_case": batch.rsplit("_", 1)[0],
        "multimodal": multimodal,
        "subject": row["SUBJECT"],
        "prompt": row["PROMPT"] or "",
        "initial_explanation": row["UC1_INITIAL_EXPLANATION"] or "",
        "follow_up": row["FOLLOW_UP_PROMPT"] or "",
        "image": url,
        "criteria": criteria,
    }


def read_all(raw: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(raw.glob("train-*.parquet")):
        for row in pq.read_table(path).to_pylist():
            sample = _sample(row)
            if sample is not None:
                rows.append(sample)
    return rows


def draw_noise(rows: list[dict[str, Any]], seed: int = SEED) -> list[dict[str, Any]]:
    """5 instances per (use case, subject); text and image instances alternate 3/2 and 2/3 by
    cell."""

    rng = random.Random(seed)
    cells: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        cells[(row["use_case"], row["subject"])].append(row)
    drawn: list[dict[str, Any]] = []
    for index, key in enumerate(sorted(cells)):
        images = 3 if index % 2 == 0 else 2
        pool = sorted(cells[key], key=lambda r: r["id"])
        with_image = [r for r in pool if r["multimodal"]]
        text = [r for r in pool if not r["multimodal"]]
        images = min(images, len(with_image))
        drawn += rng.sample(with_image, images) + rng.sample(text, PER_CELL - images)
    return drawn


def split(
    rows: list[dict[str, Any]], noise_ids: set[str], seed: int = SEED
) -> dict[str, list[dict[str, Any]]]:
    rng = random.Random(f"{seed}-split")
    out: dict[str, list[dict[str, Any]]] = {"feedback": [], "pareto": [], "test": []}
    pairs: dict[tuple[str, bool], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        pairs[(row["use_case"], row["multimodal"])].append(row)
    for key in sorted(pairs):
        pool = sorted(pairs[key], key=lambda r: r["id"])
        rng.shuffle(pool)
        by_subject: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in pool:
            if row["id"] not in noise_ids:
                by_subject[row["subject"]].append(row)
        ordered = []
        while any(by_subject.values()):
            for subject in sorted(by_subject):
                if by_subject[subject]:
                    ordered.append(by_subject[subject].pop())
        pareto = ordered[:PARETO_PER_PROMPT]
        test = ordered[PARETO_PER_PROMPT : PARETO_PER_PROMPT + TEST_PER_PROMPT]
        taken = {r["id"] for r in pareto + test}
        out["pareto"] += pareto
        out["test"] += test
        out["feedback"] += [r for r in pool if r["id"] not in taken]
    return out


def build(directory: Path, source: Path | None = None) -> dict[str, int]:
    """Download the parquet files (unless ``source`` holds them) and write the split."""

    raw = source or directory / "raw"
    if source is None:
        raw.mkdir(parents=True, exist_ok=True)
        for url in DATASET_FILES:
            target = raw / url.rsplit("/", 1)[1]
            if not target.exists():
                urllib.request.urlretrieve(url, target)
    rows = read_all(raw)
    noise = draw_noise(rows)
    parts = split(rows, {r["id"] for r in noise})
    for name, items in {**parts, "noise": noise}.items():
        with (directory / f"{name}.jsonl").open("w", encoding="utf-8") as out:
            for row in items:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {name: len(items) for name, items in {**parts, "noise": noise}.items()}
