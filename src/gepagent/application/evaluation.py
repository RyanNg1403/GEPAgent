"""D_test: the seed and each run's pick, with the gain over the seed and its bootstrap 95%
interval (10,000 resamples of the paired per-instance gains)."""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from typing import Any

from gepagent.application.ports import Benchmark, Instance
from gepagent.application.store import RolloutStore
from gepagent.domain.candidate import SEED_ID, mean_score

RESAMPLES = 10_000


async def evaluate[I: Instance](
    benchmark: Benchmark[I],
    store: RolloutStore[I],
    test: Sequence[I],
    picks: Mapping[str, Mapping[str, str]],
    seed: int,
) -> dict[str, Any]:
    """``picks`` maps a label to a candidate's prompts; the seed is added as ``c0``."""

    every = {SEED_ID: dict(benchmark.seed_prompts), **picks}
    result: dict[str, Any] = {}
    scored: dict[str, dict[str, float]] = {}
    for label, prompts in every.items():
        rows = await store.run("test", test, prompts)
        scored[label] = {k: r.score for k, r in rows.items() if r.score is not None}
        result[label] = {
            "mean": mean_score(scored[label]),
            **benchmark.test_metrics(list(rows.values())),
            "scored": len(rows),
        }
    base = scored[SEED_ID]
    for label, values in scored.items():
        if label == SEED_ID:
            continue
        gains = [values[k] - base[k] for k in values if k in base]
        if not gains:
            continue
        rng = random.Random(seed)
        boots = sorted(sum(rng.choice(gains) for _ in gains) / len(gains) for _ in range(RESAMPLES))
        low, high = int(RESAMPLES * 0.025), int(RESAMPLES * 0.975) - 1
        result[label]["gain"] = sum(gains) / len(gains)
        result[label]["gain_95"] = [boots[low], boots[high]]
    return result
