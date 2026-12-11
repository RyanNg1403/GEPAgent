"""Benchmark adapters, by name (Registry)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from gepagent.adapters.ifbench.benchmark import IFBench
from gepagent.adapters.tutorbench.benchmark import TutorBench

BENCHMARKS: dict[str, Callable[[], Any]] = {"tutorbench": TutorBench, "ifbench": IFBench}


def benchmark(name: str) -> Any:
    """A new adapter of the benchmark registered under ``name``."""

    try:
        return BENCHMARKS[name]()
    except KeyError:
        raise KeyError(f"no benchmark {name!r}; known: {sorted(BENCHMARKS)}") from None
