"""Where data and runs live: ``data/<benchmark>/`` and ``runs/<benchmark>/<run>/`` under the
working directory, or under ``GEPAGENT_HOME`` when it is set."""

from __future__ import annotations

import os
from pathlib import Path


def home() -> Path:
    return Path(os.environ.get("GEPAGENT_HOME") or ".").resolve()


def data_directory(benchmark: str) -> Path:
    return home() / "data" / benchmark


def runs_directory(benchmark: str) -> Path:
    return home() / "runs" / benchmark
