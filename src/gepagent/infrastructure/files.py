"""A run's folder (Repository):

settings.json           every hyperparameter, written once
candidates/<id>.json    each kept candidate's prompts
mutations.jsonl         one line per mutation step
mutations/<id>.jsonl    the reflector's transcript of that step
rollouts.jsonl          every rollout, failed ones too
spend.jsonl             every model call's tokens and API price
memory.json, MEMORY.md  the agent's memory
state.json              the pool, the stop and the pick
test.json               D_test results
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from gepagent.application.ports import Rollout
from gepagent.domain.candidate import Candidate, Mutation
from gepagent.domain.memory import Entry
from gepagent.domain.settings import Settings


def _lines(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def _append(path: Path, entry: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")


class JsonlLedger:
    def __init__(self, path: Path) -> None:
        self.path = path

    def record(self, kind: str, model: str, usd: Decimal, detail: Mapping[str, Any]) -> None:
        _append(
            self.path,
            {
                "at": datetime.now(UTC).isoformat(),
                "kind": kind,
                "model": model,
                "usd": str(usd),
                **detail,
            },
        )

    def spent(self) -> Decimal:
        return sum((Decimal(str(row["usd"])) for row in _lines(self.path)), Decimal(0))


class JsonlRolloutLog:
    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> list[Rollout]:
        return [Rollout.from_json(row) for row in _lines(self.path)]

    def append(self, rollout: Rollout) -> None:
        _append(self.path, rollout.to_json())


class JsonlTranscript:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")

    def write(self, entry: Mapping[str, Any]) -> None:
        _append(self.path, entry)


class FileMemoryStore:
    def __init__(self, directory: Path) -> None:
        self.json_path = directory / "memory.json"
        self.md_path = directory / "MEMORY.md"

    def load(self) -> list[Entry]:
        if not self.json_path.exists():
            return []
        return [Entry(**raw) for raw in json.loads(self.json_path.read_text())]

    def save(self, entries: Sequence[Entry], rendered: str) -> None:
        self.json_path.parent.mkdir(parents=True, exist_ok=True)
        self.json_path.write_text(
            json.dumps([asdict(e) for e in entries], ensure_ascii=False, indent=1)
        )
        self.md_path.write_text(rendered)


class RunFolder:
    def __init__(self, directory: Path) -> None:
        self._directory = directory

    @property
    def directory(self) -> Path:
        return self._directory

    @property
    def name(self) -> str:
        return self._directory.name

    # Settings ---------------------------------------------------------------------------------

    def load_settings(self) -> tuple[str, Settings] | None:
        path = self._directory / "settings.json"
        if not path.exists():
            return None
        raw = json.loads(path.read_text())
        return raw["benchmark"], Settings.from_json(raw["settings"])

    def save_settings(self, benchmark: str, settings: Settings) -> None:
        self._directory.mkdir(parents=True, exist_ok=True)
        (self._directory / "settings.json").write_text(
            json.dumps({"benchmark": benchmark, "settings": settings.to_json()}, indent=1)
        )

    # Candidates and mutations -----------------------------------------------------------------

    def load_candidates(self) -> dict[str, Candidate]:
        out: dict[str, Candidate] = {}
        for path in sorted((self._directory / "candidates").glob("*.json")):
            candidate = Candidate.from_json(json.loads(path.read_text()))
            out[candidate.id] = candidate
        return out

    def save_candidate(self, candidate: Candidate) -> None:
        folder = self._directory / "candidates"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{candidate.id}.json").write_text(
            json.dumps(candidate.to_json(), ensure_ascii=False, indent=1)
        )

    def load_mutations(self) -> list[Mutation]:
        return [Mutation.from_json(row) for row in _lines(self._directory / "mutations.jsonl")]

    def append_mutation(self, mutation: Mutation) -> None:
        _append(self._directory / "mutations.jsonl", mutation.to_json())

    def save_state(self, state: Mapping[str, Any]) -> None:
        self._directory.mkdir(parents=True, exist_ok=True)
        (self._directory / "state.json").write_text(json.dumps(state, indent=1))

    def load_state(self) -> dict[str, Any]:
        return dict(json.loads((self._directory / "state.json").read_text()))

    # Logs -------------------------------------------------------------------------------------

    def transcript(self, mutation_id: str) -> JsonlTranscript:
        return JsonlTranscript(self._directory / "mutations" / f"{mutation_id}.jsonl")

    def memory_store(self) -> FileMemoryStore:
        return FileMemoryStore(self._directory)

    def rollout_log(self) -> JsonlRolloutLog:
        return JsonlRolloutLog(self._directory / "rollouts.jsonl")

    def ledger(self, file: str = "spend.jsonl") -> JsonlLedger:
        return JsonlLedger(self._directory / file)


TOKEN_FIELDS = (
    "input_tokens",
    "cached_tokens",
    "cache_write_tokens",
    "output_tokens",
    "reasoning_tokens",
)


def spend(ledger: Path, prefix: str) -> dict[str, Any]:
    """Calls, tokens and API price by kind, from a run's ledger."""

    kinds: dict[str, dict[str, Any]] = {}
    for row in _lines(ledger):
        kind = str(row["kind"]).removeprefix(f"{prefix}-")
        total = kinds.setdefault(
            kind, {"calls": 0, **dict.fromkeys(TOKEN_FIELDS, 0), "usd": Decimal(0)}
        )
        total["calls"] += 1
        for name in TOKEN_FIELDS:
            total[name] += int(row.get(name) or 0)
        total["usd"] += Decimal(str(row.get("api_usd") or row.get("usd") or 0))
    every: dict[str, Any] = {"calls": 0, **dict.fromkeys(TOKEN_FIELDS, 0), "usd": Decimal(0)}
    for total in kinds.values():
        for name, value in total.items():
            every[name] += value
    out = {**kinds, "all": every}
    for total in out.values():
        total["usd"] = round(float(total["usd"]), 2)
    return out
