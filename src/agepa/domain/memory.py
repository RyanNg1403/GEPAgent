"""The reflection agent's memory: one ``MEMORY.md`` per run, of general lessons on how to raise
the score.

Each entry has a number the loop gives it, a section title the agent chooses and its text. The
rendered file holds at most ``limit`` characters; an edit that would pass the limit is refused
and changes nothing. Persistence is a port, so the rules here stay pure.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

TITLE = "# MEMORY"


@dataclass(slots=True)
class Entry:
    number: int
    section: str
    text: str


class MemoryRefusedError(ValueError):
    """An edit that names no entry, is empty, or would take the file over the limit."""


class MemoryStore(Protocol):
    def load(self) -> list[Entry]: ...

    def save(self, entries: Sequence[Entry], rendered: str) -> None: ...


def render(entries: Sequence[Entry]) -> str:
    """``MEMORY.md``: sections in the order they first appear, entries by number within each."""

    if not entries:
        return f"{TITLE}\n\n(empty)\n"
    sections: dict[str, list[Entry]] = {}
    for entry in sorted(entries, key=lambda e: e.number):
        sections.setdefault(entry.section, []).append(entry)
    parts = [TITLE]
    for section, items in sections.items():
        lines = [f"## {section}"]
        for entry in items:
            body = "\n  ".join(entry.text.strip().splitlines())
            lines.append(f"- [{entry.number}] {body}")
        parts.append("\n".join(lines))
    return "\n\n".join(parts) + "\n"


class Memory:
    """The run's memory, saved on every edit so a stopped run keeps it."""

    def __init__(self, store: MemoryStore, limit: int) -> None:
        self.store = store
        self.limit = limit
        self.entries = store.load()

    @property
    def text(self) -> str:
        return render(self.entries)

    @property
    def characters(self) -> int:
        return len(self.text)

    def edit(
        self, action: str, *, number: int | None = None, section: str = "", text: str = ""
    ) -> dict[str, object]:
        """Add, replace or remove one entry; the result gives the file's size after the edit."""

        section = " ".join(section.split())
        text = text.strip()
        entries = [Entry(e.number, e.section, e.text) for e in self.entries]
        by_number = {entry.number: entry for entry in entries}
        if action == "add":
            if not section or not text:
                raise MemoryRefusedError("add needs a section and a text")
            number = max(by_number, default=0) + 1
            entries.append(Entry(number, section, text))
        elif action in ("replace", "remove"):
            if number is None or number not in by_number:
                raise MemoryRefusedError(
                    f"no entry {number}; the entries are "
                    + (", ".join(str(n) for n in sorted(by_number)) or "none")
                )
            if action == "remove":
                entries = [entry for entry in entries if entry.number != number]
            else:
                if not text:
                    raise MemoryRefusedError("replace needs a text")
                by_number[number].text = text
                if section:
                    by_number[number].section = section
        else:
            raise MemoryRefusedError(f"unknown action {action!r}; use add, replace or remove")
        rendered = render(entries)
        if len(rendered) > self.limit:
            raise MemoryRefusedError(
                f"refused: MEMORY.md would hold {len(rendered)} characters, over the limit of "
                f"{self.limit}; it still holds {self.characters}. Shorten the text, or merge or "
                "remove entries first."
            )
        self.entries = entries
        self.store.save(entries, rendered)
        return {"done": action, "number": number, "characters": len(rendered), "limit": self.limit}
