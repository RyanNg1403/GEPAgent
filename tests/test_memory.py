from collections.abc import Sequence

import pytest

from gepagent.domain.memory import Entry, Memory, MemoryRefusedError


class Store:
    def __init__(self) -> None:
        self.entries: list[Entry] = []
        self.rendered = ""

    def load(self) -> list[Entry]:
        return list(self.entries)

    def save(self, entries: Sequence[Entry], rendered: str) -> None:
        self.entries, self.rendered = list(entries), rendered


def test_add_replace_remove_and_render() -> None:
    store = Store()
    memory = Memory(store, 4000)
    assert memory.edit("add", section="Works", text="short rules")["number"] == 1
    memory.edit("add", section="Fails", text="long lists")
    memory.edit("add", section="Works", text="one  example\nper rule")
    memory.edit("replace", number=1, text="shorter rules")
    memory.edit("remove", number=2)
    assert store.rendered == memory.text
    assert "## Works\n- [1] shorter rules\n- [3] one  example\n  per rule" in memory.text
    assert "Fails" not in memory.text
    assert Memory(store, 4000).text == memory.text  # reloads from the store


def test_numbers_keep_rising_after_a_removal() -> None:
    memory = Memory(Store(), 4000)
    memory.edit("add", section="A", text="x")
    memory.edit("add", section="A", text="y")
    memory.edit("remove", number=2)
    assert memory.edit("add", section="A", text="z")["number"] == 2


@pytest.mark.parametrize(
    ("action", "number", "section", "text"),
    [
        ("add", None, "", "x"),
        ("replace", 9, "", "x"),
        ("remove", None, "", ""),
        ("rewrite", None, "", ""),
    ],
)
def test_bad_edits_are_refused(action: str, number: int | None, section: str, text: str) -> None:
    with pytest.raises(MemoryRefusedError):
        Memory(Store(), 4000).edit(action, number=number, section=section, text=text)


def test_limit_refuses_and_keeps_the_file() -> None:
    store = Store()
    memory = Memory(store, 80)
    memory.edit("add", section="A", text="fits")
    before = memory.text
    with pytest.raises(MemoryRefusedError, match="over the limit of 80"):
        memory.edit("add", section="A", text="x" * 100)
    assert memory.text == before == store.rendered
