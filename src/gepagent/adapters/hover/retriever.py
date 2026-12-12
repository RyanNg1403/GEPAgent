"""The GEPA paper's HoVer retriever: BM25 (bm25s, k1=0.9, b=0.4, English stopwords, Snowball
stemmer) over the 2017 Wikipedia abstracts that DSPy hosts. Each passage reads
``"<title> | <abstract>"``. The parameters are fixed: neither variant may tune them.

The corpus (``wiki.abstracts.2017.tar.gz``, 608 MB) and the index are built once into the
benchmark's data folder the first time a real task needs them.
"""

from __future__ import annotations

import json
import shutil
import tarfile
import threading
import urllib.request
from pathlib import Path
from typing import Any

import bm25s
import Stemmer

CORPUS_URL = "https://huggingface.co/dspy/cache/resolve/main/wiki.abstracts.2017.tar.gz"
ARCHIVE = "wiki.abstracts.2017.tar.gz"
CORPUS = "wiki.abstracts.2017.jsonl"
INDEX = "bm25s_retriever"
K1 = 0.9
B = 0.4


def read_corpus(path: Path) -> list[str]:
    passages: list[str] = []
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            passages.append(f"{row['title']} | {' '.join(row['text'])}")
    return passages


def title(passage: str) -> str:
    return passage.split(" | ", maxsplit=1)[0]


class BM25Retriever:
    """Top-k passages for a query. Thread-safe; results are cached per (query, k)."""

    def __init__(self, passages: list[str], index: Any) -> None:

        self.passages = passages
        self.index = index
        self.stemmer = Stemmer.Stemmer("english")
        self.lock = threading.Lock()
        self.cache: dict[tuple[str, int], list[str]] = {}

    @staticmethod
    def build(passages: list[str]) -> BM25Retriever:
        tokens = bm25s.tokenize(
            passages, stopwords="en", stemmer=Stemmer.Stemmer("english"), show_progress=False
        )
        index = bm25s.BM25(k1=K1, b=B)
        index.index(tokens, show_progress=False)
        return BM25Retriever(passages, index)

    @staticmethod
    def open(directory: Path) -> BM25Retriever:
        """The index in ``directory``, downloading the corpus and building it first if missing.
        Each step writes to a temporary name and renames, so an interrupted step starts over."""

        directory.mkdir(parents=True, exist_ok=True)
        corpus = directory / CORPUS
        if not corpus.exists():
            archive = directory / ARCHIVE
            if not archive.exists():
                partial = archive.with_name(archive.name + ".part")
                urllib.request.urlretrieve(CORPUS_URL, partial)
                partial.rename(archive)
            unpacked = directory / "unpacked.part"
            shutil.rmtree(unpacked, ignore_errors=True)
            with tarfile.open(archive, "r:gz") as tar:
                tar.extractall(path=unpacked, filter="data")
            next(unpacked.rglob(CORPUS)).rename(corpus)
            shutil.rmtree(unpacked)
        passages = read_corpus(corpus)
        index = directory / INDEX
        if index.exists():
            return BM25Retriever(passages, bm25s.BM25.load(str(index), mmap=True))
        built = BM25Retriever.build(passages)
        partial_index = directory / (INDEX + ".part")
        shutil.rmtree(partial_index, ignore_errors=True)
        built.index.save(str(partial_index))
        partial_index.rename(index)
        return built

    def search(self, query: str, k: int) -> list[str]:

        key = (query, k)
        with self.lock:
            if key in self.cache:
                return self.cache[key]
            tokens = bm25s.tokenize(
                query, stopwords="en", stemmer=self.stemmer, show_progress=False
            )
            results, _ = self.index.retrieve(tokens, k=k, n_threads=1, show_progress=False)
            # As in GEPA's code: duplicate passages collapse, so a hop may return fewer than k.
            hits = list(dict.fromkeys(self.passages[int(i)] for i in results[0]))
            self.cache[key] = hits
            return hits
