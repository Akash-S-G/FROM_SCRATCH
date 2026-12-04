"""Source normalization, exact hashing, and shingle near-deduplication."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

_COMMENT_RE = re.compile(r"//.*?$|/\*.*?\*/", re.MULTILINE | re.DOTALL)
_TOKEN_RE = re.compile(r"[A-Za-z_]\w*|\d+|[^\s\w]")


def normalize_cpp_source(source: str) -> str:
    no_comments = _COMMENT_RE.sub("", source)
    return " ".join(_TOKEN_RE.findall(no_comments))


def normalized_sha256(source: str) -> str:
    return hashlib.sha256(normalize_cpp_source(source).encode("utf-8")).hexdigest()


def _shingles(source: str, k: int = 5) -> set[tuple[str, ...]]:
    tokens = _TOKEN_RE.findall(normalize_cpp_source(source))
    if len(tokens) < k:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + k]) for i in range(len(tokens) - k + 1)}


def jaccard_similarity(a: str, b: str, k: int = 5) -> float:
    sa = _shingles(a, k)
    sb = _shingles(b, k)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


@dataclass
class DedupResult:
    is_duplicate: bool
    match_type: str | None
    matched_record_id: str | None
    fingerprint: str


class Deduplicator:
    def __init__(self, near_dup_threshold: float = 0.90) -> None:
        self.near_dup_threshold = near_dup_threshold
        self._exact: dict[str, str] = {}
        self._corpus: list[tuple[str, str]] = []

    def check_and_register(self, record_id: str, source: str) -> DedupResult:
        fp = normalized_sha256(source)
        if fp in self._exact:
            return DedupResult(True, "exact_normalized_hash", self._exact[fp], fp)

        for prev_id, prev_src in self._corpus:
            if jaccard_similarity(source, prev_src) >= self.near_dup_threshold:
                return DedupResult(True, "near_duplicate_shingle", prev_id, fp)

        self._exact[fp] = record_id
        self._corpus.append((record_id, source))
        return DedupResult(False, None, None, fp)
