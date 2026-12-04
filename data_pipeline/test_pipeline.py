"""Tests for data_pipeline license audit, deduplication, schema v0.1, and Clang validation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from dedup import Deduplicator  # noqa: E402
from ingest import run_pipeline  # noqa: E402
from license_audit import audit_license  # noqa: E402


def test_license_audit() -> None:
    assert audit_license("MIT").allowed is True
    assert audit_license("Apache-2.0").allowed is True
    assert audit_license("BSD-3-Clause").allowed is True
    assert audit_license("GPL-3.0").allowed is False
    assert audit_license("").allowed is False


def test_deduplication() -> None:
    d = Deduplicator()
    r1 = d.check_and_register("rec-1", "int add(int a, int b) { return a + b; }")
    assert r1.is_duplicate is False

    # Same code with different whitespace & comment -> exact normalized hash match
    r2 = d.check_and_register("rec-2", "/* comment */ int add(int a,int b){return a+b;}")
    assert r2.is_duplicate is True
    assert r2.match_type == "exact_normalized_hash"


def test_seed_manifest_pipeline(tmp_path: Path) -> None:
    manifest = Path(__file__).resolve().parent / "seed_manifest.json"
    out_jsonl = tmp_path / "seed_out.jsonl"
    summary = run_pipeline(manifest, output_jsonl=out_jsonl, validate_clang=True)

    assert summary["total_items"] == 2
    assert summary["accepted_count"] == 2
    assert summary["rejected_count"] == 0

    lines = out_jsonl.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    for line in lines:
        rec = json.loads(line)
        assert rec["schema_version"] == "0.1"
        assert rec["language_version"] == "c++20"
        assert rec["quality_status"] == "mechanically_validated"
        assert rec["verification"]["compile"] == "passed"
