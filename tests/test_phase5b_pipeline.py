"""Tests for Phase 5B scripts: import_synthetic.py, fetch_hf_streams.py, and fetch_pilot_corpus helpers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data_pipeline"))

from fetch_pilot_corpus import _prune_excluded_paths  # noqa: E402
from import_synthetic import import_synthetic_jsonl  # noqa: E402


def test_import_synthetic_gates_and_shards(tmp_path: Path) -> None:
    jsonl = tmp_path / "synthetic.jsonl"
    out_dir = tmp_path / "synthetic_shards"

    records = [
        # 1. Valid DPO pair
        {
            "record_id": "syn-dpo-1",
            "synthetic_type": "dpo_pairs",
            "prompt": "Design a C++20 cache",
            "chosen": "ICachePolicy + unique_ptr",
            "rejected": "GlobalGodCache with raw new/delete",
        },
        # 2. Valid clarify with <|UNKNOWN|>
        {
            "record_id": "syn-clarify-1",
            "synthetic_type": "clarify",
            "prompt": "Build an order REST API",
            "output": "Missing persistence & auth <|UNKNOWN|>",
            "unknowns": [{"fact": "storage_backend"}],
        },
        # 3. Valid refactor (compiles under Clang C++20)
        {
            "record_id": "syn-ref-1",
            "synthetic_type": "refactor",
            "prompt": "Extract interface",
            "source_code": "class IService { public: virtual ~IService() = default; virtual int run() const = 0; };\n",
        },
        # 4. Invalid refactor (syntax error -> must be rejected!)
        {
            "record_id": "syn-ref-bad",
            "synthetic_type": "refactor",
            "prompt": "Broken code",
            "source_code": "class Broken { int x = ; };",
        },
    ]
    jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    res = import_synthetic_jsonl([jsonl], out_dir=out_dir)
    assert res["accepted_count"] == 3
    assert res["rejected_count"] == 1
    assert res["rejected"][0]["record_id"] == "syn-ref-bad"
    assert len(res["shards"]) == 1

    loaded = torch.load(res["shards"][0], map_location="cpu", weights_only=False)
    assert len(loaded) == 3
    assert all(r["provenance"]["source"] == "synthetic_verified" for r in loaded)


def test_prune_excluded_paths(tmp_path: Path) -> None:
    repo = tmp_path / "json"
    bad_dir = repo / "tests" / "thirdparty" / "imapdl"
    bad_dir.mkdir(parents=True)
    (bad_dir / "gpl_script.py").write_text("# gpl", encoding="utf-8")
    _prune_excluded_paths(repo, ["tests/thirdparty/imapdl"])
    assert not bad_dir.exists()
