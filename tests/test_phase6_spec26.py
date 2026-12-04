"""Tests for Doc 26 requirements: generate_gather_traces and <=80 token verbosity filter."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data_pipeline"))
sys.path.insert(0, str(ROOT / "tokenizer"))

from generate_gather_traces import generate_gather_traces_for_project  # noqa: E402
from import_synthetic import import_synthetic_jsonl  # noqa: E402
from train_bpe import RESERVED_CONTROL_TOKENS, collect_repo_texts, train_cpp20_bpe_tokenizer  # noqa: E402


def test_gather_trace_generator_and_reserved_tokens() -> None:
    assert "<|gather|>" in RESERVED_CONTROL_TOKENS
    assert "<|retrieve|>" in RESERVED_CONTROL_TOKENS

    proj = ROOT / "benchmarks" / "seed_v0" / "tasks" / "oop_01_layered_rest_api"
    tok = train_cpp20_bpe_tokenizer(collect_repo_texts([proj]), vocab_size=4096, min_frequency=1)
    recs = generate_gather_traces_for_project(proj, tokenizer=tok)
    assert len(recs) >= 1
    decoded = tok.decode(recs[0]["token_ids"].tolist(), skip_special_tokens=False)
    for tag in ("<|task|>", "<|UNKNOWN|>", "<|gather|>", "<|headers|>", "<|oop_arch|>", "<|impl|>"):
        assert tag in decoded


def test_import_synthetic_verbosity_cap(tmp_path: Path) -> None:
    jsonl = tmp_path / "verbose.jsonl"
    long_prose = " ".join(["word"] * 85)
    records = [
        {
            "record_id": "too-verbose",
            "synthetic_type": "dpo_pairs",
            "prompt": long_prose,
            "chosen": "ICache",
            "rejected": "GodClass",
        },
        {
            "record_id": "terse-ok",
            "synthetic_type": "dpo_pairs",
            "prompt": "Design a C++20 cache",
            "chosen": "ICache + unique_ptr",
            "rejected": "GodClass",
        },
    ]
    jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    res = import_synthetic_jsonl([jsonl], out_dir=tmp_path / "syn_out")
    assert res["accepted_count"] == 1
    assert res["rejected_count"] == 1
    assert "80 token cap" in res["rejected"][0]["reason"]
