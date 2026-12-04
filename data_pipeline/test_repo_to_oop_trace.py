"""Tests for deterministic Repo-to-OOP-Trace Converter across all 5 seed OOP projects."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data_pipeline"))
sys.path.insert(0, str(ROOT / "tokenizer"))

from repo_to_oop_trace import convert_repo_to_oop_trace  # noqa: E402
from train_bpe import collect_repo_texts, train_cpp20_bpe_tokenizer  # noqa: E402


def test_convert_all_5_seed_oop_projects() -> None:
    tasks_root = ROOT / "benchmarks" / "seed_v0" / "tasks"
    projects = sorted([p for p in tasks_root.iterdir() if p.is_dir() and (p / "CMakeLists.txt").exists()])
    assert len(projects) == 5

    tok = train_cpp20_bpe_tokenizer(collect_repo_texts([tasks_root]), vocab_size=49152, min_frequency=2)

    for proj in projects:
        shard = convert_repo_to_oop_trace(proj, tokenizer=tok, checkpoints_per_cpp=2)
        text = shard["trace_text"]
        for tag in ("<|deps_build|>", "<|oop_arch|>", "<|headers|>", "<|impl|>", "<|tests_verify|>"):
            assert tag in text
        assert len(shard["token_ids"]) > 50
        assert len(shard["project_oop_graph"]["nodes"]) > 0
        assert len(shard["checkpoints"]) >= 2
        for ckpt in shard["checkpoints"]:
            assert "local_tu_graph_t" in ckpt
            assert "aux_labels_t" in ckpt
