"""Phase 5 verification tests: corpus builder + blocklist, repair generator, and resumable Stage A-C trainer."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data_pipeline"))
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "training"))

from architecture import ModelConfig  # noqa: E402
from build_corpus import build_pilot_corpus  # noqa: E402
from generate_repair_pairs import generate_repair_pairs_for_project  # noqa: E402
from train_stage_abc import train_resumable  # noqa: E402


def _make_sample_repo(dest: Path, name: str, tag: str) -> None:
    r = dest / name
    (r / "include").mkdir(parents=True, exist_ok=True)
    (r / "src").mkdir(parents=True, exist_ok=True)
    (r / "tests").mkdir(parents=True, exist_ok=True)
    (r / "CMakeLists.txt").write_text(
        f"cmake_minimum_required(VERSION 3.20)\nproject({name} LANGUAGES CXX)\n"
        "set(CMAKE_CXX_STANDARD 20)\n"
        f"add_library({name}_lib STATIC src/impl.cpp)\n"
        f"target_include_directories({name}_lib PUBLIC include)\n",
        encoding="utf-8",
    )
    (r / "include" / "iface.hpp").write_text(
        f"#pragma once\nclass I{tag} {{ public: virtual ~I{tag}() = default; virtual int run() const = 0; }};\n",
        encoding="utf-8",
    )
    (r / "src" / "impl.cpp").write_text(
        f'#include "iface.hpp"\nclass Impl{tag} : public I{tag} {{ public: int run() const override {{ return 1; }} }};\n',
        encoding="utf-8",
    )
    (r / "tests" / "test_main.cpp").write_text("int main() { return 0; }\n", encoding="utf-8")


def test_build_corpus_blocklist_split_shards_and_resumable_trainer(tmp_path: Path) -> None:
    repos_dir = tmp_path / "repos"
    shards_dir = tmp_path / "shards"
    tok_out = tmp_path / "cpp20_bpe.json"
    ckpt_dir = tmp_path / "ckpts"

    # Create 3 valid distinct repos + 1 copy of benchmarks/seed_v0/oop_02_plugin_pipeline (must be blocklisted!)
    _make_sample_repo(repos_dir, "repo_alpha", "Alpha")
    _make_sample_repo(repos_dir, "repo_beta", "Beta")
    _make_sample_repo(repos_dir, "repo_gamma", "Gamma")
    shutil.copytree(ROOT / "benchmarks" / "seed_v0" / "tasks" / "oop_02_plugin_pipeline", repos_dir / "leak_copy")

    summary = build_pilot_corpus(repos_dir=repos_dir, shards_dir=shards_dir, tokenizer_out=tok_out, do_clone=False)
    assert summary["total_repos"] == 3, "Benchmark copy must be blocklisted"
    assert summary["train_repos"] == 2
    assert summary["val_repos"] == 1
    assert tok_out.exists()
    assert len(summary["train_shards"]) == 1
    assert len(summary["val_shards"]) == 1

    cfg = ModelConfig(
        vocab_size=max(summary["vocab_size"], 49152),
        max_seq_len=64,
        d_model=64,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        d_ctx=32,
        d_sym=32,
        n_sym_slots=4,
        n_sym_iters=2,
        cross_attn_layers=(1, 3),
    )

    train_shards = [Path(p) for p in summary["train_shards"]]
    val_shards = [Path(p) for p in summary["val_shards"]]

    # Run steps 0..1 with grad checkpointing + bf16 AMP
    res1 = train_resumable(
        cfg=cfg,
        train_shards=train_shards,
        val_shards=val_shards,
        checkpoint_dir=ckpt_dir,
        stage="C",
        total_steps=2,
        grad_accum_steps=2,
        amp_dtype="bf16",
        grad_checkpoint=True,
    )
    assert len(res1["history"]) == 2
    assert res1["history"][-1]["val_L_LM"] is not None

    # Resume from step 1 -> run steps 2..3
    res2 = train_resumable(
        cfg=cfg,
        train_shards=train_shards,
        val_shards=val_shards,
        checkpoint_dir=ckpt_dir,
        stage="C",
        total_steps=4,
        resume_path=Path(res1["last_checkpoint"]),
    )
    assert [h["step"] for h in res2["history"]] == [2, 3]


def test_repair_pair_generator_on_seed_oop() -> None:
    pairs = generate_repair_pairs_for_project(ROOT / "benchmarks" / "seed_v0" / "tasks" / "oop_02_plugin_pipeline")
    assert len(pairs) >= 2
    routes = {p["repair_route"] for p in pairs}
    assert "DECODER_PATCH" in routes
    assert "DEP_GRAPH_FIX" in routes
    for p in pairs:
        assert "error:" in p["diagnostics"].lower() or "cmake" in p["diagnostics"].lower()
