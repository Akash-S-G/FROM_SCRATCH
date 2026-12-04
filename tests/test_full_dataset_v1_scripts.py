"""Tests for Full Dataset v1 scripts: build_stage_a_shards, stage_bc layout, trainer, and dataset card."""

from __future__ import annotations

import sys
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data_pipeline"))
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "training"))

from architecture import ModelConfig  # noqa: E402
from build_full_dataset_v1 import write_full_dataset_card  # noqa: E402
from build_stage_a_shards import shard_text_stream  # noqa: E402
from train_stage_abc import train_resumable  # noqa: E402


def test_stage_a_resumable_sharding_and_recursive_trainer(tmp_path: Path) -> None:
    tok = Tokenizer.from_file(str(ROOT / "tokenizer" / "cpp20_bpe.json"))
    nl_dir = tmp_path / "shards" / "stage_a_nl"

    sample_docs = [
        f"In C++20, RAII and std::unique_ptr ensure deterministic resource cleanup in service {i}. " * 4
        for i in range(40)
    ]
    # Run 1: partial budget
    res1 = shard_text_stream(
        iter(sample_docs[:20]),
        tokenizer=tok,
        out_dir=nl_dir,
        token_budget=500,
        tokens_per_shard=250,
        seq_len=32,
        source_tag="fineweb-edu",
    )
    assert res1["train_shards"] >= 1

    # Run 2: resume from existing shards with higher budget
    res2 = shard_text_stream(
        iter(sample_docs[20:]),
        tokenizer=tok,
        out_dir=nl_dir,
        token_budget=1200,
        tokens_per_shard=250,
        seq_len=32,
        source_tag="fineweb-edu",
    )
    assert res2["train_tokens"] > res1["train_tokens"]
    assert res2["train_shards"] >= res1["train_shards"]

    # Verify train_stage_abc.py loads Stage A shards (without node_kinds) cleanly
    cfg = ModelConfig(
        vocab_size=49152,
        max_seq_len=64,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        d_ctx=32,
        d_sym=32,
        n_sym_slots=4,
        n_sym_iters=2,
        cross_attn_layers=(1,),
    )
    train_shards = sorted(nl_dir.rglob("train_shard_*.pt*"))
    val_shards = sorted(nl_dir.rglob("val_shard_*.pt*"))
    tr = train_resumable(
        cfg=cfg,
        train_shards=train_shards,
        val_shards=val_shards,
        checkpoint_dir=tmp_path / "ckpts",
        stage="A",
        total_steps=2,
    )
    assert len(tr["history"]) == 2

    # Verify FULL_DATASET_V1_CARD.md generation
    card = write_full_dataset_card(
        shards_root=tmp_path / "shards",
        card_out=tmp_path / "FULL_DATASET_V1_CARD.md",
        stage_a_summary={"stage_a_nl": res2, "stage_a_code": {}},
        stage_bc_summary={"total_repos": 0, "train_tokens": 0, "val_tokens": 0},
        synthetic_summary={"accepted_count": 0},
        blocked_hashes_count=20,
    )
    assert card.exists()
    assert "Total Tokens" in card.read_text(encoding="utf-8")
