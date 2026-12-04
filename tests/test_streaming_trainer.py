"""End-to-end test for StreamingCppDataset and train_streaming."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data_pipeline"))
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "tokenizer"))
sys.path.insert(0, str(ROOT / "training"))

from architecture import ModelConfig  # noqa: E402
from stream_dataset import StreamingCppDataset  # noqa: E402
from stream_trainer import train_streaming  # noqa: E402
from train_bpe import train_cpp20_bpe_tokenizer  # noqa: E402


def test_streaming_dataset_and_trainer(tmp_path: Path) -> None:
    tok_path = tmp_path / "tok.json"
    sample_texts = [
        "class ICache { public: virtual ~ICache() = default; virtual int get(int k) = 0; };\n",
        "cmake_minimum_required(VERSION 3.20)\nproject(demo LANGUAGES CXX)\n",
    ]
    tok = train_cpp20_bpe_tokenizer(sample_texts, vocab_size=512, min_frequency=1, save_path=tok_path)

    ds = StreamingCppDataset(
        tokenizer_path=tok_path,
        seq_len=16,
        local_shards_dir=None,
        custom_text_iter=iter(sample_texts * 4),
    )

    cfg = ModelConfig(
        vocab_size=tok.get_vocab_size(),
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
    res = train_streaming(
        cfg=cfg,
        dataset=ds,
        checkpoint_dir=tmp_path / "stream_ckpts",
        max_steps=4,
        batch_size=2,
        lr=3e-3,
    )
    assert len(res["history"]) == 4
    assert res["history"][-1]["loss"] < res["history"][0]["loss"]
    assert Path(res["last_checkpoint"]).exists()
