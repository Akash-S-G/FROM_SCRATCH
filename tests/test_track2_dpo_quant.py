"""Tests for Stage D DPO trainer (training/train_dpo.py) and CPU quantization (deployment/quantize_cpu.py)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data_pipeline"))
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "deployment"))

from architecture import CompilerAwareCodeModel, ModelConfig  # noqa: E402
from import_synthetic import import_synthetic_jsonl  # noqa: E402
from quantize_cpu import WeightOnlyQuantLinear, benchmark_and_save_quantized  # noqa: E402
from train_dpo import load_dpo_pairs, train_dpo  # noqa: E402


def _tiny_cfg() -> ModelConfig:
    return ModelConfig(
        vocab_size=49152,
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


def test_stage_d_dpo_training_and_resume(tmp_path: Path) -> None:
    jsonl = tmp_path / "dpo.jsonl"
    syn_dir = tmp_path / "synthetic"
    ckpt_dir = tmp_path / "dpo_ckpts"

    pairs = [
        {
            "record_id": "dpo-1",
            "synthetic_type": "dpo_pairs",
            "prompt": "Design a C++20 user repository",
            "chosen": "<|oop_arch|> IUserRepository + unique_ptr RAII\n<|headers|> class IUserRepository {};",
            "rejected": "<|oop_arch|> GlobalUserManager raw new/delete\n<|headers|> struct GlobalUserManager {};",
        },
        {
            "record_id": "dpo-2",
            "synthetic_type": "dpo_pairs",
            "prompt": "Design a C++20 cache eviction policy",
            "chosen": "<|oop_arch|> IEvictionPolicy + LruPolicy\n<|headers|> class IEvictionPolicy {};",
            "rejected": "<|oop_arch|> MonolithicCache with circular includes\n<|headers|> class MonolithicCache {};",
        },
    ]
    jsonl.write_text("\n".join(json.dumps(r) for r in pairs) + "\n", encoding="utf-8")
    imp = import_synthetic_jsonl([jsonl], out_dir=syn_dir)
    assert imp["accepted_count"] == 2

    tok = Tokenizer.from_file(str(ROOT / "tokenizer" / "cpp20_bpe.json"))
    batch = load_dpo_pairs(syn_dir, tok, max_seq_len=64)
    cfg = _tiny_cfg()

    res1 = train_dpo(
        cfg=cfg,
        batch=batch,
        checkpoint_dir=ckpt_dir,
        beta=0.1,
        sft_anchor_weight=0.1,
        steps=3,
        amp_dtype="bf16",
        grad_checkpoint=True,
    )
    res2 = train_dpo(
        cfg=cfg,
        batch=batch,
        checkpoint_dir=ckpt_dir,
        beta=0.1,
        sft_anchor_weight=0.1,
        steps=6,
        resume_path=Path(res1["last_checkpoint"]),
    )
    assert [h["step"] for h in res2["history"]] == [3, 4, 5]
    assert res2["history"][-1]["reward_margin"] > res1["history"][0]["reward_margin"]
    assert res2["history"][-1]["dpo_loss"] < res1["history"][0]["dpo_loss"]


def test_cpu_weight_only_int8_and_int4_quantization(tmp_path: Path) -> None:
    cfg = _tiny_cfg()
    model = CompilerAwareCodeModel(cfg)

    rep8 = benchmark_and_save_quantized(model, tmp_path / "model_int8.pt", bits=8)
    assert rep8["quant_size_mb"] < rep8["fp32_size_mb"]
    assert rep8["logit_cosine_similarity"] >= 0.98

    rep4 = benchmark_and_save_quantized(model, tmp_path / "model_int4.pt", bits=4)
    assert rep4["quant_size_mb"] < rep8["quant_size_mb"]
    assert rep4["logit_cosine_similarity"] >= 0.90

    # Verify non-DecoderBlock modules stayed in FP32
    assert model.ctx_encoder.name_proj.weight.dtype == torch.float32
    assert model.sym_core.epistemic_head.weight.dtype == torch.float32
    assert model.blocks[1].cross_attn.gamma.dtype == torch.float32
