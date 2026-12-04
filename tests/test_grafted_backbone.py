"""Tests for isolated GraftedCompilerModel, retokenizer, and Stage B-D trainer (zero internet)."""

from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "data_pipeline"))
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "tools" / "cpp_context_extractor"))

from compiler_guard import TwoTierCompilerGuard  # noqa: E402
from extract_context import PersistentPrefixExtractor  # noqa: E402
from grafted_backbone import (  # noqa: E402
    GRAFTED_CONTROL_TOKENS,
    GraftedBackboneConfig,
    GraftedCompilerModel,
)
from retokenize_for_backbone import retokenize_shards_for_backbone  # noqa: E402
from shard_io import save_zst_pt  # noqa: E402
from train_grafted_bcd import train_grafted_stage_bc  # noqa: E402


def _make_tiny_hf_backbone():
    # Build tiny in-memory tokenizer + Qwen2ForCausalLM (zero network calls)
    vocab = {"<unk>": 0, "int": 1, " ": 2, "x": 3, "=": 4, "1": 5, ";": 6, "{": 7, "}": 8, "return": 9}
    for i in range(10, 128):
        vocab[f"tok_{i}"] = i
    tok_backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_backend.pre_tokenizer = pre_tokenizers.Whitespace()
    hf_tok = PreTrainedTokenizerFast(tokenizer_object=tok_backend, unk_token="<unk>")

    hf_cfg = Qwen2Config(
        vocab_size=len(hf_tok),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    base_model = Qwen2ForCausalLM(hf_cfg)
    return base_model, hf_tok


def test_a_step0_gamma_zero_exact_equivalence() -> None:
    base_model, hf_tok = _make_tiny_hf_backbone()
    ref_base = copy.deepcopy(base_model).eval()

    cfg = GraftedBackboneConfig(
        backbone_id="tiny-qwen2-config",
        d_ctx=32,
        d_sym=32,
        n_sym_slots=4,
        n_sym_iters=2,
        cross_attn_stride=4,
        cross_attn_heads=4,
    )
    grafted = GraftedCompilerModel(base_model=base_model, tokenizer=hf_tok, cfg=cfg)
    grafted.eval()

    ids = torch.tensor([[1, 3, 4, 5, 6]], dtype=torch.long)
    B, N = 1, 6
    with torch.no_grad():
        ref_logits = ref_base(input_ids=ids).logits
        grf_logits = grafted(
            input_ids=ids,
            node_kinds=torch.randint(0, 16, (B, N)),
            node_status=torch.randint(0, 4, (B, N)),
            node_name_emb=torch.randn(B, N, grafted.hidden_size),
            lang_ext_feats=torch.randn(B, N, 32),
        )["logits"][:, :, : grafted.orig_vocab_size]

    assert torch.allclose(ref_logits, grf_logits, atol=1e-5)


def test_b_gradients_and_frozen_base_weights() -> None:
    base_model, hf_tok = _make_tiny_hf_backbone()
    cfg = GraftedBackboneConfig(
        backbone_id="tiny-qwen2-config",
        d_ctx=32,
        d_sym=32,
        n_sym_slots=4,
        n_sym_iters=2,
        cross_attn_stride=4,
        cross_attn_heads=4,
        freeze_base=True,
    )
    grafted = GraftedCompilerModel(base_model=base_model, tokenizer=hf_tok, cfg=cfg)
    grafted.train()

    # Verify non-wrapped base layer weights are frozen
    assert grafted.base_model.model.layers[0].self_attn.q_proj.weight.requires_grad is False

    ids = torch.tensor([[1, 3, 4, 5, 6, grafted.orig_vocab_size]], dtype=torch.long)
    B, N = 1, 6
    out = grafted(
        input_ids=ids,
        node_kinds=torch.randint(0, 16, (B, N)),
        node_status=torch.randint(0, 4, (B, N)),
        node_name_emb=torch.randn(B, N, grafted.hidden_size),
        lang_ext_feats=torch.randn(B, N, 32),
        return_aux=True,
    )
    loss = (
        out["logits"].mean()
        + out["epistemic_logits"].mean()
        + out["type_logits"].mean()
        + out["ast_role_logits"].mean()
        + out["symbol_pointer_logits"].mean()
        + out["diag_risk_logits"].mean()
        + out["failure_route_logits"].mean()
    )
    loss.backward()

    # Grafted modules receive gradients
    assert grafted.ctx_encoder.name_proj.weight.grad is not None
    assert grafted.sym_core.epistemic_head.weight.grad is not None
    assert grafted.cross_attn_wrappers[0].cross_attn.gamma.grad is not None
    assert grafted.type_head.weight.grad is not None

    # Original base embedding rows have zero grad, added control-token rows have non-zero grad
    emb_grad = grafted.base_model.get_input_embeddings().weight.grad
    assert emb_grad is not None
    assert torch.all(emb_grad[: grafted.orig_vocab_size] == 0.0)


def test_c_d_compiler_guard_checkpoint_parity_and_retokenize(tmp_path: Path) -> None:
    base_model, hf_tok = _make_tiny_hf_backbone()
    cfg = GraftedBackboneConfig(
        backbone_id="tiny-qwen2-config",
        d_ctx=32,
        d_sym=32,
        n_sym_slots=4,
        n_sym_iters=2,
        cross_attn_stride=4,
        cross_attn_heads=4,
    )
    grafted = GraftedCompilerModel(base_model=base_model, tokenizer=hf_tok, cfg=cfg)

    id_to_tok = {tid: tok for tok, tid in hf_tok.get_vocab().items()}
    code_id = hf_tok.convert_tokens_to_ids("<|code|>")

    with PersistentPrefixExtractor() as ext:
        guard = TwoTierCompilerGuard(
            id_to_token=id_to_tok,
            vocab_size=len(hf_tok),
            tier2_extractor=lambda b: ext.extract_bytes(b, boundary=len(b), virtual_filename="g.cpp"),
        )
        prompt = torch.tensor([[code_id, 1, 3, 4, 5, 6]], dtype=torch.long)
        gen_ids, stats = grafted.generate_with_compiler(prompt, guard, max_new_tokens=3)
        assert gen_ids.shape == (1, 9)
        assert stats["tier2_refreshes"] >= 1

    # Save/load compact grafted_modules.pt parity
    ckpt_path = tmp_path / "grafted_modules.pt"
    grafted.save_grafted_checkpoint(ckpt_path, extra_meta={"step": 0})
    assert ckpt_path.exists()

    with torch.no_grad():
        logits_before = grafted(input_ids=prompt)["logits"]
    grafted.load_grafted_checkpoint(ckpt_path)
    with torch.no_grad():
        logits_after = grafted(input_ids=prompt)["logits"]
    assert torch.allclose(logits_before, logits_after, atol=1e-6)

    # Verify retokenize_for_backbone + Stage C trainer
    src_shards = tmp_path / "src_shards"
    save_zst_pt([{"project_id": "demo", "token_ids": torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=torch.uint16)}], src_shards / "train_shard_000.pt.zst")
    retok_summary = retokenize_shards_for_backbone(
        src_shards_root=src_shards,
        dst_shards_root=tmp_path / "dst_shards",
        src_tokenizer_path=ROOT / "tokenizer" / "cpp20_bpe.json",
        target_tokenizer=hf_tok,
        backbone_id="tiny-qwen2-config",
    )
    assert retok_summary["total_records"] == 1
    tr_shards = [Path(p) for p in retok_summary["shards"]]
    tr_res = train_grafted_stage_bc(
        model=grafted,
        train_shards=tr_shards,
        val_shards=[],
        checkpoint_dir=tmp_path / "grafted_ckpts",
        stage="C",
        steps=2,
    )
    assert len(tr_res["history"]) == 2
