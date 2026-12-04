"""CPU forward-pass and parameter-count tests for v1 CompilerAwareCodeModel."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from architecture import CONTROL_TOKENS, CompilerAwareCodeModel, ModelConfig  # noqa: E402


def test_v1_small_parameter_count() -> None:
    cfg = ModelConfig.v1_small()
    with torch.device("meta"):
        model = CompilerAwareCodeModel(cfg)
    params = model.count_parameters(unique_only=True)
    # Spec target: ~370M
    assert 300_000_000 <= params <= 450_000_000, f"Unexpected v1-Small param count: {params:,}"


def test_v1_base_parameter_count() -> None:
    cfg = ModelConfig.v1_base()
    with torch.device("meta"):
        model = CompilerAwareCodeModel(cfg)
    params = model.count_parameters(unique_only=True)
    # Spec target: ~870M
    assert 750_000_000 <= params <= 1_000_000_000, f"Unexpected v1-Base param count: {params:,}"


def test_cpu_forward_pass_with_compiler_and_aux() -> None:
    # Small scaled-down config for fast CPU unit test of full forward graph
    cfg = ModelConfig(
        vocab_size=512,
        max_seq_len=128,
        d_model=64,
        n_layers=6,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        d_ctx=32,
        d_sym=32,
        n_sym_slots=8,
        n_sym_iters=2,
        cross_attn_layers=(2, 5),
    )
    model = CompilerAwareCodeModel(cfg)
    model.eval()

    B, T, N = 2, 16, 10
    input_ids = torch.randint(0, cfg.vocab_size, (B, T))
    node_kinds = torch.randint(0, cfg.n_node_kinds, (B, N))
    node_status = torch.randint(0, cfg.n_status_kinds, (B, N))
    node_name_emb = torch.randn(B, N, cfg.d_model)
    lang_ext_feats = torch.randn(B, N, cfg.n_lang_ext_feats)
    edge_types = torch.randint(0, cfg.n_edge_kinds, (B, N, N))

    with torch.no_grad():
        out = model(
            input_ids=input_ids,
            node_kinds=node_kinds,
            node_status=node_status,
            node_name_emb=node_name_emb,
            lang_ext_feats=lang_ext_feats,
            edge_types=edge_types,
            return_aux=True,
        )

    assert out["logits"].shape == (B, T, cfg.vocab_size)
    assert out["epistemic_logits"].shape == (B, cfg.n_sym_slots, 4)
    assert out["type_logits"].shape == (B, T, cfg.n_type_cats)
    assert out["ast_role_logits"].shape == (B, T, cfg.n_ast_roles)
    assert out["diag_risk_logits"].shape == (B, T, cfg.n_diag_cats)
    assert out["failure_route_logits"].shape == (B, cfg.n_failure_routes)
    assert out["symbol_pointer_logits"].shape == (B, T, N)
    assert len(CONTROL_TOKENS) == 26
