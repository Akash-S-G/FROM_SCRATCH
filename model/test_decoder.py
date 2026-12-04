"""Tests for Tier-1 compiler logit guard, JSON-to-tensor graph adapter, and Tier-2 decoder loop."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "tools" / "cpp_context_extractor"))

from architecture import CompilerAwareCodeModel, ModelConfig  # noqa: E402
from decoder import CompilerAwareDecoder  # noqa: E402
from extract_context import PersistentPrefixExtractor  # noqa: E402
from graph_adapter import context_json_to_tensors  # noqa: E402
from tier1_guard import Tier1CompilerGuard  # noqa: E402


def test_tier1_phase_switching_and_delimiter_mask() -> None:
    vocab = {0: "<|design|>", 1: "<|code|>", 2: "{", 3: "}", 4: "my_var", 5: "_var", 6: "my"}
    guard = Tier1CompilerGuard(vocab, vocab_size=len(vocab), alpha=5.0)

    # In <|design|> phase, '}' is NOT masked
    guard.step_token_text("<|design|>")
    logits = torch.zeros(len(vocab))
    guarded = guard.apply_logit_guard(logits)
    assert guarded[3].item() == 0.0

    # Enter <|code|> phase with brace_depth == 0 -> '}' MUST be masked
    guard.step_token_text("<|code|>")
    guarded = guard.apply_logit_guard(logits)
    assert guarded[3].item() < -1e6

    # Open '{' -> brace_depth == 1 -> '}' is allowed again
    assert guard.step_token_text("{") is True  # '{' is a Tier-2 checkpoint
    guarded = guard.apply_logit_guard(logits)
    assert guarded[3].item() == 0.0

    # Sync symbol 'my_var' and type prefix 'my' -> '_var' continuation gets boosted
    guard.sync_symbols(["my_var"])
    guard.step_token_text("my")
    guarded = guard.apply_logit_guard(logits)
    assert guarded[5].item() == 5.0


def test_graph_adapter_and_end_to_end_decoder_with_clang() -> None:
    cfg = ModelConfig(
        vocab_size=32,
        max_seq_len=64,
        d_model=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_ff=64,
        d_ctx=16,
        d_sym=16,
        n_sym_slots=4,
        n_sym_iters=2,
        cross_attn_layers=(1,),
    )
    model = CompilerAwareCodeModel(cfg)
    id_to_token = {
        0: "<|task|>",
        1: "<|code|>",
        2: "int ",
        3: "helper_fn",
        4: "() { ",
        5: "return ",
        6: "42;",
        7: " }",
        8: ";",
    }

    with PersistentPrefixExtractor() as ext:
        def tier2_fn(prefix_bytes: bytes) -> dict:
            return ext.extract_bytes(prefix_bytes, boundary=len(prefix_bytes), virtual_filename="gen.cpp")

        # Verify graph adapter directly on a partial C++20 prefix
        sample_env = tier2_fn(b"int helper_fn() { int val = 1;")
        tensors, syms = context_json_to_tensors(sample_env, cfg)
        assert "helper_fn" in syms
        assert "val" in syms
        assert tensors["node_kinds"].shape[1] <= 256

        decoder = CompilerAwareDecoder(model, id_to_token=id_to_token, tier2_extractor=tier2_fn)
        # Prompt ends after `int helper_fn() { ` -> triggers initial Tier-2 checkpoint
        prompt = torch.tensor([[0, 1, 2, 3, 4]], dtype=torch.long)
        out_ids, stats = decoder.generate(prompt, max_new_tokens=4, temperature=0.0)

        assert out_ids.shape == (1, 9)
        assert stats["tier2_refreshes"] >= 1
        assert "helper_fn" in stats["synced_symbols"]
