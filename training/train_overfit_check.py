#!/usr/bin/env python3
"""Stage A-C Overfit Sanity Trainer on the 5 seed C++20 OOP traces."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "data_pipeline"))
sys.path.insert(0, str(ROOT / "tokenizer"))

from architecture import CompilerAwareCodeModel, ModelConfig  # noqa: E402
from graph_to_tensor import PROJECT_OOP_SLOTS, collate_graph_batch  # noqa: E402
from repo_to_oop_trace import convert_repo_to_oop_trace  # noqa: E402
from train_bpe import collect_repo_texts, train_cpp20_bpe_tokenizer  # noqa: E402


def _build_training_examples(tasks_root: Path, seq_len: int = 96) -> tuple[list[dict[str, Any]], int]:
    projects = sorted([p for p in tasks_root.iterdir() if p.is_dir() and (p / "CMakeLists.txt").exists()])
    tok = train_cpp20_bpe_tokenizer(collect_repo_texts([tasks_root]), vocab_size=49152, min_frequency=2)
    examples: list[dict[str, Any]] = []
    for proj in projects:
        shard = convert_repo_to_oop_trace(proj, tokenizer=tok, checkpoints_per_cpp=1)
        ids = shard["token_ids"][: seq_len + 1]
        if len(ids) < 8:
            continue
        ckpt = shard["checkpoints"][0]
        examples.append(
            {
                "project_id": shard["project_id"],
                "input_ids": ids[:-1],
                "target_ids": ids[1:],
                "project_oop_graph": shard["project_oop_graph"],
                "local_tu_graph_t": ckpt["local_tu_graph_t"],
                "aux_labels_t": ckpt["aux_labels_t"],
            }
        )
    return examples, tok.get_vocab_size()


def run_overfit_check(
    tasks_root: Path | None = None,
    stage_ab_steps: int = 8,
    stage_c_steps: int = 16,
    ctx_dropout_prob: float = 0.25,
    seed: int = 42,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    root = tasks_root or (ROOT / "benchmarks" / "seed_v0" / "tasks")
    examples, actual_vocab = _build_training_examples(root, seq_len=64)
    assert len(examples) >= 5, f"Expected >= 5 seed OOP examples, got {len(examples)}"

    # Pad sequences to uniform length
    max_t = max(len(ex["input_ids"]) for ex in examples)
    B = len(examples)
    input_ids = torch.zeros((B, max_t), dtype=torch.long)
    target_ids = torch.full((B, max_t), -100, dtype=torch.long)
    for i, ex in enumerate(examples):
        t = len(ex["input_ids"])
        input_ids[i, :t] = torch.tensor(ex["input_ids"], dtype=torch.long)
        target_ids[i, :t] = torch.tensor(ex["target_ids"], dtype=torch.long)

    cfg = ModelConfig(
        vocab_size=max(actual_vocab, 49152),
        max_seq_len=128,
        d_model=128,
        n_layers=6,
        n_heads=4,
        n_kv_heads=2,
        d_ff=256,
        d_ctx=64,
        d_sym=64,
        n_sym_slots=8,
        n_sym_iters=2,
        cross_attn_layers=(2, 5),
    )

    graph_batch = collate_graph_batch(
        [ex["local_tu_graph_t"] for ex in examples],
        d_model=cfg.d_model,
        project_oop_graphs=[ex["project_oop_graph"] for ex in examples],
    )
    type_targets = torch.tensor([ex["aux_labels_t"]["type_category_id"] for ex in examples], dtype=torch.long)
    ast_targets = torch.tensor([ex["aux_labels_t"]["ast_role_id"] for ex in examples], dtype=torch.long)
    diag_targets = torch.tensor([ex["aux_labels_t"]["diag_risk_id"] for ex in examples], dtype=torch.long)
    ptr_targets = torch.tensor(
        [min(PROJECT_OOP_SLOTS + ex["aux_labels_t"]["target_decl_idx"], 255) for ex in examples],
        dtype=torch.long,
    )

    model = CompilerAwareCodeModel(cfg)
    model.train()

    # --- Stage A/B: Decoder-only LM training (gamma=0 frozen) ---
    for name, p in model.named_parameters():
        if any(k in name for k in ("ctx_encoder", "sym_core", "cross_attn", "type_head", "ast_role_head", "ptr_proj", "diag_risk_head", "failure_router_head")):
            p.requires_grad_(False)

    opt_ab = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-3)
    ab_losses: list[float] = []
    for step in range(stage_ab_steps):
        opt_ab.zero_grad()
        out = model(input_ids=input_ids)
        loss_lm = F.cross_entropy(out["logits"].view(-1, cfg.vocab_size), target_ids.view(-1), ignore_index=-100)
        loss_lm.backward()
        opt_ab.step()
        ab_losses.append(float(loss_lm.item()))

    # --- Stage C: Unfreeze compiler + symbolic + aux heads with 25% compiler-context dropout ---
    for p in model.parameters():
        p.requires_grad_(True)

    opt_c = torch.optim.AdamW(model.parameters(), lr=2e-3)
    stage_c_logs: list[dict[str, Any]] = []

    for step in range(stage_c_steps):
        opt_c.zero_grad()
        drop_ctx = (step > 0) and (torch.rand(1).item() < ctx_dropout_prob)
        if drop_ctx:
            out = model(input_ids=input_ids, return_aux=True)
        else:
            out = model(
                input_ids=input_ids,
                node_kinds=graph_batch["node_kinds"],
                node_status=graph_batch["node_status"],
                node_name_emb=graph_batch["node_name_emb"],
                lang_ext_feats=graph_batch["lang_ext_feats"],
                edge_types=graph_batch["edge_types"],
                node_pad_mask=graph_batch["node_mask"],
                return_aux=True,
            )

        l_lm = F.cross_entropy(out["logits"].view(-1, cfg.vocab_size), target_ids.view(-1), ignore_index=-100)
        l_type = F.cross_entropy(out["type_logits"][:, -1, :], type_targets)
        l_ast = F.cross_entropy(out["ast_role_logits"][:, -1, :], ast_targets)
        l_diag = F.cross_entropy(out["diag_risk_logits"][:, -1, :], diag_targets)
        if "symbol_pointer_logits" in out:
            l_ptr = F.cross_entropy(out["symbol_pointer_logits"][:, -1, :], ptr_targets)
        else:
            l_ptr = torch.zeros(1, dtype=torch.float32).squeeze()

        total_loss = l_lm + 0.1 * (l_type + l_ast + l_ptr + l_diag)
        total_loss.backward()
        opt_c.step()

        gammas = {
            f"layer_{idx}": round(float(blk.cross_attn.gamma.abs().item()), 6)
            for idx, blk in enumerate(model.blocks)
            if blk.cross_attn is not None
        }
        entry = {
            "step": step,
            "ctx_dropped": drop_ctx,
            "L_LM": round(float(l_lm.item()), 4),
            "L_type": round(float(l_type.item()), 4),
            "L_AST": round(float(l_ast.item()), 4),
            "L_ptr": round(float(l_ptr.item()), 4),
            "L_diag": round(float(l_diag.item()), 4),
            "abs_gamma": gammas,
        }
        stage_c_logs.append(entry)

    return {
        "num_examples": B,
        "stage_ab_initial_lm": ab_losses[0],
        "stage_ab_final_lm": ab_losses[-1],
        "stage_c_initial": stage_c_logs[0],
        "stage_c_final": stage_c_logs[-1],
        "stage_c_logs": stage_c_logs,
    }


def main() -> int:
    res = run_overfit_check()
    print(
        f"Stage A/B L_LM: {res['stage_ab_initial_lm']:.4f} -> {res['stage_ab_final_lm']:.4f}\n"
        f"Stage C step 0 : {res['stage_c_initial']}\n"
        f"Stage C final  : {res['stage_c_final']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
