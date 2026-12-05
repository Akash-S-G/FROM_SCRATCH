#!/usr/bin/env python3
"""Resumable Stage A/B/C trainer for CompilerAwareCodeModel.

Supports:
- AMP (none / bf16 / fp16)
- Gradient checkpointing over DecoderBlocks
- Gradient accumulation
- AdamW + linear warmup + cosine LR decay
- Resumable checkpoints (model, optimizer, scheduler, stage, global_step)
- Validation L_LM and per-layer |gamma| logging
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "data_pipeline"))

from architecture import CompilerAwareCodeModel, ModelConfig  # noqa: E402
from graph_to_tensor import N_MAX_NODES, PROJECT_OOP_SLOTS, collate_graph_batch  # noqa: E402
from shard_io import load_zst_pt  # noqa: E402


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float = 1e-5) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def load_shard_batch(shard_paths: list[Path], d_model: int, max_seq_len: int = 128) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for sp in shard_paths:
        records.extend(load_zst_pt(sp))
    if not records:
        raise ValueError("No records found in shards")

    B = len(records)
    seqs = [
        (r["token_ids"].tolist() if isinstance(r["token_ids"], torch.Tensor) else r["token_ids"])[: max_seq_len + 1]
        for r in records
    ]
    max_t = max(2, max(len(s) for s in seqs) - 1)
    input_ids = torch.zeros((B, max_t), dtype=torch.long)
    target_ids = torch.full((B, max_t), -100, dtype=torch.long)

    is_compact = "node_kinds" in records[0] and isinstance(records[0]["node_kinds"], torch.Tensor)
    type_targets = []
    ast_targets = []
    diag_targets = []
    ptr_targets = []

    if is_compact:
        node_kinds = torch.zeros((B, N_MAX_NODES), dtype=torch.long)
        node_status = torch.zeros((B, N_MAX_NODES), dtype=torch.long)
        node_name_emb = torch.zeros((B, N_MAX_NODES, d_model), dtype=torch.float32)
        lang_ext_feats = torch.zeros((B, N_MAX_NODES, 32), dtype=torch.float32)
        edge_types = torch.zeros((B, N_MAX_NODES, N_MAX_NODES), dtype=torch.long)
        node_mask = torch.ones((B, N_MAX_NODES), dtype=torch.bool)

        for i, r in enumerate(records):
            s = seqs[i]
            t = len(s) - 1
            if t > 0:
                input_ids[i, :t] = torch.tensor(s[:-1], dtype=torch.long)
                target_ids[i, :t] = torch.tensor(s[1:], dtype=torch.long)
            if "node_kinds" in r:
                node_kinds[i] = r["node_kinds"].long()
                node_status[i] = r["node_status"].long()
                lang_ext_feats[i] = r["lang_ext_feats"].float()
                node_mask[i] = r["node_mask"]
                coo = r["edges_coo"].long()
                if coo.numel() > 0:
                    edge_types[i, coo[:, 0], coo[:, 1]] = coo[:, 2]
                aux = r["aux_labels"].tolist()
                type_targets.append(aux[0])
                ast_targets.append(aux[1])
                diag_targets.append(aux[2])
                ptr_targets.append(min(PROJECT_OOP_SLOTS + aux[4], 255))
            else:
                type_targets.append(0)
                ast_targets.append(0)
                diag_targets.append(0)
                ptr_targets.append(PROJECT_OOP_SLOTS)

        graph = {
            "node_kinds": node_kinds,
            "node_status": node_status,
            "node_name_emb": node_name_emb,
            "lang_ext_feats": lang_ext_feats,
            "edge_types": edge_types,
            "node_mask": node_mask,
        }
    else:
        ckpts = []
        proj_graphs = []
        for i, r in enumerate(records):
            s = seqs[i]
            t = len(s) - 1
            if t > 0:
                input_ids[i, :t] = torch.tensor(s[:-1], dtype=torch.long)
                target_ids[i, :t] = torch.tensor(s[1:], dtype=torch.long)
            ckpt = r["checkpoints"][0] if r.get("checkpoints") else {"local_tu_graph_t": {}, "aux_labels_t": {}}
            ckpts.append(ckpt["local_tu_graph_t"])
            proj_graphs.append(r.get("project_oop_graph"))
            aux = ckpt.get("aux_labels_t", {})
            type_targets.append(aux.get("type_category_id", 0))
            ast_targets.append(aux.get("ast_role_id", 0))
            diag_targets.append(aux.get("diag_risk_id", 0))
            ptr_targets.append(min(PROJECT_OOP_SLOTS + aux.get("target_decl_idx", 0), 255))

        graph = collate_graph_batch(ckpts, d_model=d_model, project_oop_graphs=proj_graphs)

    return {
        "input_ids": input_ids,
        "target_ids": target_ids,
        "graph": graph,
        "type_targets": torch.tensor(type_targets, dtype=torch.long),
        "ast_targets": torch.tensor(ast_targets, dtype=torch.long),
        "diag_targets": torch.tensor(diag_targets, dtype=torch.long),
        "ptr_targets": torch.tensor(ptr_targets, dtype=torch.long),
    }


def _forward_with_optional_ckpt(
    model: CompilerAwareCodeModel,
    batch: dict[str, Any],
    use_compiler: bool,
    use_grad_checkpoint: bool,
    return_aux: bool,
) -> dict[str, torch.Tensor]:
    if not use_grad_checkpoint:
        if use_compiler:
            g = batch["graph"]
            return model(
                input_ids=batch["input_ids"],
                node_kinds=g["node_kinds"],
                node_status=g["node_status"],
                node_name_emb=g["node_name_emb"],
                lang_ext_feats=g["lang_ext_feats"],
                edge_types=g["edge_types"],
                node_pad_mask=g["node_mask"],
                return_aux=return_aux,
            )
        return model(input_ids=batch["input_ids"], return_aux=return_aux)

    # Manual block-level gradient checkpointing
    h_code = model.tok_emb(batch["input_ids"])
    h_intent = model.intent_proj(h_code)
    if use_compiler:
        g = batch["graph"]
        h_compiler = model.ctx_encoder(
            node_kinds=g["node_kinds"],
            node_status=g["node_status"],
            node_name_emb=g["node_name_emb"],
            lang_ext_feats=g["lang_ext_feats"],
            edge_types=g["edge_types"],
            node_pad_mask=g["node_mask"],
        )
        sym_in = torch.cat([h_intent, h_compiler], dim=1)
    else:
        h_compiler = None
        sym_in = h_intent

    h_sym, epistemic_logits = model.sym_core(sym_in)
    h_sym_mem = model.sym_to_mem(h_sym)
    h_mem = torch.cat([h_sym_mem, h_compiler], dim=1) if h_compiler is not None else h_sym_mem

    for blk in model.blocks:
        h_code = checkpoint(blk, h_code, h_mem, use_reentrant=False)

    h_final = model.final_norm(h_code)
    out: dict[str, torch.Tensor] = {
        "logits": model.lm_head(h_final),
        "epistemic_logits": epistemic_logits,
    }
    if return_aux:
        out["type_logits"] = model.type_head(h_final)
        out["ast_role_logits"] = model.ast_role_head(h_final)
        out["diag_risk_logits"] = model.diag_risk_head(h_final)
        if h_compiler is not None:
            out["symbol_pointer_logits"] = torch.matmul(
                model.ptr_proj(h_final), h_compiler.transpose(-2, -1)
            )
    return out


def _resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def _slice_and_move_batch(batch: dict[str, Any], indices: torch.Tensor, device: str) -> dict[str, Any]:
    return {
        "input_ids": batch["input_ids"][indices].to(device),
        "target_ids": batch["target_ids"][indices].to(device),
        "graph": {k: v[indices].to(device) for k, v in batch["graph"].items()},
        "type_targets": batch["type_targets"][indices].to(device),
        "ast_targets": batch["ast_targets"][indices].to(device),
        "diag_targets": batch["diag_targets"][indices].to(device),
        "ptr_targets": batch["ptr_targets"][indices].to(device),
    }


def train_resumable(
    cfg: ModelConfig,
    train_shards: list[Path],
    val_shards: list[Path],
    checkpoint_dir: Path,
    stage: str = "C",
    total_steps: int = 10,
    warmup_steps: int = 2,
    grad_accum_steps: int = 1,
    lr: float = 1e-3,
    amp_dtype: str = "none",
    grad_checkpoint: bool = False,
    ctx_dropout_prob: float = 0.25,
    init_checkpoint: Path | None = None,
    resume_path: Path | None = None,
    save_every: int = 100,
    keep_last_k: int = 1,
    micro_batch_size: int = 2,
    seq_len: int | None = None,
    device: str = "auto",
) -> dict[str, Any]:
    device = _resolve_device(device)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model = CompilerAwareCodeModel(cfg).to(device)
    if init_checkpoint is not None and init_checkpoint.exists():
        ickpt = torch.load(init_checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(ickpt["model_state"])
        del ickpt
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    if stage in ("A", "B"):
        for name, p in model.named_parameters():
            if any(
                k in name
                for k in (
                    "ctx_encoder",
                    "sym_core",
                    "cross_attn",
                    "type_head",
                    "ast_role_head",
                    "ptr_proj",
                    "diag_risk_head",
                    "failure_router_head",
                )
            ):
                p.requires_grad_(False)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    start_step = 0
    if resume_path is not None and resume_path.exists():
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_step = int(ckpt["step"]) + 1
        del ckpt
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    effective_seq_len = min(cfg.max_seq_len, seq_len) if seq_len is not None else cfg.max_seq_len
    train_batch = load_shard_batch(train_shards, d_model=cfg.d_model, max_seq_len=effective_seq_len)
    val_batch = load_shard_batch(val_shards, d_model=cfg.d_model, max_seq_len=effective_seq_len) if val_shards else None

    use_amp = amp_dtype in ("bf16", "fp16")
    torch_dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == "fp16" and device.startswith("cuda")))

    history: list[dict[str, Any]] = []
    log_path = checkpoint_dir / "train_log.jsonl"
    log_every = max(1, total_steps // 20)
    best_val: float | None = None
    best_ckpt: str | None = None

    for step in range(start_step, total_steps):
        cur_lr = _cosine_lr(step, total_steps, warmup_steps, lr)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        model.train()
        optimizer.zero_grad()
        step_loss = 0.0
        n_train = train_batch["input_ids"].size(0)
        mb = min(micro_batch_size, n_train)
        for _ in range(grad_accum_steps):
            idx = torch.randint(0, n_train, (mb,))
            sub = _slice_and_move_batch(train_batch, idx, device)
            use_compiler = (stage == "C") and (torch.rand(1).item() >= ctx_dropout_prob)
            amp_ctx = (
                torch.autocast(device_type="cpu" if device == "cpu" else "cuda", dtype=torch_dtype)
                if use_amp
                else contextlib.nullcontext()
            )
            with amp_ctx:
                out = _forward_with_optional_ckpt(
                    model, sub, use_compiler=use_compiler, use_grad_checkpoint=grad_checkpoint, return_aux=(stage == "C")
                )
                l_lm = F.cross_entropy(
                    out["logits"].view(-1, cfg.vocab_size), sub["target_ids"].view(-1), ignore_index=-100
                )
                loss = l_lm
                if stage == "C":
                    l_type = F.cross_entropy(out["type_logits"][:, -1, :], sub["type_targets"])
                    l_ast = F.cross_entropy(out["ast_role_logits"][:, -1, :], sub["ast_targets"])
                    l_diag = F.cross_entropy(out["diag_risk_logits"][:, -1, :], sub["diag_targets"])
                    loss = l_lm + 0.1 * (l_type + l_ast + l_diag)
                    if "symbol_pointer_logits" in out:
                        l_ptr = F.cross_entropy(out["symbol_pointer_logits"][:, -1, :], sub["ptr_targets"])
                        loss = loss + 0.1 * l_ptr
                loss = loss / float(grad_accum_steps)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            step_loss += float(loss.item())
            del out, sub, loss, l_lm

        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        val_lm = None
        if val_batch is not None:
            model.eval()
            with torch.no_grad():
                n_val = val_batch["input_ids"].size(0)
                v_idx = torch.arange(0, min(micro_batch_size, n_val))
                v_sub = _slice_and_move_batch(val_batch, v_idx, device)
                v_amp = (
                    torch.autocast(device_type="cpu" if device == "cpu" else "cuda", dtype=torch_dtype)
                    if use_amp
                    else contextlib.nullcontext()
                )
                with v_amp:
                    v_out = _forward_with_optional_ckpt(
                        model, v_sub, use_compiler=(stage == "C"), use_grad_checkpoint=False, return_aux=False
                    )
                    val_lm = round(
                        float(
                            F.cross_entropy(
                                v_out["logits"].view(-1, cfg.vocab_size),
                                v_sub["target_ids"].view(-1),
                                ignore_index=-100,
                            ).item()
                        ),
                        4,
                    )
                del v_out, v_sub

        gammas = {
            f"layer_{idx}": round(float(blk.cross_attn.gamma.abs().item()), 6)
            for idx, blk in enumerate(model.blocks)
            if blk.cross_attn is not None
        }
        row = {
            "step": step,
            "stage": stage,
            "device": device,
            "lr": round(cur_lr, 6),
            "train_loss": round(step_loss, 4),
            "val_L_LM": val_lm,
            "abs_gamma": gammas,
        }
        history.append(row)
        with log_path.open("a", encoding="utf-8") as lfh:
            lfh.write(json.dumps(row) + "\n")
        if step == start_step or (step + 1) % log_every == 0 or step == total_steps - 1:
            print(f"[Stage {stage} | {step + 1}/{total_steps} | {device}] loss={row['train_loss']} val={val_lm} |gamma|={gammas}", flush=True)

        if (step + 1) % save_every == 0 or step == total_steps - 1:
            ckpt_payload = {
                "step": step,
                "stage": stage,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
            }
            tmp_file = checkpoint_dir / "latest.tmp.pt"
            latest_file = checkpoint_dir / "latest.pt"
            torch.save(ckpt_payload, tmp_file)
            tmp_file.replace(latest_file)
            for old in checkpoint_dir.glob(f"stage_{stage}_step_*.pt"):
                old.unlink(missing_ok=True)
            if val_lm is not None and (best_val is None or val_lm < best_val):
                best_val = val_lm
                best_ckpt = str(latest_file)
            (checkpoint_dir / "checkpoint_manifest.json").write_text(
                json.dumps(
                    {
                        "stage": stage,
                        "last_step": step,
                        "latest_checkpoint": str(latest_file),
                        "best_val_L_LM": best_val,
                        "best_checkpoint": best_ckpt,
                        "log_file": str(log_path),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

    return {"history": history, "last_checkpoint": str(checkpoint_dir / "latest.pt")}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resumable Stage A/B/C trainer")
    parser.add_argument("--shards-dir", default="data/shards")
    parser.add_argument("--checkpoint-dir", default="training/checkpoints")
    parser.add_argument("--stage", choices=["A", "B", "C"], default="C")
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--amp", choices=["none", "bf16", "fp16"], default="none")
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--init-checkpoint", default=None)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args(argv)

    sdir = Path(args.shards_dir)
    train_shards = sorted(sdir.rglob("train_shard_*.pt*"))
    val_shards = sorted(sdir.rglob("val_shard_*.pt*"))
    res = train_resumable(
        cfg=ModelConfig.v1_small(),
        train_shards=train_shards,
        val_shards=val_shards,
        checkpoint_dir=Path(args.checkpoint_dir),
        stage=args.stage,
        total_steps=args.steps,
        grad_accum_steps=args.grad_accum,
        amp_dtype=args.amp,
        grad_checkpoint=args.grad_checkpoint,
        micro_batch_size=args.batch_size,
        seq_len=args.seq_len,
        init_checkpoint=Path(args.init_checkpoint) if args.init_checkpoint else None,
        resume_path=Path(args.resume) if args.resume else None,
    )
    last = res["history"][-1] if res["history"] else {}
    print(f"Done Stage {args.stage}: {len(res['history'])} steps | last={last} | ckpt={res['last_checkpoint']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
