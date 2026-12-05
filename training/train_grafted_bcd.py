#!/usr/bin/env python3
"""Resumable Stage B -> C -> D trainer for GraftedCompilerModel (skips Stage A).

- Stage B (gamma = 0 frozen): trains added control-token embeddings + optional replay.
- Stage C: trains ProgramContextEncoder, SymbolicReasoningCore, GatedCrossAttention, and aux heads
  with 25% compiler-context dropout.
- Stage D: precomputed-ref DPO on synthetic dpo_pairs (beta=0.1, 0.1 SFT anchor).
- Saves compact grafted_modules.pt + latest.pt + train_log.jsonl + checkpoint_manifest.json.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "data_pipeline"))
sys.path.insert(0, str(ROOT / "training"))

from grafted_backbone import GraftedBackboneConfig, GraftedCompilerModel  # noqa: E402
from train_dpo import load_dpo_pairs  # noqa: E402
from train_stage_abc import load_shard_batch  # noqa: E402


def _resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float = 1e-5) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = min(max(float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)), 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _set_stage_trainability(model: GraftedCompilerModel, stage: str) -> None:
    model.apply_freeze_policy(freeze_base=model.cfg.freeze_base, unfreeze_top_k=model.cfg.unfreeze_top_k)
    if stage == "B":
        # Keep gamma=0 frozen in Stage B; train added control-token embeddings + intent_proj
        for mod in (model.ctx_encoder, model.sym_core, model.sym_to_mem, model.type_head, model.ast_role_head, model.sym_ptr_q, model.diag_risk_head, model.failure_router):
            for p in mod.parameters():
                p.requires_grad_(False)
        for w in model.cross_attn_wrappers:
            for p in w.cross_attn.parameters():
                p.requires_grad_(False)


def train_grafted_stage_bc(
    model: GraftedCompilerModel,
    train_shards: list[Path],
    val_shards: list[Path],
    checkpoint_dir: Path,
    stage: str = "C",
    steps: int = 10,
    warmup_steps: int = 2,
    grad_accum_steps: int = 1,
    lr: float = 5e-4,
    amp_dtype: str = "none",
    grad_checkpoint: bool = False,
    ctx_dropout_prob: float = 0.25,
    max_seq_len: int = 256,
    resume_path: Optional[Path] = None,
    device: str = "auto",
) -> dict[str, Any]:
    device = _resolve_device(device)
    model.to(device)
    if grad_checkpoint and hasattr(model.base_model, "gradient_checkpointing_enable"):
        model.base_model.gradient_checkpointing_enable()

    _set_stage_trainability(model, stage)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    train_batch = load_shard_batch(train_shards, d_model=model.hidden_size, max_seq_len=max_seq_len)
    val_batch = load_shard_batch(val_shards, d_model=model.hidden_size, max_seq_len=max_seq_len) if val_shards else None

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    start_step = 0
    if resume_path is not None and resume_path.exists():
        meta = model.load_grafted_checkpoint(resume_path, map_location=device)
        start_step = int(meta.get("step", -1)) + 1

    use_amp = amp_dtype in ("bf16", "fp16")
    torch_dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == "fp16" and device.startswith("cuda")))

    log_path = checkpoint_dir / "train_log.jsonl"
    history: list[dict[str, Any]] = []
    best_val: float | None = None
    best_ckpt: str | None = None

    for step in range(start_step, steps):
        cur_lr = _cosine_lr(step, steps, warmup_steps, lr)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        model.train()
        optimizer.zero_grad()
        step_loss = 0.0
        for _ in range(grad_accum_steps):
            use_compiler = (stage == "C") and (torch.rand(1).item() >= ctx_dropout_prob)
            amp_ctx = (
                torch.autocast(device_type="cpu" if device == "cpu" else "cuda", dtype=torch_dtype)
                if use_amp
                else contextlib.nullcontext()
            )
            with amp_ctx:
                inp = train_batch["input_ids"].to(device)
                tgt = train_batch["target_ids"].to(device)
                if use_compiler:
                    g = train_batch["graph"]
                    out = model(
                        input_ids=inp,
                        node_kinds=g["node_kinds"].to(device),
                        node_status=g["node_status"].to(device),
                        node_name_emb=g["node_name_emb"].to(device),
                        lang_ext_feats=g["lang_ext_feats"].to(device),
                        edge_types=g["edge_types"].to(device),
                        node_pad_mask=g["node_mask"].to(device),
                        return_aux=True,
                    )
                else:
                    out = model(input_ids=inp, return_aux=(stage == "C"))

                l_lm = F.cross_entropy(out["logits"].view(-1, model.vocab_size), tgt.view(-1), ignore_index=-100)
                loss = l_lm
                if stage == "C":
                    l_type = F.cross_entropy(out["type_logits"][:, -1, :], train_batch["type_targets"].to(device))
                    l_ast = F.cross_entropy(out["ast_role_logits"][:, -1, :], train_batch["ast_targets"].to(device))
                    l_diag = F.cross_entropy(out["diag_risk_logits"][:, -1, :], train_batch["diag_targets"].to(device))
                    loss = l_lm + 0.1 * (l_type + l_ast + l_diag)
                    if "symbol_pointer_logits" in out:
                        l_ptr = F.cross_entropy(
                            out["symbol_pointer_logits"][:, -1, :], train_batch["ptr_targets"].to(device)
                        )
                        loss = loss + 0.1 * l_ptr
                loss = loss / float(grad_accum_steps)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            step_loss += float(loss.item())

        if scaler.is_enabled():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        val_lm = None
        if val_batch is not None:
            model.eval()
            with torch.no_grad():
                v_inp = val_batch["input_ids"].to(device)
                v_tgt = val_batch["target_ids"].to(device)
                v_out = model(input_ids=v_inp)
                val_lm = round(
                    float(F.cross_entropy(v_out["logits"].view(-1, model.vocab_size), v_tgt.view(-1), ignore_index=-100).item()),
                    4,
                )

        gammas = {
            f"layer_{idx}": round(float(w.cross_attn.gamma.abs().item()), 6)
            for idx, w in zip(model.wrapped_indices, model.cross_attn_wrappers)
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
        print(f"[Grafted Stage {stage} | step {step + 1}/{steps} | {device}] loss={row['train_loss']} val={val_lm} |gamma|={gammas}", flush=True)

        step_ckpt = checkpoint_dir / f"grafted_{stage}_step_{step:04d}.pt"
        latest_ckpt = checkpoint_dir / "latest.pt"
        model.save_grafted_checkpoint(step_ckpt, extra_meta={"stage": stage, "step": step})
        model.save_grafted_checkpoint(latest_ckpt, extra_meta={"stage": stage, "step": step})
        if val_lm is not None and (best_val is None or val_lm < best_val):
            best_val = val_lm
            best_ckpt = str(step_ckpt)
        (checkpoint_dir / "checkpoint_manifest.json").write_text(
            json.dumps(
                {
                    "stage": stage,
                    "last_step": step,
                    "latest_checkpoint": str(latest_ckpt),
                    "best_val_L_LM": best_val,
                    "best_checkpoint": best_ckpt,
                    "log_file": str(log_path),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    return {"history": history, "last_checkpoint": str(checkpoint_dir / "latest.pt")}


def train_grafted_stage_d(
    model: GraftedCompilerModel,
    dpo_batch: dict[str, torch.Tensor],
    checkpoint_dir: Path,
    beta: float = 0.1,
    sft_anchor: float = 0.1,
    steps: int = 10,
    lr: float = 2e-4,
    amp_dtype: str = "none",
    resume_path: Optional[Path] = None,
    device: str = "auto",
) -> dict[str, Any]:
    device = _resolve_device(device)
    model.to(device)
    _set_stage_trainability(model, "C")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    c_in = dpo_batch["chosen_in"].to(device)
    c_tgt = dpo_batch["chosen_tgt"].to(device)
    r_in = dpo_batch["rejected_in"].to(device)
    r_tgt = dpo_batch["rejected_tgt"].to(device)

    def _seq_logp(inp: torch.Tensor, tgt: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = model(input_ids=inp)["logits"]
        lp = F.log_softmax(logits, dim=-1)
        mask = tgt != -100
        safe = torch.where(mask, tgt, torch.zeros_like(tgt))
        tok_lp = torch.gather(lp, dim=-1, index=safe.unsqueeze(-1)).squeeze(-1) * mask.to(lp.dtype)
        s_lp = tok_lp.sum(dim=-1)
        nll = -s_lp.sum() / mask.sum().clamp(min=1)
        return s_lp, nll

    model.eval()
    with torch.no_grad():
        ref_c, _ = _seq_logp(c_in, c_tgt)
        ref_r, _ = _seq_logp(r_in, r_tgt)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    start_step = 0
    if resume_path is not None and resume_path.exists():
        meta = model.load_grafted_checkpoint(resume_path, map_location=device)
        start_step = int(meta.get("step", -1)) + 1

    use_amp = amp_dtype in ("bf16", "fp16")
    torch_dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16
    log_path = checkpoint_dir / "train_log.jsonl"
    history: list[dict[str, Any]] = []

    for step in range(start_step, steps):
        model.train()
        optimizer.zero_grad()
        amp_ctx = (
            torch.autocast(device_type="cpu" if device == "cpu" else "cuda", dtype=torch_dtype)
            if use_amp
            else contextlib.nullcontext()
        )
        with amp_ctx:
            pol_c, c_nll = _seq_logp(c_in, c_tgt)
            pol_r, _ = _seq_logp(r_in, r_tgt)
            margin = beta * ((pol_c - ref_c) - (pol_r - ref_r))
            dpo_loss = -F.logsigmoid(margin).mean()
            loss = dpo_loss + sft_anchor * c_nll
        loss.backward()
        optimizer.step()

        row = {"step": step, "stage": "D", "dpo_loss": round(float(dpo_loss.item()), 4), "reward_margin": round(float(margin.mean().item()), 4)}
        history.append(row)
        with log_path.open("a", encoding="utf-8") as lfh:
            lfh.write(json.dumps(row) + "\n")
        print(f"[Grafted Stage D | step {step + 1}/{steps} | {device}] dpo_loss={row['dpo_loss']} margin={row['reward_margin']}", flush=True)

        latest_ckpt = checkpoint_dir / "latest.pt"
        model.save_grafted_checkpoint(latest_ckpt, extra_meta={"stage": "D", "step": step})
        (checkpoint_dir / "checkpoint_manifest.json").write_text(
            json.dumps({"stage": "D", "last_step": step, "latest_checkpoint": str(latest_ckpt), "log_file": str(log_path)}, indent=2),
            encoding="utf-8",
        )

    return {"history": history, "last_checkpoint": str(checkpoint_dir / "latest.pt")}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage B -> C -> D trainer for GraftedCompilerModel")
    parser.add_argument("--backbone-id", default="Qwen/Qwen3.5-2B-Base")
    parser.add_argument("--shards-dir", default="data/shards_grafted")
    parser.add_argument("--synthetic-dir", default="data/shards/synthetic")
    parser.add_argument("--checkpoint-dir", default="training/grafted_checkpoints")
    parser.add_argument("--stage", choices=["B", "C", "D"], default="C")
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--amp", choices=["none", "bf16", "fp16"], default="fp16")
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--init-grafted", default=None)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args(argv)

    cfg = GraftedBackboneConfig(backbone_id=args.backbone_id)
    dtype = torch.float16 if args.amp == "fp16" else (torch.bfloat16 if args.amp == "bf16" else torch.float32)
    model = GraftedCompilerModel.from_pretrained(cfg, torch_dtype=dtype)
    if args.init_grafted and Path(args.init_grafted).exists():
        model.load_grafted_checkpoint(Path(args.init_grafted))

    if args.stage in ("B", "C"):
        sdir = Path(args.shards_dir)
        train_shards = sorted(sdir.rglob("train_shard_*.pt*"))
        val_shards = sorted(sdir.rglob("val_shard_*.pt*"))
        res = train_grafted_stage_bc(
            model=model,
            train_shards=train_shards,
            val_shards=val_shards,
            checkpoint_dir=Path(args.checkpoint_dir),
            stage=args.stage,
            steps=args.steps,
            grad_accum_steps=args.grad_accum,
            amp_dtype=args.amp,
            grad_checkpoint=args.grad_checkpoint,
            resume_path=Path(args.resume) if args.resume else None,
        )
    else:
        batch = load_dpo_pairs(Path(args.synthetic_dir), model.tokenizer)
        res = train_grafted_stage_d(
            model=model,
            dpo_batch=batch,
            checkpoint_dir=Path(args.checkpoint_dir),
            steps=args.steps,
            amp_dtype=args.amp,
            resume_path=Path(args.resume) if args.resume else None,
        )
    last = res["history"][-1] if res["history"] else {}
    print(f"Done Grafted Stage {args.stage}: {len(res['history'])} steps | last={last} | ckpt={res['last_checkpoint']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
