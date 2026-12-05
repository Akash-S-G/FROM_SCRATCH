#!/usr/bin/env python3
"""Stage D Resumable DPO Post-Training Trainer (with SFT anchor & precomputed ref log-probs).

Precomputes reference log-probs in a single no_grad pass so only one 372M model
resides in VRAM during training (fits comfortably on a 14.5 GB T4 GPU).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "data_pipeline"))

from architecture import CompilerAwareCodeModel, ModelConfig  # noqa: E402
from shard_io import load_zst_pt  # noqa: E402


def _sequence_logprob(
    model: CompilerAwareCodeModel,
    input_ids: torch.Tensor,
    target_ids: torch.Tensor,
    use_grad_checkpoint: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (sum_logp [B], mean_nll_loss scalar) over non-ignored tokens."""
    if not use_grad_checkpoint:
        out = model(input_ids=input_ids)
        logits = out["logits"]
    else:
        h_code = model.tok_emb(input_ids)
        h_sym, _ = model.sym_core(model.intent_proj(h_code))
        h_mem = model.sym_to_mem(h_sym)
        for blk in model.blocks:
            h_code = checkpoint(blk, h_code, h_mem, use_reentrant=False)
        logits = model.lm_head(model.final_norm(h_code))

    log_probs = F.log_softmax(logits, dim=-1)
    mask = target_ids != -100
    safe_targets = torch.where(mask, target_ids, torch.zeros_like(target_ids))
    tok_logp = torch.gather(log_probs, dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)
    tok_logp = tok_logp * mask.to(tok_logp.dtype)
    sum_logp = tok_logp.sum(dim=-1)
    mean_nll = -sum_logp.sum() / mask.sum().clamp(min=1)
    return sum_logp, mean_nll


def load_dpo_pairs(
    synthetic_dir: Path,
    tokenizer: Tokenizer,
    max_seq_len: int = 256,
) -> dict[str, torch.Tensor]:
    records: list[dict[str, Any]] = []
    for sp in sorted(synthetic_dir.glob("*.pt*")):
        for rec in load_zst_pt(sp):
            if rec.get("task_family") == "dpo_pairs" or (
                isinstance(rec.get("labels"), dict) and rec["labels"].get("chosen") and rec["labels"].get("rejected")
            ):
                records.append(rec)
    if not records:
        raise ValueError(f"No dpo_pairs found in {synthetic_dir}")

    chosen_seqs: list[list[int]] = []
    rejected_seqs: list[list[int]] = []
    for rec in records:
        prompt = rec.get("prompt", "")
        lbl = rec.get("labels", {})
        ch = f"<|task|> {prompt}\n{lbl['chosen']}"
        rj = f"<|task|> {prompt}\n{lbl['rejected']}"
        chosen_seqs.append(tokenizer.encode(ch).ids[: max_seq_len + 1])
        rejected_seqs.append(tokenizer.encode(rj).ids[: max_seq_len + 1])

    def _pad(seqs: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
        B = len(seqs)
        max_t = max(2, max(len(s) for s in seqs) - 1)
        inp = torch.zeros((B, max_t), dtype=torch.long)
        tgt = torch.full((B, max_t), -100, dtype=torch.long)
        for i, s in enumerate(seqs):
            t = len(s) - 1
            if t > 0:
                inp[i, :t] = torch.tensor(s[:-1], dtype=torch.long)
                tgt[i, :t] = torch.tensor(s[1:], dtype=torch.long)
        return inp, tgt

    c_inp, c_tgt = _pad(chosen_seqs)
    r_inp, r_tgt = _pad(rejected_seqs)
    return {"chosen_in": c_inp, "chosen_tgt": c_tgt, "rejected_in": r_inp, "rejected_tgt": r_tgt}


def _resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def train_dpo(
    cfg: ModelConfig,
    batch: dict[str, torch.Tensor],
    checkpoint_dir: Path,
    beta: float = 0.1,
    sft_anchor_weight: float = 0.1,
    steps: int = 8,
    lr: float = 5e-4,
    amp_dtype: str = "none",
    grad_checkpoint: bool = False,
    init_checkpoint: Path | None = None,
    resume_path: Path | None = None,
    device: str = "auto",
) -> dict[str, Any]:
    device = _resolve_device(device)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model = CompilerAwareCodeModel(cfg).to(device)
    if init_checkpoint is not None and init_checkpoint.exists():
        ckpt = torch.load(init_checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])

    c_in = batch["chosen_in"].to(device)
    c_tgt = batch["chosen_tgt"].to(device)
    r_in = batch["rejected_in"].to(device)
    r_tgt = batch["rejected_tgt"].to(device)

    # Precompute reference log-probs once (no second model kept in VRAM)
    model.eval()
    with torch.no_grad():
        ref_chosen_logp, _ = _sequence_logprob(model, c_in, c_tgt)
        ref_rejected_logp, _ = _sequence_logprob(model, r_in, r_tgt)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    start_step = 0
    if resume_path is not None and resume_path.exists():
        rckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(rckpt["model_state"])
        optimizer.load_state_dict(rckpt["optimizer_state"])
        start_step = int(rckpt["step"]) + 1

    use_amp = amp_dtype in ("bf16", "fp16")
    torch_dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == "fp16" and device.startswith("cuda")))

    history: list[dict[str, Any]] = []
    log_path = checkpoint_dir / "train_log.jsonl"
    log_every = max(1, steps // 20)
    for step in range(start_step, steps):
        model.train()
        optimizer.zero_grad()

        amp_ctx = (
            torch.autocast(device_type="cpu" if device == "cpu" else "cuda", dtype=torch_dtype)
            if use_amp
            else contextlib.nullcontext()
        )
        with amp_ctx:
            pol_chosen_logp, chosen_nll = _sequence_logprob(model, c_in, c_tgt, use_grad_checkpoint=grad_checkpoint)
            pol_rejected_logp, _ = _sequence_logprob(model, r_in, r_tgt, use_grad_checkpoint=grad_checkpoint)

            chosen_reward = beta * (pol_chosen_logp - ref_chosen_logp)
            rejected_reward = beta * (pol_rejected_logp - ref_rejected_logp)
            reward_margin = chosen_reward - rejected_reward
            dpo_loss = -F.logsigmoid(reward_margin).mean()
            total_loss = dpo_loss + sft_anchor_weight * chosen_nll

        if scaler.is_enabled():
            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            total_loss.backward()
            optimizer.step()

        row = {
            "step": step,
            "device": device,
            "dpo_loss": round(float(dpo_loss.item()), 4),
            "chosen_reward": round(float(chosen_reward.mean().item()), 4),
            "rejected_reward": round(float(rejected_reward.mean().item()), 4),
            "reward_margin": round(float(reward_margin.mean().item()), 4),
        }
        history.append(row)
        with log_path.open("a", encoding="utf-8") as lfh:
            lfh.write(json.dumps(row) + "\n")
        if step == start_step or (step + 1) % log_every == 0 or step == steps - 1:
            print(f"[Stage D DPO | {step + 1}/{steps} | {device}] loss={row['dpo_loss']} margin={row['reward_margin']}", flush=True)

        payload = {
            "step": step,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
        }
        ckpt_file = checkpoint_dir / f"dpo_step_{step:04d}.pt"
        torch.save(payload, ckpt_file)
        latest_file = checkpoint_dir / "latest.pt"
        torch.save(payload, latest_file)
        (checkpoint_dir / "checkpoint_manifest.json").write_text(
            json.dumps({"last_step": step, "latest_checkpoint": str(latest_file), "last_step_checkpoint": str(ckpt_file), "log_file": str(log_path)}, indent=2),
            encoding="utf-8",
        )

    return {"history": history, "last_checkpoint": str(checkpoint_dir / f"dpo_step_{steps - 1:04d}.pt")}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage D DPO Post-Training Trainer")
    parser.add_argument("--synthetic-dir", default="data/shards/synthetic")
    parser.add_argument("--tokenizer", default="tokenizer/cpp20_bpe.json")
    parser.add_argument("--checkpoint-dir", default="training/dpo_checkpoints")
    parser.add_argument("--init-checkpoint", default=None)
    parser.add_argument("--resume", default=None)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--sft-anchor", type=float, default=0.1)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--amp", choices=["none", "bf16", "fp16"], default="none")
    parser.add_argument("--grad-checkpoint", action="store_true")
    args = parser.parse_args(argv)

    tok = Tokenizer.from_file(args.tokenizer)
    batch = load_dpo_pairs(Path(args.synthetic_dir), tok)
    res = train_dpo(
        cfg=ModelConfig.v1_small(),
        batch=batch,
        checkpoint_dir=Path(args.checkpoint_dir),
        beta=args.beta,
        sft_anchor_weight=args.sft_anchor,
        steps=args.steps,
        amp_dtype=args.amp,
        grad_checkpoint=args.grad_checkpoint,
        init_checkpoint=Path(args.init_checkpoint) if args.init_checkpoint else None,
        resume_path=Path(args.resume) if args.resume else None,
    )
    last = res["history"][-1] if res["history"] else {}
    print(f"Done Stage D: {len(res['history'])} steps | last={last} | ckpt={res['last_checkpoint']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
