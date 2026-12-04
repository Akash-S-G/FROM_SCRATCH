#!/usr/bin/env python3
"""Train CompilerAwareCodeModel while streaming from local shards + HuggingFace datasets."""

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
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "data_pipeline"))

from architecture import CompilerAwareCodeModel, ModelConfig  # noqa: E402
from stream_dataset import StreamingCppDataset  # noqa: E402


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr: float = 1e-5) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = min(max(float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)), 0.0), 1.0)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def _resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def train_streaming(
    cfg: ModelConfig,
    dataset: StreamingCppDataset,
    checkpoint_dir: Path,
    max_steps: int = 20,
    batch_size: int = 2,
    grad_accum_steps: int = 1,
    lr: float = 1e-3,
    warmup_steps: int = 2,
    amp_dtype: str = "none",
    save_every: int = 200,
    keep_last_k: int = 1,
    resume_path: Path | None = None,
    device: str = "auto",
) -> dict[str, Any]:
    device = _resolve_device(device)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model = CompilerAwareCodeModel(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    start_step = 0
    if resume_path is not None and resume_path.exists():
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        start_step = int(ckpt["step"]) + 1

    loader = DataLoader(dataset, batch_size=batch_size)
    data_iter = iter(loader)

    use_amp = amp_dtype in ("bf16", "fp16")
    torch_dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16

    history: list[dict[str, Any]] = []
    log_path = checkpoint_dir / "train_log.jsonl"
    for step in range(start_step, max_steps):
        cur_lr = _cosine_lr(step, max_steps, warmup_steps, lr)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        model.train()
        optimizer.zero_grad()
        total_loss = 0.0
        sources_seen: list[str] = []

        for _ in range(grad_accum_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)

            inp = batch["input_ids"].to(device)
            tgt = batch["target_ids"].to(device)
            sources_seen.extend(list(batch["source"]))

            amp_ctx = (
                torch.autocast(device_type="cpu" if device == "cpu" else "cuda", dtype=torch_dtype)
                if use_amp
                else contextlib.nullcontext()
            )
            with amp_ctx:
                out = model(input_ids=inp)
                loss = F.cross_entropy(out["logits"].view(-1, cfg.vocab_size), tgt.view(-1), ignore_index=-100)
                loss = loss / float(grad_accum_steps)
            loss.backward()
            total_loss += float(loss.item())

        optimizer.step()
        row = {"step": step, "device": device, "lr": round(cur_lr, 6), "loss": round(total_loss, 4), "sources": sorted(set(sources_seen))}
        history.append(row)
        with log_path.open("a", encoding="utf-8") as lfh:
            lfh.write(json.dumps(row) + "\n")
        print(f"[Stream | step {step + 1}/{max_steps} | {device}] lr={row['lr']} loss={row['loss']} sources={row['sources']}", flush=True)

        if (step + 1) % save_every == 0 or step == max_steps - 1:
            payload = {
                "step": step,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
            }
            ckpt_file = checkpoint_dir / f"stream_step_{step:05d}.pt"
            tmp_file = checkpoint_dir / "latest.tmp.pt"
            latest_file = checkpoint_dir / "latest.pt"
            torch.save(payload, ckpt_file)
            torch.save(payload, tmp_file)
            tmp_file.replace(latest_file)
            old_ckpts = sorted(checkpoint_dir.glob("stream_step_*.pt"))
            for old in old_ckpts[:-keep_last_k]:
                old.unlink(missing_ok=True)
            (checkpoint_dir / "checkpoint_manifest.json").write_text(
                json.dumps({"last_step": step, "latest_checkpoint": str(latest_file), "last_step_checkpoint": str(ckpt_file), "log_file": str(log_path)}, indent=2),
                encoding="utf-8",
            )

    return {"history": history, "last_checkpoint": str(checkpoint_dir / f"stream_step_{max_steps - 1:05d}.pt")}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train while streaming from local shards + HuggingFace")
    parser.add_argument("--tokenizer", default="tokenizer/cpp20_bpe.json")
    parser.add_argument("--shards-dir", default="data/shards")
    parser.add_argument("--checkpoint-dir", default="training/stream_checkpoints")
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--stream-fineweb", action="store_true")
    parser.add_argument("--stream-starcoder", action="store_true")
    parser.add_argument("--amp", choices=["none", "bf16", "fp16"], default="none")
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--resume", default=None)
    args = parser.parse_args(argv)

    ds = StreamingCppDataset(
        tokenizer_path=Path(args.tokenizer),
        seq_len=args.seq_len,
        local_shards_dir=Path(args.shards_dir),
        stream_fineweb=args.stream_fineweb,
        stream_starcoder=args.stream_starcoder,
    )
    res = train_streaming(
        cfg=ModelConfig.v1_small(),
        dataset=ds,
        checkpoint_dir=Path(args.checkpoint_dir),
        max_steps=args.steps,
        batch_size=args.batch_size,
        amp_dtype=args.amp,
        save_every=args.save_every,
        resume_path=Path(args.resume) if args.resume else None,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
