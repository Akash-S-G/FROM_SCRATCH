#!/usr/bin/env python3
"""Offline pre-tokenized Stage A shard builder (uint16 + zstd, resumable).

Streams:
- HuggingFaceFW/fineweb-edu (sample-10BT, score >= 3.0) -> data/shards/stage_a_nl/
- bigcode/starcoderdata (cpp + cmake + C++ git-commits-cleaned, if HF_TOKEN set) -> data/shards/stage_a_code/
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Iterator

import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data_pipeline"))

from build_corpus import load_benchmark_blocklist_hashes  # noqa: E402
from dedup import normalized_sha256  # noqa: E402
from shard_io import save_zst_pt  # noqa: E402


def _existing_shard_progress(out_dir: Path, prefix: str) -> tuple[int, int]:
    """Return (next_shard_idx, existing_tokens) for resumable sharding."""
    existing = sorted(out_dir.glob(f"{prefix}_shard_*.pt.zst"))
    if not existing:
        return 0, 0
    meta_file = out_dir / f"{prefix}_progress.json"
    if meta_file.exists():
        try:
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            return len(existing), int(meta.get("tokens", 0))
        except Exception:
            pass
    return len(existing), 0


def _save_progress(out_dir: Path, prefix: str, tokens: int, shards: int) -> None:
    (out_dir / f"{prefix}_progress.json").write_text(
        json.dumps({"tokens": tokens, "shards": shards}), encoding="utf-8"
    )


def shard_text_stream(
    text_iter: Iterator[str],
    tokenizer: Tokenizer,
    out_dir: Path,
    token_budget: int,
    tokens_per_shard: int = 50_000_000,
    val_ratio: float = 0.01,
    seq_len: int = 2048,
    blocked_hashes: set[str] | None = None,
    source_tag: str = "stage_a",
) -> dict[str, Any]:
    """Pre-tokenize a text stream into uint16 + zstd shards with resume support."""
    out_dir.mkdir(parents=True, exist_ok=True)
    blocked = blocked_hashes or set()

    tr_idx, tr_tokens = _existing_shard_progress(out_dir, "train")
    va_idx, va_tokens = _existing_shard_progress(out_dir, "val")
    total_tokens = tr_tokens + va_tokens

    tr_buf: list[dict[str, Any]] = []
    va_buf: list[dict[str, Any]] = []
    tr_buf_tokens = 0
    va_buf_tokens = 0

    def _flush(split: str, buf: list[dict[str, Any]], idx: int) -> int:
        if not buf:
            return idx
        p = out_dir / f"{split}_shard_{idx:04d}.pt.zst"
        save_zst_pt(buf, p)
        return idx + 1

    for text in text_iter:
        if total_tokens >= token_budget:
            break
        if not text or not text.strip():
            continue
        if normalized_sha256(text) in blocked:
            continue

        ids = tokenizer.encode(text).ids
        if len(ids) < 8:
            continue

        # Deterministic 1% val split by content hash
        h_int = int(hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:8], 16)
        is_val = (h_int % 100) < int(round(val_ratio * 100))

        for start in range(0, len(ids), seq_len):
            chunk = ids[start : start + seq_len]
            if len(chunk) < 8:
                continue
            rec = {"project_id": source_tag, "token_ids": torch.tensor(chunk, dtype=torch.uint16)}
            if is_val:
                va_buf.append(rec)
                va_buf_tokens += len(chunk)
                va_tokens += len(chunk)
                if va_buf_tokens >= max(1, int(tokens_per_shard * val_ratio)):
                    va_idx = _flush("val", va_buf, va_idx)
                    va_buf.clear()
                    va_buf_tokens = 0
                    _save_progress(out_dir, "val", va_tokens, va_idx)
            else:
                tr_buf.append(rec)
                tr_buf_tokens += len(chunk)
                tr_tokens += len(chunk)
                if tr_buf_tokens >= tokens_per_shard:
                    tr_idx = _flush("train", tr_buf, tr_idx)
                    tr_buf.clear()
                    tr_buf_tokens = 0
                    _save_progress(out_dir, "train", tr_tokens, tr_idx)

            total_tokens = tr_tokens + va_tokens
            if total_tokens >= token_budget:
                break

    if tr_buf:
        tr_idx = _flush("train", tr_buf, tr_idx)
        _save_progress(out_dir, "train", tr_tokens, tr_idx)
    if va_buf:
        va_idx = _flush("val", va_buf, va_idx)
        _save_progress(out_dir, "val", va_tokens, va_idx)

    summary = {
        "out_dir": str(out_dir),
        "train_tokens": tr_tokens,
        "val_tokens": va_tokens,
        "train_shards": tr_idx,
        "val_shards": va_idx,
    }
    (out_dir / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _iter_fineweb() -> Iterator[str]:
    from datasets import load_dataset  # type: ignore

    ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    for row in ds:
        if float(row.get("score", 0.0)) >= 3.0:
            yield row["text"]


def _iter_starcoder(hf_token: str) -> Iterator[str]:
    from datasets import load_dataset  # type: ignore

    for subset in ("cpp", "cmake", "git-commits-cleaned"):
        try:
            ds = load_dataset(
                "bigcode/starcoderdata",
                data_dir=subset,
                split="train",
                streaming=True,
                token=hf_token,
            )
            for row in ds:
                if subset == "git-commits-cleaned":
                    fname = str(row.get("new_file", row.get("old_file", "")))
                    if not (fname.endswith((".hpp", ".h", ".cpp", ".cc")) or fname.endswith("CMakeLists.txt")):
                        continue
                yield str(row.get("content", row.get("message", "")))
        except Exception:
            continue


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build offline pre-tokenized Stage A shards")
    parser.add_argument("--tokenizer", default="tokenizer/cpp20_bpe.json")
    parser.add_argument("--shards-root", default="data/shards")
    parser.add_argument("--nl-tokens", type=int, default=500_000_000)
    parser.add_argument("--code-tokens", type=int, default=500_000_000)
    parser.add_argument("--tokens-per-shard", type=int, default=50_000_000)
    args = parser.parse_args(argv)

    tok = Tokenizer.from_file(args.tokenizer)
    blocked = load_benchmark_blocklist_hashes()
    root = Path(args.shards_root)

    res: dict[str, Any] = {}
    if args.nl_tokens > 0:
        res["stage_a_nl"] = shard_text_stream(
            _iter_fineweb(),
            tokenizer=tok,
            out_dir=root / "stage_a_nl",
            token_budget=args.nl_tokens,
            tokens_per_shard=args.tokens_per_shard,
            blocked_hashes=blocked,
            source_tag="fineweb-edu",
        )

    hf_token = os.environ.get("HF_TOKEN")
    if hf_token and args.code_tokens > 0:
        res["stage_a_code"] = shard_text_stream(
            _iter_starcoder(hf_token),
            tokenizer=tok,
            out_dir=root / "stage_a_code",
            token_budget=args.code_tokens,
            tokens_per_shard=args.tokens_per_shard,
            blocked_hashes=blocked,
            source_tag="starcoderdata",
        )
    else:
        res["stage_a_code"] = {"skipped": "HF_TOKEN not set or code_tokens == 0"}

    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
