#!/usr/bin/env python3
"""Re-tokenize existing data/shards/ into data/shards_grafted/<backbone_slug>/ (non-destructive)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer as HfRustTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data_pipeline"))
sys.path.insert(0, str(ROOT / "model"))

from grafted_backbone import GRAFTED_CONTROL_TOKENS  # noqa: E402
from shard_io import load_zst_pt, save_zst_pt  # noqa: E402


def backbone_slug(backbone_id: str) -> str:
    return backbone_id.replace("/", "__").replace(" ", "_")


def retokenize_shards_for_backbone(
    src_shards_root: Path,
    dst_shards_root: Path,
    src_tokenizer_path: Path,
    target_tokenizer: Any,
    backbone_id: str,
) -> dict[str, Any]:
    """Decode records from src_shards_root and re-encode with target_tokenizer into dst_shards_root/<slug>/."""
    missing = [t for t in GRAFTED_CONTROL_TOKENS if t not in target_tokenizer.get_vocab()]
    if missing:
        target_tokenizer.add_special_tokens({"additional_special_tokens": missing})

    src_tok = HfRustTokenizer.from_file(str(src_tokenizer_path))
    vocab_len = len(target_tokenizer)
    tok_dtype = torch.uint16 if vocab_len <= 65535 else torch.int32

    out_base = dst_shards_root / backbone_slug(backbone_id)
    out_base.mkdir(parents=True, exist_ok=True)

    shard_files = sorted([p for p in src_shards_root.rglob("*.pt*") if p.suffix in (".pt", ".zst")])
    total_records = 0
    total_tokens = 0
    written_files: list[str] = []

    for sp in shard_files:
        rel = sp.relative_to(src_shards_root)
        records = load_zst_pt(sp)
        new_recs: list[dict[str, Any]] = []
        for rec in records:
            r_copy = dict(rec)
            if "token_ids" in rec:
                raw_ids = rec["token_ids"].tolist() if isinstance(rec["token_ids"], torch.Tensor) else rec["token_ids"]
                text = src_tok.decode(raw_ids, skip_special_tokens=False)
                new_ids = target_tokenizer.encode(text, add_special_tokens=False)
                r_copy["token_ids"] = torch.tensor(new_ids, dtype=tok_dtype)
                total_tokens += len(new_ids)
            elif "source_code" in rec:
                text = f"<|task|> {rec.get('prompt', '')}\n<|code|>\n{rec['source_code']}"
                new_ids = target_tokenizer.encode(text, add_special_tokens=False)
                r_copy["token_ids"] = torch.tensor(new_ids, dtype=tok_dtype)
                total_tokens += len(new_ids)
            new_recs.append(r_copy)
            total_records += 1

        out_file = out_base / rel
        if out_file.suffix != ".zst":
            out_file = out_file.with_suffix(out_file.suffix + ".zst")
        save_zst_pt(new_recs, out_file)
        written_files.append(str(out_file))

    summary = {
        "backbone_id": backbone_id,
        "vocab_size": vocab_len,
        "token_dtype": str(tok_dtype),
        "total_records": total_records,
        "total_tokens": total_tokens,
        "shards": written_files,
    }
    (out_base / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Re-tokenize data/shards/ for an HF backbone")
    parser.add_argument("--backbone-id", default="Qwen/Qwen3.5-2B-Base")
    parser.add_argument("--src-shards", default="data/shards")
    parser.add_argument("--dst-shards", default="data/shards_grafted")
    parser.add_argument("--src-tokenizer", default="tokenizer/cpp20_bpe.json")
    args = parser.parse_args(argv)

    from transformers import AutoTokenizer  # type: ignore

    target_tok = AutoTokenizer.from_pretrained(args.backbone_id, trust_remote_code=True)
    res = retokenize_shards_for_backbone(
        src_shards_root=Path(args.src_shards),
        dst_shards_root=Path(args.dst_shards),
        src_tokenizer_path=Path(args.src_tokenizer),
        target_tokenizer=target_tok,
        backbone_id=args.backbone_id,
    )
    print(json.dumps({k: v for k, v in res.items() if k != "shards"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
