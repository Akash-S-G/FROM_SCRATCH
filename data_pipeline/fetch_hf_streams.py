#!/usr/bin/env python3
"""Streaming sampler for HuggingFaceFW/fineweb-edu and bigcode/starcoderdata (cpp + cmake)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


def sample_hf_streams(
    out_dir: Path,
    fineweb_limit: int = 50000,
    starcoder_limit: int = 10000,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {"fineweb_sampled": 0, "starcoder_sampled": 0, "notes": []}

    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        summary["notes"].append("Install `datasets` (`pip install datasets`) to stream HuggingFace corpora.")
        return summary

    # 1. HuggingFaceFW/fineweb-edu (non-gated)
    try:
        ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
        fw_path = out_dir / "fineweb_edu_sample.jsonl"
        with fw_path.open("w", encoding="utf-8") as fh:
            for row in ds:
                if float(row.get("score", 0.0)) < 3.0:
                    continue
                fh.write(json.dumps({"text": row["text"], "score": row.get("score"), "source": "fineweb-edu"}) + "\n")
                summary["fineweb_sampled"] += 1
                if summary["fineweb_sampled"] >= fineweb_limit:
                    break
    except Exception as exc:
        summary["notes"].append(f"fineweb-edu stream skipped/failed: {exc}")

    # 2. bigcode/starcoderdata (gated: requires HF_TOKEN)
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        summary["notes"].append("HF_TOKEN not set; skipping gated bigcode/starcoderdata stream.")
        return summary

    sc_path = out_dir / "starcoderdata_cpp_cmake.jsonl"
    with sc_path.open("w", encoding="utf-8") as fh:
        for subset in ("cpp", "cmake"):
            try:
                ds = load_dataset(
                    "bigcode/starcoderdata",
                    data_dir=subset,
                    split="train",
                    streaming=True,
                    token=hf_token,
                )
                count = 0
                for row in ds:
                    fh.write(json.dumps({"content": row.get("content", ""), "subset": subset}) + "\n")
                    summary["starcoder_sampled"] += 1
                    count += 1
                    if count >= starcoder_limit:
                        break
            except Exception as exc:
                summary["notes"].append(f"starcoderdata/{subset} skipped/failed: {exc}")

    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stream-sample fineweb-edu and starcoderdata")
    parser.add_argument("--out-dir", default="data/hf_streams")
    parser.add_argument("--fineweb-limit", type=int, default=50000)
    parser.add_argument("--starcoder-limit", type=int, default=10000)
    args = parser.parse_args(argv)

    res = sample_hf_streams(
        out_dir=Path(args.out_dir),
        fineweb_limit=args.fineweb_limit,
        starcoder_limit=args.starcoder_limit,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
