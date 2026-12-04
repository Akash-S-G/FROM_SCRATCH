#!/usr/bin/env python3
"""Synthetic JSONL Importer for reverse_oop, dpo_pairs, clarify, and refactor records."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data_pipeline"))

from clang_validator import validate_single_file_cpp20  # noqa: E402
from schema import make_record, validate_record_schema  # noqa: E402

VALID_SYNTHETIC_TYPES = frozenset({"reverse_oop", "dpo_pairs", "clarify", "refactor"})
MAX_NON_CODE_TOKENS = 80


def _exceeds_verbosity_cap(item: dict[str, Any], max_tokens: int = MAX_NON_CODE_TOKENS) -> bool:
    for field in ("prompt", "output", "chosen", "rejected", "domain_model", "oop_arch"):
        val = item.get(field)
        if isinstance(val, str) and len(val.split()) > max_tokens:
            return True
    return False


def import_synthetic_jsonl(
    jsonl_paths: list[Path],
    out_dir: Path,
    shard_size: int = 256,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []

    for jp in jsonl_paths:
        for line_no, raw_line in enumerate(jp.read_text(encoding="utf-8").splitlines(), start=1):
            if not raw_line.strip():
                continue
            item = json.loads(raw_line)
            rec_id = item.get("record_id", f"{jp.stem}-{line_no}")
            syn_type = item.get("synthetic_type", item.get("task_family", ""))

            if syn_type not in VALID_SYNTHETIC_TYPES:
                rejected.append({"record_id": rec_id, "reason": f"Unknown synthetic_type: {syn_type!r}"})
                continue
            if _exceeds_verbosity_cap(item):
                rejected.append({"record_id": rec_id, "reason": f"Non-code block exceeds {MAX_NON_CODE_TOKENS} token cap"})
                continue

            if syn_type == "dpo_pairs":
                if not item.get("chosen") or not item.get("rejected"):
                    rejected.append({"record_id": rec_id, "reason": "DPO pair missing chosen/rejected"})
                    continue
            elif syn_type == "clarify":
                has_unknown = bool(item.get("unknowns")) or "<|UNKNOWN|>" in str(item.get("output", ""))
                if not has_unknown:
                    rejected.append({"record_id": rec_id, "reason": "Clarify record missing explicit unknowns/<|UNKNOWN|>"})
                    continue

            src = item.get("source_code", "")
            verification: dict[str, Any] = {"parse": "not_applicable", "compile": "not_applicable"}
            if src and syn_type in ("refactor", "reverse_oop"):
                verification = validate_single_file_cpp20(src)
                if verification.get("compile") != "passed":
                    rejected.append({"record_id": rec_id, "reason": "Failed Clang C++20 syntax/compile check"})
                    continue

            record = make_record(
                record_id=rec_id,
                task_family=syn_type,
                difficulty=item.get("difficulty", "medium"),
                prompt=item.get("prompt", ""),
                requirements=item.get("requirements", []),
                constraints=item.get("constraints", []),
                source_code=src,
                verification=verification,
                labels=item.get("labels", {"chosen": item.get("chosen"), "rejected": item.get("rejected")}),
                provenance={"source": "synthetic_verified", "origin_file": jp.name},
                quality_status="mechanically_validated" if src else "verified_schema",
            )
            record["unknowns"] = item.get("unknowns", [])
            errs = validate_record_schema(record)
            if errs:
                rejected.append({"record_id": rec_id, "reason": "; ".join(errs)})
                continue

            accepted.append(record)

    shard_paths: list[str] = []
    for i in range(0, len(accepted), shard_size):
        chunk = accepted[i : i + shard_size]
        sp = out_dir / f"synthetic_shard_{i // shard_size:03d}.pt"
        torch.save(chunk, sp)
        shard_paths.append(str(sp))

    return {
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "rejected": rejected,
        "shards": shard_paths,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Import and verify synthetic JSONL into data/shards/synthetic/")
    parser.add_argument("jsonl_files", nargs="+", help="Input synthetic JSONL files")
    parser.add_argument("--out-dir", default="data/shards/synthetic")
    args = parser.parse_args(argv)

    res = import_synthetic_jsonl([Path(p) for p in args.jsonl_files], out_dir=Path(args.out_dir))
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
