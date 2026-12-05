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


def _to_str(val: Any) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, dict):
        for k in ("content", "value", "text", "code", "output", "response"):
            if k in val and isinstance(val[k], str):
                return val[k]
        return json.dumps(val, ensure_ascii=False)
    if isinstance(val, list):
        return "\n".join(
            str(m.get("content", m.get("value", m))) if isinstance(m, dict) else str(m)
            for m in val
        )
    return "" if val is None else str(val)


def _extract_chat_turns(item: dict[str, Any]) -> tuple[str, str]:
    """Extract (user_prompt, assistant_output) from messages/conversations if present."""
    turns = item.get("messages") or item.get("conversations")
    if not isinstance(turns, list):
        return "", ""
    prompts: list[str] = []
    outputs: list[str] = []
    for t in turns:
        if not isinstance(t, dict):
            continue
        role = str(t.get("role") or t.get("from") or "").lower()
        text = str(t.get("content") or t.get("value") or "")
        if role in ("user", "human", "system"):
            prompts.append(text)
        elif role in ("assistant", "gpt", "model"):
            outputs.append(text)
    return "\n".join(prompts), "\n".join(outputs)


def _infer_synthetic_type(item: dict[str, Any], path: Path) -> str:
    explicit = item.get("synthetic_type", item.get("task_family", ""))
    if explicit:
        return str(explicit)
    if item.get("chosen") and item.get("rejected"):
        return "dpo_pairs"
    low = str(path).lower()
    if "dpo" in low:
        return "dpo_pairs"
    if "refactor" in low:
        return "refactor"
    if "gather" in low or "clarify" in low:
        return "clarify"
    if "oop" in low or "arch" in low:
        return "reverse_oop"
    return ""


def _exceeds_verbosity_cap(item: dict[str, Any], max_tokens: int = MAX_NON_CODE_TOKENS) -> bool:
    for field in ("prompt", "domain_model", "oop_arch"):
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
            rec_id = item.get("record_id", f"{jp.parent.name}-{line_no}")
            syn_type = _infer_synthetic_type(item, jp)

            chat_prompt, chat_output = _extract_chat_turns(item)
            prompt_txt = _to_str(
                item.get("prompt")
                or item.get("instruction")
                or item.get("input")
                or item.get("question")
                or chat_prompt
                or ""
            )
            output_txt = _to_str(
                item.get("output")
                or item.get("response")
                or item.get("completion")
                or item.get("answer")
                or item.get("solution")
                or item.get("target")
                or item.get("text")
                or chat_output
                or ""
            )
            labels_obj = item.get("labels") if isinstance(item.get("labels"), dict) else {}
            chosen_txt = _to_str(
                item.get("chosen")
                or item.get("chosen_response")
                or item.get("chosen_code")
                or item.get("preferred")
                or item.get("positive")
                or item.get("good")
                or item.get("accepted")
                or item.get("chosen_messages")
                or labels_obj.get("chosen")
            )
            rejected_txt = _to_str(
                item.get("rejected")
                or item.get("rejected_response")
                or item.get("rejected_code")
                or item.get("dispreferred")
                or item.get("negative")
                or item.get("bad")
                or item.get("rejected_messages")
                or labels_obj.get("rejected")
            )

            if syn_type not in VALID_SYNTHETIC_TYPES:
                rejected.append({"record_id": rec_id, "reason": f"Unknown synthetic_type: {syn_type!r}", "keys": sorted(item.keys())})
                continue
            if _exceeds_verbosity_cap({"prompt": prompt_txt, **item}):
                rejected.append({"record_id": rec_id, "reason": f"Non-code block exceeds {MAX_NON_CODE_TOKENS} token cap"})
                continue

            if syn_type == "dpo_pairs":
                if not chosen_txt or not rejected_txt:
                    rejected.append({"record_id": rec_id, "reason": "DPO pair missing chosen/rejected", "keys": sorted(item.keys())})
                    continue
            elif syn_type == "clarify":
                low_out = output_txt.lower()
                has_unknown = (
                    bool(item.get("unknowns"))
                    or bool(item.get("questions"))
                    or bool(item.get("clarifications"))
                    or bool(item.get("gather_steps"))
                    or bool(item.get("files_to_read"))
                    or any(
                        tok in low_out
                        for tok in (
                            "<|unknown|>",
                            "<|gather|>",
                            "<|clarify|>",
                            "<|retrieve|>",
                            "unknown",
                            "clarif",
                            "gather",
                            "retrieve",
                        )
                    )
                )
                if not has_unknown:
                    rejected.append({"record_id": rec_id, "reason": "Clarify record missing explicit unknowns/<|UNKNOWN|>", "keys": sorted(item.keys())})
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
                prompt=prompt_txt,
                requirements=item.get("requirements", []),
                constraints=item.get("constraints", []),
                source_code=src or output_txt,
                verification=verification,
                labels=item.get("labels", {"chosen": chosen_txt, "rejected": rejected_txt}),
                provenance={"source": "synthetic_verified", "origin_file": str(jp.parent.name + "/" + jp.name)},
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
    compact_res = {
        "accepted_count": res["accepted_count"],
        "rejected_count": res["rejected_count"],
        "shards_count": len(res["shards"]),
        "rejected_sample": res["rejected"][:5],
    }
    print(json.dumps(compact_res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
