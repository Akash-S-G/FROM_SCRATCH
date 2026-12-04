#!/usr/bin/env python3
"""Modular dataset ingestion, license audit, deduplication, and Clang validation pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from clang_validator import validate_cmake_project, validate_single_file_cpp20  # noqa: E402
from dedup import Deduplicator  # noqa: E402
from license_audit import audit_license  # noqa: E402
from schema import make_record, validate_record_schema  # noqa: E402


def _read_project_bundle(project_dir: Path) -> tuple[str, dict[str, str]]:
    files: dict[str, str] = {}
    for p in sorted(project_dir.rglob("*")):
        if p.is_file() and p.suffix in (".hpp", ".h", ".cpp", ".cc", ".txt"):
            rel = p.relative_to(project_dir).as_posix()
            files[rel] = p.read_text(encoding="utf-8", errors="replace")
    bundled = "\n".join(f"// FILE: {k}\n{v}" for k, v in files.items())
    return bundled, files


def run_pipeline(
    manifest_path: Path,
    output_jsonl: Path | None = None,
    validate_clang: bool = True,
) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base_dir = manifest_path.parent
    dedup = Deduplicator()

    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for item in manifest.get("items", []):
        rec_id = item["record_id"]
        lic = audit_license(item.get("license"))
        if not lic.allowed:
            rejected.append({"record_id": rec_id, "reason": lic.reason})
            continue

        kind = item["kind"]  # "single_file" or "cmake_project"
        if kind == "single_file":
            src_path = (base_dir / item["source_path"]).resolve()
            source_code = src_path.read_text(encoding="utf-8")
            files_map = {src_path.name: source_code}
        elif kind == "cmake_project":
            proj_dir = (base_dir / item["project_dir"]).resolve()
            source_code, files_map = _read_project_bundle(proj_dir)
        else:
            rejected.append({"record_id": rec_id, "reason": f"Unsupported kind: {kind}"})
            continue

        dup = dedup.check_and_register(rec_id, source_code)
        if dup.is_duplicate:
            rejected.append(
                {
                    "record_id": rec_id,
                    "reason": f"Duplicate ({dup.match_type}) of {dup.matched_record_id}",
                }
            )
            continue

        if validate_clang:
            if kind == "single_file":
                inc_dirs = [(base_dir / p).resolve() for p in item.get("include_dirs", [])]
                verification = validate_single_file_cpp20(source_code, include_dirs=inc_dirs)
            else:
                verification = validate_cmake_project((base_dir / item["project_dir"]).resolve())
        else:
            verification = {"parse": "skipped", "compile": "skipped"}

        compile_ok = verification.get("compile") == "passed"
        tests_ok = verification.get("tests_failed", 0) == 0
        quality_status = (
            "mechanically_validated"
            if (validate_clang and compile_ok and tests_ok)
            else ("unreviewed" if not validate_clang else "failed_validation")
        )

        record = make_record(
            record_id=rec_id,
            task_family=item.get("task_family", "codebase_engineering"),
            difficulty=item.get("difficulty", "medium"),
            prompt=item["prompt"],
            requirements=item.get("requirements", []),
            constraints=item.get("constraints", []),
            source_code=source_code,
            program_context={"files": list(files_map.keys()), "project_kind": kind},
            verification=verification,
            labels={"domain": item.get("domain", "general")},
            provenance={
                "source_name": item.get("source_name", "local_seed"),
                "source_url": item.get("source_url", ""),
                "license": lic.license_id,
                "license_audit": "passed",
                "dedup_fingerprint": dup.fingerprint,
            },
            quality_status=quality_status,
        )
        schema_errs = validate_record_schema(record)
        if schema_errs:
            rejected.append({"record_id": rec_id, "reason": "; ".join(schema_errs)})
            continue

        accepted.append(record)

    if output_jsonl is not None:
        output_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with output_jsonl.open("w", encoding="utf-8") as fh:
            for rec in accepted:
                fh.write(json.dumps(rec) + "\n")

    return {
        "total_items": len(manifest.get("items", [])),
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "accepted_ids": [r["record_id"] for r in accepted],
        "rejected": rejected,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run C++20 dataset aggregation pipeline")
    parser.add_argument("manifest", help="Path to manifest JSON")
    parser.add_argument("-o", "--output", help="Path to output JSONL")
    parser.add_argument("--no-clang", action="store_true", help="Skip Clang validation")
    args = parser.parse_args(argv)

    summary = run_pipeline(
        manifest_path=Path(args.manifest),
        output_jsonl=Path(args.output) if args.output else None,
        validate_clang=not args.no_clang,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
