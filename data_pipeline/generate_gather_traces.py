#!/usr/bin/env python3
"""Deterministic hidden-header Gather-Before-Code trace generator (REQ-AG1 / REQ-AG2)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data_pipeline"))

from repo_to_oop_trace import _is_clean_source, _read_task_summary  # noqa: E402


def generate_gather_traces_for_project(
    project_dir: Path,
    tokenizer: Tokenizer,
    max_headers: int = 4,
    max_impls: int = 4,
) -> list[dict[str, Any]]:
    """Hide .hpp & CMakeLists.txt initially and emit terse Gather-Before-Code traces."""
    project_dir = project_dir.resolve()
    cmake_path = project_dir / "CMakeLists.txt"
    header_paths = sorted(
        [p for p in project_dir.rglob("*") if p.is_file() and p.suffix in (".hpp", ".h") and _is_clean_source(p, project_dir)]
    )[:max_headers]
    impl_paths = sorted(
        [p for p in project_dir.rglob("*") if p.is_file() and p.suffix in (".cpp", ".cc") and "tests" not in p.parts and _is_clean_source(p, project_dir)]
    )[:max_impls]

    if not header_paths or not impl_paths:
        return []

    task_goal = _read_task_summary(project_dir)
    cmake_txt = cmake_path.read_text(encoding="utf-8", errors="replace") if cmake_path.exists() else ""
    hdr_list = ", ".join(hp.relative_to(project_dir).as_posix() for hp in header_paths)
    hdr_contents = "\n".join(
        f"<|file_start|>{hp.relative_to(project_dir).as_posix()}\n{hp.read_text(encoding='utf-8', errors='replace')}\n<|file_end|>"
        for hp in header_paths
    )

    records: list[dict[str, Any]] = []
    for sp in impl_paths:
        rel_cpp = sp.relative_to(project_dir).as_posix()
        cpp_txt = sp.read_text(encoding="utf-8", errors="replace")
        trace = (
            f"<|task|> {task_goal}\n"
            f"<|UNKNOWN|> Need project headers and CMake targets before implementing {rel_cpp}.\n"
            f"<|gather|> read_file(CMakeLists.txt, {hdr_list})\n"
            f"<|deps_build|>\n{cmake_txt}\n"
            f"<|headers|>\n{hdr_contents}\n"
            f"<|oop_arch|> project={project_dir.name}; target_impl={rel_cpp}; headers={len(header_paths)}\n"
            f"<|impl|>\n<|file_start|>{rel_cpp}\n{cpp_txt}\n<|file_end|>"
        )
        ids = tokenizer.encode(trace).ids
        records.append(
            {
                "project_id": f"{project_dir.name}#gather#{sp.stem}",
                "trace_kind": "agentic_gather",
                "token_ids": torch.tensor(ids, dtype=torch.uint16),
            }
        )
    return records
