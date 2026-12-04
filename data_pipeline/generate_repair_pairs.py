#!/usr/bin/env python3
"""Deterministic bug-injection repair pair generator using real Clang + CMake diagnostics."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any


def _run_cmake_clang(project_dir: Path, timeout_sec: int = 30) -> tuple[bool, str]:
    build_dir = project_dir / "_build_diag"
    cfg = subprocess.run(
        [
            "cmake",
            "-S",
            str(project_dir),
            "-B",
            str(build_dir),
            "-DCMAKE_CXX_COMPILER=clang++",
            "-DCMAKE_CXX_FLAGS=-std=c++20",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout_sec,
    )
    if cfg.returncode != 0:
        return False, cfg.stdout
    bld = subprocess.run(
        ["cmake", "--build", str(build_dir), "--parallel", "2"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        timeout=timeout_sec,
    )
    return bld.returncode == 0, bld.stdout


def generate_repair_pairs_for_project(project_dir: Path) -> list[dict[str, Any]]:
    """Inject deterministic OOP/CMake bugs, capture Clang diagnostics, and emit repair pairs."""
    pairs: list[dict[str, Any]] = []
    project_dir = project_dir.resolve()
    cpp_files = sorted(
        [p for p in project_dir.rglob("*.cpp") if "tests" not in p.parts]
    )

    mutations = [
        (
            "const_qualifier_drop",
            "DECODER_PATCH",
            lambda txt: re.sub(r"\bconst\s+override\b", "override", txt, count=1),
        ),
        (
            "missing_include",
            "DECODER_PATCH",
            lambda txt: re.sub(r'^#include\s+"[^"]+"\n', "", txt, count=1, flags=re.MULTILINE),
        ),
        (
            "signature_mismatch",
            "DECODER_PATCH",
            lambda txt: re.sub(r"\bstd::optional<", "std::vector<", txt, count=1),
        ),
    ]

    for cpp in cpp_files:
        rel = cpp.relative_to(project_dir).as_posix()
        orig = cpp.read_text(encoding="utf-8")
        for bug_kind, route, mutator in mutations:
            broken = mutator(orig)
            if broken == orig:
                continue
            with tempfile.TemporaryDirectory(prefix="repair_gen_") as tmp:
                copy_dir = Path(tmp) / project_dir.name
                shutil.copytree(project_dir, copy_dir)
                (copy_dir / rel).write_text(broken, encoding="utf-8")
                ok, diag_out = _run_cmake_clang(copy_dir)
                if not ok:
                    pairs.append(
                        {
                            "project_id": project_dir.name,
                            "file": rel,
                            "bug_kind": bug_kind,
                            "repair_route": route,
                            "broken_code": broken,
                            "diagnostics": diag_out[-1500:],
                            "fixed_code": orig,
                        }
                    )

    # CMake target link typo mutation
    cmake_file = project_dir / "CMakeLists.txt"
    if cmake_file.exists():
        orig_cmake = cmake_file.read_text(encoding="utf-8")
        broken_cmake = re.sub(
            r"target_link_libraries\s*\(\s*test_runner\s+PRIVATE\s+([A-Za-z0-9_]+)",
            r"target_link_libraries(test_runner PRIVATE \1_missing_target",
            orig_cmake,
            count=1,
        )
        if broken_cmake != orig_cmake:
            with tempfile.TemporaryDirectory(prefix="repair_cmake_") as tmp:
                copy_dir = Path(tmp) / project_dir.name
                shutil.copytree(project_dir, copy_dir)
                (copy_dir / "CMakeLists.txt").write_text(broken_cmake, encoding="utf-8")
                ok, diag_out = _run_cmake_clang(copy_dir)
                if not ok:
                    pairs.append(
                        {
                            "project_id": project_dir.name,
                            "file": "CMakeLists.txt",
                            "bug_kind": "cmake_target_typo",
                            "repair_route": "DEP_GRAPH_FIX",
                            "broken_code": broken_cmake,
                            "diagnostics": diag_out[-1500:],
                            "fixed_code": orig_cmake,
                        }
                    )
    return pairs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate deterministic Clang repair pairs")
    parser.add_argument("project_dirs", nargs="+", help="Valid C++20 CMake project directories")
    parser.add_argument("-o", "--output", default="data_pipeline/repair_pairs.jsonl")
    args = parser.parse_args(argv)

    all_pairs: list[dict[str, Any]] = []
    for p in args.project_dirs:
        all_pairs.extend(generate_repair_pairs_for_project(Path(p)))

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for rec in all_pairs:
            fh.write(json.dumps(rec) + "\n")
    print(f"Generated {len(all_pairs)} repair pairs -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
