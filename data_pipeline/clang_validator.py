"""Clang C++20 validation for single-file algorithms and multi-file CMake projects."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any


def _clang_version() -> str:
    try:
        out = subprocess.check_output(["clang++", "--version"], text=True, stderr=subprocess.STDOUT)
        return out.splitlines()[0].strip() if out else "unknown"
    except Exception:
        return "unknown"


def validate_single_file_cpp20(
    source_code: str,
    timeout_sec: int = 15,
    include_dirs: list[Path] | None = None,
) -> dict[str, Any]:
    """Syntax and compile check a single-file C++20 unit with clang++."""
    ver = _clang_version()
    with tempfile.TemporaryDirectory(prefix="dp_single_") as tmp:
        tmp_path = Path(tmp)
        src_file = tmp_path / "unit.cpp"
        src_file.write_text(source_code, encoding="utf-8")

        cmd = ["clang++", "-std=c++20", "-fsyntax-only", "-Wall", "-Wextra"]
        for inc in include_dirs or []:
            cmd.extend(["-I", str(inc)])
        cmd.append(str(src_file))

        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_sec,
        )
        passed = proc.returncode == 0
        return {
            "parse": "passed" if passed else "failed",
            "compile": "passed" if passed else "failed",
            "tests_passed": 0,
            "tests_failed": 0,
            "timeout": False,
            "memory_limit_exceeded": False,
            "toolchain": {"compiler": "clang++", "version": ver, "standard": "c++20"},
            "diagnostics_tail": proc.stdout[-800:],
        }


def validate_cmake_project(project_dir: Path, timeout_sec: int = 45) -> dict[str, Any]:
    """Configure, build with Clang C++20, and run ctest in an isolated temp dir."""
    ver = _clang_version()
    with tempfile.TemporaryDirectory(prefix="dp_cmake_") as tmp:
        tmp_path = Path(tmp)
        src_copy = tmp_path / "src"
        build_dir = tmp_path / "build"
        shutil.copytree(project_dir, src_copy)
        build_dir.mkdir(parents=True, exist_ok=True)

        cfg = subprocess.run(
            [
                "cmake",
                "-S",
                str(src_copy),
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
            return {
                "parse": "failed",
                "compile": "failed",
                "tests_passed": 0,
                "tests_failed": 0,
                "timeout": False,
                "memory_limit_exceeded": False,
                "toolchain": {"compiler": "clang++", "version": ver, "standard": "c++20"},
                "diagnostics_tail": cfg.stdout[-800:],
            }

        bld = subprocess.run(
            ["cmake", "--build", str(build_dir), "--parallel", "2"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_sec,
        )
        if bld.returncode != 0:
            return {
                "parse": "passed",
                "compile": "failed",
                "tests_passed": 0,
                "tests_failed": 0,
                "timeout": False,
                "memory_limit_exceeded": False,
                "toolchain": {"compiler": "clang++", "version": ver, "standard": "c++20"},
                "diagnostics_tail": bld.stdout[-800:],
            }

        tst = subprocess.run(
            ["ctest", "--test-dir", str(build_dir), "--output-on-failure"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_sec,
        )
        tests_ok = tst.returncode == 0
        return {
            "parse": "passed",
            "compile": "passed",
            "tests_passed": 1 if tests_ok else 0,
            "tests_failed": 0 if tests_ok else 1,
            "timeout": False,
            "memory_limit_exceeded": False,
            "toolchain": {"compiler": "clang++", "version": ver, "standard": "c++20"},
            "diagnostics_tail": tst.stdout[-800:],
        }
