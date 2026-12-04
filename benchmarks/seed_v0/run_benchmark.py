#!/usr/bin/env python3
"""Deterministic sandboxed C++20 evaluation runner for benchmarks/seed_v0/.

Executes CMake + Clang C++20 + ASan/UBSan in an isolated temporary directory
per task and emits structured failure classifications matching
docs/15_INFERENCE_AND_ENGINEERING_LOOP.md.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

# Failure classifications from docs/15_INFERENCE_AND_ENGINEERING_LOOP.md (Section 6)
FAILURE_CATEGORIES = (
    "syntax/parse",
    "type/name/semantic",
    "build configuration",
    "link/dependency",
    "runtime crash",
    "assertion/test failure",
    "wrong output",
    "timeout/performance",
    "memory/resource violation",
    "sanitizer/security issue",
    "environment or tool failure",
    "invalid test oracle",
)


def classify_failure(stage: str, returncode: int, output: str, timed_out: bool = False) -> str:
    """Classify a failure into the exact docs/15 Section 6 taxonomy."""
    if timed_out:
        return "timeout/performance"

    low = output.lower()

    if stage == "configure":
        if "could not find" in low or "find_package" in low or "cmake error" in low:
            return "build configuration"
        return "environment or tool failure"

    if stage == "build":
        if "undefined reference" in low or "ld.lld:" in low or "ld:" in low or "linker command failed" in low or "cannot find -l" in low:
            return "link/dependency"
        if any(
            m in low
            for m in (
                "expected ';'",
                "expected '}'",
                "expected ')'",
                "expected expression",
                "expected unqualified-id",
                "parse error",
                "stray",
                "unterminated",
            )
        ):
            return "syntax/parse"
        if any(
            m in low
            for m in (
                "use of undeclared identifier",
                "no matching function",
                "cannot convert",
                "no member named",
                "incomplete type",
                "does not name a type",
                "constraint not satisfied",
                "error:",
            )
        ):
            return "type/name/semantic"
        return "build configuration"

    if stage == "test":
        if "addresssanitizer" in low or "undefinedbehaviorsanitizer" in low or "leak" in low or "runtime error:" in low:
            return "sanitizer/security issue"
        if "bad_alloc" in low or "out of memory" in low or "cannot allocate memory" in low:
            return "memory/resource violation"
        if "assertion" in low or "assert(" in low or "failed" in low:
            return "assertion/test failure"
        if returncode < 0 or "segmentation fault" in low or "aborted" in low or "sigsegv" in low or "sigabrt" in low:
            return "runtime crash"
        return "wrong output"

    return "environment or tool failure"


def _sandbox_preexec() -> None:
    """Apply safe sandbox resource limits without breaking ASan virtual shadow map."""
    os.setsid()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _deterministic_env() -> dict[str, str]:
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": "/tmp",
        "TZ": "UTC",
        "LC_ALL": "C",
        "LANG": "C",
        "ASAN_OPTIONS": "detect_leaks=1:abort_on_error=1:symbolize=1",
        "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1",
    }
    return env


def _run_step(cmd: list[str], cwd: Path, timeout_sec: int) -> tuple[int, str, bool]:
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=_deterministic_env(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout_sec,
            preexec_fn=_sandbox_preexec,
        )
        return proc.returncode, proc.stdout, False
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        return -1, out + f"\n[TIMEOUT after {timeout_sec}s]", True
    except OSError as exc:
        return -1, f"[OS_ERROR] {exc}", False


def run_task(task_dir: Path) -> dict[str, Any]:
    meta = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
    task_id = meta["id"]
    timeout_sec = int(meta.get("time_limit_sec", 15))

    with tempfile.TemporaryDirectory(prefix=f"seed_v0_{task_id}_") as tmp_root:
        tmp_path = Path(tmp_root)
        src_copy = tmp_path / "src_project"
        build_dir = tmp_path / "build"
        shutil.copytree(task_dir, src_copy)
        build_dir.mkdir(parents=True, exist_ok=True)

        # 1. Configure with CMake + Clang + ASan/UBSan
        cfg_cmd = [
            "cmake",
            "-S",
            str(src_copy),
            "-B",
            str(build_dir),
            "-DCMAKE_CXX_COMPILER=clang++",
            "-DCMAKE_BUILD_TYPE=Debug",
            "-DCMAKE_CXX_FLAGS=-std=c++20 -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined",
            "-DCMAKE_EXE_LINKER_FLAGS=-fsanitize=address,undefined",
        ]
        rc, out, timed_out = _run_step(cfg_cmd, tmp_path, timeout_sec)
        if rc != 0 or timed_out:
            return {
                "task_id": task_id,
                "category": meta["category"],
                "passed": False,
                "verification_status": "failed",
                "failed_stage": "configure",
                "failure_classification": classify_failure("configure", rc, out, timed_out),
                "output_tail": out[-1200:],
            }

        # 2. Build
        build_cmd = ["cmake", "--build", str(build_dir), "--parallel", "2"]
        rc, out, timed_out = _run_step(build_cmd, tmp_path, timeout_sec)
        if rc != 0 or timed_out:
            return {
                "task_id": task_id,
                "category": meta["category"],
                "passed": False,
                "verification_status": "failed",
                "failed_stage": "build",
                "failure_classification": classify_failure("build", rc, out, timed_out),
                "output_tail": out[-1200:],
            }

        # 3. Test with CTest
        test_cmd = ["ctest", "--test-dir", str(build_dir), "--output-on-failure"]
        rc, out, timed_out = _run_step(test_cmd, tmp_path, timeout_sec)
        if rc != 0 or timed_out:
            return {
                "task_id": task_id,
                "category": meta["category"],
                "passed": False,
                "verification_status": "failed",
                "failed_stage": "test",
                "failure_classification": classify_failure("test", rc, out, timed_out),
                "output_tail": out[-1200:],
            }

        return {
            "task_id": task_id,
            "category": meta["category"],
            "passed": True,
            "verification_status": "passed_selected_sanitizers_and_tests",
            "failed_stage": None,
            "failure_classification": None,
            "output_tail": out[-400:],
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run benchmarks/seed_v0 C++20 tasks")
    parser.add_argument(
        "--tasks-dir",
        default=str(Path(__file__).resolve().parent / "tasks"),
        help="Directory containing task subdirectories",
    )
    parser.add_argument("--task", help="Optional single task_id to run")
    parser.add_argument("-o", "--output", help="Optional path to write JSON report")
    args = parser.parse_args(argv)

    tasks_root = Path(args.tasks_dir)
    task_dirs = sorted(
        [p for p in tasks_root.iterdir() if p.is_dir() and (p / "task.json").exists()]
    )
    if args.task:
        task_dirs = [p for p in task_dirs if p.name == args.task]
        if not task_dirs:
            raise SystemExit(f"Task not found: {args.task}")

    results = [run_task(td) for td in task_dirs]
    passed = sum(1 for r in results if r["passed"])
    report = {
        "benchmark": "seed_v0",
        "toolchain": "clang++ C++20 + ASan + UBSan",
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "results": results,
    }

    rendered = json.dumps(report, indent=2)
    if args.output:
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
