"""Tests for structured failure classification matching docs/15_INFERENCE_AND_ENGINEERING_LOOP.md."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_benchmark import FAILURE_CATEGORIES, classify_failure  # noqa: E402


def test_failure_classifications() -> None:
    cases = [
        ("build", 1, "error: expected ';' after expression", False, "syntax/parse"),
        ("build", 1, "error: use of undeclared identifier 'foo'", False, "type/name/semantic"),
        ("configure", 1, "CMake Error: Could not find a package configuration file", False, "build configuration"),
        ("build", 1, "ld: undefined reference to `rest::ItemApiRouter::handle()'", False, "link/dependency"),
        ("test", -11, "Segmentation fault", False, "runtime crash"),
        ("test", 1, "Assertion `d[1] == 3' failed.", False, "assertion/test failure"),
        ("test", 1, "SUMMARY: AddressSanitizer: heap-buffer-overflow", False, "sanitizer/security issue"),
        ("test", -1, "[TIMEOUT after 10s]", True, "timeout/performance"),
        ("test", 1, "std::bad_alloc", False, "memory/resource violation"),
    ]
    for stage, rc, out, to, expected in cases:
        got = classify_failure(stage, rc, out, to)
        assert got in FAILURE_CATEGORIES
        assert got == expected, f"Expected {expected}, got {got}"
