"""Canonical dataset schema v0.1 matching docs/13_DATASET_SPECIFICATION.md."""

from __future__ import annotations

from typing import Any

REQUIRED_TOP_LEVEL_KEYS = (
    "record_id",
    "schema_version",
    "task_family",
    "language",
    "language_version",
    "difficulty",
    "prompt",
    "requirements",
    "constraints",
    "assumptions",
    "unknowns",
    "candidate_approaches",
    "selected_approach",
    "implementation_plan",
    "source_code",
    "program_context",
    "compiler_context",
    "tests",
    "verification",
    "labels",
    "provenance",
    "quality_status",
)


def make_record(
    *,
    record_id: str,
    task_family: str,
    difficulty: str,
    prompt: str,
    source_code: str,
    constraints: list[dict[str, Any]] | None = None,
    requirements: list[str] | None = None,
    tests: list[dict[str, Any]] | None = None,
    program_context: dict[str, Any] | None = None,
    compiler_context: dict[str, Any] | None = None,
    verification: dict[str, Any] | None = None,
    labels: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
    quality_status: str = "unreviewed",
) -> dict[str, Any]:
    return {
        "record_id": record_id,
        "schema_version": "0.1",
        "task_family": task_family,
        "language": "cpp",
        "language_version": "c++20",
        "difficulty": difficulty,
        "prompt": prompt,
        "requirements": requirements or [],
        "constraints": constraints or [],
        "assumptions": [],
        "unknowns": [],
        "candidate_approaches": [],
        "selected_approach": {},
        "implementation_plan": [],
        "source_code": source_code,
        "program_context": program_context or {},
        "compiler_context": compiler_context or {},
        "tests": tests or [],
        "verification": verification or {},
        "labels": labels or {},
        "provenance": provenance or {},
        "quality_status": quality_status,
    }


def validate_record_schema(record: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for key in REQUIRED_TOP_LEVEL_KEYS:
        if key not in record:
            errors.append(f"Missing required key: {key}")
    if record.get("schema_version") != "0.1":
        errors.append(f"Expected schema_version '0.1', got {record.get('schema_version')!r}")
    if record.get("language") != "cpp":
        errors.append(f"Expected language 'cpp', got {record.get('language')!r}")
    if record.get("language_version") != "c++20":
        errors.append(f"Expected language_version 'c++20', got {record.get('language_version')!r}")
    return errors
