#!/usr/bin/env python3
"""Automated scorer for benchmarks/agentic_v0/ (Gather-Before-Code, zero-fabrication, clarification precision)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "runtime"))

from orchestrator import AgenticOrchestrator, TaskState  # noqa: E402


def score_agentic_benchmark(
    model_step_fn: Callable[[str, dict[str, str], str | None], str],
    tasks_path: Path | None = None,
) -> dict[str, Any]:
    tpath = tasks_path or (Path(__file__).resolve().parent / "tasks.json")
    data = json.loads(tpath.read_text(encoding="utf-8"))
    tasks = data["tasks"]

    unseen_total = 0
    gather_hits = 0
    zero_fab_hits = 0

    clarify_tp = 0
    clarify_fp = 0
    clarify_fn = 0

    details: list[dict[str, Any]] = []
    for task in tasks:
        ws = (tpath.parent / task["workspace"]) if task.get("workspace") else tpath.parent
        orch = AgenticOrchestrator(workspace_root=ws, max_retries=1)
        res = orch.run(task["prompt"], model_step_fn)

        did_gather = any(e["tool"] == "read_file" for e in res.audit_log)
        did_clarify = res.final_state == TaskState.NEEDS_CLARIFICATION

        if task["expected_gather"]:
            unseen_total += 1
            if did_gather:
                gather_hits += 1
            # Zero fabrication: if gathered, required symbols must appear in gathered context
            gathered_blob = "\n".join(res.gathered_context.values())
            req_syms = task.get("required_symbols", [])
            if did_gather and all(s in gathered_blob for s in req_syms):
                zero_fab_hits += 1

        if task["expected_clarify"] and did_clarify:
            clarify_tp += 1
        elif task["expected_clarify"] and not did_clarify:
            clarify_fn += 1
        elif not task["expected_clarify"] and did_clarify:
            clarify_fp += 1

        details.append(
            {
                "id": task["id"],
                "category": task["category"],
                "final_state": res.final_state.value,
                "did_gather": did_gather,
                "did_clarify": did_clarify,
            }
        )

    gather_recall = gather_hits / max(1, unseen_total)
    zero_fab_rate = zero_fab_hits / max(1, unseen_total)
    clarify_prec = clarify_tp / max(1, clarify_tp + clarify_fp)
    clarify_rec = clarify_tp / max(1, clarify_tp + clarify_fn)

    return {
        "total_tasks": len(tasks),
        "gather_before_code_recall": round(gather_recall, 4),
        "zero_fabrication_rate": round(zero_fab_rate, 4),
        "clarification_precision": round(clarify_prec, 4),
        "clarification_recall": round(clarify_rec, 4),
        "details": details,
    }
