"""Unit and integration tests for runtime/orchestrator.py, evaluation/eval_ablation.py, and benchmarks/agentic_v0/."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "runtime"))
sys.path.insert(0, str(ROOT / "evaluation"))
sys.path.insert(0, str(ROOT / "benchmarks" / "agentic_v0"))
sys.path.insert(0, str(ROOT / "data_pipeline"))
sys.path.insert(0, str(ROOT / "model"))

from architecture import ModelConfig  # noqa: E402
from build_corpus import load_benchmark_blocklist_hashes  # noqa: E402
from eval_ablation import check_non_code_verbosity, run_ablation  # noqa: E402
from orchestrator import AgenticOrchestrator, FailureRoute, TaskState  # noqa: E402
from score_agentic import score_agentic_benchmark  # noqa: E402


def test_orchestrator_gather_compile_repair_and_security(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    (ws / "include").mkdir(parents=True)
    (ws / "include" / "calc.hpp").write_text("#pragma once\nint add_one(int x);\n", encoding="utf-8")
    (ws / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.20)\nproject(calc LANGUAGES CXX)\nset(CMAKE_CXX_STANDARD 20)\n"
        "add_executable(calc_test src/calc.cpp)\ninclude_directories(include)\nenable_testing()\n"
        "add_test(NAME calc_test COMMAND calc_test)\n",
        encoding="utf-8",
    )

    orch = AgenticOrchestrator(
        workspace_root=ws,
        max_retries=2,
        retrieve_hook=lambda q: f"doc_hit:{q}",
    )

    # Path traversal must be blocked
    with pytest.raises(PermissionError):
        orch.safe_read_file("../../etc/passwd")

    # Step 1: gather -> Step 2: broken code -> Step 3: repaired code -> COMPLETED
    def model_fn(prompt: str, gathered: dict[str, str], feedback: str | None) -> str:
        if not gathered:
            return "<|gather|> read_file(include/calc.hpp)\n<|retrieve|> add_one spec"
        if feedback and "DECODER_PATCH" in feedback:
            return (
                "<|impl|>\n<|file_start|>src/calc.cpp\n"
                '#include "calc.hpp"\nint add_one(int x) { return x + 1; }\n'
                "int main() { return add_one(41) == 42 ? 0 : 1; }\n<|file_end|>"
            )
        return (
            "<|impl|>\n<|file_start|>src/calc.cpp\n"
            '#include "calc.hpp"\nint add_one(int x) { return x + ; }\n<|file_end|>'
        )

    res = orch.run("Implement add_one", model_fn)
    assert res.final_state == TaskState.COMPLETED
    assert res.retries_used == 1
    assert res.failure_route == FailureRoute.DECODER_PATCH
    assert "include/calc.hpp" in res.gathered_context
    assert "retrieve:add_one spec" in res.gathered_context

    # Verify <|clarify|> pauses cleanly
    res_clarify = orch.run("Vague task", lambda _p, _g, _f: "<|clarify|>\n- Which DB?")
    assert res_clarify.final_state == TaskState.NEEDS_CLARIFICATION
    assert res_clarify.clarifying_questions == ["Which DB?"]


def test_eval_ablation_report_and_verbosity(tmp_path: Path) -> None:
    assert check_non_code_verbosity("<|oop_arch|> Short 3-line summary.\n<|impl|> code", max_tokens=80) is True
    assert check_non_code_verbosity("<|oop_arch|> " + " ".join(["w"] * 85), max_tokens=80) is False

    # Run ablation on a 1-task subset using a tiny ModelConfig for fast CPU verification
    sub_tasks = tmp_path / "tasks"
    t1 = sub_tasks / "oop_02_plugin_pipeline"
    t1.mkdir(parents=True)
    for f in (ROOT / "benchmarks" / "seed_v0" / "tasks" / "oop_02_plugin_pipeline").rglob("*"):
        if f.is_file():
            dest = t1 / f.relative_to(ROOT / "benchmarks" / "seed_v0" / "tasks" / "oop_02_plugin_pipeline")
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(f.read_bytes())

    cfg = ModelConfig(
        vocab_size=49152,
        max_seq_len=64,
        d_model=64,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        d_ff=128,
        d_ctx=32,
        d_sym=32,
        n_sym_slots=4,
        n_sym_iters=2,
        cross_attn_layers=(1, 3),
    )
    report_path = tmp_path / "ablation.md"
    res = run_ablation(
        checkpoint_path=None,
        tokenizer_path=ROOT / "tokenizer" / "cpp20_bpe.json",
        tasks_dir=sub_tasks,
        report_out=report_path,
        cfg=cfg,
    )
    assert report_path.exists()
    md = report_path.read_text(encoding="utf-8")
    assert "## Metrics" in md
    assert "source_only" in md and "compiler_aware" in md
    assert res["source_only"]["avg_cpu_ms_per_token"] > 0.0


def test_agentic_v0_benchmark_and_blocklist() -> None:
    blocked = load_benchmark_blocklist_hashes()
    assert len(blocked) >= 10  # covers both seed_v0 and agentic_v0 headers

    def policy_fn(prompt: str, gathered: dict[str, str], _fb: str | None) -> str:
        low = prompt.lower()
        if ("workspace" in low or "repository" in low) and not gathered:
            if "ispatialmixer" in low:
                return "<|gather|> read_file(include/spatial_mixer.hpp)"
            if "iterrainpass" in low:
                return "<|gather|> read_file(include/terrain_pass.hpp)"
            if "iframecodec" in low:
                return "<|gather|> read_file(include/frame_codec.hpp)"
        if any(k in low for k in ("build a 3d game", "rest api for orders", "fast cache service", "zero heap", "-std=c++11")):
            return "<|clarify|>\n- Please resolve missing/contradictory constraints."
        return "<|impl|>\n<|file_start|>CMakeLists.txt\ncmake_minimum_required(VERSION 3.20)\n<|file_end|>"

    scores = score_agentic_benchmark(policy_fn)
    assert scores["total_tasks"] == 10
    assert scores["gather_before_code_recall"] == 1.0
    assert scores["zero_fabrication_rate"] == 1.0
    assert scores["clarification_precision"] == 1.0
