#!/usr/bin/env python3
"""Checkpoint ablation evaluator: source_only vs compiler_aware on benchmarks/seed_v0/."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "model"))
sys.path.insert(0, str(ROOT / "runtime"))
sys.path.insert(0, str(ROOT / "tools" / "cpp_context_extractor"))

from architecture import CompilerAwareCodeModel, ModelConfig  # noqa: E402
from compiler_guard import TwoTierCompilerGuard  # noqa: E402
from extract_context import PersistentPrefixExtractor, extract_project_oop_graph  # noqa: E402
from graph_adapter import context_json_to_tensors  # noqa: E402
from orchestrator import AgenticOrchestrator, TaskState  # noqa: E402

_FILE_BLOCK_RE = re.compile(r"<\|file_start\|>([^\n]+)\n(.*?)<\|file_end\|>", re.DOTALL)
_NON_CODE_SECTION_RE = re.compile(
    r"(<\|domain_model\|>|<\|oop_arch\|>|<\|plan\|>|<\|clarify\|>)(.*?)(?=<\|[a-zA-Z_]+\|>|$)",
    re.DOTALL,
)


def check_non_code_verbosity(text: str, max_tokens: int = 80) -> bool:
    for _, body in _NON_CODE_SECTION_RE.findall(text):
        if len(body.split()) > max_tokens:
            return False
    return True


def _run_checkpoint_decode(
    model: CompilerAwareCodeModel,
    tokenizer: Tokenizer,
    task_dir: Path,
    mode: str,
    max_new_tokens: int = 16,
) -> tuple[str, float]:
    """Decode a short continuation on CPU and measure ms/token."""
    prompt_json = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
    prompt_txt = f"<|task|> {prompt_json['prompt']}\n<|headers|>\n"
    ids = torch.tensor([tokenizer.encode(prompt_txt).ids[:64]], dtype=torch.long)

    id_to_token = {tid: tok for tok, tid in tokenizer.get_vocab().items()}
    headers = sorted([p for p in task_dir.rglob("*.hpp")])
    cmake = task_dir / "CMakeLists.txt"
    proj_graph = extract_project_oop_graph(headers, cmake_path=cmake if cmake.exists() else None) if mode == "compiler_aware" else None

    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        if mode == "compiler_aware":
            with PersistentPrefixExtractor() as ext:
                guard = TwoTierCompilerGuard(
                    id_to_token=id_to_token,
                    vocab_size=model.cfg.vocab_size,
                    tier2_extractor=lambda b: ext.extract_bytes(b, boundary=len(b), virtual_filename="gen.cpp"),
                )
                guard.tier1.step_token_text("<|headers|>")
                env = guard.refresh_tier2(b"class IPlaceholder { public: virtual ~IPlaceholder() = default; };")
                ctx_tensors, _ = context_json_to_tensors(env, model.cfg)
                if proj_graph:
                    ctx_tensors["node_kinds"][0, 0] = 15  # PureVirtualInterface anchor
                out = model(input_ids=ids, use_cache=True, **ctx_tensors)
                kvs = out["past_key_values"]
                cur = torch.argmax(guard.apply_tier1_mask(out["logits"][0, -1, :])).view(1, 1)
                gen_ids = [int(cur.item())]
                for _ in range(max_new_tokens - 1):
                    step = model(input_ids=cur, past_key_values=kvs, use_cache=True)
                    kvs = step["past_key_values"]
                    nxt = torch.argmax(guard.apply_tier1_mask(step["logits"][0, -1, :])).view(1, 1)
                    gen_ids.append(int(nxt.item()))
                    guard.step_and_maybe_refresh(id_to_token.get(gen_ids[-1], ""), b"")
                    cur = nxt
        else:
            out = model(input_ids=ids, use_cache=True)
            kvs = out["past_key_values"]
            cur = torch.argmax(out["logits"][0, -1, :]).view(1, 1)
            gen_ids = [int(cur.item())]
            for _ in range(max_new_tokens - 1):
                step = model(input_ids=cur, past_key_values=kvs, use_cache=True)
                kvs = step["past_key_values"]
                cur = torch.argmax(step["logits"][0, -1, :]).view(1, 1)
                gen_ids.append(int(cur.item()))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_tok = elapsed_ms / float(max(1, max_new_tokens))
    decoded = tokenizer.decode(gen_ids, skip_special_tokens=False)
    return decoded, ms_per_tok


def evaluate_mode(
    mode: str,
    tasks_dir: Path,
    model: CompilerAwareCodeModel,
    tokenizer: Tokenizer,
    override_generator: Optional[Callable[[Path, str], tuple[str, float]]] = None,
) -> dict[str, Any]:
    task_dirs = sorted([p for p in tasks_dir.iterdir() if p.is_dir() and (p / "task.json").exists()])
    n = len(task_dirs)
    compiled = 0
    linked = 0
    tests_passed = 0
    asan_clean = 0
    verbosity_ok = 0
    latencies: list[float] = []
    per_task: list[dict[str, Any]] = []

    for td in task_dirs:
        if override_generator is not None:
            gen_text, ms_per_tok = override_generator(td, mode)
        else:
            gen_text, ms_per_tok = _run_checkpoint_decode(model, tokenizer, td, mode)
        latencies.append(ms_per_tok)
        v_ok = check_non_code_verbosity(gen_text)
        if v_ok:
            verbosity_ok += 1

        files = {m.group(1).strip(): m.group(2) for m in _FILE_BLOCK_RE.finditer(gen_text)}
        if not files:
            # No valid file blocks generated -> fails compilation/link/test
            per_task.append({"task_id": td.name, "passed": False, "failure": "no_file_blocks", "ms_per_tok": ms_per_tok})
            continue

        orch = AgenticOrchestrator(workspace_root=td, max_retries=0)
        res = orch.run(td.name, lambda _p, _g, _f, txt=gen_text: txt)
        fcls = res.failure_classification
        if res.final_state == TaskState.COMPLETED:
            compiled += 1
            linked += 1
            tests_passed += 1
            asan_clean += 1
        elif fcls in ("assertion/test failure", "wrong output", "timeout/performance"):
            compiled += 1
            linked += 1
            asan_clean += 1
        elif fcls == "sanitizer/security issue":
            compiled += 1
            linked += 1
        elif fcls == "link/dependency":
            compiled += 1

        per_task.append(
            {
                "task_id": td.name,
                "passed": res.final_state == TaskState.COMPLETED,
                "failure": fcls,
                "ms_per_tok": round(ms_per_tok, 3),
            }
        )

    return {
        "mode": mode,
        "n_tasks": n,
        "compile_rate": round(compiled / max(1, n), 4),
        "link_rate": round(linked / max(1, n), 4),
        "test_pass_rate": round(tests_passed / max(1, n), 4),
        "asan_ubsan_clean_rate": round(asan_clean / max(1, n), 4),
        "verbosity_pass_rate": round(verbosity_ok / max(1, n), 4),
        "avg_cpu_ms_per_token": round(sum(latencies) / max(1, len(latencies)), 3),
        "per_task": per_task,
    }


def render_experiment_markdown(
    checkpoint_label: str,
    base_res: dict[str, Any],
    exp_res: dict[str, Any],
) -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    def row(label: str, key: str, is_pct: bool = True) -> str:
        b = base_res[key]
        e = exp_res[key]
        d = round(e - b, 4)
        fmt = (lambda v: f"{v*100:.1f}%") if is_pct else (lambda v: f"{v:.3f}")
        dfmt = f"{d*100:+.1f}%" if is_pct else f"{d:+.3f}"
        return f"| {label} | {fmt(b)} | {fmt(e)} | {dfmt} | n={exp_res['n_tasks']} |"

    return "\n".join(
        [
            "# Experiment Record — Compiler-Aware Ablation",
            "",
            "## Metadata",
            f"- Experiment ID: eval-ablation-{now}",
            f"- Date: {now}",
            "- Owner: antigravity",
            "- Research hypothesis: TwoTierCompilerGuard + Project OOP Graph improves C++20 synthesis over source_only.",
            "- Status: Completed",
            "",
            "## Question",
            "- Does `compiler_aware` decoding improve compile/link/test/sanitizer rates over `source_only`?",
            "",
            "## Conditions",
            f"- Base model/checkpoint: `{checkpoint_label}`",
            "- Compiler/toolchain/version/flags: `clang++ -std=c++20 -fsanitize=address,undefined`",
            "- Hardware and runtime: CPU",
            "",
            "## Baselines and controls",
            "- Baseline configuration: `source_only`",
            "- Experiment configuration: `compiler_aware` (`TwoTierCompilerGuard` + Two-Scope Project OOP Graph)",
            "",
            "## Metrics",
            "| Metric | Baseline (`source_only`) | Experiment (`compiler_aware`) | Delta | Sample count / uncertainty |",
            "|---|---:|---:|---:|---|",
            row("Compile rate", "compile_rate"),
            row("Link rate", "link_rate"),
            row("Unit-test pass rate", "test_pass_rate"),
            row("ASan/UBSan clean rate", "asan_ubsan_clean_rate"),
            row("Verbosity <= 80 tok/block", "verbosity_pass_rate"),
            row("CPU ms/token", "avg_cpu_ms_per_token", is_pct=False),
            "",
            "## Results",
            f"- Quantitative results: `source_only` test_pass={base_res['test_pass_rate']*100:.1f}%, `compiler_aware` test_pass={exp_res['test_pass_rate']*100:.1f}%",
            "",
            "## Artifacts",
            f"- Checkpoint: `{checkpoint_label}`",
            "- Benchmark output: `benchmarks/seed_v0/`",
            "",
        ]
    )


def run_ablation(
    checkpoint_path: Optional[Path],
    tokenizer_path: Path,
    tasks_dir: Path,
    report_out: Path,
    cfg: Optional[ModelConfig] = None,
    override_generator: Optional[Callable[[Path, str], tuple[str, float]]] = None,
) -> dict[str, Any]:
    tok = Tokenizer.from_file(str(tokenizer_path))
    model_cfg = cfg or ModelConfig.v1_small()
    model = CompilerAwareCodeModel(model_cfg)
    if checkpoint_path is not None and checkpoint_path.exists():
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])

    base_res = evaluate_mode("source_only", tasks_dir, model, tok, override_generator=override_generator)
    exp_res = evaluate_mode("compiler_aware", tasks_dir, model, tok, override_generator=override_generator)
    md = render_experiment_markdown(str(checkpoint_path or "untrained_init"), base_res, exp_res)
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(md, encoding="utf-8")
    return {"source_only": base_res, "compiler_aware": exp_res, "report_path": str(report_out)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run source_only vs compiler_aware ablation")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--tokenizer", default="tokenizer/cpp20_bpe.json")
    parser.add_argument("--tasks-dir", default="benchmarks/seed_v0/tasks")
    parser.add_argument("-o", "--output", default="evaluation/ablation_report.md")
    args = parser.parse_args(argv)

    res = run_ablation(
        checkpoint_path=Path(args.checkpoint) if args.checkpoint else None,
        tokenizer_path=Path(args.tokenizer),
        tasks_dir=Path(args.tasks_dir),
        report_out=Path(args.output),
    )
    print(json.dumps({k: v for k, v in res.items() if k != "report_path"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
