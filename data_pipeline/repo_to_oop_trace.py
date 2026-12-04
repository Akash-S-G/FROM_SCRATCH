#!/usr/bin/env python3
"""Deterministic Repo-to-OOP-Trace Converter.

Converts any local C++20 CMake project directory (including nested CMakeLists.txt
sub-projects and multi-module repos) into:
1. A structured lifecycle trace (<|task|> -> <|deps_build|> -> <|oop_arch|> -> <|headers|> -> <|impl|> -> <|tests_verify|>)
2. Prefix-causal dual-stream shards: (token_ids, project_oop_graph, local_tu_graph_t, aux_labels_t)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools" / "cpp_context_extractor"))
sys.path.insert(0, str(ROOT / "tokenizer"))

from extract_context import PersistentPrefixExtractor, extract_project_oop_graph  # noqa: E402
from train_bpe import collect_repo_texts, train_cpp20_bpe_tokenizer  # noqa: E402

_IGNORED_PARTS = frozenset({"thirdparty", "third_party", "single_include", "_deps", "build", ".git"})


def _is_clean_source(path: Path, project_dir: Path, max_bytes: int = 65536) -> bool:
    rel_parts = set(path.relative_to(project_dir).parts)
    if rel_parts & _IGNORED_PARTS:
        return False
    try:
        return path.stat().st_size <= max_bytes
    except OSError:
        return False


def _cap_non_code_tokens(text: str, max_tokens: int = 80) -> str:
    words = text.split()
    if len(words) <= max_tokens:
        return " ".join(words)
    return " ".join(words[:max_tokens])


def _read_task_summary(project_dir: Path) -> str:
    task_json = project_dir / "task.json"
    if task_json.exists():
        try:
            data = json.loads(task_json.read_text(encoding="utf-8"))
            if data.get("prompt"):
                return _cap_non_code_tokens(str(data["prompt"]), 80)
        except Exception:
            pass
    for name in ("README.md", "README.rst", "README.txt", "README"):
        rp = project_dir / name
        if rp.exists():
            lines = [ln.strip() for ln in rp.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip() and not ln.strip().startswith("#") and not ln.strip().startswith("![")]
            summary = " ".join(lines[:2])
            return _cap_non_code_tokens(summary or f"C++20 CMake project {project_dir.name}.", 80)
    return f"Design and implement C++20 CMake project {project_dir.name}."


def _build_oop_arch_summary(project_oop_graph: dict[str, Any]) -> str:
    classes = [
        {"name": n["name"], "kind": n["kind"], "file": n["file"]}
        for n in project_oop_graph.get("nodes", [])
        if n.get("kind") in ("ClassDecl", "StructDecl", "PureVirtualInterface", "ClassTemplate")
    ]
    summary = {
        "cmake_targets": project_oop_graph.get("cmake_targets", []),
        "types": classes,
        "oop_edges": project_oop_graph.get("edges", []),
    }
    return json.dumps(summary, sort_keys=True)


def _derive_aux_labels(local_env: dict[str, Any]) -> dict[str, int]:
    ctx = local_env.get("context", {})
    decls = ctx.get("declarations", [])
    types = ctx.get("types", [])
    diags = ctx.get("diagnostics", [])
    last_decl = decls[-1] if decls else {}
    last_type = types[-1] if types else {}

    has_confirmed_err = any(
        d.get("severity") in ("error", "fatal") and not d.get("is_incomplete_prefix_artifact")
        for d in diags
    )
    return {
        "type_category_id": hash(last_type.get("type_category", "invalid")) % 128,
        "ast_role_id": hash(last_decl.get("kind", "UnexposedDecl")) % 96,
        "diag_risk_id": 1 if has_confirmed_err else 0,
        "resolved_decl_count": sum(1 for d in decls if d.get("resolution_status") == "resolved"),
        "target_decl_idx": max(0, len(decls) - 1),
    }


def discover_cmake_subprojects(root_dir: Path) -> list[Path]:
    """Find top-level and nested CMakeLists.txt sub-project directories."""
    subprojects: list[Path] = []
    for cm in sorted(root_dir.rglob("CMakeLists.txt")):
        rel_parts = set(cm.relative_to(root_dir).parts)
        if rel_parts & _IGNORED_PARTS:
            continue
        subprojects.append(cm.parent)
    return subprojects


def _convert_file_lists(
    project_dir: Path,
    sub_id: str,
    header_paths: list[Path],
    impl_paths: list[Path],
    test_paths: list[Path],
    tokenizer: Tokenizer,
    checkpoints_per_cpp: int,
) -> dict[str, Any]:
    cmake_path = project_dir / "CMakeLists.txt"
    project_oop_graph = extract_project_oop_graph(header_paths, cmake_path=cmake_path if cmake_path.exists() else None)
    oop_arch_text = _build_oop_arch_summary(project_oop_graph)

    sections: list[str] = []
    sections.append("<|task|>\n" + _read_task_summary(project_dir))
    sections.append("<|deps_build|>\n" + (cmake_path.read_text(encoding="utf-8") if cmake_path.exists() else ""))
    sections.append("<|oop_arch|>\n" + oop_arch_text)

    hdr_blocks = [
        f"<|file_start|>{hp.relative_to(project_dir).as_posix()}\n{hp.read_text(encoding='utf-8')}\n<|file_end|>"
        for hp in header_paths
    ]
    sections.append("<|headers|>\n" + "\n".join(hdr_blocks))

    impl_blocks = [
        f"<|file_start|>{sp.relative_to(project_dir).as_posix()}\n{sp.read_text(encoding='utf-8')}\n<|file_end|>"
        for sp in impl_paths
    ]
    sections.append("<|impl|>\n" + "\n".join(impl_blocks))

    tst_blocks = [
        f"<|file_start|>{tp.relative_to(project_dir).as_posix()}\n{tp.read_text(encoding='utf-8')}\n<|file_end|>"
        for tp in test_paths
    ]
    sections.append("<|tests_verify|>\n" + "\n".join(tst_blocks))

    trace_text = "\n".join(sections)
    token_ids = tokenizer.encode(trace_text).ids

    include_dirs = sorted({str(hp.parent) for hp in header_paths})
    extra_flags = [f"-I{d}" for d in include_dirs]

    checkpoints: list[dict[str, Any]] = []
    with PersistentPrefixExtractor() as ext:
        for sp in impl_paths:
            raw = sp.read_bytes()
            rel = sp.relative_to(project_dir).as_posix()
            if not raw:
                continue
            fractions = [
                max(1, int(len(raw) * (i + 1) / (checkpoints_per_cpp + 1)))
                for i in range(checkpoints_per_cpp)
            ]
            for cutoff in fractions:
                local_env = ext.extract_bytes(
                    raw_bytes=raw,
                    boundary=cutoff,
                    boundary_mode="bytes",
                    extra_flags=extra_flags,
                    virtual_filename=sp.name,
                )
                checkpoints.append(
                    {
                        "file": rel,
                        "prefix_byte_end": cutoff,
                        "prefix_token_end": local_env["prefix_token_end"],
                        "local_tu_graph_t": local_env,
                        "aux_labels_t": _derive_aux_labels(local_env),
                    }
                )

    return {
        "project_id": sub_id,
        "trace_text": trace_text,
        "token_ids": token_ids,
        "project_oop_graph": project_oop_graph,
        "checkpoints": checkpoints,
    }


def convert_repo_to_oop_subtraces(
    project_dir: Path,
    tokenizer: Tokenizer,
    checkpoints_per_cpp: int = 1,
    chunk_headers: int = 8,
    chunk_impls: int = 8,
    max_subtraces: int = 6,
) -> list[dict[str, Any]]:
    """Split large repos into multiple module-level sub-traces instead of discarding files."""
    project_dir = project_dir.resolve()
    all_headers = sorted(
        [p for p in project_dir.rglob("*") if p.is_file() and p.suffix in (".hpp", ".h") and _is_clean_source(p, project_dir)]
    )
    all_impls = sorted(
        [p for p in project_dir.rglob("*") if p.is_file() and p.suffix in (".cpp", ".cc") and "tests" not in p.parts and _is_clean_source(p, project_dir)]
    )
    all_tests = sorted(
        [p for p in project_dir.rglob("*") if p.is_file() and p.suffix in (".cpp", ".cc") and "tests" in p.parts and _is_clean_source(p, project_dir)]
    )

    n_chunks = max(
        1,
        min(
            max_subtraces,
            max(
                (len(all_headers) + chunk_headers - 1) // chunk_headers,
                (len(all_impls) + chunk_impls - 1) // chunk_impls,
            ),
        ),
    )
    shards: list[dict[str, Any]] = []
    for idx in range(n_chunks):
        hdr_slice = all_headers[idx * chunk_headers : (idx + 1) * chunk_headers]
        imp_slice = all_impls[idx * chunk_impls : (idx + 1) * chunk_impls]
        tst_slice = all_tests[idx * 4 : (idx + 1) * 4]
        if not hdr_slice and not imp_slice:
            continue
        shards.append(
            _convert_file_lists(
                project_dir=project_dir,
                sub_id=f"{project_dir.name}#mod{idx}" if n_chunks > 1 else project_dir.name,
                header_paths=hdr_slice,
                impl_paths=imp_slice,
                test_paths=tst_slice,
                tokenizer=tokenizer,
                checkpoints_per_cpp=checkpoints_per_cpp,
            )
        )
    return shards


def convert_repo_to_oop_trace(
    project_dir: Path,
    tokenizer: Tokenizer,
    checkpoints_per_cpp: int = 2,
    max_headers: int = 8,
    max_impls: int = 8,
    max_tests: int = 4,
) -> dict[str, Any]:
    """Deterministically convert a C++20 CMake project into a dual-stream OOP trace shard."""
    project_dir = project_dir.resolve()
    header_paths = sorted(
        [p for p in project_dir.rglob("*") if p.is_file() and p.suffix in (".hpp", ".h") and _is_clean_source(p, project_dir)]
    )[:max_headers]
    impl_paths = sorted(
        [p for p in project_dir.rglob("*") if p.is_file() and p.suffix in (".cpp", ".cc") and "tests" not in p.parts and _is_clean_source(p, project_dir)]
    )[:max_impls]
    test_paths = sorted(
        [p for p in project_dir.rglob("*") if p.is_file() and p.suffix in (".cpp", ".cc") and "tests" in p.parts and _is_clean_source(p, project_dir)]
    )[:max_tests]
    return _convert_file_lists(
        project_dir=project_dir,
        sub_id=project_dir.name,
        header_paths=header_paths,
        impl_paths=impl_paths,
        test_paths=test_paths,
        tokenizer=tokenizer,
        checkpoints_per_cpp=checkpoints_per_cpp,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert C++20 CMake project(s) to OOP trace shards")
    parser.add_argument("project_dirs", nargs="+", help="One or more C++20 CMake project directories")
    parser.add_argument("-o", "--output", default="data_pipeline/seed_oop_traces.jsonl")
    args = parser.parse_args(argv)

    proj_paths = [Path(p) for p in args.project_dirs]
    tok = train_cpp20_bpe_tokenizer(collect_repo_texts(proj_paths), vocab_size=49152, min_frequency=2)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for pp in proj_paths:
            shard = convert_repo_to_oop_trace(pp, tokenizer=tok)
            fh.write(json.dumps(shard) + "\n")
            print(f"Converted {pp.name}: {len(shard['token_ids'])} tokens, {len(shard['checkpoints'])} checkpoints")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
