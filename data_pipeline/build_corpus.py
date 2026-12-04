#!/usr/bin/env python3
"""Reproducible, license-audited pilot C++20 CMake corpus collector and shard builder.

Features:
- Curated catalog of 24 permissive (MIT/Apache-2.0/BSD/BSL-1.0) C++20 CMake repositories.
- Strict blocklist of benchmarks/seed_v0/ (by path and normalized file SHA-256).
- Repository-level 90% train / 10% val split.
- Trains 49,152-vocab C++20 BPE tokenizer on the training split only.
- Converts repos via repo_to_oop_trace.py into sharded .pt files under data/shards/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data_pipeline"))
sys.path.insert(0, str(ROOT / "tokenizer"))

from dedup import normalized_sha256  # noqa: E402
from license_audit import audit_license  # noqa: E402
from repo_to_oop_trace import convert_repo_to_oop_trace  # noqa: E402
from train_bpe import collect_repo_texts, train_cpp20_bpe_tokenizer  # noqa: E402

CANDIDATE_REPOS: list[dict[str, str]] = [
    {"name": "nlohmann_json", "url": "https://github.com/nlohmann/json.git", "license": "MIT"},
    {"name": "fmt", "url": "https://github.com/fmtlib/fmt.git", "license": "MIT"},
    {"name": "spdlog", "url": "https://github.com/gabime/spdlog.git", "license": "MIT"},
    {"name": "cpp_httplib", "url": "https://github.com/yhirose/cpp-httplib.git", "license": "MIT"},
    {"name": "magic_enum", "url": "https://github.com/Neargye/magic_enum.git", "license": "MIT"},
    {"name": "Catch2", "url": "https://github.com/catchorg/Catch2.git", "license": "BSL-1.0"},
    {"name": "asio", "url": "https://github.com/chriskohlhoff/asio.git", "license": "BSL-1.0"},
    {"name": "concurrentqueue", "url": "https://github.com/cameron314/concurrentqueue.git", "license": "BSD-2-Clause"},
    {"name": "abseil_cpp", "url": "https://github.com/abseil/abseil-cpp.git", "license": "Apache-2.0"},
    {"name": "benchmark", "url": "https://github.com/google/benchmark.git", "license": "Apache-2.0"},
    {"name": "cli11", "url": "https://github.com/CLIUtils/CLI11.git", "license": "BSD-3-Clause"},
    {"name": "tomlplusplus", "url": "https://github.com/marzer/tomlplusplus.git", "license": "MIT"},
    {"name": "yaml_cpp", "url": "https://github.com/jbeder/yaml-cpp.git", "license": "MIT"},
    {"name": "doctest", "url": "https://github.com/doctest/doctest.git", "license": "MIT"},
    {"name": "expected", "url": "https://github.com/TartanLlama/expected.git", "license": "CC0-1.0"},
    {"name": "span", "url": "https://github.com/tcbrindle/span.git", "license": "BSL-1.0"},
    {"name": "taskflow", "url": "https://github.com/taskflow/taskflow.git", "license": "MIT"},
    {"name": "entt", "url": "https://github.com/skypjack/entt.git", "license": "MIT"},
    {"name": "oatpp", "url": "https://github.com/oatpp/oatpp.git", "license": "Apache-2.0"},
    {"name": "drogon", "url": "https://github.com/drogonframework/drogon.git", "license": "MIT"},
    {"name": "sqlite_orm", "url": "https://github.com/fnc12/sqlite_orm.git", "license": "BSD-3-Clause"},
    {"name": "cpr", "url": "https://github.com/libcpr/cpr.git", "license": "MIT"},
    {"name": "range_v3", "url": "https://github.com/ericniebler/range-v3.git", "license": "BSL-1.0"},
    {"name": "re2", "url": "https://github.com/google/re2.git", "license": "BSD-3-Clause"},
]


def load_benchmark_blocklist_hashes(benchmark_dir: Path | None = None) -> set[str]:
    """Compute normalized file SHA-256 hashes of all files in benchmarks/seed_v0/."""
    bdir = benchmark_dir or (ROOT / "benchmarks" / "seed_v0")
    blocked: set[str] = set()
    if not bdir.exists():
        return blocked
    for p in bdir.rglob("*"):
        if p.is_file() and p.suffix in (".hpp", ".h", ".cpp", ".cc"):
            blocked.add(normalized_sha256(p.read_text(encoding="utf-8", errors="replace")))
    return blocked


def clone_permissive_repos(dest_dir: Path, max_repos: int = 24) -> list[dict[str, Any]]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    cloned: list[dict[str, Any]] = []
    for entry in CANDIDATE_REPOS[:max_repos]:
        lic = audit_license(entry["license"])
        if not lic.allowed:
            continue
        target = dest_dir / entry["name"]
        if not target.exists():
            proc = subprocess.run(
                ["git", "clone", "--depth", "1", entry["url"], str(target)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=120,
            )
            if proc.returncode != 0:
                continue
        if (target / "CMakeLists.txt").exists():
            cloned.append({"name": entry["name"], "path": target, "license": entry["license"]})
    return cloned


def discover_local_repos(repos_dir: Path, blocked_hashes: set[str]) -> list[Path]:
    """Discover C++20 CMake repos while strictly excluding benchmarks/seed_v0/ and duplicates."""
    seed_root = (ROOT / "benchmarks" / "seed_v0").resolve()
    seen_hashes: set[str] = set(blocked_hashes)
    valid_repos: list[Path] = []

    for sub in sorted(repos_dir.iterdir()):
        if not sub.is_dir():
            continue
        if sub.resolve() == seed_root or seed_root in sub.resolve().parents:
            continue
        if not (sub / "CMakeLists.txt").exists():
            continue

        # Check normalized file hashes against benchmark blocklist + cross-repo dedup
        repo_files = sorted(
            [p for p in sub.rglob("*") if p.is_file() and p.suffix in (".hpp", ".h", ".cpp", ".cc")]
        )
        if not repo_files:
            continue
        is_blocked = False
        new_hashes: list[str] = []
        for rf in repo_files:
            h = normalized_sha256(rf.read_text(encoding="utf-8", errors="replace"))
            if h in blocked_hashes:
                is_blocked = True
                break
            if h not in seen_hashes:
                new_hashes.append(h)
        if is_blocked or not new_hashes:
            continue
        seen_hashes.update(new_hashes)
        valid_repos.append(sub)
    return valid_repos


def split_repos_train_val(repos: list[Path], val_ratio: float = 0.1) -> tuple[list[Path], list[Path]]:
    ordered = sorted(repos, key=lambda p: hashlib.sha256(p.name.encode("utf-8")).hexdigest())
    if len(ordered) <= 1:
        return ordered, []
    val_count = max(1, int(round(len(ordered) * val_ratio)))
    return ordered[val_count:], ordered[:val_count]


def build_pilot_corpus(
    repos_dir: Path,
    shards_dir: Path,
    tokenizer_out: Path,
    do_clone: bool = False,
    max_repos: int = 24,
    shard_size: int = 8,
) -> dict[str, Any]:
    if do_clone:
        clone_permissive_repos(repos_dir, max_repos=max_repos)

    blocked = load_benchmark_blocklist_hashes()
    repos = discover_local_repos(repos_dir, blocked_hashes=blocked)
    train_repos, val_repos = split_repos_train_val(repos, val_ratio=0.1)

    # Train tokenizer strictly on training split only
    train_texts = collect_repo_texts(train_repos) if train_repos else [""]
    tok = train_cpp20_bpe_tokenizer(
        texts=train_texts,
        vocab_size=49152,
        min_frequency=2,
        save_path=tokenizer_out,
    )

    shards_dir.mkdir(parents=True, exist_ok=True)

    def _emit_split(split_name: str, split_repos: list[Path]) -> list[str]:
        shard_paths: list[str] = []
        buf: list[dict[str, Any]] = []
        shard_idx = 0
        for rp in split_repos:
            buf.append(convert_repo_to_oop_trace(rp, tokenizer=tok, checkpoints_per_cpp=1))
            if len(buf) >= shard_size:
                out_p = shards_dir / f"{split_name}_shard_{shard_idx:03d}.pt"
                torch.save(buf, out_p)
                shard_paths.append(str(out_p))
                buf = []
                shard_idx += 1
        if buf:
            out_p = shards_dir / f"{split_name}_shard_{shard_idx:03d}.pt"
            torch.save(buf, out_p)
            shard_paths.append(str(out_p))
        return shard_paths

    train_shards = _emit_split("train", train_repos)
    val_shards = _emit_split("val", val_repos)

    summary = {
        "total_repos": len(repos),
        "train_repos": len(train_repos),
        "val_repos": len(val_repos),
        "vocab_size": tok.get_vocab_size(),
        "tokenizer_path": str(tokenizer_out),
        "train_shards": train_shards,
        "val_shards": val_shards,
    }
    (shards_dir / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build pilot C++20 OOP corpus shards + tokenizer")
    parser.add_argument("--repos-dir", default="data/pilot_repos")
    parser.add_argument("--shards-dir", default="data/shards")
    parser.add_argument("--tokenizer-out", default="tokenizer/cpp20_bpe.json")
    parser.add_argument("--clone", action="store_true", help="Shallow-clone permissive repos from catalog")
    parser.add_argument("--max-repos", type=int, default=24)
    args = parser.parse_args(argv)

    summary = build_pilot_corpus(
        repos_dir=Path(args.repos_dir),
        shards_dir=Path(args.shards_dir),
        tokenizer_out=Path(args.tokenizer_out),
        do_clone=args.clone,
        max_repos=args.max_repos,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
