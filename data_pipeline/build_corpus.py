#!/usr/bin/env python3
"""Reproducible, disk-efficient C++20 CMake corpus collector and compact shard builder.

Features:
- --purge-raw: clone one repo at a time into /tmp, extract 3 streams (oop + gather + repair),
  write compact uint16 + zstd (*.pt.zst) shards, and immediately delete the temp clone.
- 6-domain GitHub permissive discovery (--github-discover N).
- Supports nested CMakeLists.txt sub-projects (e.g., drogon-examples).
- Strictly blocklists benchmarks/seed_v0/ and deduplicates by normalized file SHA-256.
- Splits by repository (90% train / 10% val) and writes data/manifests/corpus_manifest.json.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data_pipeline"))
sys.path.insert(0, str(ROOT / "tokenizer"))

from dedup import normalized_sha256  # noqa: E402
from generate_gather_traces import generate_gather_traces_for_project  # noqa: E402
from generate_repair_pairs import generate_repair_pairs_for_project  # noqa: E402
from license_audit import audit_license  # noqa: E402
from repo_to_oop_trace import convert_repo_to_oop_subtraces, discover_cmake_subprojects  # noqa: E402
from shard_io import compact_trace_record, save_zst_pt  # noqa: E402
from train_bpe import collect_repo_texts, train_cpp20_bpe_tokenizer  # noqa: E402

CANDIDATE_REPOS: list[dict[str, Any]] = [
    {"name": "cpp-httplib", "url": "https://github.com/yhirose/cpp-httplib.git", "license": "MIT", "domain": "web_rest", "exclude_paths": []},
    {"name": "Crow", "url": "https://github.com/CrowCpp/Crow.git", "license": "BSD-3-Clause", "domain": "web_rest", "exclude_paths": []},
    {"name": "drogon-examples", "url": "https://github.com/drogonframework/drogon-examples.git", "license": "MIT", "domain": "web_rest", "exclude_paths": []},
    {"name": "json", "url": "https://github.com/nlohmann/json.git", "license": "MIT", "domain": "serialization", "exclude_paths": ["tests/thirdparty/imapdl"]},
    {"name": "CLI11", "url": "https://github.com/CLIUtils/CLI11.git", "license": "BSD-3-Clause", "domain": "cli_desktop", "exclude_paths": []},
    {"name": "taskflow", "url": "https://github.com/taskflow/taskflow.git", "license": "MIT", "domain": "concurrency", "exclude_paths": []},
    {"name": "Catch2", "url": "https://github.com/catchorg/Catch2.git", "license": "BSL-1.0", "domain": "testing", "exclude_paths": []},
    {"name": "entt", "url": "https://github.com/skypjack/entt.git", "license": "MIT", "domain": "3d_games_ecs", "exclude_paths": []},
    {"name": "fmt", "url": "https://github.com/fmtlib/fmt.git", "license": "MIT", "domain": "cli_desktop", "exclude_paths": []},
    {"name": "spdlog", "url": "https://github.com/gabime/spdlog.git", "license": "MIT", "domain": "cli_desktop", "exclude_paths": []},
    {"name": "concurrentqueue", "url": "https://github.com/cameron314/concurrentqueue.git", "license": "BSD-2-Clause", "domain": "concurrency", "exclude_paths": []},
    {"name": "asio", "url": "https://github.com/chriskohlhoff/asio.git", "license": "BSL-1.0", "domain": "networking", "exclude_paths": []},
    {"name": "sqlite_orm", "url": "https://github.com/fnc12/sqlite_orm.git", "license": "BSD-3-Clause", "domain": "databases", "exclude_paths": []},
    {"name": "magic_enum", "url": "https://github.com/Neargye/magic_enum.git", "license": "MIT", "domain": "cli_desktop", "exclude_paths": []},
]

DOMAIN_QUERIES: dict[str, str] = {
    "3d_games_ecs": "language:C++ ecs OR opengl OR vulkan OR procedural CMakeLists",
    "web_rest": "language:C++ rest api OR http server CMakeLists",
    "databases": "language:C++ key value store OR database engine CMakeLists",
    "networking": "language:C++ async tcp OR network protocol CMakeLists",
    "audio_physics": "language:C++ audio dsp OR physics simulation CMakeLists",
    "cli_desktop": "language:C++ cli parser OR desktop utility CMakeLists",
}


def discover_multidomain_github_repos(total_limit: int = 24) -> list[dict[str, Any]]:
    """Query GitHub Search API across 6 real-world C++ domains for permissive repos."""
    if total_limit <= 0:
        return []
    per_domain = max(1, (total_limit + len(DOMAIN_QUERIES) - 1) // len(DOMAIN_QUERIES))
    seen = {r["name"].lower() for r in CANDIDATE_REPOS}
    discovered: list[dict[str, Any]] = []

    for domain, query in DOMAIN_QUERIES.items():
        url = f"https://api.github.com/search/repositories?q={urllib.parse.quote(query)}&sort=stars&per_page={min(per_domain + 3, 20)}"
        req = urllib.request.Request(url, headers={"User-Agent": "cpp20-corpus-builder"})
        try:
            with urllib.request.urlopen(req, timeout=12) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception:
            continue
        added_dom = 0
        for item in data.get("items", []):
            name = item.get("name", "")
            spdx = (item.get("license") or {}).get("spdx_id", "")
            if not name or name.lower() in seen or not audit_license(spdx).allowed:
                continue
            discovered.append(
                {
                    "name": name,
                    "url": item["clone_url"],
                    "license": spdx,
                    "domain": domain,
                    "exclude_paths": [],
                }
            )
            seen.add(name.lower())
            added_dom += 1
            if added_dom >= per_domain or len(discovered) >= total_limit:
                break
        if len(discovered) >= total_limit:
            break
    return discovered


def load_benchmark_blocklist_hashes(benchmark_dir: Path | None = None) -> set[str]:
    bdir = benchmark_dir or (ROOT / "benchmarks")
    blocked: set[str] = set()
    if not bdir.exists():
        return blocked
    for p in bdir.rglob("*"):
        if p.is_file() and p.suffix in (".hpp", ".h", ".cpp", ".cc"):
            blocked.add(normalized_sha256(p.read_text(encoding="utf-8", errors="replace")))
    return blocked


def _repo_passes_blocklist_and_dedup(repo_dir: Path, blocked_hashes: set[str], seen_hashes: set[str]) -> bool:
    repo_files = sorted([p for p in repo_dir.rglob("*") if p.is_file() and p.suffix in (".hpp", ".h", ".cpp", ".cc")])
    if not repo_files:
        return False
    new_hashes: list[str] = []
    for rf in repo_files:
        h = normalized_sha256(rf.read_text(encoding="utf-8", errors="replace"))
        if h in blocked_hashes:
            return False
        if h not in seen_hashes:
            new_hashes.append(h)
    if not new_hashes:
        return False
    seen_hashes.update(new_hashes)
    return True


def _prune_excluded(repo_dir: Path, exclude_paths: list[str]) -> None:
    for rel in exclude_paths:
        target = repo_dir / rel
        if target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
        elif target.is_file():
            target.unlink(missing_ok=True)


def discover_local_repos(repos_dir: Path, blocked_hashes: set[str]) -> list[Path]:
    seed_root = (ROOT / "benchmarks" / "seed_v0").resolve()
    seen_hashes: set[str] = set(blocked_hashes)
    valid_repos: list[Path] = []
    if not repos_dir.exists():
        return valid_repos

    for sub in sorted(repos_dir.iterdir()):
        if not sub.is_dir():
            continue
        if sub.resolve() == seed_root or seed_root in sub.resolve().parents:
            continue
        if not discover_cmake_subprojects(sub):
            continue
        if _repo_passes_blocklist_and_dedup(sub, blocked_hashes, seen_hashes):
            valid_repos.append(sub)
    return valid_repos


def split_repos_train_val(repos: list[Path], val_ratio: float = 0.1) -> tuple[list[Path], list[Path]]:
    ordered = sorted(repos, key=lambda p: hashlib.sha256(p.name.encode("utf-8")).hexdigest())
    if len(ordered) <= 1:
        return ordered, []
    val_count = max(1, int(round(len(ordered) * val_ratio)))
    return ordered[val_count:], ordered[:val_count]


def _process_repo_to_streams(
    repo_dir: Path,
    tok: Any,
    compact: bool,
    with_gather: bool,
    with_repair_pairs: bool,
    repair_out_fh: Any = None,
    max_subprojects: int = 2,
    max_subtraces: int = 2,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    oop_records: list[dict[str, Any]] = []
    gather_records: list[dict[str, Any]] = []
    repair_records: list[dict[str, Any]] = []
    subprojects = discover_cmake_subprojects(repo_dir)[:max_subprojects]
    for sp in subprojects:
        subtraces = convert_repo_to_oop_subtraces(sp, tokenizer=tok, checkpoints_per_cpp=1, max_subtraces=max_subtraces)
        for st in subtraces:
            oop_records.append(compact_trace_record(st) if compact else st)
        if with_gather:
            gather_records.extend(generate_gather_traces_for_project(sp, tokenizer=tok))
        if with_repair_pairs and len(list(sp.rglob("*.cpp"))) <= 12:
            for rp in generate_repair_pairs_for_project(sp):
                if repair_out_fh is not None:
                    repair_out_fh.write(json.dumps(rp) + "\n")
                txt = (
                    f"<|repair_route|> {rp['repair_route']}\n"
                    f"<|file_start|>{rp['file']}\n{rp['broken_code']}\n<|file_end|>\n"
                    f"DIAG: {rp['diagnostics']}\n"
                    f"<|impl|>\n<|file_start|>{rp['file']}\n{rp['fixed_code']}\n<|file_end|>"
                )
                repair_records.append(
                    {
                        "project_id": f"{rp['project_id']}#repair",
                        "token_ids": torch.tensor(tok.encode(txt).ids, dtype=torch.uint16),
                    }
                )
    return oop_records, gather_records, repair_records


class _StreamingShardWriter:
    """Incrementally flushes records to compressed shards to bound RAM usage."""

    def __init__(self, target_dir: Path, prefix: str, ext: str, shard_size: int) -> None:
        self.target_dir = target_dir
        self.prefix = prefix
        self.ext = ext
        self.shard_size = max(1, shard_size)
        self.buf: list[dict[str, Any]] = []
        self.paths: list[str] = []
        self.total_bytes = 0
        self.total_tokens = 0
        self.total_records = 0
        self.shard_idx = 0

    def add(self, records: list[dict[str, Any]]) -> None:
        if not records:
            return
        self.buf.extend(records)
        while len(self.buf) >= self.shard_size:
            self._write_chunk(self.buf[: self.shard_size])
            self.buf = self.buf[self.shard_size :]

    def _write_chunk(self, chunk: list[dict[str, Any]]) -> None:
        self.target_dir.mkdir(parents=True, exist_ok=True)
        out_p = self.target_dir / f"{self.prefix}_shard_{self.shard_idx:03d}{self.ext}"
        self.total_bytes += save_zst_pt(chunk, out_p)
        self.total_tokens += sum(len(r["token_ids"]) for r in chunk)
        self.total_records += len(chunk)
        self.paths.append(str(out_p))
        self.shard_idx += 1

    def flush(self) -> tuple[list[str], int, int, int]:
        if self.buf:
            self._write_chunk(self.buf)
            self.buf = []
        return self.paths, self.total_bytes, self.total_tokens, self.total_records


def build_pilot_corpus(
    repos_dir: Path,
    shards_dir: Path,
    tokenizer_out: Path,
    do_clone: bool = False,
    purge_raw: bool = False,
    max_repos: int = 14,
    github_discover: int = 0,
    shard_size: int = 16,
    compact: bool = True,
    with_gather: bool = True,
    with_repair_pairs: bool = False,
    stage_bc_layout: bool = False,
    manifest_out: Path | None = None,
    max_repair_repos: int = 4,
) -> dict[str, Any]:
    shards_dir.mkdir(parents=True, exist_ok=True)
    blocked = load_benchmark_blocklist_hashes()
    seen_hashes: set[str] = set(blocked)
    ext = ".pt.zst" if compact else ".pt"
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    provenance_repos: list[dict[str, Any]] = []

    oop_dir = (shards_dir / "stage_bc_oop") if stage_bc_layout else shards_dir
    rep_dir = (shards_dir / "stage_bc_repair") if stage_bc_layout else shards_dir
    train_oop_w = _StreamingShardWriter(oop_dir, "train", ext, shard_size)
    val_oop_w = _StreamingShardWriter(oop_dir, "val", ext, shard_size)
    train_gath_w = _StreamingShardWriter(oop_dir, "gather_train", ext, shard_size)
    val_gath_w = _StreamingShardWriter(oop_dir, "gather_val", ext, shard_size)
    train_rep_w = _StreamingShardWriter(rep_dir, "train", ext, shard_size)
    val_rep_w = _StreamingShardWriter(rep_dir, "val", ext, shard_size)

    max_sp = 4 if stage_bc_layout else 2
    max_st = 4 if stage_bc_layout else 2
    repair_repos_used = 0

    if purge_raw and do_clone:
        entries = [e for e in CANDIDATE_REPOS[:max_repos] if audit_license(e["license"]).allowed]
        if github_discover > 0:
            entries.extend(discover_multidomain_github_repos(github_discover))
        split_idx = max(1, int(round(len(entries) * 0.1))) if len(entries) > 1 else 0
        val_names = {e["name"] for e in entries[:split_idx]}

        if tokenizer_out.exists():
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(str(tokenizer_out))
        else:
            tok = train_cpp20_bpe_tokenizer(
                collect_repo_texts([ROOT / "benchmarks" / "seed_v0" / "tasks"]),
                vocab_size=49152,
                min_frequency=2,
                save_path=tokenizer_out,
            )

        repair_path = shards_dir / "repair_pairs.jsonl"
        with repair_path.open("w", encoding="utf-8") as rfh:
            for idx, entry in enumerate(entries, start=1):
                with tempfile.TemporaryDirectory(prefix=f"purge_{entry['name']}_") as tmp:
                    tdir = Path(tmp) / entry["name"]
                    proc = subprocess.run(
                        ["git", "clone", "--depth", "1", entry["url"], str(tdir)],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        timeout=120,
                    )
                    if proc.returncode != 0:
                        continue
                    _prune_excluded(tdir, entry.get("exclude_paths", []))
                    if not discover_cmake_subprojects(tdir):
                        continue
                    if not _repo_passes_blocklist_and_dedup(tdir, blocked, seen_hashes):
                        continue
                    sha_proc = subprocess.run(["git", "-C", str(tdir), "rev-parse", "HEAD"], stdout=subprocess.PIPE, text=True)
                    sha = sha_proc.stdout.strip() if sha_proc.returncode == 0 else "unknown"
                    run_repair = with_repair_pairs and repair_repos_used < max_repair_repos
                    oop_recs, gath_recs, rep_recs = _process_repo_to_streams(
                        tdir, tok, compact, with_gather, run_repair, rfh, max_subprojects=max_sp, max_subtraces=max_st
                    )
                    if rep_recs:
                        repair_repos_used += 1
                    split_tag = "val" if entry["name"] in val_names else "train"
                    if split_tag == "val":
                        val_oop_w.add(oop_recs)
                        val_gath_w.add(gath_recs)
                        val_rep_w.add(rep_recs)
                    else:
                        train_oop_w.add(oop_recs)
                        train_gath_w.add(gath_recs)
                        train_rep_w.add(rep_recs)
                    print(
                        f"[build_corpus] {idx}/{len(entries)} {entry['name']} ({split_tag}): "
                        f"oop={len(oop_recs)} gather={len(gath_recs)} repair={len(rep_recs)}",
                        flush=True,
                    )
                    del oop_recs, gath_recs, rep_recs
                    gc.collect()
                    provenance_repos.append(
                        {
                            "name": entry["name"],
                            "url": entry["url"],
                            "commit_sha": sha,
                            "license": entry["license"],
                            "domain": entry.get("domain", "general"),
                            "excluded_paths": entry.get("exclude_paths", []),
                            "split": split_tag,
                            "retrieval_date": now_iso,
                        }
                    )
        train_repos_n = sum(1 for r in provenance_repos if r["split"] == "train")
        val_repos_n = sum(1 for r in provenance_repos if r["split"] == "val")
    else:
        repos = discover_local_repos(repos_dir, blocked_hashes=blocked)
        train_repos, val_repos = split_repos_train_val(repos, val_ratio=0.1)

        if tokenizer_out.exists():
            from tokenizers import Tokenizer

            tok = Tokenizer.from_file(str(tokenizer_out))
        else:
            train_texts = collect_repo_texts(train_repos) if train_repos else [""]
            tok = train_cpp20_bpe_tokenizer(
                texts=train_texts,
                vocab_size=49152,
                min_frequency=2,
                save_path=tokenizer_out,
            )

        for rp in train_repos:
            run_repair = with_repair_pairs and repair_repos_used < max_repair_repos
            o, g, r = _process_repo_to_streams(rp, tok, compact, with_gather, run_repair, max_subprojects=max_sp, max_subtraces=max_st)
            if r:
                repair_repos_used += 1
            train_oop_w.add(o)
            train_gath_w.add(g)
            train_rep_w.add(r)
            del o, g, r
            gc.collect()
            provenance_repos.append({"name": rp.name, "split": "train", "retrieval_date": now_iso})
        for rp in val_repos:
            run_repair = with_repair_pairs and repair_repos_used < max_repair_repos
            o, g, r = _process_repo_to_streams(rp, tok, compact, with_gather, run_repair, max_subprojects=max_sp, max_subtraces=max_st)
            if r:
                repair_repos_used += 1
            val_oop_w.add(o)
            val_gath_w.add(g)
            val_rep_w.add(r)
            del o, g, r
            gc.collect()
            provenance_repos.append({"name": rp.name, "split": "val", "retrieval_date": now_iso})
        if purge_raw and repos_dir.exists():
            shutil.rmtree(repos_dir, ignore_errors=True)
        train_repos_n = len(train_repos)
        val_repos_n = len(val_repos)

    train_shards, train_bytes, train_tokens, train_records_n = train_oop_w.flush()
    val_shards, val_bytes, val_tokens, val_records_n = val_oop_w.flush()
    g_train_shards, g_train_bytes, g_train_tokens, _ = train_gath_w.flush()
    g_val_shards, g_val_bytes, g_val_tokens, _ = val_gath_w.flush()
    r_train_shards, r_train_bytes, r_train_tokens, _ = train_rep_w.flush()
    r_val_shards, r_val_bytes, r_val_tokens, _ = val_rep_w.flush()

    summary = {
        "compact": compact,
        "total_repos": train_repos_n + val_repos_n,
        "train_repos": train_repos_n,
        "val_repos": val_repos_n,
        "train_records": train_records_n,
        "val_records": val_records_n,
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "train_bytes": train_bytes,
        "val_bytes": val_bytes,
        "gather_train_tokens": g_train_tokens,
        "gather_val_tokens": g_val_tokens,
        "gather_bytes": g_train_bytes + g_val_bytes,
        "repair_train_tokens": r_train_tokens,
        "repair_val_tokens": r_val_tokens,
        "repair_bytes": r_train_bytes + r_val_bytes,
        "repair_train_shards": r_train_shards,
        "repair_val_shards": r_val_shards,
        "vocab_size": tok.get_vocab_size(),
        "tokenizer_path": str(tokenizer_out),
        "train_shards": train_shards,
        "val_shards": val_shards,
        "gather_train_shards": g_train_shards,
        "gather_val_shards": g_val_shards,
        "repos": provenance_repos,
    }
    (shards_dir / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if manifest_out is not None:
        manifest_out.parent.mkdir(parents=True, exist_ok=True)
        manifest_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build disk-efficient multi-domain C++20 corpus shards")
    parser.add_argument("--repos-dir", default="data/raw_repos")
    parser.add_argument("--shards-dir", default="data/shards")
    parser.add_argument("--tokenizer-out", default="tokenizer/cpp20_bpe.json")
    parser.add_argument("--manifest-out", default="data/manifests/corpus_manifest.json")
    parser.add_argument("--clone", action="store_true")
    parser.add_argument("--purge-raw", action="store_true")
    parser.add_argument("--no-compact", action="store_true")
    parser.add_argument("--no-gather", action="store_true")
    parser.add_argument("--with-repair-pairs", action="store_true")
    parser.add_argument("--stage-bc-layout", action="store_true")
    parser.add_argument("--max-repos", type=int, default=14)
    parser.add_argument("--github-discover", type=int, default=0)
    args = parser.parse_args(argv)

    summary = build_pilot_corpus(
        repos_dir=Path(args.repos_dir),
        shards_dir=Path(args.shards_dir),
        tokenizer_out=Path(args.tokenizer_out),
        do_clone=args.clone,
        purge_raw=args.purge_raw,
        max_repos=args.max_repos,
        github_discover=args.github_discover,
        compact=not args.no_compact,
        with_gather=not args.no_gather,
        with_repair_pairs=args.with_repair_pairs,
        stage_bc_layout=args.stage_bc_layout,
        manifest_out=Path(args.manifest_out),
    )
    print(
        f"[build_corpus] done: repos={summary['total_repos']} "
        f"(train={summary['train_repos']}, val={summary['val_repos']}), "
        f"train_tokens={summary['train_tokens']}, val_tokens={summary['val_tokens']}, "
        f"gather_tokens={summary['gather_train_tokens'] + summary['gather_val_tokens']}, "
        f"repair_tokens={summary['repair_train_tokens'] + summary['repair_val_tokens']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
