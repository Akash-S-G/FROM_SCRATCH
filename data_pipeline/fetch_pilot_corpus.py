#!/usr/bin/env python3
"""Shallow-clone verified permissive C++20 CMake repos and record data/manifests/pilot_manifest.json."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data_pipeline"))

from build_corpus import load_benchmark_blocklist_hashes  # noqa: E402
from dedup import normalized_sha256  # noqa: E402
from license_audit import audit_license  # noqa: E402

VERIFIED_PILOT_REPOS: list[dict[str, Any]] = [
    {"name": "cpp-httplib", "url": "https://github.com/yhirose/cpp-httplib.git", "license": "MIT", "exclude_paths": []},
    {"name": "Crow", "url": "https://github.com/CrowCpp/Crow.git", "license": "BSD-3-Clause", "exclude_paths": []},
    {"name": "drogon-examples", "url": "https://github.com/drogonframework/drogon-examples.git", "license": "MIT", "exclude_paths": []},
    {"name": "json", "url": "https://github.com/nlohmann/json.git", "license": "MIT", "exclude_paths": ["tests/thirdparty/imapdl"]},
    {"name": "CLI11", "url": "https://github.com/CLIUtils/CLI11.git", "license": "BSD-3-Clause", "exclude_paths": []},
    {"name": "taskflow", "url": "https://github.com/taskflow/taskflow.git", "license": "MIT", "exclude_paths": []},
    {"name": "Catch2", "url": "https://github.com/catchorg/Catch2.git", "license": "BSL-1.0", "exclude_paths": []},
]


def discover_github_cpp_repos(limit: int = 20) -> list[dict[str, Any]]:
    """Query GitHub Search API for additional permissive MIT/Apache-2.0/BSD-3-Clause C++ repos."""
    if limit <= 0:
        return []
    q = "language:C++ license:mit license:apache-2.0 license:bsd-3-clause CMakeLists"
    url = f"https://api.github.com/search/repositories?q={urllib.parse.quote(q)}&sort=stars&per_page={min(limit, 50)}"
    req = urllib.request.Request(url, headers={"User-Agent": "cpp20-pilot-corpus-fetcher"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return []

    found: list[dict[str, Any]] = []
    seen = {r["name"].lower() for r in VERIFIED_PILOT_REPOS}
    for item in data.get("items", []):
        name = item.get("name", "")
        spdx = (item.get("license") or {}).get("spdx_id", "")
        if not name or name.lower() in seen:
            continue
        if not audit_license(spdx).allowed:
            continue
        found.append(
            {
                "name": name,
                "url": item["clone_url"],
                "license": spdx,
                "exclude_paths": [],
            }
        )
        seen.add(name.lower())
        if len(found) >= limit:
            break
    return found


def _prune_excluded_paths(repo_dir: Path, exclude_paths: list[str]) -> None:
    for rel in exclude_paths:
        target = repo_dir / rel
        if target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
        elif target.is_file():
            target.unlink(missing_ok=True)


def _matches_blocklist(repo_dir: Path, blocked_hashes: set[str]) -> bool:
    for p in repo_dir.rglob("*"):
        if p.is_file() and p.suffix in (".hpp", ".h", ".cpp", ".cc"):
            if normalized_sha256(p.read_text(encoding="utf-8", errors="replace")) in blocked_hashes:
                return True
    return False


def fetch_pilot_corpus(
    raw_repos_dir: Path,
    manifest_out: Path,
    github_discover: int = 0,
) -> dict[str, Any]:
    raw_repos_dir.mkdir(parents=True, exist_ok=True)
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    blocked = load_benchmark_blocklist_hashes()

    targets = list(VERIFIED_PILOT_REPOS)
    if github_discover > 0:
        targets.extend(discover_github_cpp_repos(github_discover))

    records: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    for entry in targets:
        lic = audit_license(entry["license"])
        if not lic.allowed:
            continue
        dest = raw_repos_dir / entry["name"]
        if not dest.exists():
            proc = subprocess.run(
                ["git", "clone", "--depth", "1", entry["url"], str(dest)],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=180,
            )
            if proc.returncode != 0:
                failures.append({"name": entry["name"], "error": proc.stdout[-400:]})
                continue

        _prune_excluded_paths(dest, entry.get("exclude_paths", []))
        if not (dest / "CMakeLists.txt").exists():
            shutil.rmtree(dest, ignore_errors=True)
            failures.append({"name": entry["name"], "error": "Missing CMakeLists.txt"})
            continue
        if _matches_blocklist(dest, blocked):
            shutil.rmtree(dest, ignore_errors=True)
            failures.append({"name": entry["name"], "error": "Matched benchmarks/seed_v0/ blocklist"})
            continue

        sha_proc = subprocess.run(
            ["git", "-C", str(dest), "rev-parse", "HEAD"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        commit_sha = sha_proc.stdout.strip() if sha_proc.returncode == 0 else "unknown"
        records.append(
            {
                "name": entry["name"],
                "url": entry["url"],
                "commit_sha": commit_sha,
                "license": lic.license_id,
                "excluded_paths": entry.get("exclude_paths", []),
                "retrieval_date": now_iso,
                "local_path": str(dest),
            }
        )

    manifest = {"repos": records, "failures": failures}
    manifest_out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch verified permissive C++20 pilot corpus")
    parser.add_argument("--raw-dir", default="data/raw_repos")
    parser.add_argument("--manifest", default="data/manifests/pilot_manifest.json")
    parser.add_argument("--github-discover", type=int, default=0)
    args = parser.parse_args(argv)

    res = fetch_pilot_corpus(
        raw_repos_dir=Path(args.raw_dir),
        manifest_out=Path(args.manifest),
        github_discover=args.github_discover,
    )
    print(f"Fetched {len(res['repos'])} repos ({len(res['failures'])} failed) -> {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
