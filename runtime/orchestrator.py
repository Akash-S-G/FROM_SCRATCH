#!/usr/bin/env python3
"""Sandboxed agentic runtime orchestrator (docs/15 & docs/19).

Enforces:
- Task state machine (RECEIVED -> UNDERSTANDING -> GATHERING / NEEDS_CLARIFICATION
  -> PLANNING -> GENERATING -> FULL_COMPILATION -> TESTING -> REPAIRING -> COMPLETED / BLOCKED)
- Explicit permission tiers (READ_ONLY, SANDBOX_BUILD_TEST, ISOLATED_WRITE)
- Workspace-confined read_file + pluggable <|retrieve|> hook
- Isolated CMake + Clang C++20 + ASan/UBSan execution with CPU/fsize/wall-clock limits
- Failure routing (DECODER_PATCH, DEP_GRAPH_FIX, DESIGN_REPLAN, GATHER_MORE_INFO) + max_retries
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmarks" / "seed_v0"))

from run_benchmark import classify_failure  # noqa: E402


class TaskState(str, Enum):
    RECEIVED = "RECEIVED"
    UNDERSTANDING = "UNDERSTANDING"
    GATHERING = "GATHERING"
    NEEDS_CLARIFICATION = "NEEDS_CLARIFICATION"
    PLANNING = "PLANNING"
    GENERATING = "GENERATING"
    FULL_COMPILATION = "FULL_COMPILATION"
    TESTING = "TESTING"
    REPAIRING = "REPAIRING"
    COMPLETED = "COMPLETED"
    BLOCKED = "BLOCKED"


class PermissionTier(IntEnum):
    READ_ONLY = 1
    SANDBOX_BUILD_TEST = 2
    ISOLATED_WRITE = 3


class FailureRoute(str, Enum):
    DECODER_PATCH = "DECODER_PATCH"
    DEP_GRAPH_FIX = "DEP_GRAPH_FIX"
    DESIGN_REPLAN = "DESIGN_REPLAN"
    GATHER_MORE_INFO = "GATHER_MORE_INFO"


_FILE_BLOCK_RE = re.compile(r"<\|file_start\|>([^\n]+)\n(.*?)<\|file_end\|>", re.DOTALL)
_READ_FILE_CALL_RE = re.compile(r"read_file\(([^)]+)\)")
_RETRIEVE_CALL_RE = re.compile(r"<\|retrieve\|>\s*([^\n<]+)")


def route_failure(failure_class: str, output: str = "") -> FailureRoute:
    """Map docs/15 failure classification to an actionable repair route."""
    low = output.lower()
    if failure_class == "build configuration" or failure_class == "link/dependency":
        return FailureRoute.DEP_GRAPH_FIX
    if "no such file or directory" in low and ("#include" in low or "fatal error" in low):
        return FailureRoute.GATHER_MORE_INFO
    if failure_class in ("syntax/parse", "type/name/semantic", "sanitizer/security issue", "runtime crash"):
        return FailureRoute.DECODER_PATCH
    if failure_class in ("wrong output", "assertion/test failure", "timeout/performance"):
        return FailureRoute.DESIGN_REPLAN
    return FailureRoute.DECODER_PATCH


@dataclass
class SandboxLimits:
    cpu_seconds: int = 30
    wall_seconds: int = 45
    max_file_bytes: int = 64 * 1024 * 1024
    disable_network: bool = True


@dataclass
class OrchestratorResult:
    final_state: TaskState
    transitions: list[dict[str, str]] = field(default_factory=list)
    audit_log: list[dict[str, Any]] = field(default_factory=list)
    gathered_context: dict[str, str] = field(default_factory=dict)
    clarifying_questions: list[str] = field(default_factory=list)
    verification_status: str = "generated_not_checked"
    failure_classification: Optional[str] = None
    failure_route: Optional[FailureRoute] = None
    retries_used: int = 0
    diagnostics_tail: str = ""


class AgenticOrchestrator:
    """Policy-enforcing orchestrator between a code-generation model and the C++20 sandbox."""

    def __init__(
        self,
        workspace_root: Path,
        max_permission: PermissionTier = PermissionTier.ISOLATED_WRITE,
        max_retries: int = 3,
        max_gather_steps: int = 5,
        limits: SandboxLimits | None = None,
        retrieve_hook: Optional[Callable[[str], str]] = None,
    ) -> None:
        self.workspace_root = workspace_root.resolve()
        self.max_permission = max_permission
        self.max_retries = max_retries
        self.max_gather_steps = max_gather_steps
        self.limits = limits or SandboxLimits()
        self.retrieve_hook = retrieve_hook or (lambda q: f"[retrieve_unavailable] {q}")

    def _require_permission(self, tier: PermissionTier) -> None:
        if tier > self.max_permission:
            raise PermissionError(f"Requested tier {tier.name} exceeds max_permission {self.max_permission.name}")

    def safe_read_file(self, rel_path: str) -> str:
        """Read-only inspection strictly confined inside workspace_root."""
        self._require_permission(PermissionTier.READ_ONLY)
        cleaned = rel_path.strip().strip('"').strip("'")
        candidate = (self.workspace_root / cleaned).resolve()
        if candidate != self.workspace_root and self.workspace_root not in candidate.parents:
            raise PermissionError(f"Path traversal blocked: {rel_path}")
        if not candidate.is_file():
            return f"[missing_file] {cleaned}"
        return candidate.read_text(encoding="utf-8", errors="replace")

    def _sandbox_preexec(self) -> Callable[[], None]:
        cpu = self.limits.cpu_seconds
        fsize = self.limits.max_file_bytes

        def _apply() -> None:
            os.setsid()
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
            resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
            resource.setrlimit(resource.RLIMIT_FSIZE, (fsize, fsize))

        return _apply

    def _sandbox_env(self) -> dict[str, str]:
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": "/tmp",
            "TZ": "UTC",
            "LC_ALL": "C",
            "ASAN_OPTIONS": "detect_leaks=1:abort_on_error=1",
            "UBSAN_OPTIONS": "print_stacktrace=1:halt_on_error=1",
        }
        if self.limits.disable_network:
            env.update({"HTTP_PROXY": "http://127.0.0.1:0", "HTTPS_PROXY": "http://127.0.0.1:0", "NO_PROXY": ""})
        return env

    def _run_sandbox_cmd(self, cmd: list[str], cwd: Path) -> tuple[int, str, bool]:
        self._require_permission(PermissionTier.SANDBOX_BUILD_TEST)
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(cwd),
                env=self._sandbox_env(),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=self.limits.wall_seconds,
                preexec_fn=self._sandbox_preexec(),
            )
            return proc.returncode, proc.stdout, False
        except subprocess.TimeoutExpired as exc:
            out = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            return -1, out + f"\n[TIMEOUT after {self.limits.wall_seconds}s]", True

    def _build_and_test_in_sandbox(self, files: dict[str, str]) -> tuple[bool, str, Optional[str], str]:
        self._require_permission(PermissionTier.ISOLATED_WRITE)
        with tempfile.TemporaryDirectory(prefix="orch_sbx_") as tmp:
            tmp_path = Path(tmp)
            src_dir = tmp_path / "src"
            bld_dir = tmp_path / "build"
            if self.workspace_root.exists():
                shutil.copytree(self.workspace_root, src_dir)
            else:
                src_dir.mkdir(parents=True, exist_ok=True)
            bld_dir.mkdir(parents=True, exist_ok=True)

            for rel, content in files.items():
                dest = (src_dir / rel.strip()).resolve()
                if src_dir.resolve() not in dest.parents and dest != src_dir.resolve():
                    return False, "build configuration", f"Blocked unsafe file path: {rel}", "failed"
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8")

            cfg_cmd = [
                "cmake",
                "-S",
                str(src_dir),
                "-B",
                str(bld_dir),
                "-DCMAKE_CXX_COMPILER=clang++",
                "-DCMAKE_BUILD_TYPE=Debug",
                "-DCMAKE_CXX_FLAGS=-std=c++20 -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined",
                "-DCMAKE_EXE_LINKER_FLAGS=-fsanitize=address,undefined",
            ]
            rc, out, to = self._run_sandbox_cmd(cfg_cmd, tmp_path)
            if rc != 0 or to:
                return False, "configure", classify_failure("configure", rc, out, to), out[-1200:]

            bld_cmd = ["cmake", "--build", str(bld_dir), "--parallel", "2"]
            rc, out, to = self._run_sandbox_cmd(bld_cmd, tmp_path)
            if rc != 0 or to:
                return False, "build", classify_failure("build", rc, out, to), out[-1200:]

            tst_cmd = ["ctest", "--test-dir", str(bld_dir), "--output-on-failure"]
            rc, out, to = self._run_sandbox_cmd(tst_cmd, tmp_path)
            if rc != 0 or to:
                return False, "test", classify_failure("test", rc, out, to), out[-1200:]

            return True, "done", None, out[-400:]

    def run(
        self,
        task_prompt: str,
        model_step_fn: Callable[[str, dict[str, str], Optional[str]], str],
    ) -> OrchestratorResult:
        """Execute full agentic understand -> gather/clarify -> generate -> compile/test -> repair loop."""
        res = OrchestratorResult(final_state=TaskState.RECEIVED)

        def transition(to_state: TaskState, reason: str) -> None:
            res.transitions.append({"from": res.final_state.value, "to": to_state.value, "reason": reason})
            res.final_state = to_state

        transition(TaskState.UNDERSTANDING, "Task received")
        feedback: Optional[str] = None
        gather_count = 0

        while True:
            model_out = model_step_fn(task_prompt, res.gathered_context, feedback)

            # 1. Check <|clarify|> pause
            if "<|clarify|>" in model_out:
                after = model_out.split("<|clarify|>", 1)[1].strip()
                res.clarifying_questions = [ln.strip("- ").strip() for ln in after.splitlines() if ln.strip()][:5]
                transition(TaskState.NEEDS_CLARIFICATION, "Model requested user clarification")
                return res

            # 2. Check <|gather|> / <|retrieve|>
            if ("<|gather|>" in model_out or "<|retrieve|>" in model_out) and gather_count < self.max_gather_steps:
                transition(TaskState.GATHERING, "Model requested workspace/doc evidence")
                gather_count += 1
                for m in _READ_FILE_CALL_RE.finditer(model_out):
                    for arg in m.group(1).split(","):
                        rel = arg.strip()
                        if rel:
                            res.gathered_context[rel] = self.safe_read_file(rel)
                            res.audit_log.append({"tier": PermissionTier.READ_ONLY.name, "tool": "read_file", "arg": rel})
                for m in _RETRIEVE_CALL_RE.finditer(model_out):
                    q = m.group(1).strip()
                    res.gathered_context[f"retrieve:{q}"] = self.retrieve_hook(q)
                    res.audit_log.append({"tier": PermissionTier.READ_ONLY.name, "tool": "retrieve", "arg": q})
                feedback = "GATHER_OK"
                continue

            # 3. Extract generated files and run sandboxed build + test
            transition(TaskState.PLANNING, "Preparing implementation")
            transition(TaskState.GENERATING, "Parsing generated file blocks")
            files = {m.group(1).strip(): m.group(2) for m in _FILE_BLOCK_RE.finditer(model_out)}
            if not files:
                transition(TaskState.BLOCKED, "No <|file_start|>...<|file_end|> blocks produced")
                return res

            transition(TaskState.FULL_COMPILATION, "Running CMake + Clang C++20 + ASan/UBSan")
            ok, stage, fail_cls, diag_tail = self._build_and_test_in_sandbox(files)
            res.audit_log.append({"tier": PermissionTier.SANDBOX_BUILD_TEST.name, "tool": "cmake_clang_ctest", "ok": ok, "stage": stage})
            res.diagnostics_tail = diag_tail

            if ok:
                transition(TaskState.TESTING, "CTest + ASan/UBSan passed")
                res.verification_status = "passed_selected_sanitizers_and_tests"
                transition(TaskState.COMPLETED, "All checks passed")
                return res

            res.failure_classification = fail_cls
            route = route_failure(fail_cls or "environment or tool failure", diag_tail)
            res.failure_route = route
            if res.retries_used >= self.max_retries:
                transition(TaskState.BLOCKED, f"Exhausted max_retries={self.max_retries} ({fail_cls})")
                return res

            res.retries_used += 1
            transition(TaskState.REPAIRING, f"Routing failure {fail_cls} -> {route.value}")
            feedback = f"<|repair_route|> {route.value}\n{diag_tail}"
