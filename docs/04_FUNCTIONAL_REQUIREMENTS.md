# 04 — Functional Requirements

## 1. Purpose

This document defines capabilities the model or its supporting system is expected to provide. Requirements describe observable behavior. They do not prescribe a final neural architecture unless explicitly stated.

Priority labels:
- **P0:** needed for the first meaningful research prototype.
- **P1:** important after the basic prototype is stable.
- **P2:** advanced or long-term capability.

## 2. Task understanding and specification

| ID | Requirement | Priority | Acceptance evidence |
|---|---|---:|---|
| FR-001 | Accept natural-language programming tasks and existing code context. | P0 | Model processes a documented task format. |
| FR-002 | Identify the requested outcome, input/output contract and explicit constraints. | P0 | Constraint extraction evaluated against annotated cases. |
| FR-003 | Identify missing or ambiguous requirements and ask for clarification when material. | P1 | Ambiguity benchmark measures clarification precision and recall. |
| FR-004 | Separate user-provided facts, inferred assumptions and unknown information. | P0 | Output schema marks each item with provenance/confidence. |
| FR-005 | Preserve task requirements across multi-step implementation. | P1 | Long-context task tests show constraint retention. |

## 3. Problem solving and planning

| ID | Requirement | Priority | Acceptance evidence |
|---|---|---:|---|
| FR-010 | Classify the problem at a useful level without overcommitting to a pattern. | P0 | Problem-family classification and error analysis. |
| FR-011 | Generate plausible solution approaches when multiple approaches exist. | P1 | Candidate coverage on tasks with alternatives. |
| FR-012 | Select an approach based on correctness preconditions and constraints. | P0 | Algorithm/design selection benchmark. |
| FR-013 | Explain key trade-offs and reject unsuitable alternatives. | P1 | Human-reviewed rationale rubric. |
| FR-014 | Estimate time and space complexity. | P0 | Complexity accuracy benchmark. |
| FR-015 | Produce an implementation plan with components, interfaces and invariants. | P0 | Plan completeness and plan-to-code consistency review. |
| FR-016 | Revise a plan when new constraints or verification evidence invalidates it. | P1 | Controlled revision tests. |
| FR-017 | Represent uncertainty and avoid unjustified certainty. | P1 | Calibration and abstention tests. |

## 4. Code generation and understanding

| ID | Requirement | Priority | Acceptance evidence |
|---|---|---:|---|
| FR-020 | Generate C++20 code from a specification or approved plan. | P0 | Compiler and hidden-test results. |
| FR-021 | Respect project style, interfaces, existing APIs and build configuration supplied in context. | P1 | Repository/task integration tests. |
| FR-022 | Explain generated code and its important design decisions. | P0 | Human/automated rubric. |
| FR-023 | Analyze existing C++ code, including declarations, scopes, types and control/data flow where available. | P1 | Code-understanding benchmark. |
| FR-024 | Generate tests, including edge and boundary cases. | P1 | Test validity and mutation-adequacy measures. |
| FR-025 | Avoid introducing unnecessary dependencies. | P1 | Dependency diff and review. |

## 5. Compiler-aware capabilities

| ID | Requirement | Priority | Acceptance evidence |
|---|---|---:|---|
| FR-030 | Consume compiler diagnostics in a structured form. | P0 | Diagnostic-to-repair test suite. |
| FR-031 | Use parser/AST information to identify program structure. | P1 | AST-grounded task tests. |
| FR-032 | Use symbol and scope information when resolving identifiers. | P1 | Name-resolution challenge set. |
| FR-033 | Use type information when selecting or generating expressions. | P1 | Type correctness benchmark. |
| FR-034 | Distinguish incomplete-prefix conditions from confirmed compilation errors. | P1 | Partial-program diagnostic tests. |
| FR-035 | Represent unavailable, unresolved or stale compiler facts explicitly. | P1 | Uncertainty-state tests. |
| FR-036 | Investigate syntax-constrained or type-constrained decoding where feasible. | P2 | Controlled ablation against unconstrained decoding. |

## 6. Verification and repair

| ID | Requirement | Priority | Acceptance evidence |
|---|---|---:|---|
| FR-040 | Compile generated C++20 using a configured toolchain. | P0 | Reproducible build logs. |
| FR-041 | Execute code against supplied tests in an isolated environment. | P0 | Test reports and sandbox logs. |
| FR-042 | Distinguish compile failure, runtime failure, timeout, memory failure and wrong answer. | P0 | Correct failure classification. |
| FR-043 | Use failure evidence to propose a targeted correction. | P1 | Repair success and regression metrics. |
| FR-044 | Re-run relevant tests after modification. | P0 | Regression suite evidence. |
| FR-045 | Avoid changing an already correct solution based on weak or noisy signals. | P1 | False-repair rate. |
| FR-046 | Report verification limits, including incomplete tests and unknown platform behavior. | P0 | Output review. |

## 7. Engineering workflow

| ID | Requirement | Priority | Acceptance evidence |
|---|---|---:|---|
| FR-050 | Work with an explicit tool-permission policy. | P0 | Permission tests and audit trail. |
| FR-051 | Inspect repository files and build configuration before project edits. | P1 | Controlled repository tasks. |
| FR-052 | Propose a plan before multi-file modifications. | P1 | Plan approval workflow. |
| FR-053 | Make changes on a branch or isolated worktree. | P1 | Repository-state tests. |
| FR-054 | Summarize modifications and verification results. | P0 | Structured completion report. |

## 8. Multi-language requirements

| ID | Requirement | Priority | Acceptance evidence |
|---|---|---:|---|
| FR-060 | Separate language-independent problem reasoning from language-specific code semantics. | P1 | Architecture and interface review. |
| FR-061 | Support a language-specific compiler/parser adapter interface. | P1 | C++ adapter implementation and conformance tests. |
| FR-062 | Preserve language-specific facts instead of forcing false equivalences. | P1 | Cross-language representation tests. |
| FR-063 | Add a second language only after the shared representation is validated. | P2 | Transfer benchmark. |

## 9. Requirement ownership

Some requirements are model requirements (e.g., algorithm selection), while others belong to the surrounding system (e.g., sandbox execution). Documentation and evaluation must clearly identify the responsible component. A tool-using system must not claim that a deterministic compiler capability is learned by the model itself.
