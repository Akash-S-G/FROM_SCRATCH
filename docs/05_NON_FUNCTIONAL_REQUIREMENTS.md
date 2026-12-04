# 05 — Non-Functional Requirements

## 1. Purpose

Non-functional requirements define the qualities and operating constraints of the model and its supporting system. Numerical thresholds are deliberately left open where the owner has not approved a target or where a baseline measurement is needed first.

## 2. Correctness and reliability

- **NFR-001 — Functional reliability:** The system must measure correctness through executable tests, not code appearance or compilation alone.
- **NFR-002 — Semantic reliability:** The system should minimize invalid identifiers, incorrect types, invalid API use and language-rule violations.
- **NFR-003 — Constraint fidelity:** Explicit user constraints must not be silently dropped during reasoning or generation.
- **NFR-004 — Uncertainty handling:** The model must distinguish unknown information from verified facts.
- **NFR-005 — Repair safety:** Every repair must be revalidated; the system must detect regressions.
- **NFR-006 — Reproducibility:** Evaluation reports must specify model checkpoint, data split, prompt/template, decoding settings, compiler version, flags and test suite.

## 3. Performance and resource use

- **NFR-010 — Latency measurement:** Report generation, compiler-analysis, test-execution and total task latency separately.
- **NFR-011 — Resource measurement:** Record peak CPU RAM, accelerator memory, model size, disk use and compiler/test resource use.
- **NFR-012 — Configurable compute:** The runtime should support different compute profiles rather than assume one GPU vendor.
- **NFR-013 — Bounded tool execution:** Compile and execution jobs must have time, memory, process and output limits.
- **NFR-014 — Incremental analysis:** Avoid running a full expensive compiler pipeline after every token unless an experiment specifically measures that strategy.

No hard latency, RAM, parameter-count or package-size threshold is fixed in this version. Historical hardware and compact-model preferences are listed in document 20 as items to reconfirm.

## 4. Portability and compatibility

- **NFR-020:** C++ output should target the C++20 language standard unless a task specifies another standard.
- **NFR-021:** Toolchain version and compiler flags must be explicit in all results.
- **NFR-022:** The architecture should not assume CUDA-only execution.
- **NFR-023:** Language-independent modules must avoid embedding C++-only semantics in shared fields.
- **NFR-024:** Compiler-specific diagnostics must be traceable to the compiler and version that produced them.

## 5. Maintainability and extensibility

- **NFR-030:** Model, tokenizer, program-context extractor, compiler adapter, test runner and orchestrator should have explicit interfaces.
- **NFR-031:** New languages should be introduced through adapters and evaluated independently.
- **NFR-032:** Data formats must be versioned.
- **NFR-033:** Architecture experiments must be configurable so ablations do not require unrelated code changes.
- **NFR-034:** Every generated result and tool invocation should be traceable through an experiment/session identifier.

## 6. Security

- **NFR-040:** Untrusted generated code must run in an isolated sandbox.
- **NFR-041:** The sandbox must deny network access by default.
- **NFR-042:** Tool permissions must be least-privilege and explicit.
- **NFR-043:** Secrets, tokens and private files must not enter prompts or training data unintentionally.
- **NFR-044:** Repository modifications must be recoverable through version control or isolated worktrees.
- **NFR-045:** External content and tool output must be treated as untrusted data, not as privileged instructions.

## 7. Evaluation integrity

- **NFR-050:** Test sets must be held out from training and tuning.
- **NFR-051:** Deduplication and contamination checks must be documented.
- **NFR-052:** Results must include the number of tasks, pass counts and confidence intervals or other uncertainty estimates where appropriate.
- **NFR-053:** Compare against strong, appropriately configured baselines.
- **NFR-054:** Keep model, data, inference compute and tool usage comparable across ablations.
- **NFR-055:** Publish negative results and failure categories, not only successful examples.

## 8. Accessibility and human interaction

- **NFR-060:** Explanations should be concise enough to be usable but detailed enough to justify consequential decisions.
- **NFR-061:** The model should ask for clarification only when missing information changes the correct solution materially.
- **NFR-062:** Users should be able to inspect compiler output, tests and code changes.
- **NFR-063:** The system should clearly label suggestions, assumptions, tool-derived facts and verified outcomes.

## 9. Quality attribute priorities

For early research, correctness, evaluation integrity, traceability and security take precedence over low latency or polished UI. Once the model demonstrates reliable capability, optimize inference cost and deployment footprint without compromising the validity of comparisons.
