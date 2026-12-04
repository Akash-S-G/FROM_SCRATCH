# 09 — Compiler-Aware Generation

## 1. Purpose

This document defines what “compiler-aware code generation” means for the project. The goal is to investigate how compiler-derived knowledge can influence the generation process, not merely run a compiler after the model has finished.

## 2. Compiler roles

A compiler and its surrounding tooling can provide several kinds of evidence:

| Information | Examples | What it can help with |
|---|---|---|
| Lexical/parsing state | tokenization, expected grammar constructs, parse errors | Syntax validity |
| AST | declarations, expressions, statements, hierarchy | Program structure |
| Name/symbol resolution | visible declarations, resolved references, overload candidates | Identifier and name correctness |
| Type information | expression and declaration types, conversions, constraints | Type-compatible generation |
| Semantic diagnostics | invalid operations, inaccessible members, failed constraints | Semantic error diagnosis |
| Control/data flow | branches, definitions, uses, dependencies | Program understanding and analysis |
| Build/link state | missing definitions, unresolved symbols, configuration errors | Integration and build diagnosis |

Not all information is available at every generation point or from every compiler API.

## 3. Integration levels

### Level 0 — Post-generation compilation

Generate a complete program, compile it and return diagnostics. This is a baseline feedback loop, not deep model-level compiler awareness.

### Level 1 — Diagnostic-conditioned repair

The model receives structured diagnostics and edits the relevant region. Compare this against raw diagnostics and summarized diagnostics.

### Level 2 — Prefix parser state

During generation, an incremental parser tracks grammar state and can identify invalid next-token candidates. The PICARD work demonstrates incremental parsing constraints for SQL; generalizing a similar idea to C++20 is nontrivial because of preprocessing, declarations, templates and semantic context.

### Level 3 — Structured compiler context

At generation checkpoints, extract AST, symbols, types, scopes and diagnostics from the partial program and serialize relevant facts for the model.

### Level 4 — Learned compiler-context encoder

Encode structured compiler state into learned vectors and fuse those vectors with code-model hidden states. Candidate methods include cross-attention, gated fusion and layer-specific adapters.

### Level 5 — Compiler-aware internal prediction

Train the model so compiler-state representations influence next-token distributions and auxiliary predictions, while preserving causal correctness. This is the central research hypothesis, not an already achieved capability.

### Level 6 — Joint reasoning and verification

Combine task-level reasoning, program state, compiler feedback, execution evidence and plan revision in one controlled process.

## 4. Proposed generation cycle

1. Receive task, constraints and current source prefix.
2. Encode user/task context and existing source.
3. Generate a bounded code segment or continue token generation.
4. At a chosen checkpoint, request appropriate compiler analysis.
5. Extract current program context and analysis completeness.
6. Convert it to a structured representation.
7. Make the representation available to the model through the selected integration path.
8. Continue generation or revise a region.
9. At completion, perform full compilation and verification.

The exact checkpoint schedule is open. Full compilation after every token is likely too expensive and may yield noisy diagnostics on incomplete programs. Candidate schedules include each statement, completed declaration, function body, top-level declaration or fixed token/line window.

## 5. C++20-specific challenges

- Preprocessor directives and macro expansion can change the effective translation unit.
- Header inclusion and build flags affect declarations and types.
- Templates and dependent names may not be fully resolvable until instantiation.
- Overload resolution depends on candidate sets, conversions and context.
- Concepts and requires-clauses add constraint checking.
- `constexpr` and constant evaluation can affect validity and behavior.
- Name lookup can depend on scope, namespaces and argument-dependent lookup.
- Incomplete class/function/template prefixes can produce cascading diagnostics.
- Compiler versions and flags may differ in supported extensions and diagnostics.

A context adapter must record toolchain metadata and unresolved conditions rather than overstate what the compiler knows.

## 6. Compiler does not prove task correctness

A program can compile while:
- implementing the wrong algorithm;
- misinterpreting requirements;
- failing on edge cases;
- exceeding time or memory limits;
- violating security or concurrency requirements;
- producing incorrect output.

Therefore compiler signals must be combined with tests, specifications, invariants and runtime/performance checks.

## 7. Candidate neural integrations

- Compiler state appended as structured text.
- Dedicated compiler-state encoder with cross-attention.
- Gated cross-attention that can suppress irrelevant or unreliable state.
- Structural attention biases based on AST/data-flow edges.
- Specialized reasoning pathway for symbolic facts.
- Auxiliary prediction heads for expected type, symbol reference, AST role or diagnostic category.
- Constrained decoding for parser-valid or type-valid tokens where sound and computationally feasible.

Do not combine all mechanisms in the first experiment. Introduce one mechanism at a time and ablate it.

## 8. Data collection requirements

Each compiler-context training record must include:
- exact source prefix and token boundary;
- compiler identity, version, flags and target;
- compiler API and extraction version;
- analysis stage and completeness;
- structured context and diagnostics;
- next-token or next-segment target;
- provenance and validation status;
- explicit indication of unresolved or stale fields.

## 9. Main hypothesis

**H-COMPILER:** Conditioning code-generation hidden states on a learned representation of prefix-valid compiler context improves semantic validity and functional correctness over a source-only model and over a model that receives only plain-text diagnostics.

This hypothesis must be tested with identical base weights, comparable training data and inference budgets, and no future-information leakage.
