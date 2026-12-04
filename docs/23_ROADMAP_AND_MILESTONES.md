# 23 — Roadmap and Milestones

## 1. Purpose

The roadmap sequences research so the project can produce useful evidence before committing to a large model or expensive architecture redesign.

## 2. Stage 0 — Requirements and research baseline

Deliverables:
- approved project charter and scope;
- capability taxonomy;
- research-question list;
- literature map and related-work table;
- initial evaluation protocol;
- confirmed hardware, budget, model-license and deployment constraints.

Exit criteria: the first target task family and evaluation metrics are precise enough to build a baseline.

## 3. Stage 1 — Strong baseline model

Deliverables:
- selected open-weight code-capable base model;
- prompt and decoding configuration;
- C++20 compiler/test environment;
- baseline evaluation report;
- resource/latency profile.

Exit criteria: results are reproducible and failure categories are understood.

## 4. Stage 2 — Structured problem-solving dataset

Deliverables:
- versioned task/constraint/decision/code records;
- compiler-validated reference programs where appropriate;
- train/validation/held-out splits;
- data card, license audit and deduplication report.

Exit criteria: data quality and split integrity are acceptable.

## 5. Stage 3 — Training experiments

Deliverables:
- code-only SFT baseline;
- structured problem-solving SFT model;
- process-supervision experiment if labels permit;
- training curves and model cards.

Exit criteria: determine whether structured supervision improves decisions and functional outcomes.

## 6. Stage 4 — Compiler-context prototype

Deliverables:
- Clang-based context extractor;
- versioned context schema;
- prefix-causality validation;
- diagnostics-as-text baseline;
- serialized structured-context experiment.

Exit criteria: compiler context can be extracted, aligned to source revisions and evaluated.

## 7. Stage 5 — Neural integration research

Deliverables:
- compiler-context encoder prototype;
- cross-attention or another selected fusion method;
- ablation study;
- latency/memory analysis;
- semantic and functional evaluation.

Exit criteria: demonstrate whether learned fusion adds value beyond structured input.

## 8. Stage 6 — Symbolic reasoning and iterative generation

Deliverables:
- candidate learned reasoning module;
- auxiliary objectives;
- repair and plan-revision experiments;
- uncertainty and false-repair evaluation.

Exit criteria: contribution is supported by controlled comparisons.

## 9. Stage 7 — Broaden capability coverage

Add production codebase tasks and systems programming in separate benchmark tracks. Avoid mixing them into the initial score without task-specific evaluation.

## 10. Stage 8 — Multi-language generalization

Select a second language. Build its parser/compiler/runtime adapter, map shared program concepts, preserve language-specific semantics and test zero-shot/adapter/fine-tuned transfer.

## 11. Gate-based progression

Do not advance just because a prototype runs. Advance when:
- the baseline is reliable;
- data provenance and validation are acceptable;
- evaluation is contamination-aware;
- the experiment isolates the proposed contribution;
- the result is reproducible;
- limitations and regressions are documented.

## 12. Immediate next action

The next concrete project action is to write the first research protocol: select a narrow C++20 task family, choose two or three candidate base models, create a small held-out benchmark, measure baseline performance, and only then define the first SFT and compiler-context experiments.
