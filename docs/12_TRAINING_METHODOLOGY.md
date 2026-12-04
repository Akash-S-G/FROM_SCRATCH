# 12 — Training Methodology

## 1. Purpose

This document defines candidate training phases and objectives. The final recipe depends on the selected base model, compute availability, licensing, dataset quality and benchmark results.

## 2. Training philosophy

The model should learn both programming patterns and the process of selecting, constructing and verifying solutions. Training only on `(problem, final code)` pairs may improve code imitation but provides limited direct supervision for why an approach was selected or how constraints affected it.

At the same time, explicit step-by-step labels can be expensive and noisy. The project should investigate a mixture of supervised intermediate structures, executable outcomes, compiler-derived labels and preference signals.

## 3. Training phases

### Phase 0 — Baseline characterization

Before training, measure the candidate base model on a frozen validation set. Record prompt format, decoding settings, tool use, compiler version and inference resource use. This reveals whether subsequent training improved or degraded a capability.

### Phase 1 — Domain-adaptive continued pretraining (optional)

Train on curated C++ source, documentation, standards-related educational material, tests, code review examples and other permitted data. This can improve domain familiarity but may be expensive and can cause forgetting or style overfitting. It is optional, not the assumed first step.

### Phase 2 — Supervised fine-tuning

Train on high-quality task/response examples covering requirement interpretation, approach selection, planning, implementation, explanation and tests. Use structured fields so intermediate decisions can be evaluated independently.

### Phase 3 — Process supervision

Provide labels for intermediate decisions such as whether constraints were extracted correctly, an algorithm's preconditions hold, the complexity estimate is correct, a plan preserves requirements or a diagnosis is supported by compiler/test evidence.

The ICLR 2024 “Let's Verify Step by Step” study found process supervision outperformed outcome supervision on its MATH benchmark. That motivates investigation, but does not prove the same result for C++ code generation.

### Phase 4 — Outcome-based signals

Use compiler results, test results, static-analysis outcomes, performance constraints and other evidence as outcome signals. A successful compile is only one signal and must not be used as a proxy for full correctness.

### Phase 5 — Preference optimization (optional)

Construct pairs of solutions with meaningful quality differences: correct vs incorrect, appropriate vs inappropriate algorithm, minimal vs unnecessary changes, robust vs edge-case fragile. DPO or another preference method may be explored if the base training and data support it. Preferences must not simply reward longer explanations.

### Phase 6 — Reinforcement learning or search-based optimization (later)

Interactive rollouts can use compilers, tests and sandboxes. This is more expensive and can reward loopholes or benchmark overfitting. Start only after executable environments and reward validity are reliable.

## 4. Multi-objective training

Candidate objectives include:

- next-token language modeling;
- problem/constraint extraction;
- algorithm or design selection;
- complexity prediction;
- structured plan prediction;
- AST/type/symbol relation prediction;
- compiler-state-conditioned next-token prediction;
- diagnostic classification and localization;
- test outcome prediction;
- correction generation.

A generic loss is:

\[
L = L_{LM} + \sum_i \lambda_i L_i
\]

The objective weights `λ_i` must be tuned. Multiple objectives can conflict or cause negative transfer. Use ablation and gradient/optimization diagnostics where feasible.

## 5. Training record design

A record may include task statement, constraints, assumptions, candidate approaches, selected approach, rationale labels, implementation plan, source code, AST/program state, compiler metadata, tests, expected results, observed results and provenance. Missing fields should be explicitly absent or unknown, not fabricated.

## 6. Curriculum

Proposed progression:
1. Basic code syntax and small functions.
2. Standard algorithms with explicit constraints.
3. Competing algorithms and boundary conditions.
4. Multi-step data-structure and graph problems.
5. C++ language semantics and type-sensitive examples.
6. Debugging and program repair.
7. Multi-file and systems tasks.
8. Compiler-state-conditioned generation.

Curriculum order is a proposal. A mixed distribution may be better; evaluate catastrophic forgetting and generalization.

## 7. Data balancing

Avoid a dataset where all positive examples use one algorithm or one response template. Include near-miss examples, constraint variations, multiple valid approaches, ambiguous tasks, unknown facts and examples where the correct action is to ask for clarification.

## 8. Evaluation-driven training safeguards

- Keep the final benchmark hidden from training and prompt tuning.
- Deduplicate by normalized code and semantic/problem similarity where feasible.
- Maintain a separate validation set for model selection.
- Test base-model retention on general language and non-C++ tasks.
- Track all data sources and licensing.
- Measure whether process labels improve decisions, not just output format.
- Do not reward compiler success alone.

## 9. Recommended first training study

Start with a base-model benchmark, then SFT on structured C++20 problem-solving examples. Compare with an equal-volume code-only SFT dataset. If process labels are available, compare final-answer-only supervision against structured decision supervision. Add compiler-state examples only as a separate experiment so the effect is attributable.
