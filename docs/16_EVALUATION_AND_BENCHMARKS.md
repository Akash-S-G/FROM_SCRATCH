# 16 — Evaluation and Benchmarks

## 1. Purpose

The evaluation system must determine whether the model actually solves programming tasks better, not merely whether its answers look more detailed. It must isolate algorithmic reasoning, language correctness, compiler-awareness, execution behavior and engineering workflow.

## 2. Evaluation layers

### Layer A — Requirement understanding
Metrics:
- requirement extraction precision/recall;
- constraint extraction accuracy;
- ambiguity recognition;
- assumption labeling accuracy;
- task classification accuracy.

### Layer B — Problem-solving quality
Metrics:
- algorithm/design selection accuracy;
- precondition recognition;
- complexity accuracy;
- trade-off quality;
- invariant/correctness argument quality;
- ability to update decisions when constraints change.

### Layer C — Program generation
Metrics:
- parse success;
- compile success;
- type/semantic error rate;
- functional pass rate;
- pass@k where appropriate;
- hidden-test success;
- edge-case success.

### Layer D — Compiler-aware behavior
Metrics:
- diagnostic localization accuracy;
- relevant context retrieval precision;
- next-token or segment correctness with compiler context;
- reduction in semantic/compile errors;
- stale/incomplete context robustness;
- false repair rate.

### Layer E — Engineering quality
Metrics:
- regression rate;
- unnecessary change rate;
- API/interface preservation;
- test quality;
- performance and resource compliance;
- patch acceptance under review.

### Layer F — Cost and efficiency
Metrics:
- tokens generated;
- latency by stage;
- peak memory;
- compute cost;
- compiler-analysis overhead;
- tool calls and repair attempts.

## 3. Baselines

A fair evaluation should include several baselines where possible:
1. Untuned base model with a simple prompt.
2. Same base model with a structured problem-solving prompt.
3. Code-only fine-tuned model.
4. Problem-solving SFT model.
5. Model with compiler diagnostics as text.
6. Model with serialized structured compiler state.
7. Model with learned compiler encoder/fusion.
8. Model with constrained decoding or compiler-guided repair.

The comparison should control model version, weights, dataset size, prompt, decoding budget and tool use. If different models are used, disclose parameter sizes and training differences.

## 4. Benchmark families

- **Algorithmic:** curated DSA tasks with constraints, multiple approaches and hidden tests.
- **Language semantics:** targeted C++20 behavior questions and compile/type tasks.
- **Compiler diagnostics:** controlled invalid programs with root-cause labels.
- **Program understanding:** symbol, type, control/data flow and behavior questions.
- **Repair:** code with known defects, tests and expected minimal corrections.
- **Repository engineering:** multi-file changes, builds and regression tests.
- **Systems:** concurrency, memory and resource behavior with dedicated tools.
- **Transfer:** tasks in a second language after C++ concepts and adapters stabilize.

LiveCodeBench is relevant for time-separated coding evaluation and broader task types such as self-repair and execution-related tasks. It is not a complete substitute for C++20 semantic or repository-level benchmarks. Use a suitable subset and document language coverage.

## 5. Benchmark hygiene

- Deduplicate benchmark tasks against training data.
- Freeze benchmark versions and test harnesses.
- Use private/held-out tests where legally and operationally possible.
- Split by problem family and source to reduce leakage.
- Record generation settings and number of samples.
- Report pass@1 separately from pass@k.
- Do not treat public benchmark success as proof of real-world engineering ability.
- Inspect benchmark tasks for ambiguous statements and weak tests.

## 6. Example acceptance metrics

No numerical success threshold is locked. Initial experiments should establish baseline values. After baseline measurement, set project-specific target improvements and confidence criteria. A result should include absolute scores, deltas, sample counts and uncertainty estimates.

## 7. Statistical reporting

For pass/fail task metrics, report numerator and denominator, paired comparison where the same tasks are used, confidence intervals and per-category results. For small test sets, clearly state uncertainty. Do not declare an improvement from a handful of cherry-picked examples.

## 8. Error analysis

Group failures by:
- misunderstood requirement;
- missed constraint;
- incorrect algorithm;
- complexity violation;
- syntax error;
- type/name/semantic error;
- build/link issue;
- edge-case logic;
- runtime/resource failure;
- unsafe implementation;
- incorrect repair;
- tool/environment issue.

An architecture change should be motivated by a repeatable failure category and evaluated on that category and the overall benchmark.

## 9. Ablation requirements

Remove one component at a time: compiler context, encoder, cross-attention, gate, symbolic module, auxiliary head, process labels, execution feedback or search. Keep the remaining system comparable. An ablation is necessary to know which part contributes value.
