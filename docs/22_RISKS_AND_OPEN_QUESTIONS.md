# 22 — Risks and Open Questions

## 1. Research risks

### R1 — Architecture complexity without benefit
Adding encoders, gates, graph attention and reasoning modules can increase cost without improving correctness.

**Mitigation:** Establish strong baselines and add components one at a time.

### R2 — Confusing explanation with reasoning
Models may generate plausible rationale text without making valid decisions.

**Mitigation:** Score structured decisions and executable outcomes independently.

### R3 — Compiler feedback is incomplete or noisy
Partial C++ programs can produce cascading diagnostics; templates and dependent names may remain unresolved.

**Mitigation:** Record analysis completeness, source revision and unresolved status; compare full-program and incremental diagnostics.

### R4 — Compilation is mistaken for correctness
A program may compile and still implement the wrong behavior or violate performance constraints.

**Mitigation:** Use hidden tests, property tests, complexity constraints and domain-specific checks.

### R5 — Future-information leakage
Compiler state for a training prefix may inadvertently include facts derived from later source tokens.

**Mitigation:** Enforce prefix boundaries and automated leakage audits.

### R6 — Training-data contamination
Benchmark solutions or duplicated examples may be present in training data.

**Mitigation:** Deduplicate by text, tokens, AST and problem family; use time-separated evaluation where possible.

### R7 — Licensing and provenance
Source code may have redistribution or model-training restrictions.

**Mitigation:** Maintain source-level license records and publish only permitted data/artifacts.

### R8 — Catastrophic forgetting
Domain-specific fine-tuning may reduce general reasoning, instruction-following or other language capability.

**Mitigation:** Track general capability retention and use mixed/replay data if justified.

### R9 — C++ specialization prevents transfer
The representation may embed C++ assumptions and fail on other languages.

**Mitigation:** Keep universal concepts and C++ extensions separate; test a second language explicitly.

### R10 — Tool-induced false corrections
A faulty test, stale compiler context or flaky execution can cause the model to change a correct program.

**Mitigation:** Track test quality, repeated runs, reliability of signals and false-repair rate.

## 2. Product and operational risks

- Inference latency from extra context encoders and repeated tool calls.
- High memory requirements from base model, KV cache and compiler context.
- Sandboxed compilation and build systems can still be risky.
- Toolchain differences can make results non-portable.
- Users may overtrust generated code or verification labels.
- Large scope across four capability domains may prevent focused progress.

## 3. Open research decisions

1. Which base model should be used for the first baseline?
2. What parameter count and artifact size are appropriate?
3. Is the goal an entirely new pretrained model, an extension of a pretrained Transformer, or a sequence of both?
4. Should the first learned reasoning component be inside Transformer blocks or a parallel module?
5. What should the program-context schema contain in its first version?
6. Which compiler facts improve generation rather than merely post-hoc diagnosis?
7. Which C++ compiler/toolchain is the first target: Clang, GCC or both?
8. How often should partial compiler analysis run?
9. Which supervision signals can be trusted and scaled?
10. How should knowledge be stored: internal parameters, retrieval, structured external store or hybrid?
11. Which deployment constraints remain binding?
12. Which second language should be used to test generalization?

## 4. Previously expressed preferences requiring reconfirmation

The owner has previously preferred free/low-cost tools, local or portable inference, and avoiding paid APIs. A compact artifact and hardware portability were also discussed. These should be reconfirmed before architecture and deployment constraints are frozen.

## 5. Scope risks

Trying to achieve algorithmic reasoning, full C++ language expertise, systems programming, production engineering, compiler awareness, broad world knowledge and multiple languages at once is too broad for one initial training/evaluation cycle. The project should retain these as capability goals but stage them into measurable milestones.

## 6. Decision escalation

A decision that changes the research question, base-model family, training-data license, security model, target language, hardware budget or success metric should be recorded in the decision register before implementation depends on it.
