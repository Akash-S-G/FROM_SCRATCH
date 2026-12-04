# 21 — Research Hypotheses and Experiments

## 1. Purpose

This document turns broad ambitions into falsifiable research questions. Every claimed contribution should be tied to one or more hypotheses and an experiment that could disprove it.

## 2. Core hypotheses

### H1 — Structured problem-solving supervision
Training on structured constraint extraction, approach selection and implementation plans improves algorithm selection and functional correctness over code-only SFT with comparable data volume.

**Experiment:** Compare base model, code-only SFT and structured problem-solving SFT. Keep training budget and evaluation tasks controlled. Score intermediate decisions and final hidden tests.

### H2 — Compiler-context representation
Providing structured compiler state improves generation and semantic correctness over source-only context and plain-text diagnostics.

**Experiment:** Compare source-only, source + diagnostic text, source + serialized AST/symbol/type context. Use the same model weights where possible and control context token budget.

### H3 — Learned compiler-state encoder
A dedicated compiler encoder fused into code-model hidden states improves semantic correctness beyond serialized structured context.

**Experiment:** Compare the best structured-input baseline with an encoder/fusion architecture. Ablate encoder, fusion and state fields.

### H4 — Gated fusion
A learned gate improves robustness when compiler state is incomplete, irrelevant or partially unresolved.

**Experiment:** Test complete, noisy, missing, stale and contradictory context. Measure correctness, calibration and degradation under context corruption.

### H5 — Structural attention
Encoding declaration-use, AST or data-flow relations improves code understanding or generation beyond equivalent serialized facts.

**Experiment:** Compare token-only attention, relation-biased attention and graph-aware encoding. Measure accuracy and computational overhead.

### H6 — Learned symbolic reasoning
A dedicated learned reasoning module improves constraint tracking, program-relationship reasoning or decision quality beyond a plain Transformer with the same input facts.

**Experiment:** Compare separate-module and inside-block variants with parameter/compute controls. Evaluate intermediate symbolic tasks and final code outcomes.

### H7 — Process supervision
Supervising intermediate programming decisions improves reliability over final-answer-only supervision.

**Experiment:** Compare process-labeled and outcome-only variants. Ensure intermediate labels are reviewed and final tests remain held out.

### H8 — Adaptive verification
Selecting compiler/test checks based on uncertainty and task type reduces cost without reducing reliability compared with a fixed schedule.

**Experiment:** Compare fixed checkpoints, error-triggered checks and uncertainty-guided checkpoints. Measure latency, failures detected and false alarms.

### H9 — Cross-language transfer
A shared reasoning representation plus language-specific adapters transfers selected problem-solving capabilities better than independent language-specific prompting alone.

**Experiment:** Train/evaluate C++ first, then test one second language with zero-shot, adapter-only and language-data conditions.

## 3. Minimum experimental controls

- Same base checkpoint for architecture comparisons where possible.
- Same train/validation/test split.
- Same training token/data budget or explain differences.
- Same inference temperature, token budget and number of candidates.
- Same compiler version, flags and test harness.
- Same tool-call budget and sandbox.
- No hidden test information in training or repair prompts.
- Ablations for each added component.
- Report failure cases and uncertainty.

## 4. Recommended experiment sequence

1. Baseline model evaluation.
2. Structured problem-solving SFT vs code-only SFT.
3. Compiler feedback as diagnostic text.
4. Serialized compiler-state input.
5. Dedicated compiler encoder and cross-attention.
6. Gated fusion.
7. Structural attention.
8. Auxiliary AST/type/symbol prediction.
9. Learned symbolic reasoning module.
10. Adaptive compiler/execution feedback.
11. Second-language transfer.

This sequence is proposed to reduce confounding and avoid building a complex model before simpler approaches are measured.

## 5. Ablation checklist

For each successful experiment, remove one component:
- remove reasoning supervision;
- remove compiler diagnostics;
- remove AST nodes;
- remove type information;
- remove symbol/scope information;
- remove data-flow edges;
- remove gate;
- remove auxiliary heads;
- remove learned symbolic module;
- disable execution feedback;
- reduce inference search budget.

## 6. Result interpretation

If compiler state as text performs as well as a learned encoder, the encoder may not justify its complexity. If gains disappear when context length is controlled, the benefit may come from extra tokens rather than the structure. If improvements occur only on syntax tests but not hidden functional tests, the system has improved syntax validity but not problem solving. If repair raises pass rate but also increases false changes to correct code, the trade-off must be reported.

## 7. Novelty standard

A component is not novel simply because it is named differently. Novelty requires comparison with related work, a precise technical distinction, a reproducible method and evidence. The literature review should be updated before paper or competition claims are made.
