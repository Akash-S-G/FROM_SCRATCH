# 11 — Learned Symbolic Reasoning

## 1. Purpose

The project has an established direction to investigate neural reasoning together with a dedicated learned symbolic reasoning capability. This document clarifies what that phrase could mean, what it should not mean, and how to test whether the capability adds value.

## 2. Why a reasoning component is being considered

Neural language models are effective at learning distributed representations and generalizing from examples. Programming also involves explicit relationships and constraints: declarations, types, scopes, variable definitions, uses, control flow, invariants and algorithmic conditions. A structured reasoning component may help the model manipulate and maintain some of these facts more explicitly.

This does not imply that a symbolic component will automatically reason correctly. It must be supervised, evaluated and compared with alternatives such as a stronger Transformer, structured prompts or deterministic tools.

## 3. Responsibilities that may belong to the learned module

Candidate capabilities:

1. **Constraint tracking:** maintain requirements and preconditions across a task.
2. **Symbol relationship reasoning:** associate identifier uses with declarations and scopes.
3. **Type-relation reasoning:** predict or reason about type compatibility and conversions.
4. **Dependency reasoning:** represent declaration, call, data-flow and control-flow relationships.
5. **Invariant reasoning:** represent properties expected to remain true through an algorithm or program operation.
6. **Plan-state transitions:** update the selected approach when evidence changes.
7. **Uncertainty representation:** distinguish known, inferred, unresolved and contradictory facts.
8. **Candidate evaluation:** compare approaches against explicit criteria.

The learned module should not replace compiler semantic analysis or claim formal proof unless it actually uses a sound formal method.

## 4. Possible module forms

### A. Structured-state predictor

The model predicts a structured representation from task and source context. A deterministic checker or compiler can validate parts of it.

### B. Graph reasoning network

A graph encoder/message-passing module operates on declarations, types, references, data-flow or control-flow entities. Its output is fused into the code model.

### C. Neural-symbolic transition module

A module takes a state plus an action/candidate and predicts an updated state or validity score. This resembles a learned transition system, but it is not guaranteed to be logically sound.

### D. Differentiable constraint/logic component

A learned or differentiable module scores consistency with constraints. Exact symbolic solvers may also be called externally. The distinction between soft learned scoring and hard verified constraints must remain explicit.

### E. Separate planner/reasoner

A separate neural component creates a plan or candidate decisions, which are passed to the code-generation model. This can be compared with integration inside Transformer blocks.

## 5. Relationship with deterministic compiler tools

The project should keep two roles distinct:

- **Learned reasoning:** predicts, prioritizes, generalizes and proposes.
- **Deterministic analysis:** checks language rules, resolves compiler-supported semantics, parses code and executes tests.

A learned module can predict that an expression should have a particular type. The compiler can verify whether the expression actually has that type under the selected toolchain. A learned invariant predictor can propose an invariant; the system must not call it proven without a valid proof or adequate verification.

## 6. Proposed interface

```json
{
  "reasoning_request": "evaluate_candidate_approach",
  "task_state_id": "task-001",
  "program_context_id": "context-017",
  "candidate": {
    "algorithm": "dijkstra",
    "assumptions": ["all edge weights are non-negative"]
  },
  "output": {
    "supported_constraints": [],
    "violated_constraints": [],
    "unknown_conditions": [],
    "estimated_cost": null,
    "recommendation": "undetermined",
    "confidence": null
  }
}
```

This is a conceptual API, not a final tensor-level design.

## 7. Training signals

Potential training objectives:
- predict structured program facts from code;
- predict relations and graph edges;
- predict type categories and symbol targets;
- classify whether a candidate satisfies stated preconditions;
- predict algorithm suitability based on constraints;
- update state after a new constraint or diagnostic;
- rank correct versus incorrect intermediate plans;
- predict which verification action would most reduce uncertainty.

Labels should be sourced from compiler output, tests, formal rules, carefully reviewed annotations or validated program analyses. Do not label speculative reasoning text as ground truth merely because it looks convincing.

## 8. Evaluation

- Accuracy of relation and type predictions.
- Consistency of state updates.
- Constraint violation detection.
- Algorithm-selection accuracy.
- Calibration on unknown/unresolved facts.
- Effect on final compilation and functional correctness.
- Latency and memory overhead.
- Comparison with the same base model without the module.

## 9. Main hypothesis

**H-SYMBOLIC:** A learned module that operates over explicit program and constraint structure improves decision quality and code correctness beyond a source-only model and beyond providing equivalent structured facts as plain text.

The hypothesis is not established. A simpler encoder or carefully designed input representation may perform equally well.

## 10. Design warning

Do not add a “symbolic reasoning module” only as a branding feature. It must have a specific input, output, training signal, failure behavior and measurable advantage. If no benefit is observed, retain the simpler architecture.
