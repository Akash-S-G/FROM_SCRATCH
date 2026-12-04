# 07 — Problem-Solving and Reasoning

## 1. Purpose

This document defines the goal-directed problem-solving behavior the model should learn. It is not a requirement to expose private chain-of-thought or produce lengthy reasoning text. The system should maintain useful structured state and provide concise explanations of important decisions.

## 2. Why a separate problem-solving specification is needed

A program request contains more than tokens to imitate. It may include an objective, constraints, input/output behavior, unstated assumptions, environmental requirements, performance targets and existing code. If the model jumps straight from a familiar phrase to a familiar implementation, it can select the wrong approach.

Example: “Find shortest paths in a weighted graph.” This does not by itself establish whether Dijkstra, Bellman–Ford, Floyd–Warshall or another method is appropriate. Edge-weight constraints, graph size, number of sources and output requirements change the decision.

## 3. Proposed problem-solving stages

### Stage 1 — Task interpretation

Extract the user's requested outcome. Identify the kind of task: algorithm design, feature implementation, bug fix, refactoring, code explanation, optimization, systems task or repository change.

Output state:
- task objective;
- requested deliverable;
- relevant code/project context;
- explicit requirements;
- unresolved questions.

### Stage 2 — Constraint extraction

Identify input bounds, data properties, runtime/memory constraints, language standard, APIs, environment, compatibility requirements, correctness conditions and security constraints.

Each constraint should carry provenance: explicitly supplied, inferred from context, derived from an authoritative tool, or unknown. The model must not turn an inference into a user-provided fact.

### Stage 3 — Problem abstraction

Map the task to a useful conceptual structure: graph, sequence, state transition, search space, optimization problem, resource-management problem, concurrency problem, API integration or another abstraction. More than one abstraction may be valid.

### Stage 4 — Candidate generation

Generate a small, relevant set of candidate approaches. Avoid an unbounded list. Candidate methods may include algorithms, data structures, design patterns, library APIs or engineering strategies.

### Stage 5 — Feasibility and trade-off analysis

For each candidate, record:
- assumptions and preconditions;
- expected correctness conditions;
- time and memory complexity where applicable;
- implementation complexity;
- language/API compatibility;
- likely failure modes;
- evidence needed to decide.

### Stage 6 — Selection

Select an approach only when the required information is available or when assumptions are explicitly stated. If two approaches are viable, explain the trade-off. If a missing fact materially changes the decision, ask for clarification or provide conditional alternatives.

### Stage 7 — Implementation planning

Specify modules/functions, inputs and outputs, data structures, dependencies, invariants, error handling, boundary conditions and test plan. For repository tasks, also identify affected files and compatibility constraints.

### Stage 8 — Code construction

Generate code consistent with the approved plan and current program context. The model may generate code incrementally, but the architecture need not expose every token-level intermediate step to users.

### Stage 9 — Verification

Use the appropriate evidence: parsing, compilation, static analysis, unit tests, integration tests, property tests, fuzzing, runtime checks, performance profiling or formal methods where feasible.

### Stage 10 — Diagnosis and revision

Classify failures before editing. Determine whether the failure is caused by misunderstanding, algorithm choice, implementation, language semantics, build configuration, environment or test assumptions. Revise the smallest appropriate unit and rerun relevant tests.

### Stage 11 — Completion report

Report what was implemented, which checks ran, what passed, what failed, what remains uncertain and any assumptions that remain.

## 4. Structured internal state

A candidate problem state should contain:

```json
{
  "task_type": "algorithm_design",
  "objective": "Find shortest paths from one source",
  "requirements": [],
  "constraints": [],
  "assumptions": [],
  "unknowns": [],
  "abstraction": "weighted_graph_shortest_path",
  "candidates": [],
  "selected_approach": null,
  "selection_rationale": [],
  "invariants": [],
  "complexity_estimate": null,
  "implementation_plan": [],
  "verification_plan": [],
  "status": "needs_more_information"
}
```

This schema is illustrative and should be versioned after experiments. It is not necessarily a literal model output or a single serialized prompt.

## 5. Learning to decide, not merely narrate

A model can produce a convincing explanation that does not correspond to its actual decision process. Training and evaluation should therefore target observable decision quality:

- Did it extract the relevant constraints?
- Did it identify the preconditions of the selected algorithm?
- Did it reject an invalid alternative for the correct reason?
- Did it preserve the requirements in generated code?
- Did the code pass tests and satisfy complexity limits?
- Did it respond appropriately when a new constraint invalidated its plan?

A hidden evaluator can assess intermediate structured decisions independently from free-form explanations.

## 6. Reasoning methods to investigate

- Stepwise decomposition and hierarchical planning.
- Constraint-based reasoning and invariants.
- Candidate generation and ranking.
- Search, beam search or sampling with verification.
- Backtracking and localized plan revision.
- Learned symbolic state transitions.
- Process supervision and outcome supervision.
- Adaptive inference-time compute based on difficulty and uncertainty.
- Retrieval of external documentation and codebase facts.

No single method is selected as final. Their value must be established through ablation studies.

## 7. Failure handling

The model should distinguish at least:

1. Ambiguous task or missing requirements.
2. Incorrect problem abstraction.
3. Incorrect algorithm/design choice.
4. Invalid implementation plan.
5. Syntax or parsing error.
6. Type or semantic error.
7. Build/link error.
8. Runtime error or crash.
9. Wrong output.
10. Performance or resource violation.
11. Test weakness or invalid expected result.
12. Tool/environment failure.

A failure classifier is a proposed supporting component. The model must not assume every failed test indicates a code defect; test harnesses and expected outputs can also be wrong.

## 8. Research risks

- Explicit steps can become formulaic and add latency without improving decisions.
- More candidates can increase cost and produce correlated errors.
- Self-evaluation may be biased toward the model's own generated answer.
- Process labels can be noisy or inconsistent.
- A system can overfit to benchmark-specific solution formats.
- Long reasoning traces can make data expensive and do not guarantee correctness.

The preferred objective is compact, useful intermediate structure plus measurable decisions, rather than maximal reasoning verbosity.
