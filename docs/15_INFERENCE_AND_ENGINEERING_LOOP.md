# 15 — Inference and Engineering Loop

## 1. Purpose

This document describes how the trained model is expected to operate at inference time. It distinguishes the model's learned computation from external tool orchestration.

## 2. Core interaction loop

1. Receive a task and permitted context.
2. Classify task type and determine whether clarification is required.
3. Build or update the structured task state.
4. Retrieve relevant project/documentation context where needed.
5. Select a problem-solving strategy and plan.
6. Generate code or a code change.
7. Request relevant compiler or analysis information at defined checkpoints.
8. Compile and execute within an isolated environment.
9. Interpret diagnostics and test outcomes.
10. Decide whether to accept, revise, ask the user, or report an unresolved problem.
11. Re-run regression checks after each change.
12. Produce an auditable completion report.

## 3. Model versus orchestrator

### Model responsibilities
- Understand task semantics.
- Extract and reason about constraints.
- Select algorithms or designs.
- Produce structured plans.
- Generate code and patches.
- Interpret tool outputs.
- Decide whether more evidence is needed.
- Propose and assess repairs.

### Orchestrator responsibilities
- Manage tool execution and permissions.
- Track task state and revisions.
- Enforce time/resource limits.
- Invoke compiler, tests, retrieval and repository tools.
- Store logs and artifacts.
- Prevent unauthorized side effects.
- Decide which outputs can be returned to the user.

Some capabilities may later be trained into the model more deeply. A wrapper should not be presented as a neural architecture contribution.

## 4. Proposed task state machine

- `RECEIVED`
- `UNDERSTANDING`
- `NEEDS_CLARIFICATION`
- `PLANNING`
- `PLAN_READY`
- `GENERATING`
- `PARTIAL_ANALYSIS`
- `FULL_COMPILATION`
- `TESTING`
- `DIAGNOSING`
- `REPAIRING`
- `REGRESSION_TESTING`
- `COMPLETED`
- `FAILED`
- `BLOCKED`

Transitions must be logged with a reason and evidence. The orchestrator should prevent infinite repair loops and set a maximum tool/attempt budget.

## 5. Checkpoint strategy

Potential compiler checkpoints:
- after a complete declaration;
- after a function signature;
- after a statement or block;
- after a fixed number of tokens/lines;
- on a diagnostic-worthy boundary;
- after full program generation.

The best schedule is unknown. Measure latency and usefulness. Incomplete C++ prefixes can yield cascaded errors, so analysis metadata must classify preliminary diagnostics separately from full-build errors.

## 6. Failure classification

Before repair, classify the failure:
- syntax/parse;
- type/name/semantic;
- build configuration;
- link/dependency;
- runtime crash;
- assertion/test failure;
- wrong output;
- timeout/performance;
- memory/resource violation;
- sanitizer/security issue;
- environment or tool failure;
- invalid test oracle.

A repair should identify the smallest affected code region and explain which requirements may be affected. If the failure suggests a bad algorithm choice, revise the plan instead of repeatedly patching syntax.

## 7. Repair policy

- Preserve passing behavior and interfaces.
- Change the smallest reasonable region.
- Record the original failure and attempted patch.
- Rerun the failing test and relevant regression tests.
- Avoid using hidden test outputs as direct memorization examples.
- Stop and report when evidence is ambiguous or attempts are exhausted.

## 8. Verification policy

A result may be classified as:
- generated, not checked;
- parsed;
- compiled;
- passed supplied tests;
- passed hidden benchmark tests;
- passed selected sanitizers/static checks;
- performance-checked under stated conditions.

Do not collapse these states into a generic “verified” label.

## 9. Completion report

The final report should state task interpretation, chosen approach, files changed, key assumptions, compiler/toolchain details, tests executed, test results, limitations and remaining risks. It should not claim tests ran unless the orchestrator has actual results.
