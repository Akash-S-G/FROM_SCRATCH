# 18 — System Architecture

## 1. Purpose

This document defines logical system boundaries. It is not a final deployment topology or codebase structure.

## 2. Conceptual components

1. **Task interface:** receives user requirements, source files and constraints.
2. **Task-state manager:** stores requirement, assumption, plan and verification state.
3. **Core language model:** provides natural-language understanding and code generation.
4. **Problem-solving pathway:** supports algorithm/design selection, constraint reasoning and planning. It may be integrated or separate.
5. **Program-context encoder:** consumes AST, symbols, types, scopes and other compiler-derived facts. This is a candidate component.
6. **Compiler/analysis adapter:** invokes Clang initially and normalizes available analysis.
7. **Execution/test service:** builds and runs programs in an isolated environment.
8. **Knowledge/retrieval service:** provides documentation and project-specific facts when needed.
9. **Orchestrator:** controls tool calls, state transitions, budgets and permissions.
10. **Evaluation and observability:** records traces, metrics, artifacts and failures.

## 3. Logical data flow

```text
User task and repository context
        |
        v
Task understanding and constraint state
        |
        v
Problem-solving / implementation plan
        |
        v
Code-generation model <---- Program context encoder
        |                           ^
        v                           |
Generated source prefix ---- Compiler / AST / analysis adapter
        |
        v
Full build and isolated execution
        |
        v
Diagnostics + test evidence + performance evidence
        |
        v
Model diagnosis / plan revision / final report
```

The loop can revisit planning or code generation. The architecture must not force every error into a local code patch if the algorithm or task interpretation is wrong.

## 4. Component boundaries

### Core model
Owns learned representations and token/structured predictions. It should be possible to compare checkpoints with and without compiler-state training.

### Compiler adapter
Owns deterministic analysis and compiler API integration. It should not insert hidden assumptions into compiler facts. It must attach compiler version, flags and source revision.

### Context encoder
Owns the transformation of normalized compiler context into model-readable tokens or embeddings. The encoder is an architecture experiment, not a mandatory first component.

### Orchestrator
Owns permissions, retries, tool calls, budget enforcement, state tracking and artifact handling. The model proposes actions; the orchestrator enforces policy.

### Execution sandbox
Owns process isolation, resource limits, file and network access restrictions, logs and cleanup.

## 5. Initial implementation topology

A minimal research prototype can use:
- one pretrained code-capable model;
- a structured prompt or context serialization baseline;
- a C++20 compiler adapter;
- a test runner;
- an evaluation harness.

This does not yet implement the full learned compiler encoder. It creates the baseline against which that architectural change can be evaluated.

## 6. Versioning and traceability

Every run should record model checkpoint hash, tokenizer version, adapter version, compiler version, target platform, flags, dataset version, prompt schema, context schema, tool settings, random seed and execution sandbox profile.

## 7. Availability and failures

The system should continue in a reduced mode if compiler context is unavailable, but must clearly mark that no compiler analysis was used. It must never fabricate compiler results. Stale context must be invalidated or marked. Tool timeouts and internal errors must be reported separately from model errors.

## 8. Deployment is open

Local deployment, hosted inference, edge inference and hybrid execution remain open. The choice depends on model size, latency, privacy, hardware and cost requirements.
