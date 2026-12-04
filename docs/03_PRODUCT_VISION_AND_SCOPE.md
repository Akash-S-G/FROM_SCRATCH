# 03 — Product Vision and Scope

## 1. Product vision

The intended model should act as a capable engineering partner that can understand requirements, reason about solutions, work within a language and project context, generate implementations, use development tools and verify its changes. The long-term product may support interactive coding, codebase-level tasks and autonomous engineering workflows.

The first language is C++20. The long-term product should not be a C++-only system. Its shared model capabilities should be reusable where possible, while language-specific adapters expose the grammar, compiler, type system, standard library and runtime semantics of each supported language.

## 2. Target capability domains

### Domain A — Algorithmic problem solving

- Data structures and algorithms.
- Mathematical and computational reasoning.
- Algorithm selection based on constraints.
- Correctness arguments and invariants.
- Time and space complexity.
- Edge cases and adversarial inputs.
- Optimization and trade-off analysis.

### Domain B — Production software engineering

- Object-oriented and modular design.
- C++ standard library and common library APIs.
- Interfaces, abstractions and dependency management.
- Codebase navigation and modification.
- Refactoring and maintainability.
- Testing, debugging and documentation.
- API compatibility and integration.

### Domain C — Systems programming

- Memory management and object lifetime.
- Pointers, references, ownership conventions and resource management.
- Concurrency and synchronization.
- Operating-system concepts.
- Networking and systems interfaces.
- Embedded and resource-constrained programming.
- Performance, profiling and low-level optimization.

### Domain D — Compiler and language expertise

- C++20 grammar and semantics.
- ASTs and declarations.
- Types, scopes and name lookup.
- Templates, concepts and constraints.
- Overload resolution and value categories.
- Constant evaluation and compile-time behavior.
- Undefined, unspecified and implementation-defined behavior.
- Compiler diagnostics, builds, linking and toolchain differences.

The four domains are long-term coverage goals. They are not all equally implemented or benchmarked in the first prototype.

## 3. Broader conceptual knowledge

The previously established ambition includes text-based conceptual understanding of mathematics and statistics, physics and mechanics, chemistry and materials, biology and life sciences, computer science and engineering, electronics and embedded systems, economics and finance, business and operations, geography and environmental science, human behavior and social systems, medicine and healthcare concepts, and everyday practical knowledge.

This is a broad-support goal, not a promise of expert-level performance in all these domains. The purpose is to give the model useful context for engineering tasks and domain-specific software. High-stakes decisions in medicine, finance, law or safety-critical engineering require additional safeguards and authoritative sources.

## 4. Interaction modes

Proposed modes include:

1. **Problem-solving mode:** solve a well-defined algorithmic or engineering problem.
2. **Code-generation mode:** implement a specified design or function.
3. **Code-understanding mode:** explain behavior, types, dependencies and control/data flow.
4. **Debugging mode:** diagnose build, runtime, test or logical failures.
5. **Refactoring mode:** improve structure while preserving behavior.
6. **Code-review mode:** identify correctness, security, maintainability and performance risks.
7. **Project-engineering mode:** plan and execute bounded changes across files and tools.
8. **Learning mode:** explain concepts, trade-offs and examples.

These are product-level capabilities. Whether they are realized by one model, specialized heads, routing, a tool-using runtime or several internal modules remains open.

## 5. Initial prototype boundary

The initial prototype should be narrow enough to evaluate reliably. A reasonable first stage is C++20 algorithmic problem solving, code generation, compilation, test execution and repair. It should establish baseline performance before adding large-scale repository engineering or systems-level tasks.

The prototype must keep a clean boundary between:

- model intelligence and generation;
- compiler and static-analysis services;
- execution and test infrastructure;
- orchestration and tool permissions;
- user interface and session management.

## 6. Deferred scope

- Full autonomous engineering on large unknown repositories.
- Broad production use across every C++ library and build system.
- Real-time collaboration and IDE plugin integrations.
- Multimodal inputs such as screenshots, diagrams and voice.
- Simultaneous full support for many languages.
- Formal verification of arbitrary generated programs.
- Unrestricted tool execution.

## 7. Scope expansion rule

A new capability should be added only when it has a defined user task, data source, measurable acceptance criteria, safety boundary and an explanation of how it contributes to the central research question. Avoid adding features solely because they are possible.
