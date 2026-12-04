# 06 — Capability Taxonomy

## 1. Purpose

This taxonomy defines what “C++ intelligence” means for the project. It prevents the project from being reduced to syntax completion or competitive-programming benchmarks alone.

## 2. Domain A — Algorithmic problem solving

### Knowledge
- Arrays, strings, linked structures, stacks, queues, heaps, hash tables, trees, graphs and disjoint-set structures.
- Searching, sorting, traversal, greedy methods, divide-and-conquer, dynamic programming, backtracking and graph algorithms.
- Discrete mathematics, combinatorics, probability and numerical reasoning relevant to algorithms.
- Invariants, induction, loop correctness, amortized analysis and complexity classes at an applied level.

### Decisions
- Identify the actual computational problem.
- Extract input-size and value constraints.
- Determine algorithm preconditions.
- Compare time/memory trade-offs.
- Select a data structure and justify it.
- Detect edge cases and adversarial patterns.

### Evaluation
Algorithm selection accuracy, correctness, hidden-test solve rate, complexity accuracy, robustness to constraint changes and ability to explain why alternatives fail.

## 3. Domain B — Production software engineering

### Knowledge
- OOP, encapsulation, interfaces, composition, generic programming and modular design.
- Standard Library facilities and common APIs.
- Error handling, resource management, testing and documentation.
- Build systems, dependency management and version-control workflows.
- Refactoring, code review and maintainability principles.

### Decisions
- Choose abstractions appropriate to the requirements.
- Avoid unnecessary complexity and dependencies.
- Preserve public interfaces and behavior when modifying code.
- Identify architectural coupling and likely regression areas.
- Design testable modules and stable APIs.

### Evaluation
Repository tasks, API compatibility, test pass rate, regression rate, maintainability review, unnecessary-change rate and dependency correctness.

## 4. Domain C — Systems programming

### Knowledge
- Process and thread concepts, synchronization, atomics and concurrency patterns.
- Memory layout, stack/heap, object lifetime, allocation and resource acquisition.
- Filesystems, networking, sockets and OS-facing APIs.
- Embedded and resource-constrained programming concepts.
- Cache locality, profiling, latency, throughput and resource limits.

### Decisions
- Choose safe ownership and lifetime strategies.
- Identify data races, deadlocks and synchronization requirements.
- Understand blocking and non-blocking I/O trade-offs.
- Optimize only after identifying bottlenecks.
- Consider hardware and resource constraints.

### Evaluation
Concurrency tests, sanitizers, stress tests, resource usage, performance benchmarks and static analysis. Some properties require specialized tools and cannot be established by a language model alone.

## 5. Domain D — Compiler and language expertise

### Knowledge
- C++20 syntax and semantic rules.
- Declaration processing, scope, name lookup and overload resolution.
- Type deduction, conversions, value categories, references and object lifetime.
- Templates, concepts, constraints and dependent names.
- Constant evaluation, modules/toolchain features where supported, macros and preprocessing.
- Undefined, unspecified and implementation-defined behavior.
- Compilation stages, object files, linking and diagnostics.

### Decisions
- Interpret compiler errors in context.
- Distinguish syntax errors from semantic and build errors.
- Choose type-correct expressions and APIs.
- Recognize when compiler state is incomplete or ambiguous.
- Account for toolchain/version differences.

### Evaluation
Compile rate, diagnostic localization, type correctness, AST/semantic question accuracy, standard conformance and cross-compiler comparison.

## 6. Cross-cutting conceptual knowledge

The model should have broad text-based conceptual understanding across mathematics and statistics; physics and mechanics; chemistry and materials; biology; electronics and embedded systems; economics and finance; business and operations; geography and environment; human behavior and social systems; medical concepts; and everyday practical knowledge.

This is a broad coverage aspiration, not a claim that the model should act as a domain expert in all fields. The model should be able to connect such knowledge to software tasks while citing or retrieving authoritative sources when factual recency or high-stakes accuracy matters.

## 7. Cross-domain skills

- Requirements interpretation.
- Abstraction and decomposition.
- Causal and invariant-based reasoning.
- Search and alternative exploration.
- Uncertainty estimation.
- Tool selection and result interpretation.
- Planning and progress tracking.
- Failure diagnosis and repair.
- Verification and reporting.

## 8. Capability maturity levels

| Level | Description |
|---|---|
| 0 — Surface generation | Produces plausible syntax and familiar snippets. |
| 1 — Task-aware generation | Captures requirements and constraints. |
| 2 — Deliberate solution selection | Compares and selects approaches based on conditions. |
| 3 — Structure-aware generation | Uses AST, symbols, types and program context. |
| 4 — Evidence-guided engineering | Uses compilation, tests and execution feedback to revise work. |
| 5 — Multi-step engineering | Handles bounded multi-file tasks with planning, tool control and regression testing. |
| 6 — Cross-language generalization | Reuses problem-solving capabilities across languages with language-specific semantic adapters. |

These levels are an internal capability framework, not a standardized external scale.
