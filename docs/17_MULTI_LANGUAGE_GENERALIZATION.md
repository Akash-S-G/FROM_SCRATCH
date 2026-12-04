# 17 — Multi-Language Generalization

## 1. Purpose

C++20 is the first language. The architecture and data design should support future languages without pretending that different languages have identical type systems, execution models or compiler semantics.

## 2. Two-part design

### Shared reasoning core

Potential shared capabilities:
- natural-language requirement understanding;
- constraint extraction;
- algorithm and design selection;
- complexity reasoning;
- task decomposition and planning;
- general code-generation behavior;
- testing strategy;
- failure classification;
- uncertainty and evidence tracking.

### Language-specific adapter

Each language adapter provides:
- tokenizer/parser conventions where needed;
- grammar and syntax information;
- AST or equivalent structural representation;
- type/name/scope semantics;
- language-specific diagnostics;
- compiler/interpreter/build integration;
- standard library and API documentation retrieval;
- execution and test configuration.

## 3. Why a universal representation is difficult

C++ uses static types, templates, overload resolution, references, value categories and object lifetime semantics. Python allows dynamic object behavior and optional type information. Rust has ownership, borrowing and lifetimes as central language concepts. Java has its own generic, class and runtime model.

A common field such as `type` may exist across languages, but its semantics are not necessarily interchangeable. The common representation should preserve broad concepts and attach typed language-specific extensions. Unknown or not-applicable values are legitimate.

## 4. Proposed adapter contract

```text
LanguageAdapter
  identify_language(source, metadata)
  parse(source, build_context)
  extract_program_context(source_revision, prefix_boundary)
  collect_diagnostics(source, build_context)
  compile_or_check(source, build_context)
  execute(test_case, sandbox_profile)
  explain_toolchain_context()
  serialize_language_specific_facts()
```

Each method must return provenance, tool versions, analysis completeness and error status. The exact code interface can be designed later.

## 5. Language onboarding process

1. Select a language based on user need and available tooling/data.
2. Define its syntax, semantic and runtime adapter.
3. Map supported concepts to the shared representation.
4. Document concepts that cannot be mapped safely.
5. Build a language-specific benchmark.
6. Evaluate zero-shot transfer from the C++-trained model.
7. Evaluate adapter/context-only transfer.
8. Evaluate additional language-specific fine-tuning.
9. Measure whether performance in C++ regresses.

## 6. Transfer experiments

Compare:
- shared model, no target-language tuning;
- shared model plus target-language compiler context;
- shared model plus target-language data;
- separate language-specific model;
- multilingual model trained jointly.

Measure capability transfer, forgetting, context quality, tokenizer efficiency and cost.

## 7. Language priorities

No second language is finalized. Python, Rust and Java have appeared in discussions as possible future targets, but the choice should depend on research value, available tooling, user demand and whether the shared representation survives the test.

## 8. Design rule

Do not force every language into a C++-shaped architecture. C++ is the first experiment, not the definition of universal programming semantics.
