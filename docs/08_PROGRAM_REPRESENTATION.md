# 08 — Program Representation

## 1. Purpose

This document proposes a representation for the program state that may be supplied to or learned by the model. The representation should bridge a language-independent conceptual core and language-specific compiler details.

It is a research proposal, not a finalized schema. The representation must be validated for usefulness, cost, information loss and transfer across languages.

## 2. Design goals

1. Capture information that matters for generation and reasoning.
2. Preserve relationships that are hard to infer from raw token distance alone.
3. Avoid forcing unrelated language concepts into false equivalence.
4. Represent incomplete, unresolved and stale facts explicitly.
5. Support incremental updates as code changes.
6. Keep stable identifiers and source locations for traceability.
7. Allow multiple compiler adapters to expose comparable concepts.
8. Avoid leaking future code into a prefix-conditioned generation state.

## 3. Proposed layers

### 3.1 Language-independent layer

- Program units and regions.
- Functions, methods, modules and declarations.
- Identifiers and declaration-use relationships.
- Expression and statement roles.
- Scope and visibility relationships.
- Types at an abstract level where applicable.
- Control-flow and data-flow relationships.
- Dependencies and external API references.
- Diagnostics and source spans.
- Analysis confidence/status.

### 3.2 Language-specific extension layer

For C++20, preserve:
- templates and template parameters;
- concepts and requires-clauses;
- overload candidate sets and resolution status;
- value categories and reference binding;
- cv-qualification and conversions;
- dependent names and dependent types;
- object lifetime and storage duration facts where available;
- preprocessor and macro-origin information;
- constant-evaluation facts;
- compiler-specific extensions and diagnostics.

Other languages will require their own extension schemas. Rust ownership/borrowing/lifetimes, Python dynamic object behavior and Java generic/dispatch semantics should not be invented as direct equivalents of C++ fields.

## 4. Proposed data model

```json
{
  "schema_version": "0.1",
  "language": "cpp",
  "language_version": "c++20",
  "toolchain": {
    "compiler": "clang",
    "compiler_version": "unknown",
    "target": "unknown",
    "flags": []
  },
  "program_revision": "revision-id",
  "analysis_stage": "partial_translation_unit",
  "source_regions": [],
  "declarations": [],
  "references": [],
  "scopes": [],
  "types": [],
  "control_flow": [],
  "data_flow": [],
  "dependencies": [],
  "diagnostics": [],
  "unknowns": [],
  "provenance": []
}
```

### Declaration record

Potential fields: `id`, `kind`, `name`, `qualified_name`, `source_span`, `scope_id`, `type_id`, `visibility`, `definition_status`, `language_specific_attributes`.

### Reference record

Potential fields: `source_span`, `spelling`, `resolved_declaration_id`, `candidate_declaration_ids`, `resolution_status`, `reference_kind`.

### Type record

Potential fields: `type_id`, `canonical_spelling`, `type_category`, `cv_qualifiers`, `reference_kind`, `template_arguments`, `is_dependent`, `resolution_status`.

### Scope record

Potential fields: `scope_id`, `parent_scope_id`, `scope_kind`, `declared_symbols`, `source_span`, `visibility_status`.

### Diagnostic record

Potential fields: `diagnostic_id`, `severity`, `category`, `message`, `source_span`, `related_spans`, `compiler_id`, `compiler_version`, `is_confirmed`, `is_incomplete_prefix_artifact`.

### Unknown record

Potential fields: `fact`, `reason_unknown`, `dependencies`, `retry_condition`, `confidence`.

## 5. State and uncertainty

Compiler state is not always complete. A partial prefix may contain an open function, an unfinished template declaration or a name whose type depends on later context. The representation should use explicit statuses such as:

- `resolved`;
- `partially_resolved`;
- `unresolved`;
- `not_applicable`;
- `not_yet_available`;
- `stale`;
- `analysis_failed`.

A missing value must not automatically mean a negative fact. For example, “type not known yet” is different from “expression has no valid type.”

## 6. Relationship representation

Represent edges such as:
- declaration defines identifier;
- reference uses declaration;
- declaration belongs to scope;
- expression has type;
- AST node is parent/child of another node;
- value is derived from another value;
- statement controls another statement;
- function calls another function;
- type depends on template parameter;
- diagnostic refers to a source region.

Graph representation is a candidate because program relationships are not purely sequential. However, graph size, serialization overhead and useful-edge selection must be measured.

## 7. Incremental update model

Each compiler-context snapshot should be tied to a precise source revision and prefix boundary. When source changes, affected regions and dependencies should be invalidated. A stale snapshot must not be used as if it described the current code.

A proposed context envelope:

```json
{
  "source_revision": "rev-17",
  "prefix_token_end": 248,
  "analysis_timestamp": "experiment-controlled",
  "is_stale": false,
  "analysis_completeness": "partial",
  "context": {}
}
```

The timestamp is for traceability; training examples must not use future or post-prefix facts.

## 8. Prefix-causality and leakage rule

For next-token position *t*, compiler-derived state must be computed only from the available prefix up to *t* and permitted task context. It must not contain declarations, types, diagnostics or execution outcomes that depend on future tokens. This is essential to avoid training leakage and unrealistic inference conditions.

## 9. Representation experiments

Compare:
1. raw source only;
2. source plus compiler diagnostics as text;
3. serialized structured state;
4. graph/AST-aware embeddings;
5. dedicated compiler encoder;
6. learned fusion of compiler state and token hidden states.

Measure task accuracy, semantic correctness, token cost, memory, latency, sensitivity to missing fields and cross-language transfer.
