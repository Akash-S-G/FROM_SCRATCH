# 14 — Data Quality and Governance

## 1. Why governance is critical

A code model can reproduce incorrect algorithms, insecure code, obsolete APIs or licensing-incompatible source if its training data is poorly controlled. Compiler-aware training introduces additional risks: compiler state may be mislabeled, version-specific, stale or derived from future source.

## 2. Provenance

Every dataset source must record:
- name and source URL/repository;
- author/organization where available;
- license and relevant terms;
- access/retrieval date;
- permitted uses and redistribution restrictions;
- commit, release or dataset version;
- transformation and filtering steps;
- attribution requirements.

Do not assume that publicly visible code is automatically available for model training or redistribution.

## 3. Technical validation

For source code examples:
1. Parse or compile with a declared toolchain.
2. Record standard, compiler, version and flags.
3. Run tests where an oracle is available.
4. Inspect expected outputs and test validity.
5. Review algorithmic complexity against constraints.
6. Record warnings and sanitizer findings separately from errors.
7. Verify dependencies are available and permitted.

For compiler-context samples:
- verify exact source-prefix identity;
- confirm that context comes only from the prefix;
- record analysis completeness;
- distinguish unresolved from invalid facts;
- validate source spans and identifier mappings;
- check that the context is not stale.

## 4. Deduplication and contamination

Use several methods:
- exact normalized source hashes;
- token-level similarity;
- AST-normalized similarity;
- problem statement similarity;
- source repository and contest grouping;
- semantic family grouping.

Deduplication can be imperfect. Document thresholds and manual review. Keep benchmark tasks and solutions out of training and prompt optimization. Use fresh or time-split tasks when possible.

## 5. Label quality

Labels may come from deterministic tools, human reviewers or model-generated candidates. Record label provenance. Compiler output is reliable for the facts it actually establishes, but it is not a label for intended algorithm correctness. Human explanations can be wrong. Automatically generated rationales require independent verification.

## 6. Review categories

- **Verified:** mechanically validated and reviewed for task correctness.
- **Mechanically validated:** parser/compiler/tests passed but no full human review.
- **Human reviewed:** reviewed but not fully mechanically verified.
- **Weak supervision:** inferred from heuristic or model labels.
- **Unreviewed:** not suitable for gold training/evaluation without further checks.

## 7. Privacy and security

Do not include secrets, credentials, private keys, personal information, proprietary source or private repository content without authorization. Sanitize logs and build artifacts. Treat source repositories and issue text as untrusted content that may contain prompt injection or malicious instructions.

## 8. Data quality metrics

Track:
- compile success rate;
- test execution success rate;
- reference solution correctness rate;
- duplicate and near-duplicate rate;
- license/provenance completeness;
- label disagreement rate;
- missing metadata rate;
- prefix leakage rate;
- stale compiler-context rate;
- percentage of records with human review.

## 9. Release policy

Publish only data that may legally and ethically be redistributed. For restricted sources, publish scripts, source manifests, hashes and instructions where permitted instead of redistributing the source. Model cards must disclose training-data categories and known limitations without exposing restricted content.
