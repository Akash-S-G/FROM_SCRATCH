# 01 — Project Charter

## 1. Project summary

The project investigates and develops an intelligent code-generation model whose central capability is goal-driven software problem solving. The model should understand a task, derive a suitable approach, plan an implementation, generate code, and use compiler, test and execution evidence to verify and revise the result.

C++20 is the first target language because it offers a rich combination of algorithms, systems programming, static typing, templates, memory semantics and compiler-visible structure. It is a starting specialization, not the final boundary. The model should eventually support other programming languages through language-specific analysis and tool adapters around a reusable reasoning core.

The research ambition is model-centric. It concerns how the model represents program state, reasons about requirements and code, uses compiler knowledge, learns from intermediate decisions and predicts code. A compiler wrapper or agent orchestration layer alone does not satisfy this ambition.

## 2. Vision

Build a model that behaves more like a disciplined software engineer than a code-completion engine: it identifies the real task, considers constraints, chooses and justifies a solution, constructs an implementation, and verifies that implementation against evidence.

The model should not be defined as “a model that always thinks in long prose.” It should be defined by observable capabilities: correct decisions, useful intermediate representations, effective use of tools, measured correctness and appropriate uncertainty.

## 3. Mission

Research which model-level changes, training signals and compiler integrations improve reliable program synthesis and engineering problem solving, beginning with C++20 and designing for later language generalization.

## 4. Core objectives

1. Establish a precise capability definition for intelligent code generation.
2. Build reliable C++20 baselines using existing models and reproducible evaluation.
3. Develop structured problem-solving and implementation representations.
4. Extract useful program state from compilers and related static-analysis tools.
5. Investigate how compiler-derived state can influence neural representations and next-token generation.
6. Investigate a learned symbolic reasoning capability that complements neural sequence modeling.
7. Train and evaluate with signals for intermediate decisions as well as final program outcomes.
8. Determine which abstractions can be reused across languages and which require language-specific adapters.
9. Release reproducible experiments, data documentation and model documentation where licenses permit.

## 5. Non-goals

The project is not intended to:

- Invent a new programming language.
- Replace GCC, Clang, MSVC or another compiler.
- Claim that compilation guarantees program correctness.
- Build only a user-interface chatbot around an existing model.
- Treat long chain-of-thought text as proof of reasoning ability.
- Guarantee that a model can solve every possible program or know every library.
- Support every programming language in the initial prototype.
- Commit to a completely new Transformer before a strong baseline and ablation study exist.

## 6. Intended operating philosophy

- **Evidence before novelty claims:** architecture changes must be compared against strong baselines.
- **Model-centric contribution:** the central research contribution must affect learned capability or internal information use, not merely external orchestration.
- **Compiler as a source of structured evidence:** diagnostics, ASTs, symbols and types can support generation, but they are not an oracle for algorithmic intent or runtime correctness.
- **Separation of concerns:** task reasoning, program representation, language semantics, execution and orchestration should have explicit interfaces.
- **Uncertainty-aware behavior:** unresolved types, incomplete programs, unknown dependencies and ambiguous requirements must be represented as unknown, not guessed as facts.
- **Portability by design:** C++20-specific information must not contaminate the universal portion of the data model.
- **Reproducibility:** preserve dataset versions, toolchain versions, seeds, prompts, decoding settings and checkpoint identities.

## 7. Stakeholders and users

Primary user groups include programmers solving algorithmic problems, software engineers building and maintaining codebases, systems programmers and researchers studying code models. The first evaluation user is a technically capable evaluator who can inspect code and judge correctness. Later product interfaces may serve learners or developers with less compiler knowledge.

## 8. Definition of success

Success is not measured by code fluency alone. A successful research milestone demonstrates measurable improvement over a documented baseline on unseen tasks, with no hidden reliance on leaked test information. Evaluation should separately report:

- problem and constraint understanding;
- algorithm or design choice quality;
- syntax and compilation success;
- type/semantic diagnostics;
- functional correctness on tests;
- complexity and performance suitability;
- repair quality and regression rate;
- inference cost and latency;
- transfer to tasks or languages not used for training.

A claim of a new architecture requires controlled comparisons showing that the architectural change—not merely more training data, more parameters or more inference-time sampling—caused the improvement.

## 9. Project identity

No final public project name has been selected. The previously considered name “Forge-4B” was explicitly rejected and must not be reused. “C++-First Intelligent Code-Generation Model” is a descriptive working title only.
