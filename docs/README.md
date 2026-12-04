# C++-First Intelligent Code-Generation Model

**Documentation set:** Research and product specification  
**Version:** 0.1 (working baseline)  
**Status:** Research direction established; architecture and experimental design remain open  
**Project name:** Not selected. Do not use the discarded name “Forge-4B”.

## 1. What this project is

This project investigates a code-generation model that can understand programming requirements, derive a suitable solution, plan an implementation, generate code, and verify and revise its work. C++20 is the first language of study and implementation. The longer-term goal is to support additional programming languages without redesigning the entire problem-solving capability for each language.

The central research ambition is not simply to fine-tune a general model to produce more C++ examples. It is to investigate how problem-solving, structured program reasoning, compiler-derived knowledge and verification can become part of a model's learned generation process.

The project has two complementary tracks:

1. **Research track:** investigate changes to model representations, Transformer information flow, learned symbolic reasoning, training objectives and compiler-state-conditioned generation.
2. **Prototype track:** establish reproducible baselines and build working compiler-aware experiments using existing open-weight models and C++ tooling. A pretrained model is a practical baseline, not a permanent limitation on the research ambition.

The project is not a new programming language, not merely a compiler wrapper, and not just a generic agent that calls tools. Deterministic compilers and execution tools support verification; the model's learned problem-solving capability remains the central subject.

## 2. Confirmed direction

- Start with **C++20**.
- Design for eventual **multi-language support**; do not make all abstractions C++-specific.
- Cover four C++ capability domains: algorithmic problem solving, production software engineering, systems programming, and compiler/language expertise.
- Target autonomous engineering workflows: understand, plan, implement, compile, test, debug, improve and verify.
- Initial world understanding is text-based, not multimodal.
- Include broad conceptual knowledge beyond programming, while avoiding a claim of expert knowledge in every domain.
- Investigate a **hybrid neural and symbolic approach**: neural representations plus explicit structured program information.
- Investigate a **dedicated learned symbolic reasoning capability**. Its exact placement and form are undecided.
- Treat compiler integration as more than post-generation checking. The research hypothesis is that compiler-derived state can condition internal representations and code-token prediction.

## 3. What is not decided

No final model architecture, model size, parameter count, training corpus, inference runtime, storage architecture, compiler adapter interface or optimization target has been approved. A decoder-only Transformer with compiler-context encoding is a useful baseline, not a locked architecture. Fully replacing the Transformer is an exploratory option, not a requirement.

Previous discussions mentioned compact distribution, a roughly 4 GB model-artifact target, CPU portability, AMD GPU constraints, and free/low-cost infrastructure. These are **historical constraints to reconfirm**, not binding requirements in this specification.

## 4. Reading order

1. `docs/01_PROJECT_CHARTER.md`
2. `docs/02_PROBLEM_DEFINITION_AND_RESEARCH_GAP.md`
3. `docs/03_PRODUCT_VISION_AND_SCOPE.md`
4. `docs/04_FUNCTIONAL_REQUIREMENTS.md` and `docs/05_NON_FUNCTIONAL_REQUIREMENTS.md`
5. `docs/06_CAPABILITY_TAXONOMY.md` through `docs/09_COMPILER_AWARE_GENERATION.md`
6. `docs/10_TRANSFORMER_ARCHITECTURE_RESEARCH.md` and `docs/11_LEARNED_SYMBOLIC_REASONING.md`
7. `docs/12_TRAINING_METHODOLOGY.md` through `docs/17_MULTI_LANGUAGE_GENERALIZATION.md`
8. `docs/18_SYSTEM_ARCHITECTURE.md` through `docs/25_DECISION_REGISTER.md`
9. Templates in `templates/`

## 5. Interpretation rules

The documents distinguish:

- **Confirmed:** explicitly established project direction.
- **Proposed:** a recommended starting design that still requires approval or experiments.
- **Hypothesis:** a claim that must be tested.
- **Open:** no decision has been made.
- **Deferred:** deliberately outside the immediate prototype.

Do not silently turn proposals into requirements. Do not claim novelty until the literature review and controlled experiments support it. Do not treat compiler success as proof of functional correctness.

## 6. Intended use

This documentation is a project knowledge base and specification. It can be handed to a coding or research agent as context, but it is not a build prompt. Implementation instructions, repository choices and agent permissions should be derived from these requirements after the project owner approves the relevant decisions.
