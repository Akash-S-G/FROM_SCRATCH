# 25 — Architecture and Requirements Decision Register

## 1. Purpose

This register prevents explored ideas from being mistaken for approved decisions. Update it whenever scope, architecture, training or deployment decisions change.

## 2. Confirmed project direction

| ID | Decision | Status | Notes |
|---|---|---|---|
| D-001 | C++20 is the first target language. | Confirmed | Starting specialization, not final scope. |
| D-002 | Long-term design should support additional programming languages. | Confirmed | Second language not chosen. |
| D-003 | Cover algorithmic, production engineering, systems and compiler-level C++ intelligence. | Confirmed goal | Staged implementation required. |
| D-004 | Target understand, plan, implement, compile, test, debug, improve and verify workflows. | Confirmed goal | Exact autonomy/permissions open. |
| D-005 | Initial world understanding is text-based, not multimodal. | Confirmed | Modalities can be revisited later. |
| D-006 | Include broad conceptual knowledge beyond programming. | Confirmed goal | Broad understanding, not expert depth in all domains. |
| D-007 | Investigate neural reasoning with a dedicated learned symbolic reasoning capability. | Confirmed direction | Module form and placement open. |
| D-008 | Use hybrid neural representations and explicit structured knowledge. | Confirmed direction | Storage arrangement open. |
| D-009 | Do not reuse the rejected name “Forge-4B”. | Confirmed | No replacement name selected. |
| D-010 | Design a completely new model architecture from scratch (no fine-tuning of a pretrained model). | Confirmed | Moved from former O-002. |
| D-011 | Inference/decoding must run comfortably on CPU hardware, with an in-process Clang 23.1.7 two-tier compiler engine (per-token fast guard + checkpoint incremental AST/symbol refresh). | Confirmed | CPU inference + two-tier in-process Clang 23.1.7 engine; exact model size/artifact target remains open in O-003. |

**Impact note (D-010 / former O-002):** Designing a new architecture from scratch shifts the project away from fine-tuning existing checkpoints and directly impacts:
- `docs/10_TRANSFORMER_ARCHITECTURE_RESEARCH.md` — architectural candidates are now evaluated as from-scratch designs rather than adapters/extensions on a pretrained Transformer;
- `docs/12_TRAINING_METHODOLOGY.md` — full pretraining, curriculum, and objective design are required rather than SFT-only adaptation;
- `docs/20_COMPUTE_AND_DEPLOYMENT_CONSTRAINTS.md` — compute, data volume, and training budget requirements increase substantially compared to fine-tuning;
- `docs/23_ROADMAP_AND_MILESTONES.md` — Stage 1 baseline comparisons and Stage 3 training experiments must account for from-scratch training rather than pretrained checkpoint fine-tuning.

## 3. Proposed design decisions

| ID | Proposal | Status | Rationale |
|---|---|---|---|
| P-001 | Establish decoder-only Transformer as the first baseline. | Proposed | Enables controlled extension comparisons. |
| P-002 | Begin compiler work with Clang tooling. | Proposed | AST and LibTooling provide an accessible C++ frontend. |
| P-003 | Use structured program context at generation checkpoints. | Proposed | More practical than full compilation per token. |
| P-004 | Compare text serialization before adding a learned compiler encoder. | Proposed | Separates value of information from value of architecture. |
| P-005 | Use SFT with structured decisions as an initial training experiment. | Proposed | Establishes a supervised baseline. |
| P-006 | Keep code generation autoregressive for the first research prototype. | Proposed | Avoids changing generation and compiler integration simultaneously. |

## 4. Open decisions

| ID | Question | What evidence is needed |
|---|---|---|
| O-001 | Which base model? | C++ benchmark, license, context and resource comparison. |
| O-003 | Model size and artifact target? | Deployment needs and hardware benchmark. |
| O-004 | Clang only, GCC only or both initially? | Target compiler use cases and portability test. |
| O-005 | Where should learned symbolic reasoning live? | Module placement ablations. |
| O-006 | Cross-attention, gated fusion or structural attention? | Controlled experiments. |
| O-007 | Which program-context fields are essential? | Feature ablation and task analysis. |
| O-008 | How is knowledge stored? | Internal parameters vs retrieval vs structured store experiments. |
| O-009 | What is the first training curriculum? | Capability priorities and data readiness. |
| O-010 | What hardware and budget remain current? | Owner confirmation. |
| O-011 | What is the second language? | Transfer goal and tooling readiness. |
| O-012 | What level of tool autonomy is allowed? | Risk and user permission policy. |

## 5. Historical constraints requiring confirmation

Earlier discussions mentioned a compact model artifact around 4 GB, 16 GB system RAM, AMD GPU/no CUDA locally, a preference for free infrastructure and a Kaggle two-T4 setup. These are not assumed to remain current or to be final acceptance criteria. Confirm before using them to constrain architecture.

## 6. Change control

For each new decision record:
- ID and date;
- decision statement;
- status (proposed/accepted/rejected/deferred);
- alternatives considered;
- evidence and assumptions;
- consequences for requirements, data, architecture and evaluation;
- owner approval.

No architecture choice should be treated as final only because it appears in an implementation branch or generated code.
