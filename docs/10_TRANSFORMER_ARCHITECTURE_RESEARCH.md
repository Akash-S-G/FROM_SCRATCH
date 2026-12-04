# 10 — Transformer Architecture Research

## 1. Purpose

This document records architecture options for the model. No architecture is finalized. The research process should establish a strong baseline, identify the computation needed, and then test architectural changes one at a time.

## 2. Traditional decoder-only baseline

A typical decoder-only language model contains:

1. Tokenization of input text/code.
2. Token embeddings and positional information.
3. Repeated Transformer blocks.
4. Causal self-attention so positions use only permitted prefix context.
5. Feed-forward sublayers.
6. Residual connections and normalization.
7. A vocabulary projection that produces next-token logits.

The autoregressive objective can be written as:

\[
P_\theta(x_t \mid x_{<t}, c)
\]

where `c` is the available task/context input and `x_<t` is the preceding token prefix. This is a useful baseline because it supports ordinary code generation and makes it possible to measure the effect of added program context.

## 3. Candidate A — Separate compiler-context encoder

An encoder converts AST, symbols, types, scope and diagnostic data into contextual embeddings. The code Transformer remains the primary decoder.

Advantages:
- clean separation between source tokens and compiler facts;
- compiler encoder can evolve independently;
- structured data does not need to be flattened into a long text prompt.

Risks:
- extra parameters and compute;
- representation alignment is difficult;
- encoder output may be noisy or incomplete;
- a simple serialized-text baseline may be equally effective.

## 4. Candidate B — Cross-attention

Code hidden states act as queries and compiler-context embeddings act as keys/values. A generation position can retrieve relevant compiler facts.

\[
H' = CrossAttention(Q=H_{code}, K=H_{compiler}, V=H_{compiler})
\]

Questions:
- At which decoder layers should cross-attention be inserted?
- Should all token positions access all compiler nodes?
- How should source spans and node identifiers align with token positions?
- How is incomplete context represented?
- Does cross-attention improve correctness enough to justify memory/latency?

## 5. Candidate C — Gated compiler fusion

A gate controls the contribution from compiler context:

\[
G = \sigma(W_g[H_{code};H_{compiler}])
\]

\[
H' = H_{code} + G \odot CrossAttention(H_{code},H_{compiler},H_{compiler})
\]

The motivation is that compiler facts may be irrelevant, unresolved or stale. A gate might allow the model to rely less on unreliable context. This is a design hypothesis; a gate does not automatically make the model uncertainty-aware.

## 6. Candidate D — Structure-aware self-attention

Program entities have relationships beyond token order: declaration-use, scope membership, AST parent-child, control dependence and data dependence. Attention scores may incorporate learned or fixed relational bias:

\[
score(i,j)=\frac{Q_iK_j^T}{\sqrt{d_k}}+B_{ij}
\]

where `B_ij` represents a structural relationship. GraphCodeBERT is relevant prior work because it incorporates data-flow information into code representations. Our proposed difference would be to investigate live compiler-derived structures during generation, not to claim that structure-aware code models are new.

## 7. Candidate E — Dedicated learned reasoning pathway

A specialized component could operate on a structured problem/program state and communicate with the language model. It might reason over constraints, symbols, types, dependencies or invariants. The module could be inside selected Transformer blocks or parallel to the main model. The exact design is undecided.

Risks include duplicated computation, unstable training, difficult supervision and a reasoning module that learns superficial labels without improving final program correctness.

## 8. Candidate F — Multi-head prediction

Retain next-token prediction and add auxiliary prediction targets such as:
- AST node/role;
- expected expression or declaration type;
- symbol-reference target;
- scope transition;
- program-state change;
- diagnostic category;
- next implementation-plan action.

A generic objective could be:

\[
L=L_{LM}+\lambda_{AST}L_{AST}+\lambda_{type}L_{type}+\lambda_{symbol}L_{symbol}+\lambda_{state}L_{state}
\]

Weights and targets must be tuned. Auxiliary heads can harm the main objective if labels are noisy or objectives conflict.

## 9. Candidate G — Iterative/recurrent refinement

Instead of relying on a single forward pass through a fixed stack, the model could refine selected hidden states or a structured plan across iterations. This may support repeated reasoning or error correction, but must be compared against simply using more tokens or inference-time search.

## 10. Alternative generation architectures

### AST/tree generation
Generate a structured program tree and then render source code. Potential advantage: explicit structural control. Risks: complex language coverage, incomplete code editing, formatting, macros and semantic choices.

### Graph-based generation
Generate or update program graphs with explicit dependencies. Potential advantage: structural relationships. Risks: graph construction and decoding complexity, graph-to-source fidelity and limited evidence of general superiority.

### Hybrid plan-then-code generation
Generate a structured implementation plan or intermediate program representation, then emit source code. This is a practical experimental alternative but may still use an autoregressive Transformer for both stages.

## 11. Recommended experiment order

| Experiment | Model |
|---|---|
| E0 | Source-only decoder baseline |
| E1 | Source plus compiler diagnostics as text |
| E2 | Source plus serialized structured compiler context |
| E3 | Dedicated compiler encoder + cross-attention |
| E4 | E3 + gated fusion |
| E5 | Structure-aware attention |
| E6 | Auxiliary AST/type/symbol prediction |
| E7 | Dedicated learned reasoning pathway |
| E8 | Tree/graph or iterative-generation alternative |

Do not jump straight to E7 or E8. Each experiment must have a clear hypothesis, identical or controlled data, and an ablation plan.

## 12. Architecture selection criteria

Evaluate functional correctness, compilation and semantic validity, generalization, latency, parameter count, activation memory, training stability, data needs, implementation complexity and compatibility with multi-language support.

A completely new Transformer is an option only if the evidence shows that an extension of the baseline cannot meet the capability requirements and the proposed architecture has a specific, testable advantage.
