# 24 — Research References

This list provides a starting literature map. It does not constitute a complete systematic review. Before making novelty claims, review each paper's method, assumptions, datasets, languages, limitations and subsequent related work.

## 1. Transformer foundations

**Vaswani et al. (2017), “Attention Is All You Need.”** Introduces the Transformer architecture based on attention mechanisms rather than recurrence/convolution in the sequence-transduction setting. It is a foundation for understanding standard Transformer blocks, not a code-generation method by itself.

- Google Research: https://research.google/pubs/attention-is-all-you-need/
- arXiv: https://arxiv.org/abs/1706.03762

## 2. Structure-aware code representations

**Guo et al. (2021), “GraphCodeBERT: Pre-training Code Representations with Data Flow.”** Uses data-flow relations and structure-aware pretraining tasks to improve code representations. Relevant to the idea that code is not only a flat token sequence. Its tasks and architecture should be distinguished from live compiler-state-conditioned autoregressive generation.

- arXiv: https://arxiv.org/abs/2009.08366

## 3. Constrained decoding

**Scholak, Schucher and Bahdanau (2021), “PICARD: Parsing Incrementally for Constrained Auto-Regressive Decoding from Language Models.”** Uses incremental parsing to reject inadmissible token continuations in text-to-SQL. Relevant to syntax-aware decoding, but its demonstrated domain is SQL; C++20 adaptation is a separate challenge.

- ACL Anthology: https://aclanthology.org/2021.emnlp-main.779/

## 4. Process supervision

**Lightman et al. (ICLR 2024), “Let's Verify Step by Step.”** Compares process supervision and outcome supervision on mathematical reasoning, reporting that process supervision significantly outperformed outcome supervision on its MATH setting. This motivates studying intermediate programming-decision supervision, but does not prove transfer to code generation.

- ICLR: https://proceedings.iclr.cc/paper_files/paper/2024/hash/aca97732e30bcf1303bc22ac3924fd16-Abstract-Conference.html
- arXiv: https://arxiv.org/abs/2305.20050

## 5. Compiler/type-constrained generation

**Mündler et al. (PLDI 2025), “Type-Constrained Code Generation with Language Models.”** Studies type-constrained decoding using type systems, prefix automata and search over inhabitable types. The paper formalizes a foundational typed language and extends to TypeScript. It reports reductions in compilation errors in its evaluation. It does not establish a general solution for full C++20 templates and semantics.

- ACM DOI: https://doi.org/10.1145/3729274
- PLDI program: https://pldi25.sigplan.org/details/pldi-2025-papers/25/Type-Constrained-Code-Generation-with-Language-Models

## 6. Execution-guided generation

**Lavon, Katz and Wolf (NeurIPS 2025), “Execution Guided Line-by-Line Code Generation.”** Proposes execution-guided classifier-free guidance using candidate code execution signals during line-by-line generation. Relevant to integrating runtime evidence earlier in the generation process. Its reported method and task conditions should be studied before adapting it.

- NeurIPS: https://proceedings.neurips.cc/paper_files/paper/2025/hash/d8b69a226ec6bea8f187ca990abb2dae-Abstract-Conference.html
- arXiv: https://arxiv.org/abs/2506.10948

## 7. Search and competition-level code generation

**Li et al. (Science 2023), “Competition-level code generation with AlphaCode.”** Uses large-scale candidate generation and filtering/clustering for competitive-programming tasks. Relevant to search and selection beyond one greedy completion. It is not evidence that generating millions of candidates is practical for this project's resource constraints.

- PubMed record: https://pubmed.ncbi.nlm.nih.gov/36480631/
- DOI: https://doi.org/10.1126/science.abq1158

## 8. Code evaluation

**Jain et al. (ICLR 2025), “LiveCodeBench: Holistic and Contamination Free Evaluation of Large Language Models for Code.”** Provides time-collected contest problems and evaluates code generation, execution, self-repair and test-output prediction. Useful for benchmark hygiene and broader code-model evaluation. Check the release version, language support and task conditions before selecting it.

- ICLR: https://proceedings.iclr.cc/paper_files/paper/2025/hash/94074dd5a072d28ff75a76dabed43767-Abstract-Conference.html
- Official repository: https://github.com/LiveCodeBench/LiveCodeBench

## 9. C++ compiler tooling

**Clang LibTooling.** Official documentation for building standalone tools on Clang's frontend infrastructure.

- https://clang.llvm.org/docs/LibTooling.html

**Introduction to the Clang AST.** Official explanation of Clang AST structure and inspection.

- https://clang.llvm.org/docs/IntroductionToTheClangAST.html

## 10. How these references map to the project

| Research question | Starting reference |
|---|---|
| Standard Transformer behavior | Attention Is All You Need |
| Code structure and data flow | GraphCodeBERT |
| Incremental syntax constraints | PICARD |
| Intermediate reasoning supervision | Let's Verify Step by Step |
| Type-aware generation constraints | Type-Constrained Code Generation |
| Execution feedback during generation | Execution Guided Line-by-Line Code Generation |
| Candidate search and filtering | AlphaCode |
| Robust code evaluation | LiveCodeBench |
| C++ AST extraction | Clang AST and LibTooling |

## 11. Literature review warning

The project must not say “no one has integrated compiler information into LLM generation.” Existing work already covers constrained parsing, type constraints, compiler feedback, execution guidance and structural code representations. The research claim must identify a precise distinction, such as a particular learned compiler-state representation, training signal, integration point, C++20-specific capability or cross-language transfer result, and then test it.
