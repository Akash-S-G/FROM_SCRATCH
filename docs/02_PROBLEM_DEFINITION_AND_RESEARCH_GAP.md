# 02 — Problem Definition and Research Gap

## 1. Problem statement

Current code language models are trained to predict code tokens from context and can produce useful programs. However, token-level plausibility is not the same as solving an engineering task. A generated program may be syntactically plausible yet select an inappropriate algorithm, violate an unstated constraint, use an inaccessible symbol, misunderstand an API, mishandle memory, fail on edge cases or compile while producing incorrect results.

The project studies how to make a code model more goal-driven and more aware of the evolving program it is constructing. The target is not to remove statistical prediction; autoregressive prediction may remain the generation mechanism. The target is to enrich what the model represents, what it reasons over, what supervises its learning and what evidence it uses while generating.

## 2. Three distinct capability levels

### 2.1 Pattern-informed generation

The model recognizes a familiar request and generates code that resembles examples seen during training. This is useful, but can fail when the problem wording, constraints, APIs or program context differ from familiar cases.

### 2.2 Goal-directed problem solving

The model derives a solution from requirements and constraints. It identifies missing information, considers alternatives, selects an approach, explains key trade-offs and plans the implementation.

### 2.3 Evidence-guided engineering

The model or system checks the implementation using parsing, compilation, static analysis, tests, execution and performance evidence. It diagnoses failures and makes targeted revisions. It must also avoid changing correct code in response to misleading or incomplete feedback.

The project aims to combine all three, with the second and third being areas of particular emphasis.

## 3. Why compiler awareness matters

A compiler has structured knowledge that is not fully represented in a raw source string. Depending on the compiler and analysis stage, it can expose parse state, AST nodes, declarations, symbol resolution, types, scopes, diagnostics, control-flow information and build/link outcomes. This information can help the model avoid or diagnose errors.

However, a compiler does not know whether the chosen algorithm satisfies the user's intended objective. A compiler can accept an inefficient algorithm, a wrong interpretation of the specification or a program that returns the wrong answer. Therefore compiler information must be combined with task-level reasoning and execution-based verification.

## 4. Research gap to investigate

Existing work has explored several components independently:

- structural code representations and data-flow-aware pretraining;
- constrained decoding using parsers;
- type-constrained generation;
- compiler and execution feedback;
- process supervision for intermediate reasoning;
- search and candidate filtering for challenging programming tasks.

These works mean that “using a compiler with an LLM” or “using an AST” is not, by itself, a defensible novelty claim. The research opportunity is to investigate combinations and model-level integrations, especially whether live compiler-derived state can be represented and used by a learned code-generation model in a way that improves semantic correctness and generalizes beyond one narrow task setting.

This gap is a hypothesis requiring a systematic literature review. The documents do not claim that no previous system has attempted a similar design.

## 5. Primary research question

**How can compiler-derived program state and structured problem-solving representations be incorporated into a code model's learned computation so that the model generates more correct, context-aware programs than a source-only baseline?**

## 6. Secondary research questions

1. Which intermediate problem-solving decisions can be supervised reliably?
2. Does process supervision improve algorithm selection and implementation correctness for programming tasks?
3. Which compiler facts are useful during generation: syntax state, AST, symbols, types, scopes, control flow, diagnostics or combinations?
4. Is compiler information better supplied as serialized text, dedicated embeddings, cross-attention memory, structural attention biases or a specialized reasoning pathway?
5. At which layers or generation checkpoints should compiler information be integrated?
6. Can the model learn when compiler context is incomplete, stale or unreliable?
7. How should a model combine neural generalization with deterministic symbolic checks?
8. Does a shared program-context representation transfer across languages?
9. Which performance improvements survive when training data, parameter count, decoding budget and tool calls are held constant?

## 7. Testable claims versus assumptions

| Statement | Status |
|---|---|
| Compiler diagnostics can identify some classes of syntax, type and build problems. | Established capability; toolchain-dependent |
| Compilation success does not establish functional correctness. | Established principle |
| Data-flow and structural representations can help some code-model tasks. | Supported by prior work; task-dependent |
| Process supervision can improve some multi-step reasoning tasks. | Supported by research on mathematical reasoning; transfer to code must be tested |
| Live compiler state will improve C++20 next-token prediction. | Research hypothesis |
| A learned symbolic module will outperform a well-designed structured context encoder. | Open hypothesis |
| One common representation will preserve useful semantics across many languages. | Open hypothesis |
| A completely new Transformer is necessary. | Not established; no evidence yet |

## 8. Example of the intended difference

Task: find shortest paths in a weighted graph.

A pattern-matching answer might immediately produce Dijkstra's algorithm. A goal-directed model should determine whether negative weights are possible, whether the graph is directed, whether one source or all pairs are required, input sizes, path reconstruction requirements and performance constraints. It should then choose among suitable alternatives and state assumptions. The compiler can check the C++ implementation, while tests and mathematical reasoning check behavior.

## 9. Research contribution criteria

A future contribution should identify:

- the exact limitation addressed;
- the model component changed;
- the training or inference signal introduced;
- the baseline systems;
- the controlled ablations;
- the evaluation tasks and metrics;
- statistical uncertainty and failure cases;
- the scope within which the conclusion is supported.

Claims should be phrased narrowly. An improvement on C++ algorithmic tasks does not automatically prove general software-engineering intelligence or multi-language generalization.
