# 20 — Compute and Deployment Constraints

## 1. Purpose

This document records compute and deployment considerations without inventing a final hardware target. A model that is excellent but impossible to train or run within available resources is not a useful research plan. Conversely, premature size limits can unnecessarily constrain research.

## 2. Historical constraints mentioned in prior planning

The project discussions previously mentioned:
- interest in compact model artifacts, with a rough 4 GB artifact goal;
- a personal laptop with 16 GB RAM and AMD Radeon graphics;
- no CUDA/cuDNN support on that laptop;
- preference for free or low-cost tools and avoiding paid APIs;
- use of Kaggle GPU sessions for experiments;
- a previously observed Kaggle setup with two Tesla T4 GPUs and approximately 14.5 GB memory per GPU;
- interest in portable acceleration and local distribution.

These are historical notes. The owner must reconfirm which remain current before they become hard requirements. A 4 GB artifact target is not the same as a 4 GB RAM requirement or a 4 GB model parameter count.

## 3. Separate resource budgets

Track these independently:
- training model parameters and optimizer state;
- training activation memory;
- fine-tuning method and trainable parameter count;
- checkpoint storage;
- quantized artifact size;
- inference KV cache;
- peak inference RAM/VRAM;
- compiler and AST extraction overhead;
- sandbox and test-runner resources;
- data storage and preprocessing time.

## 4. Candidate development profiles

### Profile A — Laptop CPU
Useful for data preprocessing, small compiler tools, dataset validation, evaluation orchestration and inference with very small quantized models. Not assumed to be suitable for training a large model.

### Profile B — Temporary cloud/notebook accelerator
Useful for baseline inference and parameter-efficient fine-tuning if the platform provides adequate GPU memory, session time and licensing-compatible storage. Experiments must checkpoint frequently and avoid assuming continuous availability.

### Profile C — Local edge deployment
A longer-term target. Requires measured model quantization, context window, KV cache, compiler overhead, power and thermal behavior. No edge device target has been finalized.

## 5. Training strategy considerations

Possible approaches include full fine-tuning, LoRA/QLoRA or another parameter-efficient method, continued pretraining, SFT and later preference/RL optimization. Selection depends on model architecture, hardware, framework support and desired distribution artifact. Do not select an approach based solely on familiarity.

## 6. Model selection criteria

Compare candidate base models on:
- C++20 baseline performance;
- instruction following and structured output;
- context window and tokenizer behavior;
- license and redistribution rights;
- fine-tuning support;
- inference memory and latency;
- model artifact size after quantization;
- general reasoning and transfer ability;
- tool-calling compatibility if needed.

Do not assume a model is best because it has a familiar name or a particular parameter count.

## 7. Runtime portability

Avoid making the research pipeline dependent on CUDA-only APIs. Keep data processing, compiler adapters and evaluation independent from inference runtime. Benchmark CPU, AMD and NVIDIA paths separately when available.

## 8. Cost controls

- Begin with small pilot datasets and training runs.
- Use learning curves to decide whether more data helps.
- Save resumable checkpoints and experiment metadata.
- Cache deterministic compiler extraction where source revisions match.
- Use a limited tool/retry budget in early evaluations.
- Avoid repeated large-model calls for deterministic checks.

## 9. Decisions requiring confirmation

1. Is a 4 GB model artifact still a hard target, a preference or obsolete?
2. What is the current primary development machine and available accelerator?
3. Are hosted GPU sessions acceptable for training, with local inference as the final goal?
4. Is fully offline inference a hard requirement or a future deployment option?
5. What latency and memory targets matter to intended users?
6. What budget, if any, is available for compute?
