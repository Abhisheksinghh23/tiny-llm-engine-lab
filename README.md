# Tiny LLM Engine Lab

A transformer inference engine written from scratch in TypeScript, running Karpathy's 15M-parameter `stories15M` model in the browser. It is a lab: change how the engine works and watch the effect live.

**Live demo:** https://abhisheksinghh23.github.io/tiny-llm-engine-lab/

## What you can do
- Stream text with greedy, temperature and top-k sampling (seeded, reproducible).
- **KV cache on/off:** with it off, every token re-runs the whole context. Compare tokens/sec and per-token latency.
- **int8 weights:** group-quantised (group size 32) weights and activations. Compare size, speed and output drift against fp32.
- **Live internals:** next-token probability bars and an attention view for every layer and head.
- **Step mode:** pause after each token and inspect.
- **Benchmark:** runs all four settings on your device and measures int8 drift (top-1 agreement, KL divergence).

## How it works
`src/engine.ts` parses the llama2.c checkpoint and implements RMSNorm, RoPE, multi-head attention with a KV cache and SwiGLU in plain TypeScript. `src/tokenizer.ts` is a port of the llama2.c BPE tokenizer. Inference runs in a Web Worker (`src/worker.ts`) so the UI stays responsive.

## Correctness
`test/parity.ts` compares output with the C reference (`run.c` from llama2.c): greedy output matches character for character on every prompt tried, including a prompt with non-ASCII characters, and seeded sampling matches for the first several hundred characters before floating-point differences can flip a sample. Turning the KV cache on and off gives identical text.

## Honest limits
- The 15M model only writes simple children's stories. The point is the engine.
- int8 is about 3.6x smaller, but in plain JavaScript it is about the same speed as fp32 (measured on the author's machine; run the benchmark on yours). The ~3x speedup in the llama2.c README is a C figure.
- The 60.8 MB checkpoint is downloaded from Hugging Face on first visit and cached by the browser.

## Build
`./build.sh` bundles with esbuild into `dist/`. Weights: MIT (https://huggingface.co/karpathy/tinyllamas). Format and tokenizer: MIT (https://github.com/karpathy/llama2.c).
