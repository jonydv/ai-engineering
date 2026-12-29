# 02 — LLM Core & Inference Lab

Transparent, benchmarkable implementations of Transformer fundamentals, decoding controls, parameter-efficient fine-tuning, and inference optimization. Runs completely on CPU in seconds, with a ready-to-run CUDA/PEFT QLoRA script for cloud GPUs.

## Concepts Covered

- **Self-Attention** — Scaled dot-product, causal mask, multi-head weights (`src/llm_lab/attention.py`)
- **Temperature & Top-p** — Nucleus sampling & entropy sweep (`src/llm_lab/sampling.py`)
- **Prompting vs. RAG vs. Fine-tuning** — Decision matrix (`src/llm_lab/adaptation_matrix.py`)
- **LoRA & QLoRA** — `LoRALinear` + memory table + GPU training template (`src/llm_lab/lora.py`, `scripts/train_qlora_gpu.py`)
- **KV Cache** — Prefill vs decode benchmark (`src/llm_lab/kv_cache.py`)
- **Quantization** — FP32/FP16/INT8/INT4 memory & fidelity table (`src/llm_lab/quantization.py`)

## Run Locally

```bash
uv run python 02-llm-core-and-inference-lab/scripts/run_benchmarks.py
uv run python 02-llm-core-and-inference-lab/scripts/train_qlora_gpu.py --dry-run
```
