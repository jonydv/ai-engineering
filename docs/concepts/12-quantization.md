# 12. Quantization

- **Pillar:** Tuning & Inference
- **Implementation in this repo:** [`quantization.py`](../../02-llm-core-and-inference-lab/src/llm_lab/quantization.py)

## 1. How does it work?
Represents model weights (and optionally activations/KV cache) in fewer bits—e.g., FP16 (2 bytes/param), INT8 (1 byte), or INT4 (0.5 byte)—cutting VRAM ~2x-4x.

## 2. Why is it needed?
Large models are often memory-bound rather than compute-bound; smaller weights fit on cheaper GPUs and load faster per generated token.

## 3. When should you use it?
Use INT8/FP8 for near-lossless serving, and INT4 (AWQ/GPTQ/GGUF) for cost-sensitive or edge/laptop deployments after verifying task accuracy.

## 4. What are its limitations and trade-offs?
Aggressive quantization (especially INT4/INT2) can degrade reasoning, math, or rare-token accuracy. Always evaluate on your domain benchmark, not just perplexity.
