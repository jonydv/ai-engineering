# 10. LoRA & QLoRA

- **Pillar:** Tuning & Inference
- **Implementation in this repo:** [`lora.py`](../../02-llm-core-and-inference-lab/src/llm_lab/lora.py)

## 1. How does it work?
Freezes base model weights `W` and trains low-rank adapter matrices `A` and `B` (`W + (alpha/r) A B`). QLoRA applies the same idea over a 4-bit NF4 quantized frozen base.

## 2. Why is it needed?
Full fine-tuning of multi-billion parameter models requires huge GPU memory for weights, gradients, and optimizer states. Adapters shrink trainable parameters to <1%.

## 3. When should you use it?
Use LoRA when you have enough VRAM for FP16/BF16 base weights. Use QLoRA to fine-tune 7B-70B models on a single consumer/cloud GPU, then swap adapters per tenant or task.

## 4. What are its limitations and trade-offs?
Very low rank can underfit complex new capabilities; QLoRA runs slightly slower during training due to on-the-fly dequantization and slightly trails full BF16 tuning in some tasks.
