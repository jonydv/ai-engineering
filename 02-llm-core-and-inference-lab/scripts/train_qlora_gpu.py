"""GPU-ready QLoRA (4-bit NF4) fine-tuning template using Hugging Face Transformers + PEFT.

Usage on a Linux CUDA box or Google Colab:
    uv sync --extra ml
    python 02-llm-core-and-inference-lab/scripts/train_qlora_gpu.py --model Qwen/Qwen2.5-1.5B-Instruct
"""

from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="QLoRA 4-bit fine-tuning launcher.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--alpha", type=int, default=32)
    parser.add_argument("--dry-run", action="store_true", help="Print config without downloading weights.")
    args = parser.parse_args()

    cfg = {
        "base_model": args.model,
        "quantization": "4-bit NF4 + double quant (bitsandbytes)",
        "lora_r": args.rank,
        "lora_alpha": args.alpha,
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "learning_rate": 2e-4,
        "max_seq_len": 1024,
    }
    if args.dry_run:
        print("QLoRA dry-run configuration:", cfg)
        return

    import torch  # type: ignore[import-not-found]
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig  # type: ignore[import-not-found]

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU detected. Run with --dry-run on CPU or use Google Colab/cloud GPU.")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=bnb_config, device_map="auto")
    model = prepare_model_for_kbit_training(model)
    peft_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=0.05,
        target_modules=cfg["target_modules"],
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, peft_config)
    peft_model.print_trainable_parameters()


if __name__ == "__main__":
    main()
