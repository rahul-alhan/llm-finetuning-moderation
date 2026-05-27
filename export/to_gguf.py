"""Merge LoRA adapter into base model and export as GGUF for Ollama / llama.cpp.

This calls into Unsloth's built-in GGUF export which wraps llama.cpp's
convert + quantize. Tested with Q4_K_M and Q5_K_M.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def export(base: str, adapter: str, out_path: str, quant: str = "q4_k_m"):
    from unsloth import FastLanguageModel
    from peft import PeftModel

    print(f"Loading base {base} ...")
    model, tokenizer = FastLanguageModel.from_pretrained(base, load_in_4bit=True)
    print(f"Attaching adapter {adapter} ...")
    model = PeftModel.from_pretrained(model, adapter)
    model = model.merge_and_unload()

    out_dir = Path(out_path).parent
    out_dir.mkdir(parents=True, exist_ok=True)

    # Unsloth exposes save_pretrained_gguf which calls llama.cpp's tooling.
    print(f"Exporting GGUF ({quant}) → {out_path}")
    model.save_pretrained_gguf(str(out_dir), tokenizer, quantization_method=quant)
    print("Done.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--quant", default="q4_k_m", choices=["q4_k_m", "q5_k_m", "q8_0", "f16"])
    args = p.parse_args()
    export(args.base, args.adapter, args.out, args.quant)


if __name__ == "__main__":
    main()
