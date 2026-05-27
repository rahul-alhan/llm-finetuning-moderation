"""Lightweight HF-transformers inference for the fine-tuned adapter."""
from __future__ import annotations

import argparse


def classify(base: str, adapter: str, text: str) -> str:
    from peft import PeftModel
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(base, load_in_4bit=True)
    model = PeftModel.from_pretrained(model, adapter)
    FastLanguageModel.for_inference(model)

    messages = [
        {"role": "system", "content": "You are a content moderation classifier. Reply with exactly one of: APPROVE, REJECT, ESCALATE."},
        {"role": "user", "content": f"User-submitted text: {text}"},
    ]
    inputs = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    ).to(model.device)
    out = model.generate(inputs, max_new_tokens=8, do_sample=False)
    return tokenizer.decode(out[0][inputs.shape[-1]:], skip_special_tokens=True).strip()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--text", required=True)
    args = p.parse_args()
    print(classify(args.base, args.adapter, args.text))


if __name__ == "__main__":
    main()
