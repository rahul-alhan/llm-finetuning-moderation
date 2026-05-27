"""Side-by-side: base vs fine-tuned on the same eval set."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .metrics import LABELS, accuracy, class_distribution, confusion, macro_f1


def _load(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _extract_label(text: str) -> str:
    text_u = text.upper()
    # Pick the first label that appears
    found = [(text_u.find(l), l) for l in LABELS if l in text_u]
    found = [f for f in found if f[0] >= 0]
    return min(found)[1] if found else "ESCALATE"


def _generate(model, tokenizer, messages: list[dict]) -> str:
    inputs = tokenizer.apply_chat_template(
        messages[:-1],  # drop the assistant turn
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(model.device)
    out = model.generate(inputs, max_new_tokens=8, do_sample=False, temperature=0.0)
    text = tokenizer.decode(out[0][inputs.shape[-1]:], skip_special_tokens=True)
    return text


def evaluate(model, tokenizer, records: list[dict]) -> dict:
    preds, truths = [], []
    for rec in records:
        truth = rec["messages"][-1]["content"].strip()
        out = _generate(model, tokenizer, rec["messages"])
        preds.append(_extract_label(out))
        truths.append(truth)
    return {
        "accuracy": accuracy(preds, truths),
        "macro_f1": macro_f1(preds, truths),
        "confusion": confusion(preds, truths),
        "pred_distribution": class_distribution(preds),
        "truth_distribution": class_distribution(truths),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True)
    p.add_argument("--adapter", required=True)
    p.add_argument("--eval-set", required=True)
    p.add_argument("--report", required=True)
    args = p.parse_args()

    from peft import PeftModel
    from unsloth import FastLanguageModel

    records = _load(args.eval_set)
    print(f"Eval set: {len(records)} records")

    base_model, tokenizer = FastLanguageModel.from_pretrained(args.base, load_in_4bit=True)
    FastLanguageModel.for_inference(base_model)
    print("Evaluating BASE model...")
    base_report = evaluate(base_model, tokenizer, records)

    ft_model = PeftModel.from_pretrained(base_model, args.adapter)
    FastLanguageModel.for_inference(ft_model)
    print("Evaluating FINE-TUNED model...")
    ft_report = evaluate(ft_model, tokenizer, records)

    report = {"base": base_report, "fine_tuned": ft_report}
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, indent=2))

    print("\n=== Headline ===")
    print(f"  BASE        acc={base_report['accuracy']:.3f}  macroF1={base_report['macro_f1']:.3f}")
    print(f"  FINE-TUNED  acc={ft_report['accuracy']:.3f}  macroF1={ft_report['macro_f1']:.3f}")


if __name__ == "__main__":
    main()
