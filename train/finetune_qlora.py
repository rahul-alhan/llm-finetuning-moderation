"""QLoRA fine-tune with Unsloth — single-GPU consumer-hardware recipe."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import CONFIG


def _load_records(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def train(base_model: str, data_path: str, out_path: str):
    # Imports are deferred so the module is importable on a CPU-only box for tests.
    from datasets import Dataset
    from trl import SFTTrainer
    from transformers import TrainingArguments
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import get_chat_template

    records = _load_records(data_path)
    print(f"Loaded {len(records):,} training records")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model,
        max_seq_length=CONFIG.max_seq_length,
        load_in_4bit=True,
    )
    tokenizer = get_chat_template(tokenizer, chat_template="llama-3.1")

    model = FastLanguageModel.get_peft_model(
        model,
        r=CONFIG.lora_r,
        lora_alpha=CONFIG.lora_alpha,
        lora_dropout=CONFIG.lora_dropout,
        target_modules=list(CONFIG.target_modules),
        use_dora=CONFIG.use_dora,
        bias="none",
        random_state=CONFIG.seed,
    )

    def _to_text(rec: dict) -> dict:
        text = tokenizer.apply_chat_template(rec["messages"], tokenize=False)
        return {"text": text}

    ds = Dataset.from_list([_to_text(r) for r in records])

    args = TrainingArguments(
        output_dir=out_path,
        per_device_train_batch_size=CONFIG.per_device_train_batch_size,
        gradient_accumulation_steps=CONFIG.gradient_accumulation_steps,
        learning_rate=CONFIG.learning_rate,
        num_train_epochs=CONFIG.num_train_epochs,
        warmup_ratio=CONFIG.warmup_ratio,
        weight_decay=CONFIG.weight_decay,
        lr_scheduler_type=CONFIG.lr_scheduler_type,
        optim=CONFIG.optim,
        logging_steps=20,
        save_strategy="epoch",
        seed=CONFIG.seed,
        bf16=True,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds,
        dataset_text_field="text",
        max_seq_length=CONFIG.max_seq_length,
        args=args,
    )
    trainer.train()

    model.save_pretrained(out_path)
    tokenizer.save_pretrained(out_path)
    print(f"Adapter + tokenizer → {out_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", required=True, help="HF model id (4-bit Unsloth variant recommended)")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    train(args.base, args.data, args.out)


if __name__ == "__main__":
    main()
