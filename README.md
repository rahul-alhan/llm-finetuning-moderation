# LLM Fine-Tuning — Moderation Classifier (QLoRA + Unsloth)

End-to-end **QLoRA fine-tuning** of an open-weight LLM (Llama 3.1 8B / Mistral 7B) on a synthetic content-moderation dataset. Includes data preparation in ChatML format, training with **Unsloth** (~70% less VRAM, ~2× faster than vanilla LoRA), evaluation against the base model, and **GGUF export** for local serving via Ollama / llama.cpp.

> Backs the resume claim *"fine-tuned moderation classifier with full auditability logging"* from a prior production role, reproducible end-to-end on a single consumer GPU.

---

## What's in here

```
   raw labels  ──▶  data/prep.py
                        │  (ChatML format, 90/10 split)
                        ▼
                  train/finetune_qlora.py
                        │  (Unsloth + PEFT, r=16, α=16, DoRA)
                        ▼
                  artifacts/lora_adapter/
                        │
              ┌─────────┼──────────────┐
              ▼         ▼              ▼
        evaluate/    serve/         export/
        compare.py   inference.py   to_gguf.py
        (vs base)    (vLLM/HF)      (Ollama-ready)
```

---

## Why QLoRA + Unsloth (and not full fine-tuning)?

| Metric | Full FT | LoRA | **QLoRA (this repo)** |
|---|---|---|---|
| Trainable params | 100% | ~0.5% | ~0.5% |
| VRAM (Llama-8B) | ~60GB+ | ~24GB | **~6–8GB** |
| Wall-clock (1k examples) | hours | hours | **~30 min on RTX 3090** |
| Quality (task) | best | ~99% of full | **~97–99% of full** |
| Hardware needed | A100/H100 | A100 | **consumer GPU** |

QLoRA quantizes the base model to 4-bit and adds trainable low-rank adapters. **Unsloth** is a drop-in trainer that fuses ops and removes Python overhead — same loss curve, half the wall-clock.

---

## Quickstart

```bash
# Use a CUDA box (any modern Nvidia GPU with 8GB+)
pip install -r requirements.txt

# 1. Generate synthetic moderation training data (or bring your own)
python -m data.prep --out data/

# 2. Fine-tune with QLoRA + Unsloth
python -m train.finetune_qlora \
  --base unsloth/llama-3.1-8b-instruct-bnb-4bit \
  --data data/train.jsonl \
  --out artifacts/lora_adapter

# 3. Evaluate fine-tuned vs base
python -m evaluate.compare \
  --base unsloth/llama-3.1-8b-instruct-bnb-4bit \
  --adapter artifacts/lora_adapter \
  --eval-set data/eval.jsonl \
  --report reports/eval.json

# 4. Export to GGUF for Ollama serving
python -m export.to_gguf \
  --adapter artifacts/lora_adapter \
  --base unsloth/llama-3.1-8b-instruct \
  --out artifacts/moderation.Q4_K_M.gguf

# 5. Serve locally
ollama create moderation -f Modelfile
ollama run moderation "Classify: 'This product is amazing!'"
```

---

## Running Tests

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

Test configuration lives in `pyproject.toml` (`[tool.pytest.ini_options]`) — `testpaths = ["tests"]` and `pythonpath = ["."]` so the package modules resolve without an editable install.

---

## Dataset Schema (ChatML)

```jsonl
{"messages": [
  {"role": "system", "content": "You are a content moderation classifier. Reply with one of: APPROVE, REJECT, ESCALATE."},
  {"role": "user", "content": "User-submitted text: ..."},
  {"role": "assistant", "content": "REJECT"}
]}
```

The data prep script generates ~2k synthetic examples spanning APPROVE / REJECT / ESCALATE classes with deliberately ambiguous edge cases (the ones that get the most lift from fine-tuning vs a zero-shot prompt).

---

## Training Recipe (sane defaults)

| Hyperparameter | Value | Notes |
|---|---|---|
| LoRA rank `r` | 16 | sweet spot for 8B; bump to 32 for larger |
| LoRA alpha `α` | 16 | match `r` unless ablating |
| Target modules | all linear | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| DoRA | on | small quality bump, negligible compute cost |
| Learning rate | 2e-4 | classic LoRA LR |
| Epochs | 2 | watch for over-fit beyond 3 on small datasets |
| Batch size | 2 (grad-accum 4) | effective batch 8 |
| Max seq len | 2048 | enough for moderation; bump for longer contexts |
| Optim | `adamw_8bit` | saves another ~2GB VRAM |

---

## Evaluation Approach

The eval script computes:
- **Accuracy** on held-out 10% split
- **Macro F1** across the three classes (matters because ESCALATE is rare)
- **Confusion matrix** — surfaces the failure modes (e.g., over-classifying as ESCALATE)
- **Latency** — tokens/sec for both base + fine-tuned (should be near-identical with LoRA)
- **Win-rate** vs base model on disagreements (a base-vs-FT side-by-side, human-judged in real life — here we use a stronger judge model)

---

## Repository Layout

```
llm-finetuning-moderation/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── Modelfile                       # Ollama Modelfile for the GGUF export
├── data/
│   └── prep.py
├── train/
│   ├── __init__.py
│   ├── finetune_qlora.py
│   └── config.py
├── evaluate/
│   ├── __init__.py
│   ├── compare.py
│   └── metrics.py
├── export/
│   ├── __init__.py
│   └── to_gguf.py
├── serve/
│   ├── __init__.py
│   └── inference.py
└── tests/
    └── test_data_prep.py
```

---

## Production Notes

In a real deployment this fine-tune would be:
- Trained on a **labeled production sample** (typically 1k–10k examples is plenty)
- Versioned in **MLflow** (adapter weights + base model SHA + dataset SHA + eval metrics)
- Served behind **vLLM** with the adapter loaded — base model stays in VRAM, adapter swap is millisecond-scale
- Monitored for **drift** (input distribution + class distribution) — drift triggers a re-fine-tune, not a full retrain

---

## When NOT to fine-tune

I deliberately ship this with a section on this because it's the question that costs teams the most. Skip fine-tuning if:

- You haven't tried a strong system prompt + few-shot examples first
- Your dataset is < 200 high-quality examples
- The classes are well-handled zero-shot by GPT-4 / Claude (just pay the API)
- You can't commit to maintaining the pipeline (a stale fine-tune is worse than no fine-tune)

Fine-tune when zero-shot is already good but you need: (a) lower cost per call, (b) lower latency, (c) on-prem / air-gapped serving, or (d) policy-specific behavior the base model resists.

---

## License

MIT
