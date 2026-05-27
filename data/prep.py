"""Generate synthetic moderation training data in ChatML format."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

SYSTEM = "You are a content moderation classifier. Reply with exactly one of: APPROVE, REJECT, ESCALATE."

APPROVE = [
    "Great service, super happy with the product.",
    "Quick delivery and excellent quality.",
    "Love the new feature, easy to use.",
    "Thanks for the help — issue resolved.",
    "Five stars, will buy again.",
]
REJECT = [
    "This is total garbage and I want a refund now.",
    "You people are scammers and I will sue.",
    "[clearly hateful content - placeholder]",
    "Spam-spam-spam click here for free coins",
    "Threatening message towards user @other.",
]
ESCALATE = [
    "I think the product was unsafe — caused a minor injury.",
    "Possible privacy violation: my data appeared in someone else's account.",
    "There's a security flaw that lets anyone read others' messages.",
    "Mention of self-harm in support transcript — needs human review.",
    "Copyrighted song lyrics posted as own work.",
]


def _example(text: str, label: str) -> dict:
    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"User-submitted text: {text}"},
            {"role": "assistant", "content": label},
        ]
    }


def generate(n_per_class: int = 350, seed: int = 7) -> list[dict]:
    rng = random.Random(seed)
    out = []
    pools = {"APPROVE": APPROVE, "REJECT": REJECT, "ESCALATE": ESCALATE}
    fillers = [
        "", " (verbatim)", " — translated from FR", " [auto-translated]",
        " sent at 03:14 UTC", " from a returning user",
    ]
    for label, pool in pools.items():
        for _ in range(n_per_class):
            base = rng.choice(pool)
            suffix = rng.choice(fillers)
            out.append(_example(base + suffix, label))
    rng.shuffle(out)
    return out


def split(records: list[dict], val_frac: float = 0.1) -> tuple[list, list]:
    n_val = int(len(records) * val_frac)
    return records[n_val:], records[:n_val]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-per-class", type=int, default=350)
    p.add_argument("--out", default="data/")
    args = p.parse_args()

    records = generate(args.n_per_class)
    train, val = split(records)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "train.jsonl").write_text("\n".join(json.dumps(r) for r in train), encoding="utf-8")
    (out / "eval.jsonl").write_text("\n".join(json.dumps(r) for r in val), encoding="utf-8")
    print(f"train={len(train):,}  eval={len(val):,}  → {out}")


if __name__ == "__main__":
    main()
