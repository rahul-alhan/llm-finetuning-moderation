"""Classification metrics for moderation eval."""
from __future__ import annotations

from collections import Counter

LABELS = ["APPROVE", "REJECT", "ESCALATE"]


def accuracy(preds: list[str], truths: list[str]) -> float:
    n = sum(1 for p, t in zip(preds, truths) if p == t)
    return n / max(1, len(preds))


def macro_f1(preds: list[str], truths: list[str]) -> float:
    f1s = []
    for cls in LABELS:
        tp = sum(1 for p, t in zip(preds, truths) if p == cls and t == cls)
        fp = sum(1 for p, t in zip(preds, truths) if p == cls and t != cls)
        fn = sum(1 for p, t in zip(preds, truths) if p != cls and t == cls)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        f1s.append(f1)
    return sum(f1s) / len(f1s)


def confusion(preds: list[str], truths: list[str]) -> dict:
    counts: dict[str, dict[str, int]] = {t: {p: 0 for p in LABELS} for t in LABELS}
    for p, t in zip(preds, truths):
        if t in counts and p in counts[t]:
            counts[t][p] += 1
    return counts


def class_distribution(items: list[str]) -> dict[str, int]:
    return dict(Counter(items))
