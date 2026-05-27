"""Smoke tests for data prep — no GPU needed."""
from __future__ import annotations

from data.prep import generate, split
from evaluate.metrics import LABELS, accuracy, macro_f1


def test_generate_balanced():
    records = generate(n_per_class=10)
    labels = [r["messages"][-1]["content"] for r in records]
    for lbl in LABELS:
        assert labels.count(lbl) == 10


def test_chatml_shape():
    records = generate(n_per_class=2)
    for r in records:
        msgs = r["messages"]
        assert len(msgs) == 3
        assert msgs[0]["role"] == "system"
        assert msgs[1]["role"] == "user"
        assert msgs[2]["role"] == "assistant"
        assert msgs[2]["content"] in LABELS


def test_split_sizes():
    records = generate(n_per_class=50)
    train, val = split(records, val_frac=0.1)
    assert len(val) == 15  # 50*3*0.1
    assert len(train) == 150 - 15


def test_metric_sanity():
    preds = ["APPROVE", "REJECT", "ESCALATE", "APPROVE"]
    truths = ["APPROVE", "REJECT", "REJECT", "APPROVE"]
    assert accuracy(preds, truths) == 0.75
    assert 0.0 < macro_f1(preds, truths) < 1.0
