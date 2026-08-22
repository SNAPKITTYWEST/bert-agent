"""tests/test_dataset.py"""
import json, tempfile, pytest
from pathlib import Path
from unittest.mock import MagicMock
from bert.dataset import (
    EntailmentExample, CrossEncoderDataset,
    generate_hard_negatives, LABEL_MAP,
)

def fake_tokenizer(max_length=512):
    tok = MagicMock()
    import torch
    tok.return_value = {
        "input_ids": torch.zeros(1, max_length, dtype=torch.long),
        "attention_mask": torch.ones(1, max_length, dtype=torch.long),
    }
    return tok

def test_label_map_completeness():
    assert set(LABEL_MAP.values()) == {0, 1, 2}

def test_cross_encoder_dataset_len():
    examples = [EntailmentExample("p", "h", i % 3) for i in range(20)]
    ds = CrossEncoderDataset(examples, fake_tokenizer())
    assert len(ds) == 20

def test_cross_encoder_dataset_item_keys():
    examples = [EntailmentExample("premise text", "hypothesis text", 2)]
    ds = CrossEncoderDataset(examples, fake_tokenizer())
    item = ds[0]
    assert "input_ids" in item
    assert "attention_mask" in item
    assert "label" in item
    assert item["label"].item() == 2

def test_hard_negatives_are_contradiction():
    positives = [EntailmentExample("The battle of Hastings was in 1066.", "Hastings occurred in 1066.", 2)]
    negs = generate_hard_negatives(positives * 10, n=5, seed=0)
    assert all(ex.label == 0 for ex in negs)

def test_hard_negatives_differ_from_originals():
    ex = EntailmentExample("A B C D E", "one two three four five", 2)
    negs = generate_hard_negatives([ex] * 20, n=10, seed=42)
    for neg in negs:
        assert neg.hypothesis != ex.hypothesis
