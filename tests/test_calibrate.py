"""tests/test_calibrate.py — threshold calibration unit tests"""
import numpy as np
import pytest
from bert.calibrate import calibrate_threshold


def test_zero_fpr_threshold_exists():
    # All contradictions should have low scores, all entailments high
    scores = np.array([0.1, 0.15, 0.9, 0.95, 0.92])
    labels = np.array([0,   0,    2,   2,    2])
    threshold, metrics = calibrate_threshold(scores, labels, target_fpr=0.0)
    # At threshold >= 0.9, no contradiction (score 0.1, 0.15) passes
    assert metrics["fpr"] == 0.0
    assert metrics["tp"] == 3

def test_perfect_separation():
    scores = np.concatenate([np.zeros(100), np.ones(100)])
    labels = np.concatenate([np.zeros(100, dtype=int), 2 * np.ones(100, dtype=int)])
    threshold, metrics = calibrate_threshold(scores, labels, target_fpr=0.0)
    assert metrics["fpr"]  == 0.0
    assert metrics["precision"] == 1.0

def test_all_entailment():
    scores = np.array([0.9, 0.8, 0.95])
    labels = np.array([2, 2, 2])
    threshold, metrics = calibrate_threshold(scores, labels, target_fpr=0.0)
    # No non-entailment examples → fpr is 0 by definition
    assert metrics["fpr"] == 0.0

def test_metrics_keys():
    scores = np.random.rand(50)
    labels = np.random.randint(0, 3, 50)
    _, metrics = calibrate_threshold(scores, labels)
    for key in ("threshold", "precision", "recall", "f1", "fpr", "tp", "fp", "fn", "tn"):
        assert key in metrics
