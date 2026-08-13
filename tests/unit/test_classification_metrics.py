"""Unit tests for the shot-outcome metrics, against hand-computed values.

These exist because the made/missed pool is 63/37: a metrics bug that quietly reports
accuracy-like numbers would make a majority-class model look like a working one.
"""
from __future__ import annotations

import numpy as np
import pytest

from bed.evaluation.classification import (
    average_precision,
    balanced_accuracy,
    bootstrap_ci,
    brier_score,
    confusion_matrix,
    evaluate,
    expected_calibration_error,
    format_comparison,
    paired_delta,
    precision_recall_f1,
    roc_auc,
    stratified_report,
)


def test_confusion_matrix_layout():
    y = [0, 0, 1, 1, 1]
    pred = [0, 1, 1, 1, 0]
    assert confusion_matrix(y, pred).tolist() == [[1, 1], [1, 2]]


def test_roc_auc_perfect_and_inverted():
    y = [0, 0, 1, 1]
    assert roc_auc(y, [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert roc_auc(y, [0.9, 0.8, 0.2, 0.1]) == pytest.approx(0.0)


def test_roc_auc_all_ties_is_one_half():
    assert roc_auc([0, 0, 1, 1], [0.5] * 4) == pytest.approx(0.5)


def test_roc_auc_known_value():
    # 2 positives, 2 negatives; one negative outranks one positive -> 3/4 concordant
    assert roc_auc([0, 1, 0, 1], [0.1, 0.4, 0.5, 0.9]) == pytest.approx(0.75)


def test_roc_auc_is_nan_for_a_single_class():
    """Must NOT silently return 0.5 -- that is indistinguishable from a useless model."""
    assert np.isnan(roc_auc([1, 1, 1], [0.2, 0.7, 0.9]))
    assert np.isnan(roc_auc([0, 0, 0], [0.2, 0.7, 0.9]))


def test_roc_auc_is_prevalence_independent():
    """The property that makes AUC the primary metric on a 63/37 pool."""
    rng = np.random.default_rng(0)
    pos = rng.normal(1.0, 1.0, 400)
    neg = rng.normal(0.0, 1.0, 400)
    balanced = roc_auc([1] * 400 + [0] * 400, np.concatenate([pos, neg]))
    skewed = roc_auc([1] * 100 + [0] * 400, np.concatenate([pos[:100], neg]))
    assert abs(balanced - skewed) < 0.05


def test_balanced_accuracy_punishes_the_majority_classifier():
    """A constant 'missed' prediction on a 63/37 pool: accuracy 0.63, balanced 0.50."""
    y = [0] * 63 + [1] * 37
    pred = [0] * 100
    report = evaluate(y, [0.0] * 100)
    assert report.accuracy == pytest.approx(0.63)
    assert balanced_accuracy(y, pred) == pytest.approx(0.5)
    assert report.balanced_accuracy == pytest.approx(0.5)


def test_precision_recall_f1_known_values():
    y = [0, 0, 1, 1, 1]
    pred = [0, 1, 1, 1, 0]
    m = precision_recall_f1(y, pred)
    assert m["precision_made"] == pytest.approx(2 / 3)
    assert m["recall_made"] == pytest.approx(2 / 3)
    assert m["f1_made"] == pytest.approx(2 / 3)
    assert m["precision_missed"] == pytest.approx(0.5)
    assert m["recall_missed"] == pytest.approx(0.5)
    assert m["macro_f1"] == pytest.approx((2 / 3 + 0.5) / 2)


def test_average_precision_perfect_ranking():
    assert average_precision([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)


def test_brier_and_ece_reward_calibration():
    y = [0, 0, 1, 1]
    assert brier_score(y, [0.0, 0.0, 1.0, 1.0]) == pytest.approx(0.0)
    assert expected_calibration_error(y, [0.0, 0.0, 1.0, 1.0]) == pytest.approx(0.0)
    # confidently wrong
    assert brier_score(y, [1.0, 1.0, 0.0, 0.0]) == pytest.approx(1.0)


def test_ece_detects_overconfidence():
    # always predicts 0.9 but is right only half the time
    y = [1, 0] * 50
    assert expected_calibration_error(y, [0.9] * 100) == pytest.approx(0.4, abs=0.01)


def test_evaluate_reports_prevalence():
    report = evaluate([0] * 63 + [1] * 37, np.linspace(0, 1, 100))
    assert report.n == 100
    assert report.prevalence == pytest.approx(0.37)
    assert "AUC" in str(report)


def test_stratified_report_splits_by_stratum():
    y = [0, 1, 0, 1]
    p = [0.1, 0.9, 0.9, 0.1]
    reports = stratified_report(y, p, ["lo", "lo", "hi", "hi"])
    assert set(reports) == {"lo", "hi"}
    assert reports["lo"].accuracy == pytest.approx(1.0)
    assert reports["hi"].accuracy == pytest.approx(0.0)


def test_paired_delta_matches_hand_computation():
    mean, t, wins = paired_delta([0.90, 0.92, 0.91], [0.88, 0.89, 0.90])
    assert mean == pytest.approx(0.02, abs=1e-9)
    assert wins == "3/3"
    assert t > 3


def test_paired_delta_zero_variance():
    mean, t, wins = paired_delta([0.9, 0.9], [0.8, 0.8])
    assert mean == pytest.approx(0.1)
    assert np.isinf(t)
    assert wins == "2/2"

    mean, t, _ = paired_delta([0.9, 0.9], [0.9, 0.9])
    assert mean == 0.0 and t == 0.0


def test_paired_delta_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        paired_delta([0.9, 0.8], [0.9])
    with pytest.raises(ValueError):
        paired_delta([], [])


def test_format_comparison_flags_differences_inside_seed_noise():
    """CLAUDE.md: never report a delta under ~1.5 points as real."""
    assert "inside seed noise" in format_comparison("a", [0.900, 0.901], "b", [0.898, 0.899])
    assert "inside seed noise" not in format_comparison("a", [0.93, 0.94], "b", [0.90, 0.91])


def test_bootstrap_ci_brackets_the_point_estimate():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    p = np.clip(y * 0.6 + rng.normal(0.2, 0.2, 300), 0, 1)
    lo, hi = bootstrap_ci(roc_auc, y, p, n=200, seed=0)
    assert lo < roc_auc(y, p) < hi
