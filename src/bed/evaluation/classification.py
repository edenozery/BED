"""Classification metrics for the shot-outcome campaign.

Accuracy alone is not a usable metric here. The clean made/missed pool is 36.8% made, so a
model that always says "missed" scores 0.632 and looks respectable. **ROC-AUC is the
primary metric** (prevalence-independent), with balanced accuracy second; raw accuracy is
reported only alongside its prevalence.

Deliberately numpy-only. sklearn is optional in this environment -- `group_shuffle_split`
already carries an ImportError fallback for exactly that reason -- and metrics silently
unavailable at the end of a 14-hour training run would be worse than useless.

`paired_delta` is the comparison CLAUDE.md mandates: seed noise on this data is ~1.5
points, an unpaired view previously hid a real effect, and two single-run findings later
evaporated on 3-seed re-runs. Compare per seed, never pooled.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np


def _as_arrays(y_true, y_score) -> Tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true).astype(int).ravel()
    p = np.asarray(y_score, dtype=float).ravel()
    if y.shape != p.shape:
        raise ValueError(f"y_true {y.shape} and y_score {p.shape} must match")
    return y, p


def confusion_matrix(y_true, y_pred) -> np.ndarray:
    """[[tn, fp], [fn, tp]]."""
    y, q = _as_arrays(y_true, y_pred)
    q = q.astype(int)
    return np.array([[int(((y == 0) & (q == 0)).sum()), int(((y == 0) & (q == 1)).sum())],
                     [int(((y == 1) & (q == 0)).sum()), int(((y == 1) & (q == 1)).sum())]])


def precision_recall_f1(y_true, y_pred) -> Dict[str, float]:
    """Per-class and macro precision/recall/F1."""
    (tn, fp), (fn, tp) = confusion_matrix(y_true, y_pred)

    def prf(tp_, fp_, fn_):
        precision = tp_ / (tp_ + fp_) if (tp_ + fp_) else 0.0
        recall = tp_ / (tp_ + fn_) if (tp_ + fn_) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        return precision, recall, f1

    p1, r1, f1_pos = prf(tp, fp, fn)
    p0, r0, f1_neg = prf(tn, fn, fp)
    return {
        "precision_made": p1, "recall_made": r1, "f1_made": f1_pos,
        "precision_missed": p0, "recall_missed": r0, "f1_missed": f1_neg,
        "macro_f1": (f1_pos + f1_neg) / 2,
    }


def balanced_accuracy(y_true, y_pred) -> float:
    """Mean of per-class recall -- the accuracy a balanced test set would have shown."""
    (tn, fp), (fn, tp) = confusion_matrix(y_true, y_pred)
    recall_pos = tp / (tp + fn) if (tp + fn) else 0.0
    recall_neg = tn / (tn + fp) if (tn + fp) else 0.0
    return (recall_pos + recall_neg) / 2


def roc_auc(y_true, y_score) -> float:
    """Rank-based AUC (Mann-Whitney), ties averaged.

    Returns NaN -- not 0.5 -- when only one class is present. A silent 0.5 there would be
    indistinguishable from a genuinely uninformative model.
    """
    y, p = _as_arrays(y_true, y_score)
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(p, kind="mergesort")
    ranks = np.empty(len(p), dtype=float)
    ranks[order] = np.arange(1, len(p) + 1)
    # average ranks within tied score groups
    sorted_p = p[order]
    start = 0
    for i in range(1, len(sorted_p) + 1):
        if i == len(sorted_p) or sorted_p[i] != sorted_p[start]:
            if i - start > 1:
                ranks[order[start:i]] = ranks[order[start:i]].mean()
            start = i
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(y_true, y_score) -> float:
    """Area under precision-recall, computed as the step-wise sum sklearn uses."""
    y, p = _as_arrays(y_true, y_score)
    if (y == 1).sum() == 0:
        return float("nan")
    order = np.argsort(-p, kind="mergesort")
    y = y[order]
    tp = np.cumsum(y)
    precision = tp / np.arange(1, len(y) + 1)
    return float((precision * y).sum() / (y == 1).sum())


def brier_score(y_true, y_score) -> float:
    y, p = _as_arrays(y_true, y_score)
    return float(np.mean((p - y) ** 2))


def expected_calibration_error(y_true, y_score, bins: int = 10) -> float:
    """Mean |confidence - accuracy| over equal-width probability bins."""
    y, p = _as_arrays(y_true, y_score)
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
        if not mask.any():
            continue
        total += mask.mean() * abs(p[mask].mean() - y[mask].mean())
    return float(total)


def bootstrap_ci(
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    y_true,
    y_score,
    n: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float]:
    """Percentile bootstrap CI for any of the metrics above."""
    y, p = _as_arrays(y_true, y_score)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        value = metric_fn(y[idx], p[idx])
        if not np.isnan(value):
            values.append(value)
    if not values:
        return float("nan"), float("nan")
    return (float(np.percentile(values, 100 * alpha / 2)),
            float(np.percentile(values, 100 * (1 - alpha / 2))))


@dataclass
class ClassificationReport:
    n: int
    prevalence: float
    accuracy: float
    balanced_accuracy: float
    roc_auc: float
    average_precision: float
    macro_f1: float
    brier: float
    ece: float
    confusion: list

    def to_dict(self) -> dict:
        return asdict(self)

    def __str__(self) -> str:
        return (f"n={self.n} prev={self.prevalence:.3f}  AUC={self.roc_auc:.4f}  "
                f"bal_acc={self.balanced_accuracy:.4f}  acc={self.accuracy:.4f}  "
                f"macroF1={self.macro_f1:.4f}")


def evaluate(y_true, y_score, threshold: float = 0.5) -> ClassificationReport:
    """Full metric set from probabilities. `y_score` is P(made)."""
    y, p = _as_arrays(y_true, y_score)
    pred = (p >= threshold).astype(int)
    return ClassificationReport(
        n=len(y),
        prevalence=float(y.mean()),
        accuracy=float((pred == y).mean()),
        balanced_accuracy=balanced_accuracy(y, pred),
        roc_auc=roc_auc(y, p),
        average_precision=average_precision(y, p),
        macro_f1=precision_recall_f1(y, pred)["macro_f1"],
        brier=brier_score(y, p),
        ece=expected_calibration_error(y, p),
        confusion=confusion_matrix(y, pred).tolist(),
    )


def stratified_report(
    y_true, y_score, strata: Sequence, threshold: float = 0.5
) -> Dict[str, ClassificationReport]:
    """Metrics per stratum.

    Used with the clip-ID region as the stratum: a model exploiting the ID shortcut shows a
    large gap between regions, so this is a permanent, free confound detector.
    """
    y, p = _as_arrays(y_true, y_score)
    strata = np.asarray(strata).ravel()
    return {str(value): evaluate(y[strata == value], p[strata == value], threshold)
            for value in sorted(set(strata.tolist()))}


def paired_delta(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float, str]:
    """(mean difference, t statistic, "wins/n") for two per-seed score lists.

    `a - b`, paired by position, so both lists must come from the same seeds in the same
    order. Lifted out of `scripts/vit_campaign.py` because CLAUDE.md makes this the
    required comparison method for the whole project.
    """
    if len(a) != len(b):
        raise ValueError(f"paired comparison needs equal lengths, got {len(a)} and {len(b)}")
    if not a:
        raise ValueError("no scores to compare")
    diffs = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    mean = float(diffs.mean())
    if len(diffs) < 2:
        return mean, float("nan"), f"{int((diffs > 0).sum())}/{len(diffs)}"
    sd = float(diffs.std(ddof=1))
    t = float("inf") if sd == 0 else mean / (sd / np.sqrt(len(diffs)))
    if sd == 0 and mean == 0:
        t = 0.0
    return mean, t, f"{int((diffs > 0).sum())}/{len(diffs)}"


def format_comparison(name_a: str, a: Sequence[float], name_b: str, b: Sequence[float]) -> str:
    mean, t, wins = paired_delta(a, b)
    verdict = "" if abs(mean) >= 0.015 else "   (inside seed noise ~1.5pts)"
    return (f"{name_a} {np.mean(a):.4f} vs {name_b} {np.mean(b):.4f}  "
            f"delta {mean:+.4f} (t={t:.1f}, {wins}){verdict}")
