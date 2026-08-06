"""Random-search hyperparameter optimization for the shot classifier.

Random search rather than grid: with 6+ hyperparameters a grid explodes
combinatorially while spending most of its budget varying dimensions the model
doesn't care about, whereas random search covers each dimension's range
independently for the same number of trials. Plain Python, no Optuna -- matching
this project's "no extra framework" convention, and the search space is small
enough that the bookkeeping is a few dozen lines.

This is only practical because embeddings are cached
(`bed.data_prep.build_embeddings`): a trial trains the LSTM head alone, in seconds,
with no CNN forward pass per epoch.

**Every trial uses the same grouped split.** Tuning on a leaky split would select
whichever configuration memorizes duplicate clips best -- actively worse than not
tuning. See `bed.training.common.group_by_id_proximity`.
"""
from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class SearchSpace:
    """Per-hyperparameter candidate values, sampled independently per trial."""

    hidden_dim: List[int] = field(default_factory=lambda: [64, 128, 256])
    num_layers: List[int] = field(default_factory=lambda: [1, 2, 4])
    dropout: List[float] = field(default_factory=lambda: [0.1, 0.3, 0.5])
    pooling: List[str] = field(default_factory=lambda: ["last", "mean", "max", "attn"])
    lr: List[float] = field(default_factory=lambda: [3e-4, 1e-3, 3e-3])
    weight_decay: List[float] = field(default_factory=lambda: [0.0, 1e-4, 1e-3])
    batch_size: List[int] = field(default_factory=lambda: [16, 32, 64])
    label_smoothing: List[float] = field(default_factory=lambda: [0.0, 0.05, 0.1])

    def sample(self, rng: random.Random) -> Dict[str, Any]:
        return {name: rng.choice(values) for name, values in vars(self).items()}

    def size(self) -> int:
        total = 1
        for values in vars(self).values():
            total *= len(values)
        return total


def random_search(
    train_fn: Callable[..., Dict[str, Any]],
    num_trials: int = 30,
    space: Optional[SearchSpace] = None,
    seed: int = 42,
    output_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Run `num_trials` random configurations, best validation accuracy wins.

    `train_fn(**params, trial_dir=...)` must return a dict containing
    `best_val_acc`. Results are written after every trial, so an interrupted search
    still leaves a usable leaderboard.
    """
    space = space or SearchSpace()
    rng = random.Random(seed)
    output_dir = Path(output_dir) if output_dir else None
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(
        "random search: %d trials over a space of %d combinations", num_trials, space.size()
    )

    results: List[Dict[str, Any]] = []
    seen: set = set()

    for trial in range(1, num_trials + 1):
        params = space.sample(rng)

        # cheap de-duplication; the space is large enough that collisions are rare,
        # but re-running an identical config wastes a trial for no information
        key = tuple(sorted(params.items()))
        attempts = 0
        while key in seen and attempts < 20:
            params = space.sample(rng)
            key = tuple(sorted(params.items()))
            attempts += 1
        seen.add(key)

        trial_dir = output_dir / f"trial_{trial:03d}" if output_dir else None
        try:
            outcome = train_fn(trial_dir=trial_dir, **params)
            record = {"trial": trial, "params": params, **{k: v for k, v in outcome.items() if k != "history"}}
        except Exception as exc:  # noqa: BLE001 - a bad config must not end the search
            logger.warning("trial %d failed (%s): %s", trial, type(exc).__name__, exc)
            record = {"trial": trial, "params": params, "best_val_acc": float("nan"), "error": str(exc)}

        results.append(record)
        accuracy = record.get("best_val_acc", float("nan"))
        best_so_far = max((r.get("best_val_acc") or 0) for r in results)
        logger.info(
            "trial %d/%d val_acc=%.4f (best %.4f) %s",
            trial, num_trials, accuracy, best_so_far, _format(params),
        )

        if output_dir:
            with open(output_dir / "results.json", "w") as f:
                json.dump(results, f, indent=2)

    return sorted(results, key=lambda r: r.get("best_val_acc") or -1, reverse=True)


def _format(params: Dict[str, Any]) -> str:
    return " ".join(f"{k}={v}" for k, v in sorted(params.items()))


def summarize(results: List[Dict[str, Any]], top_n: int = 10) -> str:
    ranked = sorted(results, key=lambda r: r.get("best_val_acc") or -1, reverse=True)
    lines = [f"{'rank':>4} {'val_acc':>8}  params", "-" * 100]
    for rank, record in enumerate(ranked[:top_n], 1):
        accuracy = record.get("best_val_acc")
        shown = f"{accuracy:.4f}" if accuracy is not None else "   n/a"
        lines.append(f"{rank:>4} {shown:>8}  {_format(record['params'])}")
    return "\n".join(lines)
