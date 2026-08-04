"""Phase 4 target: HuggingFace TimeSformer made/missed classifier.

Ported architecture will come from `training_scripts/train_timesformer_made_missed.py`.
Flagged `overfit_flagged` in `configs/models_registry.yaml` (shot_classification.
timesformer) -- train_acc reached 1.0 on a 300-clip dataset while val_acc capped at
0.80 with rising val_loss, a clear overfitting signature. Kept as a real data point,
not archived, but not a recommended default. Not yet ported; this stub exists so
`shot_classification.registry` can reference the name before the real implementation
lands.
"""
from __future__ import annotations

from typing import List, Optional

from bed.shot_classification.base import ShotResult


class TimeSformerShotClassifier:
    def __init__(self, version: str = "latest", device: Optional[str] = None):
        raise NotImplementedError(
            "TimeSformerShotClassifier is a Phase 4 target, not yet ported. "
            "See configs/models_registry.yaml (shot_classification.timesformer) for "
            "its documented metrics from the original prototype (overfit_flagged)."
        )

    def classify_from_embeddings(
        self, embeddings: list, fps: float, window_sec: float, stride_sec: float, threshold: float
    ) -> List[ShotResult]:
        raise NotImplementedError
