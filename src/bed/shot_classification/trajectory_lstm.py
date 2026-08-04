"""Phase 4 target: plain LSTM over raw ball-trajectory features (no CNN).

Ported architecture will come from `training_scripts/train_shot_lstm.py`. Input is a
5-D per-frame hoop-relative feature (dx, dy, distance-to-hoop, vx, vy), not an image
crop -- the cheapest model in the original prototype and, by a wide margin, the one
with the best documented result (val_acc 0.928, F1 0.938; see configs/
models_registry.yaml, shot_classification.trajectory_lstm). Its training dataset
(datasets/shot_vs_noshot_clips/hoop_centric_features/) does not currently exist on
disk and must be regenerated via a ported `create_hoop_centric_features.py` (a
Phase 4 `data_prep` task) before this can be retrained/reproduced. Not yet ported;
this stub exists so `shot_classification.registry` can reference the name before the
real implementation lands.
"""
from __future__ import annotations

from typing import List, Optional

from bed.shot_classification.base import ShotResult


class TrajectoryLSTMShotClassifier:
    def __init__(self, version: str = "latest", device: Optional[str] = None):
        raise NotImplementedError(
            "TrajectoryLSTMShotClassifier is a Phase 4 target, not yet ported. "
            "See configs/models_registry.yaml (shot_classification.trajectory_lstm) "
            "for its documented metrics from the original prototype -- the best "
            "documented result in the whole repo."
        )

    def classify_from_embeddings(
        self, embeddings: list, fps: float, window_sec: float, stride_sec: float, threshold: float
    ) -> List[ShotResult]:
        raise NotImplementedError
