"""Phase 4 target: SlowFast (facebookresearch/pytorchvideo) made/missed classifier.

Ported architecture will come from `training_scripts/train_slowfast_made_missed.py`.
Operates on raw RGB rim-centric clips (no ball-location input, no ResNet embeddings)
-- a genuinely different input pipeline from the other backends, so this will need
its own rim-centric clip loader rather than reusing `data_prep.embeddings`.
Documented val_acc ~0.83-0.85 (one 64-frame run hit 0.92 at only 7 epochs, flagged as
possibly noisy in `configs/models_registry.yaml`, shot_classification.slowfast).
Not yet ported; this stub exists so `shot_classification.registry` can reference the
name before the real implementation lands.
"""
from __future__ import annotations

from typing import List, Optional

from bed.shot_classification.base import ShotResult


class SlowFastShotClassifier:
    def __init__(self, version: str = "latest", device: Optional[str] = None):
        raise NotImplementedError(
            "SlowFastShotClassifier is a Phase 4 target, not yet ported. "
            "See configs/models_registry.yaml (shot_classification.slowfast) for "
            "its documented metrics from the original prototype."
        )

    def classify_from_embeddings(
        self, embeddings: list, fps: float, window_sec: float, stride_sec: float, threshold: float
    ) -> List[ShotResult]:
        raise NotImplementedError
