"""Phase 4 target: ViT backbone + temporal Transformer shot classifier.

Ported architecture will come from `training_scripts/train_vit.py` (final,
attention-pooling version) / `bed_pipeline/pipeline.py`'s `ViTTemporalShotClassifier`
+ `ViTTemporalShotClassifierLegacy`. Documented val_acc ~0.84 / F1 ~0.87 on
shot/no-shot -- see `configs/models_registry.yaml` (shot_classification.vit_temporal).
Not yet ported; this stub exists so `shot_classification.registry` can reference the
name before the real implementation lands.
"""
from __future__ import annotations

from typing import List, Optional

from bed.shot_classification.base import ShotResult


class ViTTemporalShotClassifier:
    def __init__(self, version: str = "latest", device: Optional[str] = None):
        raise NotImplementedError(
            "ViTTemporalShotClassifier is a Phase 4 target, not yet ported. "
            "See configs/models_registry.yaml (shot_classification.vit_temporal) for "
            "its documented metrics from the original prototype."
        )

    def classify_from_embeddings(
        self, embeddings: list, fps: float, window_sec: float, stride_sec: float, threshold: float
    ) -> List[ShotResult]:
        raise NotImplementedError
