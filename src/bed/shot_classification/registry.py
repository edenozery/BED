"""Name -> ShotClassifier backend lookup.

Lets the pipeline orchestrator select a shot-classification architecture by string
(from a config file or CLI flag) without unconditionally importing every backend
module -- some pull in heavy/optional dependencies (timm, pytorchvideo, transformers).
"""
from __future__ import annotations

from typing import Any


def get(name: str, **kwargs) -> Any:
    if name == "resnet_lstm":
        from bed.shot_classification.resnet_lstm import ResNetLSTMShotClassifier

        return ResNetLSTMShotClassifier(**kwargs)
    if name == "vit_temporal":
        from bed.shot_classification.vit_temporal import ViTTemporalShotClassifier

        return ViTTemporalShotClassifier(**kwargs)
    if name == "slowfast":
        from bed.shot_classification.slowfast import SlowFastShotClassifier

        return SlowFastShotClassifier(**kwargs)
    if name == "timesformer":
        from bed.shot_classification.timesformer import TimeSformerShotClassifier

        return TimeSformerShotClassifier(**kwargs)
    if name == "trajectory_lstm":
        from bed.shot_classification.trajectory_lstm import TrajectoryLSTMShotClassifier

        return TrajectoryLSTMShotClassifier(**kwargs)
    raise ValueError(
        f"Unknown shot classifier backend '{name}'. "
        "Choices: resnet_lstm (ported, Phase 2), vit_temporal | slowfast | timesformer | "
        "trajectory_lstm (Phase 4 targets, see configs/models_registry.yaml for their "
        "documented metrics from the original prototype)."
    )
