"""ShotClassifier interface shared by every shot / made-missed classification backend.

The original prototype tried five different architectures over several months
(ResNet+LSTM, ViT-temporal, SlowFast, TimeSformer, trajectory-LSTM) with very
different input shapes (image crops, cached embeddings, raw ball-trajectory
features) and never settled on one winner (see configs/models_registry.yaml for
the documented metrics of each). This interface lets the pipeline orchestrator
swap between them via `shot_classification.registry` without hardcoding one.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Protocol


@dataclass
class ShotResult:
    start_frame: int
    end_frame: int
    start_time: float
    end_time: float
    shot_prob: float
    is_shot: bool


class ShotClassifier(Protocol):
    def classify_from_embeddings(
        self,
        embeddings: list,
        fps: float,
        window_sec: float,
        stride_sec: float,
        threshold: float,
    ) -> List[ShotResult]:
        """Slide fixed-size windows over a per-frame embedding/feature sequence and
        return a shot probability per window."""
        ...
