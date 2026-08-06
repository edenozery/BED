"""Bidirectional LSTM over 5-D hoop-centric ball-trajectory features.

Ported from `training_scripts/train_shot_lstm.py` (and its
`basketball_tracking_linux` twin). This is the cheapest model in the project -- no
CNN, no pretrained backbone, ~100k parameters over a 5-D per-frame input -- and it
holds the best documented result in the whole repo: val_acc 0.928 / F1 0.938 on
shot-vs-no-shot, beating every image-based architecture the prototype tried.

Its features come from `bed.data_prep.hoop_features`, not from image crops, so
unlike the other backends it takes no ResNet embeddings and cannot reuse
`crop_ball_context`. `classify_from_embeddings` therefore expects (T, 5) trajectory
features; passing it 512-D ResNet embeddings raises rather than silently producing
nonsense, since both are just "a sequence of vectors" and the mistake is easy to make.

The training dataset this was originally fit on
(`datasets/shot_vs_noshot_clips/hoop_centric_features/`) is not on disk; see
`bed.data_prep.hoop_features` and `bed build-dataset hoop-features` to regenerate it.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from bed.common.config import resolve_device
from bed.common.registry import ModelRegistry
from bed.data_prep.hoop_features import FEATURE_DIM, resample_features
from bed.shot_classification.base import ShotResult


class TrajectoryLSTM(nn.Module):
    """BiLSTM over per-frame trajectory features, classified from the last timestep."""

    def __init__(
        self,
        input_dim: int = FEATURE_DIM,
        hidden_dim: int = 64,
        num_layers: int = 1,
        num_classes: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(
            nn.Linear(2 * hidden_dim, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, input_dim) -> logits: (B, num_classes)."""
        out, _ = self.lstm(x)
        return self.classifier(out[:, -1, :])


class TrajectoryLSTMShotClassifier:
    def __init__(self, version: str = "latest", device: Optional[str] = None, target_frames: int = 150):
        entry = ModelRegistry().get("shot_classification", "trajectory_lstm", version)
        if entry.path is None or not entry.path.exists():
            raise FileNotFoundError(
                f"Trajectory-LSTM weights not available ({entry.path}). "
                "This backend's dataset and checkpoint were never on disk during the "
                "reorg -- regenerate features with `bed build-dataset hoop-features` "
                "and train with `bed train trajectory-lstm`."
            )

        self.device = torch.device(resolve_device(device))
        checkpoint = torch.load(entry.path, map_location=self.device, weights_only=False)
        config = checkpoint.get("config", {}) or {}
        self.target_frames = config.get("target_frames", target_frames)

        self.model = TrajectoryLSTM(
            input_dim=config.get("input_dim", FEATURE_DIM),
            hidden_dim=config.get("hidden_dim", 64),
            num_layers=config.get("num_layers", 1),
            num_classes=config.get("num_classes", 2),
            dropout=config.get("dropout", 0.3),
        )
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def classify_from_embeddings(
        self,
        embeddings: Sequence[np.ndarray],
        fps: float,
        window_sec: float = 6.0,
        stride_sec: float = 2.0,
        threshold: float = 0.5,
    ) -> List[ShotResult]:
        """`embeddings` must be per-frame (5,) hoop-centric features, not ResNet embeddings."""
        if embeddings and np.asarray(embeddings[0]).shape[-1] != FEATURE_DIM:
            raise ValueError(
                f"trajectory_lstm expects {FEATURE_DIM}-D hoop-centric features per frame "
                f"(see bed.data_prep.hoop_features), got {np.asarray(embeddings[0]).shape[-1]}-D. "
                "This backend does not consume ResNet embeddings."
            )

        window_frames = max(1, int(window_sec * fps))
        stride_frames = max(1, int(stride_sec * fps))

        results: List[ShotResult] = []
        start = 0
        while start < len(embeddings):
            end = min(len(embeddings), start + window_frames)
            window = np.asarray(embeddings[start:end], dtype=np.float32)
            resampled = resample_features(window, self.target_frames)
            logits = self.model(torch.from_numpy(resampled).unsqueeze(0).to(self.device))
            prob = torch.softmax(logits, dim=1)[0, 1].item()
            results.append(
                ShotResult(
                    start_frame=start,
                    end_frame=end - 1,
                    start_time=start / fps,
                    end_time=end / fps,
                    shot_prob=prob,
                    is_shot=prob >= threshold,
                )
            )
            start += stride_frames
        return results
