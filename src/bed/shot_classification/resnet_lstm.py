"""ResNet-18 + bidirectional LSTM shot classifier.

Ported from `bed_pipeline/pipeline.py`'s `ShotDetectorResNetLSTM` -- the model
architecture actually used by the currently-deployed checkpoint
(`shot_detection_models/resnet_lstm_shot_new.pt`, val_acc ~0.854, config:
hidden_dim=128, num_layers=4, pooling="last").

This port fixes one latent bug found while reading the original `run_windows()`:
it manually re-derived the LSTM's classification path (`lstm_out[:, -1, :]` ->
classifier) instead of calling the model's own pooling logic, which meant any
checkpoint configured with pooling other than "last" (mean/max/attn/mil) would
have been classified incorrectly. This port always routes through
`model._pool()`/the MIL branch, matching `ShotDetectorResNetLSTM.forward()`. The
currently-deployed checkpoint uses pooling="last", so this fix does not change its
output -- it only matters for other checkpoints trained with different pooling.
"""
from __future__ import annotations

import math
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
from torchvision import models

from bed.common.config import resolve_device
from bed.common.detections import Detection
from bed.common.registry import ModelRegistry
from bed.data_prep.embeddings import crop_ball_context, preprocess_crop, sample_to_length
from bed.shot_classification.base import ShotResult


def pool_lstm_output(h: torch.Tensor, pooling: str) -> torch.Tensor:
    """Collapse (B, T, D) LSTM output to (B, D) using the named pooling mode."""
    if pooling == "last":
        return h[:, -1, :]
    if pooling == "mean":
        return h.mean(dim=1)
    if pooling == "max":
        return h.max(dim=1).values
    if pooling == "attn":
        q = h[:, -1, :]
        d = h.shape[-1]
        scores = torch.einsum("btd,bd->bt", h, q) / math.sqrt(max(d, 1))
        return torch.einsum("btd,bt->bd", h, torch.softmax(scores, dim=1))
    raise ValueError(f"Unknown pooling '{pooling}'. Choose from last|mean|max|attn|mil.")


def classify_lstm_output(
    lstm_out: torch.Tensor,
    pooling: str,
    classifier: nn.Module,
    time_classifier: nn.Module,
) -> torch.Tensor:
    """Turn (B, T, 2*hidden) LSTM output into (B, num_classes) logits.

    A free function rather than a method so the embedding-only training model
    (`bed.training.train_resnet_lstm.LSTMOverEmbeddings`) can share this exact logic
    without holding a reference to a full `ShotDetectorResNetLSTM` -- doing that
    would register the frozen ResNet as a submodule and bloat every saved checkpoint
    with a duplicate copy of it.
    """
    if pooling == "mil":
        probs_t = torch.softmax(time_classifier(lstm_out), dim=-1)
        p1 = probs_t[..., 1].max(dim=1).values
        probs = torch.stack([1.0 - p1, p1], dim=-1).clamp(min=1e-8, max=1.0)
        return torch.log(probs)
    return classifier(pool_lstm_output(lstm_out, pooling))


class ShotDetectorResNetLSTM(nn.Module):
    """ResNet-18 + bidirectional LSTM shot detector with selectable pooling."""

    def __init__(
        self,
        hidden_dim: int = 128,
        num_layers: int = 1,
        num_classes: int = 2,
        dropout: float = 0.3,
        pooling: str = "last",  # last|mean|max|attn|mil
        input_dropout: Optional[float] = None,
    ):
        super().__init__()
        resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.resnet = nn.Sequential(*list(resnet.children())[:-1])  # (B, 512, 1, 1)
        self.resnet_features = 512
        self.pooling = pooling
        self.input_dropout = nn.Dropout(dropout if input_dropout is None else float(input_dropout))

        self.lstm = nn.LSTM(
            input_size=self.resnet_features,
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
        self.time_classifier = nn.Linear(2 * hidden_dim, num_classes)  # per-timestep logits, for MIL pooling

    def _pool(self, h: torch.Tensor) -> torch.Tensor:
        return pool_lstm_output(h, self.pooling)

    def _classify_lstm_out(self, lstm_out: torch.Tensor) -> torch.Tensor:
        return classify_lstm_output(lstm_out, self.pooling, self.classifier, self.time_classifier)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, 3, H, W) -> logits: (B, num_classes)."""
        b, t, c, h, w = x.shape
        feats = self.resnet(x.view(b * t, c, h, w)).view(b, t, -1)  # (B, T, 512)
        feats = self.input_dropout(feats)
        lstm_out, _ = self.lstm(feats)
        return self._classify_lstm_out(lstm_out)


class ResNetLSTMShotClassifier:
    """Loads a trained `ShotDetectorResNetLSTM` checkpoint and classifies windows of
    per-frame embeddings. Also exposes `embed()` so callers (e.g. the windowed-DP
    ball tracker, which gates transitions on appearance similarity) can reuse this
    exact checkpoint's ResNet weights rather than a separately-initialized one --
    the original prototype's ball tracker deliberately reused the shot classifier's
    own ResNet for this reason, since a fine-tuned checkpoint's ResNet weights can
    differ from stock ImageNet weights.
    """

    def __init__(self, version: str = "latest", device: Optional[str] = None):
        entry = ModelRegistry().get("shot_classification", "resnet_lstm", version)
        if entry.path is None or not entry.path.exists():
            raise FileNotFoundError(f"ResNet-LSTM shot classifier weights not found: {entry.path}")

        self.device = torch.device(resolve_device(device))
        checkpoint = torch.load(entry.path, map_location=self.device, weights_only=False)
        config = checkpoint.get("config", {}) or {}
        self.target_frames = config.get("target_frames", 150)

        self.model = ShotDetectorResNetLSTM(
            hidden_dim=config.get("hidden_dim", 128),
            num_layers=config.get("num_layers", 1),
            num_classes=config.get("num_classes", 2),
            dropout=config.get("dropout", 0.3),
            pooling=config.get("pooling", "last"),
            input_dropout=config.get("input_dropout"),
        )
        # strict=False: older checkpoints (including the currently-deployed one)
        # predate the `time_classifier` head added for MIL pooling and simply don't
        # have those keys -- harmless to leave randomly-initialized since it's unused
        # unless pooling="mil". The original prototype's equivalent loader used a
        # strict load here, which would crash on this exact checkpoint.
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def embed(self, frame: np.ndarray, detection: Optional[Detection] = None) -> np.ndarray:
        """Crop around `detection` (or frame center) and return this model's own
        512-D ResNet embedding for it."""
        crop = crop_ball_context(frame, detection)
        tensor = preprocess_crop(crop).unsqueeze(0).to(self.device)
        feat = self.model.resnet(tensor)  # (1, 512, 1, 1)
        return feat.view(-1).cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def classify_from_embeddings(
        self,
        embeddings: List[np.ndarray],
        fps: float,
        window_sec: float = 6.0,
        stride_sec: float = 2.0,
        threshold: float = 0.5,
    ) -> List[ShotResult]:
        window_frames = max(1, int(window_sec * fps))
        stride_frames = max(1, int(stride_sec * fps))
        total = len(embeddings)

        windows = []
        start = 0
        while start < total:
            end = min(total, start + window_frames)
            windows.append((start, end))
            start += stride_frames

        results: List[ShotResult] = []
        for start_idx, end_idx in windows:
            resampled = sample_to_length(embeddings[start_idx:end_idx], self.target_frames)
            feats = torch.from_numpy(resampled).unsqueeze(0).to(self.device)  # (1, T, 512)
            lstm_out, _ = self.model.lstm(feats)
            logits = self.model._classify_lstm_out(lstm_out)
            prob = torch.softmax(logits, dim=1)[0, 1].item() if self.model.pooling != "mil" else torch.exp(logits)[0, 1].item()
            results.append(
                ShotResult(
                    start_frame=int(start_idx),
                    end_frame=int(end_idx - 1),
                    start_time=start_idx / fps,
                    end_time=end_idx / fps,
                    shot_prob=prob,
                    is_shot=prob >= threshold,
                )
            )
        return results
