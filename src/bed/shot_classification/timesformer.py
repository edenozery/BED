"""TimeSformer video classifier for made-vs-missed shots.

Ported from `training_scripts/train_timesformer_made_missed.py`: HuggingFace's
`TimesformerForVideoClassification` (Kinetics-400 pretrained) with a fresh 2-class
head, over raw rim-centric clips.

**Flagged `overfit_flagged` in the registry.** Its recorded run reached train_acc
1.0 while val_acc capped at 0.80 with *rising* val loss, on a 300-clip dataset --
the classic small-data overfit signature. It's ported because it's a real data
point and the architecture may be worth revisiting with more data, not because it's
a recommended default.
"""
from __future__ import annotations

import logging
from typing import List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from bed.common.config import resolve_device
from bed.common.registry import ModelRegistry
from bed.shot_classification.base import ShotResult

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "facebook/timesformer-base-finetuned-k400"


def resize_temporal_embeddings(model, new_num_frames: int) -> bool:
    """Interpolate learned temporal position embeddings to a new clip length.

    Pretrained TimeSformer checkpoints are configured for 8 frames; training on 16
    or 32 otherwise fails on a shape mismatch. Linearly interpolating the temporal
    embedding along T adapts it instead of discarding the pretrained weights.
    """
    current = int(getattr(model.config, "num_frames", new_num_frames))
    if current == new_num_frames:
        return False

    embeddings = model.timesformer.embeddings
    time_embed = getattr(embeddings, "time_embeddings", None)
    if time_embed is None:
        logger.warning("no time_embeddings found; skipping temporal resize")
        return False

    with torch.no_grad():
        weight = time_embed.weight if hasattr(time_embed, "weight") else time_embed
        emb = weight.data if hasattr(weight, "data") else weight
        old_t, dim = emb.shape[-2], emb.shape[-1]
        if old_t == new_num_frames:
            return False
        resized = F.interpolate(
            emb.reshape(1, old_t, dim).permute(0, 2, 1),
            size=new_num_frames,
            mode="linear",
            align_corners=False,
        ).permute(0, 2, 1).reshape(new_num_frames, dim)
        if hasattr(time_embed, "weight"):
            time_embed.weight = nn.Parameter(resized)
        else:
            embeddings.time_embeddings = nn.Parameter(resized)

    model.config.num_frames = new_num_frames
    if hasattr(model, "timesformer") and hasattr(model.timesformer, "config"):
        model.timesformer.config.num_frames = new_num_frames
    logger.info("resized temporal embeddings %d -> %d frames", old_t, new_num_frames)
    return True


def load_timesformer(
    model_name: str = DEFAULT_MODEL,
    num_frames: int = 8,
    num_classes: int = 2,
    pretrained: bool = True,
) -> nn.Module:
    from transformers import TimesformerConfig, TimesformerForVideoClassification

    if pretrained:
        model = TimesformerForVideoClassification.from_pretrained(
            model_name, num_labels=num_classes, ignore_mismatched_sizes=True
        )
    else:
        config = TimesformerConfig(num_frames=num_frames, num_labels=num_classes)
        model = TimesformerForVideoClassification(config)
    resize_temporal_embeddings(model, num_frames)
    return model


class TimeSformerWrapper(nn.Module):
    """Unwraps HuggingFace's `ModelOutput` so the shared training loop sees plain logits."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, 3, H, W) -> logits (B, num_classes)."""
        return self.model(pixel_values=x).logits


class TimeSformerShotClassifier:
    def __init__(self, version: str = "latest", device: Optional[str] = None):
        entry = ModelRegistry().get("shot_classification", "timesformer", version)
        if entry.path is None or not entry.path.exists():
            raise FileNotFoundError(
                f"TimeSformer weights not available ({entry.path}). Train with "
                "`bed train timesformer` -- but note this backend is flagged "
                "overfit_flagged in the registry."
            )
        self.device = torch.device(resolve_device(device))
        checkpoint = torch.load(entry.path, map_location=self.device, weights_only=False)
        config = checkpoint.get("config", {}) or {}
        self.num_frames = config.get("num_frames", 8)

        model = load_timesformer(
            config.get("model_name", DEFAULT_MODEL),
            num_frames=self.num_frames,
            num_classes=config.get("num_classes", 2),
            pretrained=False,
        )
        self.model = TimeSformerWrapper(model)
        self.model.load_state_dict(checkpoint.get("model_state_dict", checkpoint), strict=False)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def classify_clip(self, clip: torch.Tensor, threshold: float = 0.5) -> float:
        """clip: (T, 3, H, W) rim-centric frames -> probability of the positive class."""
        logits = self.model(clip.unsqueeze(0).to(self.device))
        return torch.softmax(logits, dim=1)[0, 1].item()

    def classify_from_embeddings(
        self,
        embeddings: Sequence[np.ndarray],
        fps: float,
        window_sec: float = 6.0,
        stride_sec: float = 2.0,
        threshold: float = 0.5,
    ) -> List[ShotResult]:
        raise NotImplementedError(
            "timesformer classifies raw rim-centric video clips, not embeddings. "
            "Use classify_clip() with a (T, 3, H, W) tensor from bed.data_prep.rim_centric."
        )
