"""Temporal augmentation for cached feature sequences.

Every architecture tried on this dataset drives training accuracy to ~1.000 while
validation plateaus near 0.92 -- the models memorise 2766 clips easily. That is a
data-volume ceiling, and augmentation is the standard lever for it: the backbone is
frozen and its features cached, so image-space augmentation is impossible, but the
*temporal* axis is still free to perturb.

All of these operate on (T, D) cached sequences:

  temporal crop   take a contiguous sub-window and resample to T. A shot is still a
                  shot when it starts slightly earlier or later in the window, so
                  this is label-preserving and attacks the model's habit of keying
                  on absolute frame position.
  frame dropout   drop random frames and hold the previous one. Mimics the detector
                  losing the ball, which genuinely happens ~5% of frames in this
                  data, so it trains the model to tolerate it.
  feature noise   small Gaussian jitter, a mild smoothness prior.
  mixup           blend two sequences and their labels. The strongest regulariser
                  here because it creates genuinely new points rather than
                  perturbing existing ones, at the cost of soft targets.

Mixup needs a loss that accepts soft targets, so it is applied by a collate function
rather than per-sample, and pairs with `soft_target_cross_entropy`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


@dataclass
class AugmentConfig:
    temporal_crop: float = 0.0      # fraction of T to drop before resampling, e.g. 0.2
    frame_dropout: float = 0.0      # probability of replacing a frame with its predecessor
    feature_noise: float = 0.0      # std of Gaussian noise added to features
    mixup_alpha: float = 0.0        # Beta(a, a) mixing weight; 0 disables

    @property
    def any_per_sample(self) -> bool:
        return bool(self.temporal_crop or self.frame_dropout or self.feature_noise)


def _resample(x: np.ndarray, target: int) -> np.ndarray:
    idx = np.linspace(0, len(x) - 1, target).astype(int)
    return x[idx]


class AugmentedFeatureDataset(Dataset):
    """Wraps cached (N, T, D) features, augmenting only while training."""

    def __init__(self, features: np.ndarray, labels: np.ndarray,
                 config: Optional[AugmentConfig] = None, train: bool = True, seed: int = 0):
        self.features = features.astype(np.float32)
        self.labels = labels.astype(np.int64)
        self.config = config or AugmentConfig()
        self.train = train
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        x = self.features[idx]
        if self.train and self.config.any_per_sample:
            x = self._augment(x)
        return torch.from_numpy(np.ascontiguousarray(x)), int(self.labels[idx])

    def _augment(self, x: np.ndarray) -> np.ndarray:
        cfg, rng, t = self.config, self._rng, len(x)

        if cfg.temporal_crop > 0:
            keep = max(4, int(round(t * (1.0 - rng.uniform(0, cfg.temporal_crop)))))
            start = rng.integers(0, t - keep + 1)
            x = _resample(x[start:start + keep], t)

        if cfg.frame_dropout > 0:
            x = x.copy()
            drop = rng.random(t) < cfg.frame_dropout
            drop[0] = False  # nothing to hold from at the start
            for i in np.flatnonzero(drop):
                x[i] = x[i - 1]

        if cfg.feature_noise > 0:
            x = x + rng.normal(0, cfg.feature_noise, x.shape).astype(np.float32)

        return x


def mixup_collate(alpha: float, num_classes: int = 2):
    """Collate that blends pairs within a batch, returning soft targets."""

    def collate(batch):
        xs = torch.stack([b[0] for b in batch])
        ys = torch.tensor([b[1] for b in batch], dtype=torch.long)
        targets = F.one_hot(ys, num_classes).float()

        if alpha <= 0:
            return xs, targets

        lam = float(np.random.beta(alpha, alpha))
        perm = torch.randperm(xs.size(0))
        return lam * xs + (1 - lam) * xs[perm], lam * targets + (1 - lam) * targets[perm]

    return collate


def soft_target_cross_entropy(logits: torch.Tensor, targets: torch.Tensor,
                              label_smoothing: float = 0.0) -> torch.Tensor:
    """Cross-entropy against soft targets, so mixup's blended labels work.

    Falls back to the hard-label path when given class indices, letting the same
    training loop handle both augmented and plain batches.
    """
    if targets.ndim == 1:
        return F.cross_entropy(logits, targets, label_smoothing=label_smoothing)
    if label_smoothing:
        targets = targets * (1 - label_smoothing) + label_smoothing / targets.size(-1)
    return -(targets * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()
