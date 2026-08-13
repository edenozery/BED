"""Train the temporal head of the ViT-temporal shot classifier over cached features.

The ViT backbone is frozen and its output cached by `bed.data_prep.vit_features`, so
this trains only the temporal transformer and attention-pooled head -- seconds per
run rather than hours, which is what makes tuning practical.

Uses the same clip-ID-proximity grouped split as the ResNet-LSTM trainer, so the two
architectures are directly comparable: both frozen-backbone, both on the identical
split, both on the ball-centered crops.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from bed.shot_classification.vit_temporal import TemporalAttnPool
from bed.training.common import TrainingConfig, fit, group_by_id_proximity, group_shuffle_split

logger = logging.getLogger(__name__)


class FeatureSequenceDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        self.features = features.astype(np.float32)
        self.labels = labels.astype(np.int64)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return torch.from_numpy(self.features[idx]), int(self.labels[idx])


class TemporalTransformerHead(nn.Module):
    """Temporal transformer + learned-query attention pooling over frozen features.

    This is `ViTTemporal` with the ViT stripped out, since the backbone's output is
    precomputed. Submodules keep the same names (`temporal_pos`, `clip_cls`,
    `temporal_encoder`, `pool`, `head`) so a checkpoint trained here maps onto the
    full inference model without remapping keys.

    Outputs 2 logits rather than the single logit the original used, so the shared
    training loop's cross-entropy path applies unchanged and the result is directly
    comparable with the ResNet-LSTM numbers.
    """

    def __init__(
        self,
        feature_dim: int,
        d_model: Optional[int] = None,
        nhead: int = 8,
        num_layers: int = 4,
        max_T: int = 360,
        dropout: float = 0.1,
        num_classes: int = 2,
        add_clip_cls: bool = True,
    ):
        super().__init__()
        d_model = d_model or feature_dim
        self.project = nn.Identity() if d_model == feature_dim else nn.Linear(feature_dim, d_model)

        self.temporal_pos = nn.Parameter(torch.zeros(1, max_T, d_model))
        self.clip_cls = nn.Parameter(torch.zeros(1, 1, d_model)) if add_clip_cls else None
        nn.init.trunc_normal_(self.temporal_pos, std=0.02)
        if self.clip_cls is not None:
            nn.init.trunc_normal_(self.clip_cls, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=4 * d_model, dropout=dropout,
            batch_first=True, activation="gelu", norm_first=True,
        )
        # enable_nested_tensor=False: with norm_first=True PyTorch disables the
        # nested-tensor fast path anyway, and leaving it on crashes MPS with an
        # "MPSNDArray ... buffer is not large enough" assertion.
        self.temporal_encoder = nn.TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.pool = TemporalAttnPool(d_model, n_heads=nhead, dropout=dropout)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, feature_dim) -> logits (B, num_classes)."""
        b, t, _ = x.shape
        if t > self.temporal_pos.shape[1]:
            raise ValueError(f"T={t} exceeds max_T={self.temporal_pos.shape[1]}")

        e = self.project(x) + self.temporal_pos[:, :t, :]
        tokens = e if self.clip_cls is None else torch.cat([self.clip_cls.expand(b, -1, -1), e], dim=1)
        z = self.temporal_encoder(tokens)
        frame_tokens = z[:, 1:, :] if self.clip_cls is not None else z
        clip_vec, _weights = self.pool(frame_tokens)
        return self.head(clip_vec)


def load_feature_cache(cache_dir: Path, labels_file: str = "labels.csv"):
    """Load a cached feature set and its labels.

    `labels_file` selects which label column to read. The shot/no-shot caches under
    `data/processed/` cover exactly the made/missed clip pool, so
    `bed.data_prep.made_missed` writes a second `labels_made_missed.csv` beside the
    original rather than overwriting it -- the same cache then serves both tasks.
    """
    cache_dir = Path(cache_dir)
    rows = (cache_dir / labels_file).read_text().splitlines()[1:]
    features, labels, paths = [], [], []
    for row in rows:
        if not row.strip():
            continue
        dirname, stem, label = row.split(",")
        path = cache_dir / dirname / f"{stem}.npy"
        if not path.exists():
            continue
        features.append(np.load(path))
        labels.append(int(label))
        paths.append(Path(dirname) / f"{stem}.mp4")
    if not features:
        raise RuntimeError(f"no cached features under {cache_dir}")
    return np.stack(features), np.asarray(labels, dtype=np.int64), paths


def train_vit_temporal(
    cache_dir: Path,
    output_dir: Path,
    config: Optional[TrainingConfig] = None,
    d_model: Optional[int] = None,
    nhead: int = 8,
    num_layers: int = 4,
    dropout: float = 0.1,
    group_max_gap: int = 5,
    device: Optional[str] = None,
    verbose: bool = True,
    labels_file: str = "labels.csv",
) -> Dict[str, Any]:
    config = config or TrainingConfig(epochs=30, batch_size=32, lr=1e-4)

    features, labels, paths = load_feature_cache(Path(cache_dir), labels_file=labels_file)
    feature_dim = features.shape[-1]

    groups = group_by_id_proximity(paths, max_gap=group_max_gap)
    indices = list(range(len(labels)))
    train_idx, val_idx = group_shuffle_split(indices, groups, config.val_split, seed=config.seed)

    if verbose:
        positives = int((labels == 1).sum())
        logger.info("%d clips (%d shot / %d no_shot), %d-D features, %d groups -> %d train / %d val",
                    len(labels), positives, len(labels) - positives, feature_dim,
                    len(set(groups)), len(train_idx), len(val_idx))

    model = TemporalTransformerHead(
        feature_dim=feature_dim, d_model=d_model, nhead=nhead,
        num_layers=num_layers, dropout=dropout, max_T=max(360, features.shape[1]),
    )
    config.model_config = {
        "arch": "vit_temporal",
        "feature_dim": feature_dim,
        "d_model": d_model or feature_dim,
        "nhead": nhead,
        "num_temporal_layers": num_layers,
        "dropout": dropout,
        "num_classes": 2,
        "target_frames": features.shape[1],
        "trained_on_cached_features": True,
        "group_max_gap": group_max_gap,
    }

    result = fit(
        model,
        FeatureSequenceDataset(features[train_idx], labels[train_idx]),
        FeatureSequenceDataset(features[val_idx], labels[val_idx]),
        config, Path(output_dir), device=device,
    )
    result.update(num_groups=len(set(groups)), num_train=len(train_idx), num_val=len(val_idx))
    return result
