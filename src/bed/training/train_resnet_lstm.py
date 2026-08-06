"""Train the ResNet-LSTM shot classifier over cached embeddings.

The ResNet is frozen and its output cached by `bed.data_prep.build_embeddings`, so
this trains only the BiLSTM and classifier head. That makes a run take seconds
rather than hours, which is what makes hyperparameter search feasible
(`bed.training.hpo`).

The split is grouped by clip-ID proximity, not by filename. That distinction is the
whole point: filenames here carry no play identifier, so the prototype's "grouped"
split silently degenerated into a random one, letting near-duplicate windows of the
same play land on both sides and inflating validation accuracy.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from bed.data_prep.build_embeddings import EMBEDDING_DIM, load_embedding_cache
from bed.shot_classification.resnet_lstm import classify_lstm_output
from bed.training.common import TrainingConfig, fit, group_by_id_proximity, group_shuffle_split

logger = logging.getLogger(__name__)


class EmbeddingSequenceDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        self.features = features.astype(np.float32)
        self.labels = labels.astype(np.int64)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return torch.from_numpy(self.features[idx]), int(self.labels[idx])


class LSTMOverEmbeddings(nn.Module):
    """The LSTM half of `ShotDetectorResNetLSTM`, fed precomputed embeddings.

    Submodules are named exactly as in `ShotDetectorResNetLSTM` (`lstm.*`,
    `classifier.*`, `time_classifier.*`), so a checkpoint saved here loads straight
    into the full inference model under `strict=False` -- the only absent keys are
    the frozen ResNet's, which the inference model rebuilds from ImageNet weights
    anyway.

    It deliberately does *not* hold a `ShotDetectorResNetLSTM` instance to reuse its
    classification logic: doing so registers the frozen ResNet as a submodule, and
    every saved checkpoint then carries a redundant copy of it (134 extra keys, all
    stock ImageNet weights). The shared logic lives in
    `bed.shot_classification.resnet_lstm.classify_lstm_output` instead.
    """

    def __init__(
        self,
        hidden_dim: int = 128,
        num_layers: int = 1,
        num_classes: int = 2,
        dropout: float = 0.3,
        pooling: str = "last",
        input_dropout: Optional[float] = None,
    ):
        super().__init__()
        self.pooling = pooling
        self.input_dropout = nn.Dropout(dropout if input_dropout is None else float(input_dropout))
        self.lstm = nn.LSTM(
            input_size=EMBEDDING_DIM,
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
        self.time_classifier = nn.Linear(2 * hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, 512) -> logits (B, num_classes)."""
        out, _ = self.lstm(self.input_dropout(x))
        return classify_lstm_output(out, self.pooling, self.classifier, self.time_classifier)


def train_resnet_lstm(
    cache_dir: Path,
    output_dir: Path,
    config: Optional[TrainingConfig] = None,
    hidden_dim: int = 128,
    num_layers: int = 4,
    dropout: float = 0.3,
    pooling: str = "last",
    group_max_gap: int = 5,
    device: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    config = config or TrainingConfig(epochs=40, batch_size=32, lr=1e-3)

    features, labels, paths = load_embedding_cache(Path(cache_dir))
    if features.shape[-1] != EMBEDDING_DIM:
        raise ValueError(f"expected {EMBEDDING_DIM}-D embeddings, got {features.shape[-1]}-D")

    groups = group_by_id_proximity(paths, max_gap=group_max_gap)
    indices = list(range(len(labels)))
    train_idx, val_idx = group_shuffle_split(indices, groups, config.val_split, seed=config.seed)

    if verbose:
        positives = int((labels == 1).sum())
        logger.info(
            "%d clips (%d shot / %d no_shot) in %d groups -> %d train / %d val",
            len(labels), positives, len(labels) - positives, len(set(groups)),
            len(train_idx), len(val_idx),
        )

    model = LSTMOverEmbeddings(
        hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout, pooling=pooling
    )
    config.model_config = {
        "arch": "resnet_lstm",
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "dropout": dropout,
        "pooling": pooling,
        "num_classes": 2,
        "target_frames": features.shape[1],
        "trained_on_cached_embeddings": True,
        "group_max_gap": group_max_gap,
    }

    result = fit(
        model,
        EmbeddingSequenceDataset(features[train_idx], labels[train_idx]),
        EmbeddingSequenceDataset(features[val_idx], labels[val_idx]),
        config,
        Path(output_dir),
        device=device,
    )
    result["num_groups"] = len(set(groups))
    result["num_train"] = len(train_idx)
    result["num_val"] = len(val_idx)
    return result
