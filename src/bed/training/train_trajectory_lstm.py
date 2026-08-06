"""Train the trajectory-LSTM shot classifier on hoop-centric features."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from bed.data_prep.hoop_features import FEATURE_DIM, load_feature_dataset
from bed.shot_classification.trajectory_lstm import TrajectoryLSTM
from bed.training.common import TrainingConfig, fit, group_shuffle_split, infer_group_id

logger = logging.getLogger(__name__)


class TrajectoryFeatureDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        self.features = features.astype(np.float32)
        self.labels = labels.astype(np.int64)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        return torch.from_numpy(self.features[idx]), int(self.labels[idx])


def train_trajectory_lstm(
    dataset_path: Path,
    output_dir: Path,
    config: Optional[TrainingConfig] = None,
    hidden_dim: int = 64,
    num_layers: int = 1,
    dropout: float = 0.3,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Fit the trajectory LSTM on an .npz produced by `bed.data_prep.hoop_features`.

    Splits are grouped by clip name when the dataset carries one, so clips cut from
    the same source play can't straddle train/val -- they're near-duplicates, and
    letting them leak is the fastest way to a fake-looking accuracy.
    """
    config = config or TrainingConfig(epochs=40, batch_size=32, lr=1e-3)
    features, labels, clip_names = load_feature_dataset(Path(dataset_path))

    if features.shape[-1] != FEATURE_DIM:
        raise ValueError(f"expected {FEATURE_DIM}-D features, got {features.shape[-1]}-D")

    indices = list(range(len(labels)))
    if clip_names is not None:
        groups = [infer_group_id(Path(str(name))) for name in clip_names]
    else:
        logger.warning("dataset has no clip_names; falling back to an ungrouped split")
        groups = [str(i) for i in indices]

    train_idx, val_idx = group_shuffle_split(indices, groups, config.val_split, seed=config.seed)
    logger.info(
        "%d train / %d val clips over %d groups", len(train_idx), len(val_idx), len(set(groups))
    )

    model = TrajectoryLSTM(
        input_dim=FEATURE_DIM, hidden_dim=hidden_dim, num_layers=num_layers, dropout=dropout
    )
    config.model_config = {
        "input_dim": FEATURE_DIM,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "dropout": dropout,
        "num_classes": 2,
        "target_frames": features.shape[1],
        "arch": "trajectory_lstm",
    }

    return fit(
        model,
        TrajectoryFeatureDataset(features[train_idx], labels[train_idx]),
        TrajectoryFeatureDataset(features[val_idx], labels[val_idx]),
        config,
        Path(output_dir),
        device=device,
    )
