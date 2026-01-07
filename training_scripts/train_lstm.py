#!/usr/bin/env python3
"""
Train the LSTM classifier using cached boxes and embeddings.
"""

import argparse
import logging
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Make sure the pipeline package is importable
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO_ROOT))

from bed_pipeline.pipeline import ShotDetectorResNetLSTM, select_device
from training_scripts.clip_processing import (
    load_cached_embeddings,
    list_video_clips,
)


class EmbeddingLSTMClassifier(nn.Module):
    """LSTM + classifier that operates on 512-dimensional embeddings."""

    def __init__(
        self,
        input_dim: int = 512,
        hidden_dim: int = 128,
        num_layers: int = 1,
        dropout: float = 0.3,
        num_classes: int = 2,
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
        lstm_out, _ = self.lstm(x)
        last = lstm_out[:, -1, :]
        return self.classifier(last)


def load_embeddings_from_cache(
    clip_paths: list[tuple[Path, int]], cache_dir: Path
) -> tuple[list[np.ndarray], list[int]]:
    features: list[np.ndarray] = []
    labels: list[int] = []
    missing: list[Path] = []

    for clip, label in clip_paths:
        emb = load_cached_embeddings(clip, cache_dir)
        if emb is None:
            missing.append(clip)
            continue
        features.append(emb.astype(np.float32))
        labels.append(label)

    if missing:
        logging.warning(
            "Missing cached embeddings for %d clip(s). Run preprocess_clips_for_training first.",
            len(missing),
        )

    return features, labels


def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for x, y in dataloader:
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * x.size(0)
        _, preds = torch.max(logits, dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)

    return running_loss / total, correct / total


def evaluate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)
            y = y.to(device)

            logits = model(x)
            loss = criterion(logits, y)

            running_loss += loss.item() * x.size(0)
            _, preds = torch.max(logits, dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

    return running_loss / total, correct / total


def main():
    parser = argparse.ArgumentParser(description="Train the shot LSTM from cached clips.")
    parser.add_argument("--shots-dir", type=Path, required=True, nargs="+", help="Directories with shot clips.")
    parser.add_argument("--no-shots-dir", type=Path, required=True, nargs="+", help="Directories with no-shot clips.")
    parser.add_argument("--output-model", type=Path, required=True, help="Path to save the trained model.")
    parser.add_argument("--device", type=str, default="auto", help="PyTorch device (cuda/mps/cpu/auto).")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for training.")
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Optimizer learning rate.")
    parser.add_argument("--hidden-dim", type=int, default=128, help="LSTM hidden dimension.")
    parser.add_argument("--num-layers", type=int, default=1, help="Number of LSTM layers.")
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout for LSTM/classifier.")
    parser.add_argument("--val-split", type=float, default=0.25, help="Fraction of data used for validation.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=REPO_ROOT / "shot_detection_cache",
        help="Directory containing cached boxes and embeddings.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = select_device(args.device)
    logging.info("Using device %s", device)

    shot_clips = []
    for shot_dir in args.shots_dir:
        shot_clips.extend(list_video_clips(shot_dir))
    no_shot_clips = []
    for no_shot_dir in args.no_shots_dir:
        no_shot_clips.extend(list_video_clips(no_shot_dir))

    if not shot_clips or not no_shot_clips:
        raise RuntimeError("Shot and no-shot directories must contain at least one clip each.")

    all_clips = [(path, 1) for path in shot_clips] + [(path, 0) for path in no_shot_clips]
    random.shuffle(all_clips)

    split_idx = int(len(all_clips) * (1.0 - args.val_split))
    train_clips = all_clips[:split_idx]
    val_clips = all_clips[split_idx:]

    if not val_clips:
        raise RuntimeError("Validation split produced zero clips. Reduce --val-split.")

    logging.info("Loading validation embeddings (%d clips)", len(val_clips))
    val_features, val_labels = load_embeddings_from_cache(val_clips, args.cache_dir)
    if not val_features:
        raise RuntimeError("Validation set produced no cached embeddings.")

    logging.info("Loading training embeddings (%d clips)", len(train_clips))
    train_features, train_labels = load_embeddings_from_cache(train_clips, args.cache_dir)
    if not train_features:
        raise RuntimeError("Training set produced no cached embeddings.")

    val_tensor = torch.from_numpy(np.stack(val_features, axis=0))
    val_labels_tensor = torch.from_numpy(np.array(val_labels, dtype=np.int64))
    val_loader = DataLoader(
        TensorDataset(val_tensor, val_labels_tensor),
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
    )

    train_tensor = torch.from_numpy(np.stack(train_features, axis=0))
    train_labels_tensor = torch.from_numpy(np.array(train_labels, dtype=np.int64))
    train_loader = DataLoader(
        TensorDataset(train_tensor, train_labels_tensor),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
    )

    model = EmbeddingLSTMClassifier(
        input_dim=train_tensor.shape[-1],
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    best_val_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        logging.info(
            "Epoch %d/%d | train loss %.4f acc %.3f | val loss %.4f acc %.3f",
            epoch,
            args.epochs,
            train_loss,
            train_acc,
            val_loss,
            val_acc,
        )
        best_val_acc = max(best_val_acc, val_acc)

    final_model = ShotDetectorResNetLSTM(
        hidden_dim=args.hidden_dim, num_layers=args.num_layers, dropout=args.dropout
    ).to(device)
    final_model.eval()
    for param in final_model.resnet.parameters():
        param.requires_grad = False

    final_model.lstm.load_state_dict(model.lstm.state_dict())
    final_model.classifier.load_state_dict(model.classifier.state_dict())

    args.output_model.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": final_model.state_dict(),
        "config": {
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "dropout": args.dropout,
            "target_frames": train_tensor.shape[1],
            "num_classes": train_labels_tensor.max().item() + 1 if train_labels_tensor.numel() else 2,
        },
        "best_val_acc": best_val_acc,
    }
    torch.save(checkpoint, args.output_model)
    logging.info("Saved trained model to %s", args.output_model)


if __name__ == "__main__":
    main()

