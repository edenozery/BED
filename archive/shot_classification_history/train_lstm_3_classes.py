#!/usr/bin/env python3
"""
Train a 3-class LSTM classifier (shot made / shot missed / no shot) using cached boxes and embeddings.
"""

import argparse
import logging
import random
import sys
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple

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
        num_classes: int = 3,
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
    clip_paths: List[Tuple[Path, int]],
    cache_dir: Path,
    digit_index: Optional[Dict[str, Path]] = None,
) -> Tuple[List[np.ndarray], List[int]]:
    features: list[np.ndarray] = []
    labels: list[int] = []
    missing: list[Path] = []

    for clip, label in clip_paths:
        emb = load_cached_embeddings(clip, cache_dir)
        if emb is None and digit_index is not None:
            digits = "".join(re.findall(r"\d+", clip.stem))
            fallback_path = digit_index.get(digits)
            if fallback_path is not None and fallback_path.exists():
                emb = np.load(fallback_path)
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


def build_digit_index(cache_dir: Path) -> Dict[str, Path]:
    """
    Build a map from numeric ids to cached embedding paths.
    If duplicate digits are found, the value is set to None to mark ambiguity.
    """
    index: dict[str, Path | None] = {}
    emb_dir = cache_dir / "embeddings"
    if not emb_dir.exists():
        return {}
    for p in emb_dir.glob("*.npy"):
        digits = "".join(re.findall(r"\d+", p.stem))
        if not digits:
            continue
        if digits in index:
            index[digits] = None
        else:
            index[digits] = p
    # Drop ambiguous entries (set to None) so we don't accidentally load wrong file
    return {k: v for k, v in index.items() if v is not None}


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
    parser = argparse.ArgumentParser(description="Train the 3-class shot LSTM from cached clips.")
    parser.add_argument(
        "--shots-made-dir",
        type=Path,
        required=True,
        nargs="+",
        help="Directories with made-shot clips.",
    )
    parser.add_argument(
        "--shots-missed-dir",
        type=Path,
        required=True,
        nargs="+",
        help="Directories with missed-shot clips.",
    )
    parser.add_argument(
        "--no-shots-dir",
        type=Path,
        required=True,
        nargs="+",
        help="Directories with no-shot clips.",
    )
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

    shot_made_clips = []
    for shot_dir in args.shots_made_dir:
        shot_made_clips.extend(list_video_clips(shot_dir))

    shot_missed_clips = []
    for shot_dir in args.shots_missed_dir:
        shot_missed_clips.extend(list_video_clips(shot_dir))

    no_shot_clips = []
    for no_shot_dir in args.no_shots_dir:
        no_shot_clips.extend(list_video_clips(no_shot_dir))

    if not shot_made_clips or not shot_missed_clips or not no_shot_clips:
        raise RuntimeError("All three classes must contain at least one clip.")

    # Label mapping: 0 = no shot, 1 = shot missed, 2 = shot made
    all_clips = (
        [(path, 2) for path in shot_made_clips]
        + [(path, 1) for path in shot_missed_clips]
        + [(path, 0) for path in no_shot_clips]
    )
    random.shuffle(all_clips)

    split_idx = int(len(all_clips) * (1.0 - args.val_split))
    train_clips = all_clips[:split_idx]
    val_clips = all_clips[split_idx:]

    if not val_clips:
        raise RuntimeError("Validation split produced zero clips. Reduce --val-split.")

    digit_index = build_digit_index(args.cache_dir)
    if digit_index:
        logging.info("Built digit cache index with %d unique ids", len(digit_index))

    logging.info("Loading validation embeddings (%d clips)", len(val_clips))
    val_features, val_labels = load_embeddings_from_cache(val_clips, args.cache_dir, digit_index)
    if not val_features:
        raise RuntimeError("Validation set produced no cached embeddings.")

    logging.info("Loading training embeddings (%d clips)", len(train_clips))
    train_features, train_labels = load_embeddings_from_cache(train_clips, args.cache_dir, digit_index)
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
    best_epoch = 0
    best_state: dict | None = None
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
        # Save best when val improves and train/val gap is small.
        if val_acc > best_val_acc and abs(val_acc - train_acc) <= 0.05:
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = {
                "lstm": model.lstm.state_dict(),
                "classifier": model.classifier.state_dict(),
            }
            logging.info(
                "New best checkpoint at epoch %d (val acc %.3f, train acc %.3f, gap %.3f)",
                epoch,
                val_acc,
                train_acc,
                abs(val_acc - train_acc),
            )
            # Save immediately using the current best weights.
            best_model = ShotDetectorResNetLSTM(
                hidden_dim=args.hidden_dim, num_layers=args.num_layers, dropout=args.dropout, num_classes=3
            ).to(device)
            best_model.eval()
            for param in best_model.resnet.parameters():
                param.requires_grad = False
            best_model.lstm.load_state_dict(best_state["lstm"])
            best_model.classifier.load_state_dict(best_state["classifier"])
            checkpoint = {
                "model_state_dict": best_model.state_dict(),
                "config": {
                    "hidden_dim": args.hidden_dim,
                    "num_layers": args.num_layers,
                    "dropout": args.dropout,
                    "target_frames": train_tensor.shape[1],
                    "num_classes": 3,
                },
                "best_val_acc": best_val_acc,
                "best_epoch": best_epoch,
            }
            torch.save(checkpoint, args.output_model)
            logging.info("Saved interim best model to %s", args.output_model)

    final_model = ShotDetectorResNetLSTM(
        hidden_dim=args.hidden_dim, num_layers=args.num_layers, dropout=args.dropout, num_classes=3
    ).to(device)
    final_model.eval()
    for param in final_model.resnet.parameters():
        param.requires_grad = False

    if best_state is not None:
        final_model.lstm.load_state_dict(best_state["lstm"])
        final_model.classifier.load_state_dict(best_state["classifier"])
    else:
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
            "num_classes": 3,
        },
        "best_val_acc": best_val_acc,
        "best_epoch": best_epoch,
    }
    torch.save(checkpoint, args.output_model)
    logging.info("Saved trained model to %s", args.output_model)


if __name__ == "__main__":
    main()


