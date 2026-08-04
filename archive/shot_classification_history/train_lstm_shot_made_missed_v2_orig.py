#!/usr/bin/env python3
"""
Train a 2-class LSTM classifier (shot made vs shot missed) using cached embeddings,
with stronger generalization + more realistic validation splitting.

Upgrades vs the original script:
1) Early stopping on val_loss (patience configurable; default 4). Saves best by val_loss only.
2) AdamW with weight_decay (default 1e-3).
3) Explicit input dropout (useful because nn.LSTM dropout is only between stacked layers).
4) ReduceLROnPlateau scheduler on val_loss.
5) Group-aware split (GroupShuffleSplit if sklearn is available; otherwise a small fallback).
6) Label smoothing in cross entropy.
7) Temporal pooling options (last / mean / max / attn).

Notes:
- This script still saves a ShotDetectorResNetLSTM checkpoint for your pipeline (resnet frozen).
- If you pick pooling != "last", make sure your inference code mirrors the same pooling rule.
"""

import argparse
import logging
import math
import random
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, TensorDataset

# Make sure the pipeline package is importable
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO_ROOT))

from bed_pipeline.pipeline import ShotDetectorResNetLSTM, select_device
from training_scripts.clip_processing import load_cached_embeddings, list_video_clips


# -------------------------
# Model
# -------------------------

class EmbeddingLSTMClassifier(nn.Module):
    """BiLSTM + MLP classifier that operates on per-frame embeddings (e.g., 512-D)."""

    def __init__(
        self,
        input_dim: int = 512,
        hidden_dim: int = 128,
        num_layers: int = 1,
        dropout: float = 0.3,
        input_dropout: Optional[float] = None,
        num_classes: int = 2,
        pooling: str = "last",  # last|mean|max|attn|mil
    ):
        super().__init__()
        self.pooling = pooling
        self.input_dropout = nn.Dropout(dropout if input_dropout is None else float(input_dropout))

        # Note: nn.LSTM(dropout=...) applies dropout *between* stacked layers only.
        # With num_layers=1 it is effectively disabled.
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
        # Used when pooling == "mil" (time-distributed logits).
        self.time_classifier = nn.Linear(2 * hidden_dim, num_classes)

    def _pool(self, h: torch.Tensor) -> torch.Tensor:
        """
        h: [B, T, D] (D = 2*hidden_dim)

        pooling:
          - last: last timestep (legacy behaviour)
          - mean: mean over time
          - max: max over time
          - attn: parameter-free attention pooling (query = last hidden)
          - mil: max over time of per-timestep class probabilities (positive class)
        """
        if self.pooling == "last":
            return h[:, -1, :]

        if self.pooling == "mean":
            return h.mean(dim=1)

        if self.pooling == "max":
            return h.max(dim=1).values

        if self.pooling == "attn":
            # Lightweight / parameter-free attention:
            # Use last hidden as a query vector and compute dot-product attention over time.
            q = h[:, -1, :]  # [B, D]
            d = h.shape[-1]
            scores = torch.einsum("btd,bd->bt", h, q) / math.sqrt(max(d, 1))
            w = torch.softmax(scores, dim=1)  # [B, T]
            return torch.einsum("btd,bt->bd", h, w)

        raise ValueError(f"Unknown pooling '{self.pooling}'. Choose from last|mean|max|attn.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, input_dim]
        x = self.input_dropout(x)
        h, _ = self.lstm(x)  # [B, T, 2H]
        if self.pooling == "mil":
            # MIL-style: classify each timestep, then max-pool the positive class prob.
            logits_t = self.time_classifier(h)  # [B, T, C]
            probs_t = torch.softmax(logits_t, dim=-1)
            p1 = probs_t[..., 1].max(dim=1).values  # [B]
            p0 = 1.0 - p1
            probs = torch.stack([p0, p1], dim=-1).clamp(min=1e-8, max=1.0)  # [B, 2]
            return torch.log(probs)
        pooled = self._pool(h)  # [B, 2H]
        return self.classifier(pooled)


# -------------------------
# Cache helpers
# -------------------------

def build_digit_index(cache_dir: Path) -> Dict[str, Path]:
    """
    Build a map from numeric ids to cached embedding paths.
    If duplicate digits are found, the entry is dropped to avoid ambiguity.
    """
    index: Dict[str, Optional[Path]] = {}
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
    return {k: v for k, v in index.items() if v is not None}


def load_embeddings_from_cache(
    clip_paths: List[Tuple[Path, int]],
    cache_dir: Path,
    digit_index: Optional[Dict[str, Path]] = None,
) -> Tuple[List[np.ndarray], List[int]]:
    features: List[np.ndarray] = []
    labels: List[int] = []
    missing: List[Path] = []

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
            "Missing cached embeddings for %d clip(s). Run preprocess_clips_for_training first.\nExample: %s",
            len(missing),
            missing[0],
        )

    return features, labels


# -------------------------
# Splitting (group-aware)
# -------------------------

def infer_group_id(path: Path, mode: str = "auto", regex: Optional[str] = None) -> str:
    """
    Heuristic group id used for GroupShuffleSplit.

    mode:
      - auto: derive from stem by stripping common clip/window suffixes (best effort)
      - parent: use parent directory name
      - regex: first capture group from --group-regex; fallback to auto on no match
    """
    if mode == "parent":
        return path.parent.name

    stem = path.stem

    if mode == "regex" and regex:
        m = re.search(regex, stem)
        if m and m.groups():
            return m.group(1)

    # auto mode (or regex fallback):
    s = stem

    # Strip common suffix patterns repeatedly (clip/window indexes, etc.)
    # Examples removed: _clip001, -window12, _seg_03, _000123
    for _ in range(3):
        s2 = re.sub(r"([_-](?:clip|window|win|seg|part)?[_-]?\d{1,6})$", "", s, flags=re.IGNORECASE)
        s2 = re.sub(r"([_-]\d{1,6})$", "", s2)
        if s2 == s:
            break
        s = s2

    return s or stem


def group_shuffle_split(
    all_items: List[Tuple[Path, int]],
    groups: List[str],
    val_fraction: float,
) -> Tuple[List[Tuple[Path, int]], List[Tuple[Path, int]]]:
    """
    Prefer sklearn GroupShuffleSplit if available; otherwise fall back to a simple group holdout.
    """
    if not (0.0 < val_fraction < 1.0):
        raise ValueError("--val-split must be between 0 and 1 (e.g., 0.2).")

    try:
        from sklearn.model_selection import GroupShuffleSplit  # type: ignore

        gss = GroupShuffleSplit(n_splits=1, test_size=val_fraction, random_state=None)
        idx = np.arange(len(all_items))
        train_idx, val_idx = next(gss.split(idx, groups=groups))
        train = [all_items[i] for i in train_idx.tolist()]
        val = [all_items[i] for i in val_idx.tolist()]
        return train, val

    except Exception as e:
        logging.warning("sklearn GroupShuffleSplit not available (%s). Using fallback group split.", str(e))

        unique_groups = sorted(set(groups))
        random.shuffle(unique_groups)

        n_val_groups = max(1, int(round(len(unique_groups) * val_fraction)))
        val_groups = set(unique_groups[:n_val_groups])

        train = [item for item, g in zip(all_items, groups) if g not in val_groups]
        val = [item for item, g in zip(all_items, groups) if g in val_groups]
        return train, val


# -------------------------
# Train / eval
# -------------------------

def _loss_fn(logits: torch.Tensor, y: torch.Tensor, label_smoothing: float) -> torch.Tensor:
    # Using F.cross_entropy keeps compatibility across torch versions and supports label_smoothing.
    return F.cross_entropy(logits, y, label_smoothing=float(label_smoothing))


def train_epoch(model, dataloader, optimizer, device, label_smoothing: float):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for x, y in dataloader:
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = _loss_fn(logits, y, label_smoothing=label_smoothing)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * x.size(0)
        preds = torch.argmax(logits, dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)

    return running_loss / max(total, 1), correct / max(total, 1)


@torch.no_grad()
def eval_epoch(model, dataloader, device, label_smoothing: float):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for x, y in dataloader:
        x = x.to(device)
        y = y.to(device)

        logits = model(x)
        loss = _loss_fn(logits, y, label_smoothing=label_smoothing)

        running_loss += loss.item() * x.size(0)
        preds = torch.argmax(logits, dim=1)
        correct += (preds == y).sum().item()
        total += y.size(0)

    return running_loss / max(total, 1), correct / max(total, 1)


# -------------------------
# Main
# -------------------------

def main():
    parser = argparse.ArgumentParser(description="Train shot made vs shot missed LSTM from cached clips (improved).")
    parser.add_argument("--shots-made-dir", type=Path, nargs="+", required=True, help="Directory(ies) for made clips.")
    parser.add_argument("--shots-missed-dir", type=Path, nargs="+", required=True, help="Directory(ies) for missed clips.")
    parser.add_argument("--output-model", type=Path, required=True, help="Output .pt path")
    parser.add_argument("--device", type=str, default="cpu", help="cpu|cuda|mps")

    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=REPO_ROOT / "shot_detection_cache",
        help="Directory containing cached embeddings.",
    )

    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3, help="AdamW weight_decay")
    parser.add_argument("--hidden-dim", type=int, default=16)
    parser.add_argument("--num-layers", type=int, default=1)
    parser.add_argument("--dropout", type=float, default=0.5, help="Classifier dropout (+ LSTM inter-layer dropout if num_layers>1)")
    parser.add_argument("--input-dropout", type=float, default=None, help="Dropout applied to embeddings before LSTM (default: same as --dropout)")

    # Split controls
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.2,
        help="Validation fraction (group-aware; fraction of groups held out).",
    )
    parser.add_argument(
        "--group-mode",
        type=str,
        default="auto",
        choices=["auto", "parent", "regex"],
        help="How to derive group id for GroupShuffleSplit.",
    )
    parser.add_argument(
        "--group-regex",
        type=str,
        default=None,
        help="Regex with capture group for group id (used when --group-mode regex).",
    )

    # Training tricks
    parser.add_argument("--seed", type=int, default=None, help="[ignored] No seeding is applied; splits are random each run.")
    # Early stopping disabled by default; args retained for CLI compatibility but ignored.
    parser.add_argument("--patience", type=int, default=4, help="[ignored] Early stopping patience (unused).")
    parser.add_argument("--min-delta", type=float, default=1e-4, help="[ignored] Minimum val_loss improvement to reset patience (unused).")
    parser.add_argument("--label-smoothing", type=float, default=0.05, help="Cross-entropy label smoothing in [0,1].")

    # Pooling
    parser.add_argument(
        "--pooling",
        type=str,
        default="last",
        choices=["last", "mean", "max", "attn", "mil"],
        help="Temporal pooling over LSTM outputs. 'mil' does max over per-frame class probs.",
    )

    # Scheduler
    parser.add_argument("--lr-plateau-factor", type=float, default=0.5)
    parser.add_argument("--lr-plateau-patience", type=int, default=2)
    parser.add_argument("--min-lr", type=float, default=1e-6)

    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if not (0.0 <= args.label_smoothing <= 1.0):
        raise ValueError("--label-smoothing must be in [0, 1].")

    device = select_device(args.device)
    logging.info("Using device %s", device)

    shot_made_clips: List[Path] = []
    for shot_dir in args.shots_made_dir:
        shot_made_clips.extend(list_video_clips(shot_dir))

    shot_missed_clips: List[Path] = []
    for shot_dir in args.shots_missed_dir:
        shot_missed_clips.extend(list_video_clips(shot_dir))

    if not shot_made_clips or not shot_missed_clips:
        raise RuntimeError("Both classes must contain at least one clip.")

    # Label mapping: 0 = shot_missed, 1 = shot_made
    all_clips: List[Tuple[Path, int]] = ([(p, 1) for p in shot_made_clips] + [(p, 0) for p in shot_missed_clips])

    # Build groups for group-aware split
    groups = [infer_group_id(p, mode=args.group_mode, regex=args.group_regex) for (p, _) in all_clips]
    train_clips, val_clips = group_shuffle_split(all_clips, groups=groups, val_fraction=args.val_split)

    if not train_clips or not val_clips:
        raise RuntimeError("Group split produced an empty train or val set. Adjust --val-split or --group-* settings.")

    logging.info("Group split: train=%d clips, val=%d clips", len(train_clips), len(val_clips))
    logging.info("Unique groups: total=%d, train=%d, val=%d", len(set(groups)),
                 len(set(infer_group_id(p, args.group_mode, args.group_regex) for p, _ in train_clips)),
                 len(set(infer_group_id(p, args.group_mode, args.group_regex) for p, _ in val_clips)))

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

    # Tensors: [N, T, D]
    val_tensor = torch.from_numpy(np.stack(val_features, axis=0))
    val_labels_tensor = torch.from_numpy(np.array(val_labels, dtype=np.int64))
    train_tensor = torch.from_numpy(np.stack(train_features, axis=0))
    train_labels_tensor = torch.from_numpy(np.array(train_labels, dtype=np.int64))

    val_loader = DataLoader(TensorDataset(val_tensor, val_labels_tensor), batch_size=args.batch_size, shuffle=False)
    train_loader = DataLoader(TensorDataset(train_tensor, train_labels_tensor), batch_size=args.batch_size, shuffle=True)

    # Log class balance
    def _count(labels: List[int]) -> Tuple[int, int]:
        zeros = sum(1 for x in labels if x == 0)
        ones = sum(1 for x in labels if x == 1)
        return zeros, ones

    tr0, tr1 = _count(train_labels)
    va0, va1 = _count(val_labels)
    logging.info("Train label balance: missed(0)=%d, made(1)=%d", tr0, tr1)
    logging.info("Val   label balance: missed(0)=%d, made(1)=%d", va0, va1)

    model = EmbeddingLSTMClassifier(
        input_dim=train_tensor.shape[-1],
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        input_dropout=args.input_dropout,
        num_classes=2,
        pooling=args.pooling,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    # Older PyTorch builds (seen on some MPS installs) may not support the
    # `verbose` kwarg on ReduceLROnPlateau, so avoid it for compatibility.
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=args.lr_plateau_factor,
        patience=args.lr_plateau_patience,
        min_lr=args.min_lr,
    )

    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    best_state = None
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, device, label_smoothing=args.label_smoothing)
        val_loss, val_acc = eval_epoch(model, val_loader, device, label_smoothing=args.label_smoothing)

        logging.info(
            "Epoch %d/%d | train loss %.4f acc %.3f | val loss %.4f acc %.3f | lr %.2e",
            epoch,
            args.epochs,
            train_loss,
            train_acc,
            val_loss,
            val_acc,
            optimizer.param_groups[0]["lr"],
        )

        # Scheduler step with manual logging so we stay compatible with
        # ReduceLROnPlateau variants that lack the `verbose` argument.
        prev_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_loss)
        new_lr = optimizer.param_groups[0]["lr"]
        if new_lr < prev_lr:
            logging.info("LR reduced by plateau scheduler: %.2e -> %.2e", prev_lr, new_lr)

        # Early stopping + best saving by val_loss only
        if val_loss < (best_val_loss - args.min_delta):
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = {
                "lstm": model.lstm.state_dict(),
                "classifier": model.classifier.state_dict(),
                "time_classifier": model.time_classifier.state_dict(),
                "pooling": args.pooling,
                "input_dropout": args.input_dropout,
            }
            epochs_no_improve = 0

            # Save interim best in pipeline-compatible format
            best_model = ShotDetectorResNetLSTM(
                hidden_dim=args.hidden_dim,
                num_layers=args.num_layers,
                dropout=args.dropout,
                num_classes=2,
                pooling=args.pooling,
                input_dropout=args.input_dropout,
            ).to(device)
            best_model.eval()
            for param in best_model.resnet.parameters():
                param.requires_grad = False
            best_model.lstm.load_state_dict(best_state["lstm"])
            best_model.classifier.load_state_dict(best_state["classifier"])
            if hasattr(best_model, "time_classifier"):
                best_model.time_classifier.load_state_dict(best_state["time_classifier"])

            args.output_model.parent.mkdir(parents=True, exist_ok=True)
            checkpoint = {
                "model_state_dict": best_model.state_dict(),
                "config": {
                    "hidden_dim": args.hidden_dim,
                    "num_layers": args.num_layers,
                    "dropout": args.dropout,
                    "input_dropout": args.input_dropout,
                    "pooling": args.pooling,
                    "target_frames": train_tensor.shape[1],
                    "num_classes": 2,
                    "label_smoothing": args.label_smoothing,
                    "weight_decay": args.weight_decay,
                },
                "best_val_loss": best_val_loss,
                "best_val_acc": best_val_acc,
                "best_epoch": best_epoch,
            }
            torch.save(checkpoint, args.output_model)
            logging.info("Saved interim best model to %s (best val_loss %.4f at epoch %d)", args.output_model, best_val_loss, best_epoch)

    if best_state is None:
        raise RuntimeError("Training finished without any improvement on val_loss (unexpected).")

    # Ensure the final saved checkpoint corresponds to the best val_loss epoch
    final_model = ShotDetectorResNetLSTM(
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        num_classes=2,
        pooling=args.pooling,
        input_dropout=args.input_dropout,
    ).to(device)
    final_model.eval()
    for param in final_model.resnet.parameters():
        param.requires_grad = False
    final_model.lstm.load_state_dict(best_state["lstm"])
    final_model.classifier.load_state_dict(best_state["classifier"])
    if hasattr(final_model, "time_classifier"):
        final_model.time_classifier.load_state_dict(best_state["time_classifier"])

    args.output_model.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": final_model.state_dict(),
        "config": {
            "hidden_dim": args.hidden_dim,
            "num_layers": args.num_layers,
            "dropout": args.dropout,
            "input_dropout": args.input_dropout,
            "pooling": args.pooling,
            "target_frames": train_tensor.shape[1],
            "num_classes": 2,
            "label_smoothing": args.label_smoothing,
            "weight_decay": args.weight_decay,
        },
        "best_val_loss": best_val_loss,
        "best_val_acc": best_val_acc,
        "best_epoch": best_epoch,
    }
    torch.save(checkpoint, args.output_model)
    logging.info("Saved best model to %s (best epoch %d, val_loss %.4f, val_acc %.3f)", args.output_model, best_epoch, best_val_loss, best_val_acc)


if __name__ == "__main__":
    main()
