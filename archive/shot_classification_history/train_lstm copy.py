#!/usr/bin/env python3
"""
Train the LSTM classifier used in the shot detection pipeline.

This script builds a dataset from raw shot / no-shot clips by:
  1. Running YOLO + ResNet on every frame to extract 512-D embeddings.
  2. Resampling each clip to a fixed number of frames.
  3. Training a bidirectional LSTM + classifier on the embeddings.

Usage:
  python training_scripts/train_lstm.py \
      --shots-dir datasets/shot_vs_noshot_clips/shot \
      --no-shots-dir datasets/shot_vs_noshot_clips/no_shot \
      --output-model shot_detection_models/resnet_lstm_shot.pt
"""

import argparse
import logging
import random
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

# Make sure the pipeline package is importable
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO_ROOT))

from bed_pipeline.pipeline import (
    DetectionInfo,
    ShotDetectorResNetLSTM,
    apply_tracking,
    crop_ball,
    detect_ball,
    extract_embeddings,
    load_yolo,
    preprocess_crop,
    sample_to_length,
    select_device,
)


VIDEO_EXTENSIONS = [".mp4", ".mov", ".avi", ".mkv"]


def sanitize_cache_path(cache_root: Path, clip_path: Path) -> Path:
    """Create deterministic subpath for a clip under the cache root."""
    try:
        relative = clip_path.relative_to(REPO_ROOT)
    except ValueError:
        relative = clip_path
    parts = relative.parts
    sanitized = "_".join(parts)
    return cache_root / sanitized


def ensure_boxes_cache(
    clip_path: Path,
    yolo,
    resnet: ShotDetectorResNetLSTM,
    device: torch.device,
    context: float,
    crop_size: int,
    conf_thres: float,
    cache_dir: Path,
    tracking_mode: str,
    tracking_window: float,
    tracking_interp_gap: float,
    tracking_similarity_threshold: float,
) -> Optional[np.ndarray]:
    cache_dir = cache_dir / "boxes"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = sanitize_cache_path(cache_dir, clip_path).with_suffix(".npz")
    if cache_path.exists():
        data = np.load(cache_path)
        return data["boxes"]

    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        logging.warning("Cannot open clip %s for detection", clip_path)
        return None

    detection_info = []
    frame_idx = 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        box = detect_ball(yolo, frame, conf_thres)
        embedding = None
        if box is not None:
            crop = crop_ball(frame, box, context=context, out_size=crop_size)
            crop_tensor = preprocess_crop(crop)
            with torch.no_grad():
                feat = resnet.resnet(crop_tensor.unsqueeze(0).to(device))
            embedding = feat.view(-1).cpu().numpy().astype(np.float32)

        detection_info.append(
            DetectionInfo(
                frame_idx=frame_idx,
                box=box,
                embedding=embedding,
                conf=box[4] if box is not None else 0.0,
            )
        )
        frame_idx += 1

    cap.release()

    if not detection_info:
        logging.warning("Clip %s produced no detections", clip_path)
        return None

    boxes, _, _, _ = apply_tracking(
        detection_info,
        fps=fps,
        mode=tracking_mode,
        window_sec=tracking_window,
        interp_gap_sec=tracking_interp_gap,
        similarity_threshold=tracking_similarity_threshold,
    )

    boxes_arr = np.full((len(boxes), 5), np.nan, dtype=np.float32)
    for i, box in enumerate(boxes):
        if box is not None:
            boxes_arr[i] = np.array(box, dtype=np.float32)

    np.savez(cache_path, boxes=boxes_arr)
    return boxes_arr


def load_or_compute_embeddings(
    clip_path: Path,
    resnet: ShotDetectorResNetLSTM,
    device: torch.device,
    cache_dir: Path,
    context: float,
    crop_size: int,
    target_frames: int,
    boxes: np.ndarray,
) -> Optional[np.ndarray]:
    cache_dir = cache_dir / "embeddings"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = sanitize_cache_path(cache_dir, clip_path).with_suffix(".npy")
    if cache_path.exists():
        return np.load(cache_path)

    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        logging.warning("Cannot open clip %s for cropping", clip_path)
        return None

    crops = []
    last_tensor = None
    idx = 0
    total_frames = int(boxes.shape[0])
    last_box: Optional[Tuple[int, int, int, int, float]] = None

    while True:
        ret, frame = cap.read()
        if not ret or idx >= total_frames:
            break
        box_array = boxes[idx]
        box = None
        if not np.isnan(box_array).all():
            # Convert to tuple with proper types: x1, y1, x2, y2 (int), conf (float)
            box = (
                int(box_array[0]),
                int(box_array[1]),
                int(box_array[2]),
                int(box_array[3]),
                float(box_array[4]),
            )
        crop = crop_ball(
            frame,
            box,
            context=context,
            out_size=crop_size,
            fallback_box=last_box,
        )
        if box is not None:
            last_box = box
        crop_tensor = preprocess_crop(crop)
        if crop_tensor is None and last_tensor is not None:
            crop_tensor = last_tensor
        elif crop_tensor is None:
            crop_tensor = preprocess_crop(
                crop_ball(
                    frame,
                    None,
                    context=context,
                    out_size=crop_size,
                    fallback_box=last_box,
                )
            )
        crops.append(crop_tensor)
        last_tensor = crop_tensor
        idx += 1

    cap.release()

    if not crops:
        logging.warning("Clip %s yielded no crops", clip_path)
        return None

    embeddings = extract_embeddings(resnet, crops, device)
    sampled = sample_to_length(embeddings, target_frames)
    sampled = sampled.astype(np.float32)
    np.save(cache_path, sampled)
    return sampled


class EmbeddingLSTMClassifier(nn.Module):
    """LSTM + classifier that operates on 512-D embeddings."""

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


def list_video_clips(directory: Path) -> List[Path]:
    clips = []
    for ext in VIDEO_EXTENSIONS:
        clips.extend(sorted(directory.rglob(f"*{ext}")))
    return clips


def collect_clip_embeddings(
    clip_paths: List[Tuple[Path, int]],
    yolo,
    resnet: ShotDetectorResNetLSTM,
    device: torch.device,
    args: argparse.Namespace,
    cache_dir: Path,
) -> Tuple[List[np.ndarray], List[int]]:
    features = []
    labels = []

    for clip, label in clip_paths:
        logging.info("Processing clip %s", clip)
        boxes = ensure_boxes_cache(
            clip,
            yolo,
            resnet,
            device,
            args.context,
            args.crop_size,
            args.confidence,
            cache_dir,
            args.tracking_mode,
            args.tracking_window,
            args.tracking_interp_gap,
            args.tracking_similarity_threshold,
        )
        if boxes is None:
            continue
        emb = load_or_compute_embeddings(
            clip,
            resnet,
            device,
            cache_dir,
            context=args.context,
            crop_size=args.crop_size,
            target_frames=args.target_frames,
            boxes=boxes,
        )
        if emb is None:
            continue
        features.append(emb)
        labels.append(label)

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
    parser = argparse.ArgumentParser(description="Train the shot LSTM from clips.")
    parser.add_argument("--shots-dir", type=Path, required=True, nargs="+", help="Directory containing shot clips.")
    parser.add_argument(
        "--no-shots-dir", type=Path, required=True, nargs="+", help="Directory containing non-shot clips."
    )
    parser.add_argument("--output-model", type=Path, required=True, help="Path to save the trained model.")
    parser.add_argument(
        "--yolo-weights",
        type=Path,
        default=REPO_ROOT / "basketball_detector/train3/weights/best.pt",
        help="YOLO weights used for ball detection.",
    )
    parser.add_argument("--device", type=str, default="auto", help="PyTorch device (cuda/mps/cpu/auto).")
    parser.add_argument("--target-frames", type=int, default=150, help="Number of frames per clip after resampling.")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for training.")
    parser.add_argument("--epochs", type=int, default=20, help="Training epochs.")
    parser.add_argument("--learning-rate", type=float, default=1e-3, help="Optimizer learning rate.")
    parser.add_argument("--hidden-dim", type=int, default=128, help="LSTM hidden dimension.")
    parser.add_argument("--num-layers", type=int, default=1, help="Number of LSTM layers.")
    parser.add_argument("--dropout", type=float, default=0.3, help="Dropout for LSTM/classifier.")
    parser.add_argument("--context", type=float, default=1.4, help="Crop context multiplier.")
    parser.add_argument("--crop-size", type=int, default=112, help="Square crop size for ResNet.")
    parser.add_argument("--confidence", type=float, default=0.25, help="YOLO confidence threshold.")
    parser.add_argument("--val-split", type=float, default=0.25, help="Fraction of data used for validation.")
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for data shuffling."
    )
    # Tracking arguments
    parser.add_argument(
        "--tracking-mode",
        type=str,
        default="window",
        choices=["none", "kalman", "neural", "window"],
        help="Tracking mode to use.",
    )
    parser.add_argument(
        "--tracking-window",
        type=float,
        default=1.0,
        help="Tracking window size in seconds (for window mode).",
    )
    parser.add_argument(
        "--tracking-interp-gap",
        type=float,
        default=0.1,
        help="Maximum gap in seconds to interpolate between detections.",
    )
    parser.add_argument(
        "--tracking-similarity-threshold",
        type=float,
        default=0.65,
        help="Minimum cosine similarity for tracking (for neural/window modes).",
    )
    parser.add_argument(
        "--pipeline-batch-size",
        type=int,
        default=8,
        help="Number of clips processed through the pipeline per batch.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=REPO_ROOT / "shot_detection_cache",
        help="Directory to store cached detections and embeddings.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = select_device(args.device)
    logging.info("Using device %s", device)

    yolo = load_yolo(args.yolo_weights, device)
    resnet_model = ShotDetectorResNetLSTM(
        hidden_dim=args.hidden_dim, num_layers=args.num_layers, dropout=args.dropout
    )
    resnet_model.to(device)
    resnet_model.eval()
    for param in resnet_model.resnet.parameters():
        param.requires_grad = False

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

    logging.info("Preparing validation set (%d clips)", len(val_clips))
    val_features, val_labels = collect_clip_embeddings(val_clips, yolo, resnet_model, device, args, args.cache_dir)
    if not val_features:
        raise RuntimeError("Validation set produced no valid embeddings.")

    val_tensor = torch.from_numpy(np.stack(val_features, axis=0))
    val_labels_tensor = torch.from_numpy(np.array(val_labels, dtype=np.int64))
    val_loader = DataLoader(
        TensorDataset(val_tensor, val_labels_tensor),
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
    )

    model = EmbeddingLSTMClassifier(
        input_dim=val_tensor.shape[-1],
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    best_val_acc = 0.0
    chunk_size = args.pipeline_batch_size

    for epoch in range(1, args.epochs + 1):
        random.shuffle(train_clips)
        epoch_loss = 0.0
        epoch_correct = 0
        epoch_total = 0

        for chunk_start in range(0, len(train_clips), chunk_size):
            chunk = train_clips[chunk_start : chunk_start + chunk_size]
            features, labels = collect_clip_embeddings(chunk, yolo, resnet_model, device, args, args.cache_dir)
            if not features:
                continue

            batch_tensor = torch.from_numpy(np.stack(features, axis=0))
            batch_labels = torch.from_numpy(np.array(labels, dtype=np.int64))

            loader = DataLoader(
                TensorDataset(batch_tensor, batch_labels),
                batch_size=args.batch_size,
                shuffle=True,
                drop_last=False,
            )

            loss, acc = train_epoch(model, loader, criterion, optimizer, device)
            epoch_loss += loss * len(labels)
            epoch_correct += acc * len(labels)
            epoch_total += len(labels)

        if epoch_total == 0:
            logging.warning("Epoch %d: no training data processed", epoch)
            continue

        train_loss = epoch_loss / epoch_total
        train_acc = epoch_correct / epoch_total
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
            "target_frames": args.target_frames,
        },
        "best_val_acc": best_val_acc,
    }
    torch.save(checkpoint, args.output_model)
    logging.info("Saved trained model to %s", args.output_model)


if __name__ == "__main__":
    main()

