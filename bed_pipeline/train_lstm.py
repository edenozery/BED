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


def extract_clip_embeddings(
    clip_path: Path,
    yolo,
    resnet: nn.Module,
    device: torch.device,
    context: float,
    crop_size: int,
    conf_thres: float,
    target_frames: int,
    tracking_mode: str,
    tracking_window: float,
    tracking_interp_gap: float,
    tracking_similarity_threshold: float,
) -> Optional[np.ndarray]:
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        logging.warning("Cannot open clip %s, skipping", clip_path)
        return None

    detection_info = []
    frame_idx = 0
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        box = detect_ball(yolo, frame, conf_thres)
        detection_info.append(
            DetectionInfo(
                frame_idx=frame_idx,
                box=box,
                embedding=None,
                conf=box[4] if box is not None else 0.0,
            )
        )
        frame_idx += 1

    cap.release()

    if not detection_info:
        logging.warning("Clip %s produced no detections, skipping", clip_path)
        return None

    boxes, _, statuses, _ = apply_tracking(
        detection_info,
        fps=fps,
        mode=tracking_mode,
        window_sec=tracking_window,
        interp_gap_sec=tracking_interp_gap,
        similarity_threshold=tracking_similarity_threshold,
    )

    cap = cv2.VideoCapture(str(clip_path))
    crops = []
    last_crop_tensor = None
    idx = 0
    last_detection_box: Optional[Tuple[int, int, int, int, float]] = None

    while True:
        ret, frame = cap.read()
        if not ret or idx >= len(boxes):
            break
        box = boxes[idx]
        crop = crop_ball(
            frame,
            box,
            context=context,
            out_size=crop_size,
            fallback_box=last_detection_box,
        )
        if box is not None:
            last_detection_box = box
        crop_tensor = preprocess_crop(crop)
        if crop_tensor is None and last_crop_tensor is not None:
            crop_tensor = last_crop_tensor
        elif crop_tensor is None:
            crop_tensor = preprocess_crop(
                crop_ball(
                    frame,
                    None,
                    context=context,
                    out_size=crop_size,
                    fallback_box=last_detection_box,
                )
            )
        crops.append(crop_tensor)
        last_crop_tensor = crop_tensor
        idx += 1

    cap.release()

    if not crops:
        logging.warning("Clip %s produced no crops, skipping", clip_path)
        return None

    embeddings = extract_embeddings(resnet, crops, device)
    sampled = sample_to_length(embeddings, target_frames)
    return sampled.astype(np.float32)


def build_dataset(
    shot_dirs: List[Path],
    no_shot_dirs: List[Path],
    yolo,
    resnet: nn.Module,
    device: torch.device,
    args: argparse.Namespace,
) -> Tuple[np.ndarray, np.ndarray]:
    features = []
    labels = []

    def process_directory(paths: List[Path], label: int):
        for clip in paths:
            logging.info("Processing clip %s", clip)
            emb = extract_clip_embeddings(
                clip,
                yolo,
                resnet,
                device,
                context=args.context,
                crop_size=args.crop_size,
                conf_thres=args.confidence,
                target_frames=args.target_frames,
                tracking_mode=args.tracking_mode,
                tracking_window=args.tracking_window,
                tracking_interp_gap=args.tracking_interp_gap,
                tracking_similarity_threshold=args.tracking_similarity_threshold,
            )
            if emb is None:
                continue
            features.append(emb)
            labels.append(label)

    for shot_dir in shot_dirs:
        process_directory(list_video_clips(shot_dir), label=1)

    for no_shot_dir in no_shot_dirs:
        process_directory(list_video_clips(no_shot_dir), label=0)

    if not features:
        raise RuntimeError("No embeddings collected from any clip.")

    return np.stack(features, axis=0), np.array(labels, dtype=np.int64)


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

    shot_dirs = [d for d in args.shots_dir if d.exists()]
    no_shot_dirs = [d for d in args.no_shots_dir if d.exists()]
    if not shot_dirs or not no_shot_dirs:
        raise RuntimeError("Shot and no-shot directories must exist.")

    features, labels = build_dataset(
        shot_dirs,
        no_shot_dirs,
        yolo,
        resnet_model.resnet,
        device,
        args,
    )

    permutation = np.random.permutation(len(labels))
    features = features[permutation]
    labels = labels[permutation]

    split_idx = int(len(labels) * (1.0 - args.val_split))
    train_features = torch.from_numpy(features[:split_idx])
    train_labels = torch.from_numpy(labels[:split_idx])
    val_features = torch.from_numpy(features[split_idx:])
    val_labels = torch.from_numpy(labels[split_idx:])

    train_loader = DataLoader(
        TensorDataset(train_features, train_labels),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        TensorDataset(val_features, val_labels),
        batch_size=args.batch_size,
        shuffle=False,
        drop_last=False,
    )

    model = EmbeddingLSTMClassifier(
        input_dim=features.shape[-1],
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
        if val_acc > best_val_acc:
            best_val_acc = val_acc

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

