#!/usr/bin/env python3
"""
Train a ViT + temporal transformer shot detector using ball bounding boxes.

Key differences vs the existing ResNet+LSTM script:
- Uses ball boxes (cached from preprocessing) to crop frames on-the-fly.
- Per-frame ViT encoder (spatial attention) -> temporal Transformer (time attention).
- Binary shot / no-shot head with BCEWithLogitsLoss.

Expected inputs (no manifest needed):
- Directories of shot and no-shot clips; the script will find videos, shuffle, and
  split into train/val automatically.
- A cache directory that already contains ball box caches in `cache_dir/boxes/*.npz`
  (produced by `preprocess_clips_for_training.py`). Each boxes file stores
  an array shaped (num_frames, 5) with xyxy+conf per frame; NaNs mean no detection.

Usage example:
  python train_vit.py \
    --shots-dir /path/to/shots \
    --no-shots-dir /path/to/no_shots \
    --cache-dir /Users/eden/projects/BED/shot_detection_cache \
    --vit-name vit_base_patch16_224 \
    --epochs 20 --batch-size 2 --target-frames 150 --val-split 0.2
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass
from datetime import datetime
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
import torch.nn.functional as F

# Add repo root so we can import helpers like sanitize_cache_path and crop_ball.
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO_ROOT))

from training_scripts.clip_processing import sanitize_cache_path, list_video_clips  # noqa: E402
from bed_pipeline.pipeline import crop_ball  # noqa: E402

try:
    import timm  # noqa: E402
except ImportError as exc:  # pragma: no cover - import guard
    raise SystemExit(
        "timm is required for ViT models. Install with `pip install timm`."
    ) from exc

# -----------------------------------------------------------------------------
# Defaults and paths
# -----------------------------------------------------------------------------
if Path("/workspace").exists():
    BASE_DIR = Path("/workspace")
else:
    BASE_DIR = Path(__file__).parent

DEFAULT_CACHE = REPO_ROOT / "shot_detection_cache"
OUTPUT_DIR = REPO_ROOT / "shot_detection_models"

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# -----------------------------------------------------------------------------
# Data utilities
# -----------------------------------------------------------------------------
def _boxes_cache_path(cache_dir: Path, clip_path: Path) -> Path:
    root = cache_dir / "boxes"
    return sanitize_cache_path(root, clip_path).with_suffix(".npz")


def _crops_cache_path(cache_dir: Path, clip_path: Path) -> Path:
    root = cache_dir / "crops"
    return sanitize_cache_path(root, clip_path).with_suffix(".npz")


def _gather_clips(shots_dirs: List[Path], no_shots_dirs: List[Path]) -> List[Tuple[Path, int]]:
    clips: List[Tuple[Path, int]] = []
    for d in shots_dirs:
        if d.exists():
            clips.extend([(p, 1) for p in list_video_clips(d)])
    for d in no_shots_dirs:
        if d.exists():
            clips.extend([(p, 0) for p in list_video_clips(d)])
    return clips


def _torch_crop_and_resize(
    frame_bgr: np.ndarray,
    box: Optional[Tuple[int, int, int, int, float]],
    context: float,
    out_size: int,
    device: torch.device,
    last_box: Optional[Tuple[int, int, int, int, float]] = None,
) -> Tuple[torch.Tensor, Optional[Tuple[int, int, int, int, float]]]:
    """Crop around box (or last_box) on device; resize/normalize on device."""
    # Use fallback center logic matching crop_ball
    h, w, _ = frame_bgr.shape
    side = max(1, min(h, w) // 2)
    center_box = box if box is not None else last_box
    if center_box is not None:
        cx = (center_box[0] + center_box[2]) / 2.0
        cy = (center_box[1] + center_box[3]) / 2.0
    else:
        cx = w / 2.0
        cy = h / 2.0
    half = side / 2.0
    x1 = int(max(0, np.floor(cx - half)))
    y1 = int(max(0, np.floor(cy - half)))
    x2 = int(min(w, np.ceil(cx + half)))
    y2 = int(min(h, np.ceil(cy + half)))
    if x2 <= x1:
        x2 = min(w, x1 + 1)
    if y2 <= y1:
        y2 = min(h, y1 + 1)

    # Convert frame to torch on device and crop
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    frame_t = torch.from_numpy(frame_rgb).to(device, non_blocking=True).permute(2, 0, 1).float() / 255.0
    crop_t = frame_t[:, y1:y2, x1:x2]
    if crop_t.numel() == 0:
        crop_t = frame_t

    crop_t = crop_t.unsqueeze(0)
    crop_t = F.interpolate(crop_t, size=(out_size, out_size), mode="bilinear", align_corners=False)
    crop_t = crop_t.squeeze(0)
    crop_t = (crop_t - IMAGENET_MEAN.to(device)) / IMAGENET_STD.to(device)
    return crop_t, (box if box is not None else last_box)


def _sample_indices(n: int, target: int) -> List[int]:
    if n <= 0:
        return []
    if n >= target:
        return list(np.linspace(0, n - 1, target).astype(int))
    out = list(range(n))
    out.extend([n - 1] * (target - n))
    return out


class BallBoxCropDataset(Dataset):
    """
    Dataset that:
      1) Loads precomputed ball boxes from cache (npz with key 'boxes').
      2) Re-opens the original video and crops around the ball per frame.
      3) Samples to a fixed number of frames and normalizes to ImageNet stats.

    Output: (T, 3, H, W), label
    """

    def __init__(
        self,
        entries: List[Tuple[Path, int]],
        cache_dir: Path,
        target_frames: int,
        crop_size: int,
        context: float = 1.4,
        use_precomputed: bool = False,
    ):
        super().__init__()
        self.entries = entries
        self.cache_dir = cache_dir
        self.target_frames = target_frames
        self.crop_size = crop_size
        self.context = context
        self.use_precomputed = use_precomputed

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int):
        clip_path, label_int = self.entries[idx]
        clip_path = Path(clip_path)
        label = torch.tensor(label_int, dtype=torch.float32)

        # If precomputed crops exist and allowed, load them
        crops_path = _crops_cache_path(self.cache_dir, clip_path)
        if self.use_precomputed and crops_path.exists():
            with np.load(crops_path) as data:
                crops_arr = data.get("crops")
            if crops_arr is None or not crops_arr.size:
                raise ValueError(f"No precomputed crops stored for {clip_path}")
            # Stored as float16; cast to float32 to match model parameters
            crops_t = torch.from_numpy(crops_arr).float()  # (N,3,H,W), already normalized
            idxs = _sample_indices(crops_t.shape[0], self.target_frames)
            crops_t = crops_t[idxs]
            return crops_t, label

        # Fallback: on-the-fly cropping
        boxes_path = _boxes_cache_path(self.cache_dir, clip_path)
        if not boxes_path.exists():
            raise FileNotFoundError(f"Missing boxes cache for {clip_path}: {boxes_path}")

        with np.load(boxes_path) as data:
            boxes_arr = data.get("boxes")
        if boxes_arr is None or not boxes_arr.size:
            raise ValueError(f"No boxes stored for {clip_path}")

        cap = cv2.VideoCapture(str(clip_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {clip_path}")

        crops: List[torch.Tensor] = []
        last_box: Optional[Tuple[int, int, int, int, float]] = None
        frame_idx = 0
        total_frames = int(min(boxes_arr.shape[0], cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))

        while frame_idx < total_frames:
            ret, frame = cap.read()
            if not ret:
                break
            box_vals = boxes_arr[frame_idx]
            box = None
            if not np.isnan(box_vals).all():
                box = (
                    int(box_vals[0]),
                    int(box_vals[1]),
                    int(box_vals[2]),
                    int(box_vals[3]),
                    float(box_vals[4]),
                )
            crop = crop_ball(
                frame,
                box,
                context=self.context,
                out_size=self.crop_size,
                fallback_box=last_box,
            )
            if box is not None:
                last_box = box

            # BGR -> RGB, float32, normalize
            crop_tensor = torch.from_numpy(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255.0
            crop_tensor = (crop_tensor - IMAGENET_MEAN) / IMAGENET_STD
            crops.append(crop_tensor)

            frame_idx += 1

        cap.release()

        if not crops:
            raise ValueError(f"No frames read for {clip_path}")

        idxs = _sample_indices(len(crops), self.target_frames)
        crops = [crops[i] for i in idxs]
        clip_tensor = torch.stack(crops, dim=0)  # (T, 3, H, W)
        return clip_tensor, label


# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------
class TemporalAttnPool(nn.Module):
    """Learned-query attention pooling over time that returns frame weights."""

    def __init__(self, d_model: int, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.query = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.trunc_normal_(self.query, std=0.02)
        self.mha = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, H: torch.Tensor, key_padding_mask=None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            H: (B, T, D) temporal features
        Returns:
            clip_vec: (B, D)
            frame_weights: (B, T) attention weights over frames (softmax over T)
        """
        B, T, D = H.shape
        q = self.query.expand(B, 1, D)
        attn_out, attn_w = self.mha(
            query=q,
            key=H,
            value=H,
            key_padding_mask=key_padding_mask,
            need_weights=True,
            average_attn_weights=False,
        )
        clip_vec = self.norm(attn_out.squeeze(1))  # (B, D)
        frame_weights = attn_w.mean(dim=1).squeeze(1)  # (B, T)
        return clip_vec, frame_weights


class ViTTemporalShotClassifier(nn.Module):
    def __init__(
        self,
        vit_name: str = "vit_base_patch16_224",
        pretrained: bool = True,
        d_model: Optional[int] = None,
        nhead: int = 8,
        num_temporal_layers: int = 4,
        max_T: int = 360,
        dropout: float = 0.1,
        add_clip_cls: bool = True,
        img_size: int = 224,
    ):
        super().__init__()

        # Bind ViT input size to our crop size so patch_embed asserts pass and pos-embed resizes.
        self.vit = timm.create_model(
            vit_name,
            pretrained=pretrained,
            num_classes=0,
            img_size=img_size,
        )
        self.use_forward_features = hasattr(self.vit, "forward_features")

        if d_model is None:
            d_model = getattr(self.vit, "num_features", None) or getattr(self.vit, "embed_dim", None)
        if d_model is None:
            raise ValueError("Could not infer d_model from ViT; please pass --d-model.")

        self.temporal_pos = nn.Parameter(torch.zeros(1, max_T, d_model))
        self.add_clip_cls = add_clip_cls
        if add_clip_cls:
            self.clip_cls = nn.Parameter(torch.zeros(1, 1, d_model))
        else:
            self.clip_cls = None

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.temporal_encoder = nn.TransformerEncoder(enc_layer, num_layers=num_temporal_layers)
        self.pool = TemporalAttnPool(d_model=d_model, n_heads=nhead, dropout=dropout)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

        nn.init.trunc_normal_(self.temporal_pos, std=0.02)
        if self.clip_cls is not None:
            nn.init.trunc_normal_(self.clip_cls, std=0.02)

    def _vit_frame_embed(self, frames_btchw: torch.Tensor) -> torch.Tensor:
        if self.use_forward_features:
            feats = self.vit.forward_features(frames_btchw)
            if isinstance(feats, dict) and "x" in feats:
                feats = feats["x"]
            if feats.dim() == 3:
                return feats[:, 0]
            return feats
        out = self.vit(frames_btchw)
        if out.dim() == 3:
            return out[:, 0]
        return out

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: (B, T, 3, H, W)
        Returns:
            clip_logit: (B, 1)
            frame_weights: (B, T)
        """
        if x.ndim == 6:
            # Handle common stray singleton (B, T, 1, 3, H, W) or channel-last (B, T, H, W, 3)
            if x.shape[2] == 1 and x.shape[3] == 3:
                x = x.squeeze(2)
            elif x.shape[-1] == 3:
                x = x.permute(0, 1, 4, 2, 3).contiguous()
        if x.ndim != 5:
            raise ValueError(f"Expected input shape (B, T, 3, H, W); got {tuple(x.shape)}")

        B, T, C, H, W = x.shape
        if T > self.temporal_pos.shape[1]:
            raise AssertionError(f"T={T} exceeds max_T={self.temporal_pos.shape[1]}")

        x_flat = x.view(B * T, C, H, W)
        e_flat = self._vit_frame_embed(x_flat)
        e = e_flat.view(B, T, -1)  # (B, T, D)

        e = e + self.temporal_pos[:, :T, :]

        tokens = e
        if self.clip_cls is not None:
            cls = self.clip_cls.expand(B, -1, -1)
            tokens = torch.cat([cls, e], dim=1)  # (B, T+1, D)

        z = self.temporal_encoder(tokens)
        frame_tokens = z[:, 1:, :] if self.clip_cls is not None else z  # (B, T, D)
        clip_vec, frame_weights = self.pool(frame_tokens)
        clip_logit = self.head(clip_vec)  # (B,1)
        return clip_logit, frame_weights


# -----------------------------------------------------------------------------
# Training / evaluation
# -----------------------------------------------------------------------------
@dataclass
class TrainConfig:
    shots_dirs: List[Path]
    no_shots_dirs: List[Path]
    cache_dir: Path
    output_dir: Path
    target_frames: int = 150
    crop_size: int = 224
    context: float = 1.4
    batch_size: int = 2
    grad_accum: int = 2
    epochs: int = 20
    lr: float = 3e-5
    weight_decay: float = 1e-4
    lr_vit: Optional[float] = None
    num_workers: int = 4
    pos_weight: Optional[float] = None
    vit_name: str = "vit_base_patch16_224"
    pretrained: bool = True
    nhead: int = 8
    num_temporal_layers: int = 4
    max_T: int = 360
    dropout: float = 0.1
    add_clip_cls: bool = True
    freeze_vit: bool = False
    amp: bool = True
    val_split: float = 0.2
    seed: int = 42
    log_steps: int = 50
    precompute_crops: bool = False


def _make_dataloaders(cfg: TrainConfig, train_entries: List[Tuple[Path, int]], val_entries: List[Tuple[Path, int]]):
    pin = torch.cuda.is_available()  # pin_memory not supported on MPS/CPU
    train_ds = BallBoxCropDataset(
        entries=train_entries,
        cache_dir=cfg.cache_dir,
        target_frames=cfg.target_frames,
        crop_size=cfg.crop_size,
        context=cfg.context,
        use_precomputed=cfg.precompute_crops,
    )
    val_ds = BallBoxCropDataset(
        entries=val_entries,
        cache_dir=cfg.cache_dir,
        target_frames=cfg.target_frames,
        crop_size=cfg.crop_size,
        context=cfg.context,
        use_precomputed=cfg.precompute_crops,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin,
    )
    return train_loader, val_loader


def _precompute_crops_for_entries(
    entries: List[Tuple[Path, int]],
    cache_dir: Path,
    target_frames: int,
    crop_size: int,
    context: float,
    device: torch.device,
) -> None:
    cache_root = cache_dir / "crops"
    cache_root.mkdir(parents=True, exist_ok=True)

    for clip_path, _ in tqdm(entries, desc="Precomputing crops", unit="clip"):
        crops_path = _crops_cache_path(cache_dir, clip_path)
        if crops_path.exists():
            continue

        boxes_path = _boxes_cache_path(cache_dir, clip_path)
        if not boxes_path.exists():
            continue
        with np.load(boxes_path) as data:
            boxes_arr = data.get("boxes")
        if boxes_arr is None or not boxes_arr.size:
            continue

        cap = cv2.VideoCapture(str(clip_path))
        if not cap.isOpened():
            continue

        crops: List[torch.Tensor] = []
        last_box: Optional[Tuple[int, int, int, int, float]] = None
        frame_idx = 0
        total_frames = int(min(boxes_arr.shape[0], cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))

        while frame_idx < total_frames:
            ret, frame = cap.read()
            if not ret:
                break
            box_vals = boxes_arr[frame_idx]
            box = None
            if not np.isnan(box_vals).all():
                box = (
                    int(box_vals[0]),
                    int(box_vals[1]),
                    int(box_vals[2]),
                    int(box_vals[3]),
                    float(box_vals[4]),
                )
            crop_t, last_box = _torch_crop_and_resize(
                frame_bgr=frame,
                box=box,
                context=context,
                out_size=crop_size,
                device=device,
                last_box=last_box,
            )
            crops.append(crop_t.cpu())
            frame_idx += 1

        cap.release()
        if not crops:
            continue

        idxs = _sample_indices(len(crops), target_frames)
        crops = [crops[i] for i in idxs]
        crops_stack = torch.stack(crops, dim=0).half().numpy()
        np.savez(crops_path, crops=crops_stack)


def _filter_entries_with_crops(entries: List[Tuple[Path, int]], cache_dir: Path) -> Tuple[List[Tuple[Path, int]], int]:
    """Keep only entries that already have precomputed crops; return filtered and missing count."""
    keep: List[Tuple[Path, int]] = []
    missing = 0
    for clip_path, lbl in entries:
        if _crops_cache_path(cache_dir, clip_path).exists():
            keep.append((clip_path, lbl))
        else:
            missing += 1
    return keep, missing


def _compute_metrics(preds: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    tp = float(((preds == 1) & (labels == 1)).sum())
    fp = float(((preds == 1) & (labels == 0)).sum())
    fn = float(((preds == 0) & (labels == 1)).sum())
    tn = float(((preds == 0) & (labels == 0)).sum())
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def _train_or_eval(
    model: nn.Module,
    loader: DataLoader,
    criterion,
    optimizer,
    device,
    scaler: Optional[GradScaler],
    grad_accum: int,
    train: bool,
    use_amp: bool,
    log_steps: int,
):
    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    preds_all: List[int] = []
    labels_all: List[int] = []
    total = 0

    if train:
        optimizer.zero_grad()

    start = time.time()
    progress = tqdm(total=len(loader), disable=False, leave=False, desc="Train" if train else "Val")
    for step, (clips, labels) in enumerate(loader):
        clips = clips.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.set_grad_enabled(train):
            # Use autocast only when device supports it (cuda); avoid warning on mps/cpu
            autocast_ctx = (
                autocast(enabled=False)
                if not use_amp or device.type != "cuda"
                else autocast(device_type="cuda", enabled=True)
            )
            with autocast_ctx:
                clip_logits, _ = model(clips)
                logits = clip_logits.squeeze(1)
                loss = criterion(logits, labels)
                loss = loss / grad_accum

            if train:
                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                if (step + 1) % grad_accum == 0:
                    if scaler is not None:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad()

        total_loss += loss.item() * grad_accum * clips.size(0)
        probs = torch.sigmoid(logits)
        preds = (probs >= 0.5).long()
        preds_all.extend(preds.cpu().numpy().tolist())
        labels_all.extend(labels.cpu().numpy().tolist())
        total += clips.size(0)

        if log_steps > 0 and (step + 1) % log_steps == 0:
            elapsed = time.time() - start
            avg_loss_so_far = total_loss / total if total else 0.0
            progress.set_postfix({"avg_loss": f"{avg_loss_so_far:.4f}", "elapsed_s": f"{elapsed:.1f}"})
        progress.update(1)

    if train and (step + 1) % grad_accum != 0:
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        optimizer.zero_grad()
    progress.close()

    avg_loss = total_loss / total
    preds_np = np.array(preds_all)
    labels_np = np.array(labels_all)
    acc = float((preds_np == labels_np).mean())
    metrics = _compute_metrics(preds_np, labels_np)
    return avg_loss, acc, metrics


def main():
    parser = argparse.ArgumentParser(description="Train ViT + temporal Transformer for shot detection (ball boxes -> crops).")
    parser.add_argument("--shots-dir", type=Path, nargs="+", required=True, help="Directories containing shot clips.")
    parser.add_argument("--no-shots-dir", type=Path, nargs="+", required=True, help="Directories containing no-shot clips.")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE, help="Cache dir that holds boxes/ (from preprocessing).")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Where to save checkpoints and logs.")
    parser.add_argument("--target-frames", type=int, default=150, help="Number of frames per clip after sampling.")
    parser.add_argument("--crop-size", type=int, default=224, help="Crop size for ViT input.")
    parser.add_argument("--context", type=float, default=1.4, help="Context multiplier around ball box.")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-5, help="LR for temporal transformer/head; ViT gets lr_vit if provided.")
    parser.add_argument("--lr-vit", type=float, default=None, help="Optional separate LR for ViT backbone (default: same as lr).")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--pos-weight", type=float, default=None, help="Optional BCE pos_weight for class imbalance.")
    parser.add_argument("--vit-name", type=str, default="vit_base_patch16_224")
    parser.add_argument("--d-model", type=int, default=None, help="Override ViT embedding dim.")
    parser.add_argument("--pretrained", action="store_true", default=True, help="Use ImageNet-pretrained ViT (default).")
    parser.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--num-temporal-layers", type=int, default=4)
    parser.add_argument("--max-T", type=int, default=360, help="Max frames ViT temporal encoder supports.")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--no-clip-cls", dest="add_clip_cls", action="store_false", help="Disable clip CLS; mean-pool time tokens instead.")
    parser.add_argument("--freeze-vit", action="store_true", help="Freeze ViT encoder; train only temporal + head.")
    parser.add_argument("--no-amp", dest="amp", action="store_false", help="Disable mixed precision.")
    parser.add_argument("--val-split", type=float, default=0.2, help="Validation split fraction.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--log-steps", type=int, default=50, help="Log training progress every N steps (also drives tqdm postfix refresh).")
    parser.add_argument("--precompute-crops", action="store_true", help="Precompute ball crops to cache (uses device for resize/normalize) before training.")
    args = parser.parse_args()

    cfg = TrainConfig(
        shots_dirs=args.shots_dir,
        no_shots_dirs=args.no_shots_dir,
        cache_dir=args.cache_dir,
        output_dir=args.output_dir,
        target_frames=args.target_frames,
        crop_size=args.crop_size,
        context=args.context,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        epochs=args.epochs,
        lr=args.lr,
        lr_vit=args.lr_vit,
        weight_decay=args.weight_decay,
        num_workers=args.num_workers,
        pos_weight=args.pos_weight,
        vit_name=args.vit_name,
        pretrained=args.pretrained,
        nhead=args.nhead,
        num_temporal_layers=args.num_temporal_layers,
        max_T=args.max_T,
        dropout=args.dropout,
        add_clip_cls=args.add_clip_cls,
        freeze_vit=args.freeze_vit,
        amp=args.amp,
        val_split=args.val_split,
        seed=args.seed,
        log_steps=args.log_steps,
        precompute_crops=args.precompute_crops,
    )

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = cfg.output_dir / f"vit_temporal_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(run_dir / "train.log"),
        ],
    )
    logging.info("Run directory: %s", run_dir)
    logging.info("Cache dir: %s", cfg.cache_dir)

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    logging.info("Using device: %s", device)

    # Gather clips and split
    random.seed(cfg.seed)
    all_clips = _gather_clips(cfg.shots_dirs, cfg.no_shots_dirs)
    if not all_clips:
        raise RuntimeError("No clips found in the provided shots/no-shots directories.")
    random.shuffle(all_clips)
    split_idx = int(len(all_clips) * (1.0 - cfg.val_split))
    split_idx = max(1, min(split_idx, len(all_clips) - 1))
    train_entries = all_clips[:split_idx]
    val_entries = all_clips[split_idx:]
    logging.info("Dataset split: %d train / %d val (val_split=%.2f)", len(train_entries), len(val_entries), cfg.val_split)

    if cfg.precompute_crops:
        logging.info("Precomputing crops to cache (device=%s)...", device)
        _precompute_crops_for_entries(
            train_entries + val_entries,
            cache_dir=cfg.cache_dir,
            target_frames=cfg.target_frames,
            crop_size=cfg.crop_size,
            context=cfg.context,
            device=device,
        )
        # Filter to only clips that have precomputed crops; skip missing to avoid box lookups
        train_entries, missing_train = _filter_entries_with_crops(train_entries, cfg.cache_dir)
        val_entries, missing_val = _filter_entries_with_crops(val_entries, cfg.cache_dir)
        if missing_train or missing_val:
            logging.warning(
                "Skipping %d train and %d val clip(s) with no precomputed crops. Train=%d, Val=%d remain.",
                missing_train,
                missing_val,
                len(train_entries),
                len(val_entries),
            )
        if not train_entries or not val_entries:
            raise RuntimeError("No data remaining after filtering for precomputed crops.")

    train_loader, val_loader = _make_dataloaders(cfg, train_entries, val_entries)

    model = ViTTemporalShotClassifier(
        vit_name=cfg.vit_name,
        pretrained=cfg.pretrained,
        d_model=args.d_model,
        nhead=cfg.nhead,
        num_temporal_layers=cfg.num_temporal_layers,
        max_T=cfg.max_T,
        dropout=cfg.dropout,
        add_clip_cls=cfg.add_clip_cls,
        img_size=cfg.crop_size,
    ).to(device)

    if cfg.freeze_vit:
        for p in model.vit.parameters():
            p.requires_grad = False
        logging.info("ViT encoder frozen; training temporal transformer + head only.")

    params = [
        {"params": model.temporal_encoder.parameters()},
        {"params": model.head.parameters()},
    ]
    if not cfg.freeze_vit:
        params.append({"params": model.vit.parameters(), "lr": cfg.lr_vit or cfg.lr})
    optimizer = torch.optim.AdamW(
        params,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)

    pos_weight = torch.tensor(cfg.pos_weight, device=device) if cfg.pos_weight is not None else None
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    scaler = GradScaler(enabled=cfg.amp and device.type == "cuda")

    best_f1 = 0.0
    best_epoch = -1
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": [], "val_f1": []}

    for epoch in range(cfg.epochs):
        logging.info("Epoch %d/%d", epoch + 1, cfg.epochs)
        train_loss, train_acc, train_metrics = _train_or_eval(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            scaler,
            cfg.grad_accum,
            train=True,
            use_amp=cfg.amp and device.type == "cuda",
            log_steps=cfg.log_steps,
        )
        val_loss, val_acc, val_metrics = _train_or_eval(
            model,
            val_loader,
            criterion,
            optimizer,
            device,
            scaler=None,
            grad_accum=1,
            train=False,
            use_amp=False,
            log_steps=0,
        )
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_metrics["f1"])

        logging.info(
            "Train loss %.4f acc %.4f | Val loss %.4f acc %.4f f1 %.4f (P %.3f R %.3f)",
            train_loss,
            train_acc,
            val_loss,
            val_acc,
            val_metrics["f1"],
            val_metrics["precision"],
            val_metrics["recall"],
        )

        if val_metrics["f1"] >= best_f1:
            best_f1 = val_metrics["f1"]
            best_epoch = epoch + 1
            ckpt = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_metrics": val_metrics,
                "config": cfg.__dict__,
            }
            torch.save(ckpt, run_dir / "best_model.pt")
            logging.info("  -> Saved new best checkpoint (F1=%.4f)", best_f1)

    torch.save(
        {
            "epoch": cfg.epochs,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": cfg.__dict__,
            "history": history,
        },
        run_dir / "last_model.pt",
    )

    with open(run_dir / "history.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_epoch": best_epoch,
                "best_f1": best_f1,
                "history": history,
                "train_manifest": str(cfg.train_manifest),
                "val_manifest": str(cfg.val_manifest),
            },
            f,
            indent=2,
        )

    logging.info("Training done. Best epoch %d | best F1 %.4f", best_epoch, best_f1)


if __name__ == "__main__":
    main()

