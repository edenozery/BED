#!/usr/bin/env python3
"""
Train a ResNet-18 + BiLSTM classifier for rim-centric made vs missed clips.

Data layout (same as SlowFast script):
  data_root/
    made/*.mp4
    missed/*.mp4

Outputs:
  output_dir/
    split.json
    history.json
    best.pth
    last.pth
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models
from tqdm import tqdm

import av  # PyAV


# -------------------------
# Repro
# -------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# -------------------------
# Video utils
# -------------------------

def list_videos(folder: Path) -> List[Path]:
    exts = {".mp4", ".mov", ".m4v", ".avi", ".webm"}
    paths = [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in exts]
    paths.sort()
    return paths


def decode_all_frames_pyav(video_path: str) -> List[np.ndarray]:
    container = av.open(video_path)
    stream = container.streams.video[0]
    frames = []
    for frame in container.decode(stream):
        frames.append(frame.to_rgb().to_ndarray())
    container.close()
    return frames


def uniform_sample_indices(num_total: int, num_samples: int) -> np.ndarray:
    if num_total <= 0:
        return np.zeros((num_samples,), dtype=np.int64)
    if num_total >= num_samples:
        idx = np.linspace(0, num_total - 1, num=num_samples)
        return np.round(idx).astype(np.int64)
    idx = np.linspace(0, num_total - 1, num=num_total)
    idx = np.round(idx).astype(np.int64).tolist()
    idx += [idx[-1]] * (num_samples - len(idx))
    return np.array(idx, dtype=np.int64)


# -------------------------
# Dataset
# -------------------------

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class RimClipDataset(Dataset):
    def __init__(
        self,
        items: List[Tuple[Path, int]],
        fast_frames: int = 32,
        resize: int = 112,
        hflip_p: float = 0.0,
        rot_deg: float = 0.0,
        brightness: float = 0.0,
        contrast: float = 0.0,
        noise_std: float = 0.0,
        train: bool = True,
    ):
        self.items = items
        self.fast_frames = fast_frames
        self.resize = resize
        self.hflip_p = float(hflip_p)
        self.rot_deg = float(rot_deg)
        self.brightness = float(brightness)
        self.contrast = float(contrast)
        self.noise_std = float(noise_std)
        self.train = train

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> Dict[str, Any]:
        path, label = self.items[i]

        frames = decode_all_frames_pyav(str(path))  # list of (H,W,3) uint8
        if len(frames) == 0:
            frames = [np.zeros((self.resize, self.resize, 3), dtype=np.uint8)] * self.fast_frames

        idx = uniform_sample_indices(len(frames), self.fast_frames)
        sampled = [frames[j] for j in idx]

        x = torch.from_numpy(np.stack(sampled, axis=0)).permute(0, 3, 1, 2).float() / 255.0  # (T,3,H,W)

        if x.shape[-1] != self.resize or x.shape[-2] != self.resize:
            x = F.interpolate(x, size=(self.resize, self.resize), mode="bilinear", align_corners=False)

        if self.train:
            if self.rot_deg > 0:
                deg = float(np.random.uniform(-self.rot_deg, self.rot_deg))
                theta = np.deg2rad(deg)
                theta_mat = torch.tensor(
                    [[[np.cos(theta), -np.sin(theta), 0.0],
                      [np.sin(theta),  np.cos(theta), 0.0]]],
                    dtype=x.dtype,
                    device=x.device,
                ).expand(x.shape[0], 2, 3)
                grid = F.affine_grid(theta_mat, size=x.size(), align_corners=False)
                x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

            if self.hflip_p > 0.0 and random.random() < self.hflip_p:
                x = torch.flip(x, dims=[3])

            if self.brightness > 0 or self.contrast > 0:
                b = 1.0 + float(np.random.uniform(-self.brightness, self.brightness))
                c = float(np.random.uniform(-self.contrast, self.contrast))
                x = x * b + c

            if self.noise_std > 0:
                noise = torch.randn_like(x) * float(self.noise_std)
                x = x + noise

        x = (x - IMAGENET_MEAN) / IMAGENET_STD
        # keep as (T,3,H,W)
        return {"video": x, "label": torch.tensor(label, dtype=torch.long)}


def collate_resnet_lstm(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    videos = torch.stack([b["video"] for b in batch], dim=0)  # (B,T,3,H,W)
    labels = torch.stack([b["label"] for b in batch], dim=0)
    return {"video": videos, "labels": labels}


# -------------------------
# Model
# -------------------------

class ResNetLSTM(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 128,
        num_layers: int = 1,
        num_classes: int = 2,
        dropout: float = 0.3,
        pretrained: bool = True,
    ):
        super().__init__()
        resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.resnet = nn.Sequential(*list(resnet.children())[:-1])  # (B,512,1,1)
        self.resnet_features = 512

        self.lstm = nn.LSTM(
            input_size=self.resnet_features,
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

    def freeze_resnet(self):
        for p in self.resnet.parameters():
            p.requires_grad = False

    def unfreeze_resnet(self, unfreeze_from_layer: int = 0):
        # unfreeze all from child index
        children = list(self.resnet.children())
        for i, child in enumerate(children):
            if i >= unfreeze_from_layer:
                for p in child.parameters():
                    p.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,T,3,H,W)
        b, t, c, h, w = x.shape
        x = x.view(b * t, c, h, w)
        feats = self.resnet(x).view(b, t, -1)  # (B,T,512)
        lstm_out, _ = self.lstm(feats)
        logits = self.classifier(lstm_out[:, -1, :])
        return logits


# -------------------------
# Train / Eval
# -------------------------

@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    ce = nn.CrossEntropyLoss()
    correct, total = 0, 0
    total_loss = 0.0
    for batch in loader:
        video = batch["video"].to(device)
        labels = batch["labels"].to(device)
        logits = model(video)
        loss = ce(logits, labels)
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.numel()
        total_loss += float(loss.item()) * labels.numel()
    acc = correct / total if total else 0.0
    avg_loss = total_loss / total if total else 0.0
    return {"val_accuracy": acc, "val_loss": avg_loss}


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    grad_accum_steps: int,
    max_grad_norm: float,
) -> float:
    model.train()
    ce = nn.CrossEntropyLoss()
    running_loss = 0.0
    seen = 0

    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(tqdm(loader, desc="Train", leave=False)):
        video = batch["video"].to(device)
        labels = batch["labels"].to(device)

        logits = model(video)
        loss = ce(logits, labels) / grad_accum_steps
        loss.backward()

        if (step + 1) % grad_accum_steps == 0:
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        running_loss += float(loss.item()) * labels.numel() * grad_accum_steps
        seen += labels.numel()

    return running_loss / seen if seen else 0.0


# -------------------------
# Main
# -------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, required=True)
    ap.add_argument("--output_dir", type=str, required=True)
    ap.add_argument("--val_frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--fast_frames", type=int, default=32)
    ap.add_argument("--resize", type=int, default=112)
    ap.add_argument("--hflip_p", type=float, default=0.0)
    ap.add_argument("--rot_deg", type=float, default=0.0)
    ap.add_argument("--brightness", type=float, default=0.0)
    ap.add_argument("--contrast", type=float, default=0.0)
    ap.add_argument("--noise_std", type=float, default=0.0)

    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--num_workers", type=int, default=0)

    ap.add_argument("--optimizer", type=str, default="sgd", choices=["sgd", "adamw"])
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--momentum", type=float, default=0.9)

    ap.add_argument("--grad_accum_steps", type=int, default=1)
    ap.add_argument("--warmup_ratio", type=float, default=0.0)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)

    ap.add_argument("--hidden_dim", type=int, default=128)
    ap.add_argument("--lstm_layers", type=int, default=1)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--freeze_epochs", type=int, default=0, help="If >0, freeze ResNet for this many epochs, then unfreeze.")

    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)

    data_root = Path(args.data_root)
    made_dir = data_root / "made"
    missed_dir = data_root / "missed"

    made = list_videos(made_dir)
    missed = list_videos(missed_dir)
    if not made or not missed:
        raise RuntimeError(f"Found made={len(made)} missed={len(missed)}; expected non-empty made/ and missed/.")

    items: List[Tuple[Path, int]] = [(p, 1) for p in made] + [(p, 0) for p in missed]
    random.shuffle(items)

    n = len(items)
    n_val = max(1, int(round(n * args.val_frac)))
    train_items = items[:-n_val]
    val_items = items[-n_val:]

    with open(out_dir / "split.json", "w") as f:
        json.dump(
            {
                "seed": args.seed,
                "val_frac": args.val_frac,
                "n_total": n,
                "n_train": len(train_items),
                "n_val": len(val_items),
            },
            f,
            indent=2,
        )

    train_ds = RimClipDataset(
        train_items,
        fast_frames=args.fast_frames,
        resize=args.resize,
        hflip_p=args.hflip_p,
        rot_deg=args.rot_deg,
        brightness=args.brightness,
        contrast=args.contrast,
        noise_std=args.noise_std,
        train=True,
    )
    val_ds = RimClipDataset(
        val_items,
        fast_frames=args.fast_frames,
        resize=args.resize,
        hflip_p=0.0,
        rot_deg=0.0,
        brightness=0.0,
        contrast=0.0,
        noise_std=0.0,
        train=False,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_resnet_lstm,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_resnet_lstm,
        drop_last=False,
    )

    device = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    print(f"Using device: {device}")

    model = ResNetLSTM(
        hidden_dim=args.hidden_dim,
        num_layers=args.lstm_layers,
        num_classes=2,
        dropout=args.dropout,
        pretrained=True,
    )
    model.to(device)

    def make_optimizer(finetune: bool):
        if args.optimizer == "sgd":
            if finetune:
                return torch.optim.SGD(
                    [
                        {"params": model.resnet.parameters(), "lr": args.lr * 0.1},
                        {"params": list(model.lstm.parameters()) + list(model.classifier.parameters()), "lr": args.lr * 0.1},
                    ],
                    momentum=args.momentum,
                    weight_decay=args.weight_decay,
                )
            else:
                return torch.optim.SGD(
                    list(model.lstm.parameters()) + list(model.classifier.parameters()),
                    lr=args.lr,
                    momentum=args.momentum,
                    weight_decay=args.weight_decay,
                )
        else:
            if finetune:
                return torch.optim.AdamW(
                    [
                        {"params": model.resnet.parameters(), "lr": args.lr * 0.1},
                        {"params": list(model.lstm.parameters()) + list(model.classifier.parameters()), "lr": args.lr * 0.1},
                    ],
                    weight_decay=args.weight_decay,
                )
            else:
                return torch.optim.AdamW(
                    list(model.lstm.parameters()) + list(model.classifier.parameters()),
                    lr=args.lr,
                    weight_decay=args.weight_decay,
                )

    total_steps = math.ceil(len(train_loader) / max(1, args.grad_accum_steps)) * args.epochs
    warmup_steps = int(args.warmup_ratio * total_steps)

    def lr_lambda(step: int) -> float:
        if total_steps <= 1:
            return 1.0
        if warmup_steps > 0 and step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    best_acc = -1.0
    history = []
    best_path = out_dir / "best.pth"
    last_path = out_dir / "last.pth"

    # Phase 1: optional freeze
    freeze_epochs = max(0, int(args.freeze_epochs))
    optimizer = make_optimizer(finetune=False)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    model.freeze_resnet()

    for epoch in range(1, args.epochs + 1):
        finetune = epoch > freeze_epochs
        if finetune and any(not p.requires_grad for p in model.resnet.parameters()):
            model.unfreeze_resnet(unfreeze_from_layer=6)
            optimizer = make_optimizer(finetune=True)
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

        print(f"\nEpoch {epoch}/{args.epochs}")
        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            device,
            grad_accum_steps=max(1, args.grad_accum_steps),
            max_grad_norm=float(args.max_grad_norm),
        )

        metrics = evaluate(model, val_loader, device)
        metrics.update({"epoch": epoch, "train_loss": train_loss})
        history.append(metrics)

        print(f"train_loss={train_loss:.4f}  val_loss={metrics['val_loss']:.4f}  val_acc={metrics['val_accuracy']:.4f}")

        torch.save(
            {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "args": vars(args),
                "history": history,
            },
            last_path,
        )

        if metrics["val_accuracy"] > best_acc:
            best_acc = metrics["val_accuracy"]
            torch.save(
                {
                    "epoch": epoch,
                    "best_val_accuracy": best_acc,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "args": vars(args),
                    "history": history,
                },
                best_path,
            )
            print(f"Saved best model: {best_path} (val_acc={best_acc:.4f})")

        with open(out_dir / "history.json", "w") as f:
            json.dump(history, f, indent=2)

    print(f"\nDone. Best val_accuracy={best_acc:.4f}")
    print(f"Best checkpoint: {best_path}")
    print(f"Last checkpoint: {last_path}")


if __name__ == "__main__":
    main()

