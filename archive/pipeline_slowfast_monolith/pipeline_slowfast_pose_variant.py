#!/usr/bin/env python3
"""
End-to-end basketball event pipeline for macOS/CPU/MPS.

Steps per video:
1) Split into sliding windows (default 6s window, 2s stride).
2) For every frame, run YOLO ball detection (keep top-confidence ball box).
3) Crop around the detected ball, normalize, and extract a 512D ResNet embedding.
4) For each window, resample embeddings to the model's expected length (150) and
   run the LSTM classifier to get shot probabilities.

Defaults:
  YOLO: /Users/eden/projects/BED/basketball_detector/train3/weights/best.pt
  Shot model: /Users/eden/projects/BED/shot_detection_models/resnet_lstm_20251210_174705/best_model.pt

Outputs: prints per-window probabilities and optionally saves a JSON file.
"""

import argparse
import json
import logging
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, Generator, List, Optional, Tuple, Set

import cv2
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from tqdm import tqdm
from ultralytics import YOLO
try:
    import timm  # type: ignore
except Exception:
    timm = None

try:
    from bed_pipeline.window_ball_tracker import track_window, TrackDet
except ImportError:
    # Fallback for when running pipeline.py directly
    from window_ball_tracker import track_window, TrackDet

try:
    from bed_pose_pipeline.samurai_player_tracker import (
        load_samurai_predictor,
        track_possessor_with_samurai,
    )
except ImportError:
    load_samurai_predictor = None  # type: ignore
    track_possessor_with_samurai = None  # type: ignore

# ------------------------------------------------------------------------------
# Model definition (matches training in train_shot_resnet_lstm.py)
# ------------------------------------------------------------------------------

FAST_FRAMES = 64

class ShotDetectorResNetLSTM(nn.Module):
    """ResNet-18 + bidirectional LSTM shot detector with selectable pooling."""

    def __init__(
        self,
        hidden_dim: int = 128,
        num_layers: int = 1,
        num_classes: int = 2,
        dropout: float = 0.3,
        pooling: str = "last",  # last|mean|max|attn|mil
        input_dropout: Optional[float] = None,
    ):
        super().__init__()
        resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.resnet = nn.Sequential(*list(resnet.children())[:-1])  # (B, 512, 1, 1)
        self.resnet_features = 512
        self.pooling = pooling
        self.input_dropout = nn.Dropout(dropout if input_dropout is None else float(input_dropout))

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
        # For MIL pooling (per-timestep logits).
        self.time_classifier = nn.Linear(2 * hidden_dim, num_classes)

    def _pool(self, h: torch.Tensor) -> torch.Tensor:
        """
        h: (B, T, D) where D = 2*hidden_dim
        pooling:
          - last: last timestep
          - mean: mean over time
          - max: max over time
          - attn: parameter-free attention pooling (query = last hidden)
        """
        if self.pooling == "last":
            return h[:, -1, :]
        if self.pooling == "mean":
            return h.mean(dim=1)
        if self.pooling == "max":
            return h.max(dim=1).values
        if self.pooling == "attn":
            q = h[:, -1, :]
            d = h.shape[-1]
            scores = torch.einsum("btd,bd->bt", h, q) / math.sqrt(max(d, 1))
            w = torch.softmax(scores, dim=1)
            return torch.einsum("btd,bt->bd", h, w)
        raise ValueError(f"Unknown pooling '{self.pooling}'. Choose from last|mean|max|attn|mil.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, 3, H, W)
        Returns:
            logits: (B, num_classes)
        """
        b, t, c, h, w = x.shape
        x = x.view(b * t, c, h, w)
        feats = self.resnet(x).view(b, t, -1)  # (B, T, 512)
        feats = self.input_dropout(feats)
        lstm_out, _ = self.lstm(feats)

        if self.pooling == "mil":
            logits_t = self.time_classifier(lstm_out)
            probs_t = torch.softmax(logits_t, dim=-1)
            p1 = probs_t[..., 1].max(dim=1).values
            p0 = 1.0 - p1
            probs = torch.stack([p0, p1], dim=-1).clamp(min=1e-8, max=1.0)
            return torch.log(probs)

        pooled = self._pool(lstm_out)
        return self.classifier(pooled)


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
        clip_vec = self.norm(attn_out.squeeze(1))
        frame_weights = attn_w.mean(dim=1).squeeze(1)
        return clip_vec, frame_weights


class ViTTemporalShotClassifier(nn.Module):
    """ViT backbone + temporal Transformer with learned-query attention pooling."""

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

        if timm is None:
            raise ImportError("timm is required for ViT models. Install with `pip install timm`.")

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
            raise ValueError("Could not infer d_model from ViT; please pass d_model.")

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
        Returns: clip_logit (B,1), frame_weights (B,T)
        """
        if x.ndim == 6:
            if x.shape[2] == 1 and x.shape[3] == 3:
                x = x.squeeze(2)
            elif x.shape[-1] == 3:
                x = x.permute(0, 1, 4, 2, 3).contiguous()
        if x.ndim != 5:
            raise ValueError(f"Expected input shape (B, T, 3, H, W); got {tuple(x.shape)}")

        B, T, C, H, W = x.shape
        x_flat = x.view(B * T, C, H, W)
        e_flat = self._vit_frame_embed(x_flat)
        e = e_flat.view(B, T, -1)

        if T > self.temporal_pos.shape[1]:
            raise AssertionError(f"T={T} exceeds max_T={self.temporal_pos.shape[1]}")
        e = e + self.temporal_pos[:, :T, :]

        tokens = e
        if self.clip_cls is not None:
            cls = self.clip_cls.expand(B, -1, -1)
            tokens = torch.cat([cls, e], dim=1)

        z = self.temporal_encoder(tokens)
        frame_tokens = z[:, 1:, :] if self.clip_cls is not None else z  # (B,T,D)
        clip_vec, frame_weights = self.pool(frame_tokens)
        clip_logit = self.head(clip_vec)
        return clip_logit, frame_weights


class ViTTemporalShotClassifierLegacy(nn.Module):
    """Legacy MIL-pooling ViT (logsumexp/topk/max) to load old checkpoints."""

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
        mil_pooling: str = "logsumexp",
        mil_alpha: float = 10.0,
        mil_topk: int = 8,
    ):
        super().__init__()

        if timm is None:
            raise ImportError("timm is required for ViT models. Install with `pip install timm`.")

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
            raise ValueError("Could not infer d_model from ViT; please pass d_model.")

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
        self.mil_head = nn.Linear(d_model, 1)
        self.mil_pooling = mil_pooling
        self.mil_alpha = mil_alpha
        self.mil_topk = mil_topk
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
        if x.ndim == 6:
            if x.shape[2] == 1 and x.shape[3] == 3:
                x = x.squeeze(2)
            elif x.shape[-1] == 3:
                x = x.permute(0, 1, 4, 2, 3).contiguous()
        if x.ndim != 5:
            raise ValueError(f"Expected input shape (B, T, 3, H, W); got {tuple(x.shape)}")

        B, T, C, H, W = x.shape
        x_flat = x.view(B * T, C, H, W)
        e_flat = self._vit_frame_embed(x_flat)
        e = e_flat.view(B, T, -1)

        if T > self.temporal_pos.shape[1]:
            raise AssertionError(f"T={T} exceeds max_T={self.temporal_pos.shape[1]}")
        e = e + self.temporal_pos[:, :T, :]

        tokens = e
        if self.clip_cls is not None:
            cls = self.clip_cls.expand(B, -1, -1)
            tokens = torch.cat([cls, e], dim=1)

        z = self.temporal_encoder(tokens)
        frame_tokens = z[:, 1:, :] if self.clip_cls is not None else z  # (B,T,D)
        frame_logits = self.mil_head(frame_tokens).squeeze(-1)  # (B,T)

        if self.mil_pooling == "max":
            clip_logit = frame_logits.max(dim=1).values
        elif self.mil_pooling == "topk":
            k = min(self.mil_topk, frame_logits.shape[1])
            clip_logit = torch.topk(frame_logits, k=k, dim=1).values.mean(dim=1)
        else:
            clip_logit = torch.logsumexp(self.mil_alpha * frame_logits, dim=1) / self.mil_alpha

        clip_logit = clip_logit.unsqueeze(1)
        return clip_logit, frame_logits


# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

SLOWFAST_MEAN = torch.tensor([0.45, 0.45, 0.45]).view(3, 1, 1)
SLOWFAST_STD = torch.tensor([0.225, 0.225, 0.225]).view(3, 1, 1)


def _replace_global_avgpool_with_adaptive(module: nn.Module) -> None:
    for name, child in module.named_children():
        if isinstance(child, nn.AvgPool3d):
            k = child.kernel_size
            k_tuple = (k, k, k) if isinstance(k, int) else tuple(k)
            if len(k_tuple) == 3 and k_tuple[0] >= 8 and k_tuple[1] >= 7 and k_tuple[2] >= 7:
                setattr(module, name, nn.AdaptiveAvgPool3d((1, 1, 1)))
                continue
        _replace_global_avgpool_with_adaptive(child)


def load_slowfast(model_path: Path, device: torch.device, num_classes: int = 2) -> nn.Module:
    checkpoint = torch.load(model_path, map_location="cpu")
    pretrained_name = "slowfast_r50"
    args = checkpoint.get("args", {})
    if isinstance(args, dict):
        pretrained_name = args.get("model", pretrained_name)
    model = torch.hub.load("facebookresearch/pytorchvideo", pretrained_name, pretrained=True)
    if hasattr(model, "blocks") and hasattr(model.blocks[-1], "proj") and isinstance(model.blocks[-1].proj, nn.Linear):
        in_features = model.blocks[-1].proj.in_features
        model.blocks[-1].proj = nn.Linear(in_features, num_classes)
    else:
        last_linear_name = None
        last_linear = None
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                last_linear_name = name
                last_linear = module
        if last_linear is None:
            raise RuntimeError("Could not find a Linear head to replace in SlowFast model.")
        parent = model
        parts = last_linear_name.split(".")
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], nn.Linear(last_linear.in_features, num_classes))

    _replace_global_avgpool_with_adaptive(model)
    state_dict = checkpoint.get("model") or checkpoint.get("model_state_dict") or checkpoint
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        logging.warning("SlowFast load: missing keys: %s", missing)
    if unexpected:
        logging.warning("SlowFast load: unexpected keys: %s", unexpected)
    model.to(device)
    model.eval()
    return model


def _uniform_sample_indices(num_total: int, num_samples: int) -> np.ndarray:
    if num_total <= 0:
        return np.zeros((num_samples,), dtype=np.int64)
    if num_total >= num_samples:
        idx = np.linspace(0, num_total - 1, num=num_samples)
        return np.round(idx).astype(np.int64)
    idx = np.linspace(0, num_total - 1, num=num_total)
    idx = np.round(idx).astype(np.int64).tolist()
    idx += [idx[-1]] * (num_samples - len(idx))
    return np.array(idx, dtype=np.int64)


def _pack_pathway(frames_cthw: torch.Tensor, alpha: int) -> List[torch.Tensor]:
    c, t, h, w = frames_cthw.shape
    slow_t = max(1, t // alpha)
    idx = torch.linspace(0, t - 1, steps=slow_t).round().long().to(frames_cthw.device)
    slow = frames_cthw.index_select(dim=1, index=idx)
    fast = frames_cthw
    return [slow, fast]


def preprocess_slowfast_from_crops(
    crops_bgr: List[np.ndarray],
    resize: int = 112,
    fast_frames: int = FAST_FRAMES,
    alpha: int = 4,
) -> List[torch.Tensor]:
    idx = _uniform_sample_indices(len(crops_bgr), fast_frames)
    sampled = [crops_bgr[i] for i in idx]
    x = torch.from_numpy(np.stack(sampled, axis=0)).permute(0, 3, 1, 2).float() / 255.0  # (T,3,H,W)
    if x.shape[-1] != resize or x.shape[-2] != resize:
        x = F.interpolate(x, size=(resize, resize), mode="bilinear", align_corners=False)
    x = (x - SLOWFAST_MEAN) / SLOWFAST_STD
    x = x.permute(1, 0, 2, 3).contiguous()  # (C,T,H,W)
    return _pack_pathway(x, alpha=alpha)


def select_device(device_arg: str) -> torch.device:
    """Pick device with preference cuda > mps > cpu when auto."""
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_shot_model(model_path: Path, device: torch.device) -> ShotDetectorResNetLSTM:
    """Load a trained shot model (ResNet+LSTM or ViT) with checkpoint-aware config."""
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    config = checkpoint.get("config", {}) or {}
    state_dict_keys = set(checkpoint.get("model_state_dict", {}).keys())
    if "vit_name" in config:
        # Determine architecture version by keys
        if any(k.startswith("pool.") for k in state_dict_keys):
            model = ViTTemporalShotClassifier(
                vit_name=config.get("vit_name", "vit_base_patch16_224"),
                pretrained=False,
                d_model=config.get("d_model"),
                nhead=config.get("nhead", 8),
                num_temporal_layers=config.get("num_temporal_layers", 4),
                max_T=config.get("max_T", 360),
                dropout=config.get("dropout", 0.1),
                add_clip_cls=config.get("add_clip_cls", True),
                img_size=config.get("crop_size", 224),
            )
        else:
            model = ViTTemporalShotClassifierLegacy(
                vit_name=config.get("vit_name", "vit_base_patch16_224"),
                pretrained=False,
                d_model=config.get("d_model"),
                nhead=config.get("nhead", 8),
                num_temporal_layers=config.get("num_temporal_layers", 4),
                max_T=config.get("max_T", 360),
                dropout=config.get("dropout", 0.1),
                add_clip_cls=config.get("add_clip_cls", True),
                img_size=config.get("crop_size", 224),
                mil_pooling=config.get("mil_pooling", "logsumexp"),
                mil_alpha=config.get("mil_alpha", 10.0),
                mil_topk=config.get("mil_topk", 8),
            )
        model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        model.to(device)
        model.eval()
        return model, "vit", config

    # ResNet+LSTM model
    hidden_dim = config.get("hidden_dim", 128)
    num_layers = config.get("num_layers", 1)
    dropout = config.get("dropout", 0.3)
    num_classes = config.get("num_classes", 2)
    pooling = config.get("pooling", "last")
    input_dropout = config.get("input_dropout")

    model = ShotDetectorResNetLSTM(
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        num_classes=num_classes,
        dropout=dropout,
        pooling=pooling,
        input_dropout=input_dropout,
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    model.to(device)
    model.eval()
    return model, "resnet_lstm", config


def load_yolo(model_path: Path, device: torch.device) -> YOLO:
    """Load YOLO weights and move to device."""
    yolo = YOLO(str(model_path))
    try:
        yolo.to(device)
    except Exception:
        # ultralytics handles device internally; fallback silently on CPU if needed
        logging.warning("Falling back to YOLO default device.")
    return yolo


def detect_ball(yolo: YOLO, frame: np.ndarray, conf_thres: float) -> Optional[Tuple[int, int, int, int, float]]:
    """Return xyxy + conf for highest-confidence ball detection (class 0)."""
    results = yolo(frame, conf=conf_thres, verbose=False)[0]
    return extract_box_from_result(results, conf_thres)


def extract_box_from_result(result, conf_thres: float) -> Optional[Tuple[int, int, int, int, float]]:
    """Extract xyxy + conf for highest-confidence ball detection (class 0) from YOLO result."""
    if result.boxes is None or len(result.boxes) == 0:
        return None

    boxes = result.boxes
    # Filter to ball class (0); if absent, allow any class to avoid empty frames
    cls = boxes.cls.cpu().numpy().astype(int)
    conf = boxes.conf.cpu().numpy()
    xyxy = boxes.xyxy.cpu().numpy()

    ball_indices = np.where(cls == 0)[0]
    candidates = ball_indices if len(ball_indices) else np.arange(len(boxes))
    best_idx = candidates[np.argmax(conf[candidates])]
    x1, y1, x2, y2 = xyxy[best_idx].astype(int)
    return x1, y1, x2, y2, float(conf[best_idx])


def extract_box_for_class(result, class_id: int) -> Optional[Tuple[int, int, int, int, float]]:
    if result is None or result.boxes is None or len(result.boxes) == 0:
        return None
    boxes = result.boxes
    cls = boxes.cls.cpu().numpy().astype(int)
    conf = boxes.conf.cpu().numpy()
    xyxy = boxes.xyxy.cpu().numpy()
    cls_indices = np.where(cls == class_id)[0]
    if len(cls_indices) == 0:
        return None
    best_idx = cls_indices[np.argmax(conf[cls_indices])]
    x1, y1, x2, y2 = xyxy[best_idx].astype(int)
    return x1, y1, x2, y2, float(conf[best_idx])


def crop_ball(
    frame: np.ndarray,
    box: Optional[Tuple[int, int, int, int, float]],
    context: float,
    out_size: int,
    fallback_box: Optional[Tuple[int, int, int, int, float]] = None,
) -> np.ndarray:
    """
    Crop around the ball center with a fixed square size (min(h,w)//8).
    When a detection exists we center on it. Otherwise we reuse the last known
    detection center, falling back to the image center if no prior detection.
    """
    h, w = frame.shape[:2]
    side = max(1, min(h, w) // 2)
    center_box = box if box is not None else fallback_box
    if center_box is not None:
        cx = (center_box[0] + center_box[2]) / 2.0
        cy = (center_box[1] + center_box[3]) / 2.0
    else:
        cx = w / 2.0
        cy = h / 2.0

    half = side / 2.0
    x1 = int(max(0, math.floor(cx - half)))
    y1 = int(max(0, math.floor(cy - half)))
    x2 = int(min(w, math.ceil(cx + half)))
    y2 = int(min(h, math.ceil(cy + half)))

    if x2 <= x1:
        x2 = min(w, x1 + 1)
    if y2 <= y1:
        y2 = min(h, y1 + 1)

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        crop = frame  # fallback to whole frame if something went wrong
    return cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_LINEAR)


def preprocess_crop(crop_bgr: np.ndarray) -> torch.Tensor:
    """BGR -> RGB, float, normalize to ImageNet stats."""
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(crop_rgb).permute(2, 0, 1).float() / 255.0
    return (tensor - IMAGENET_MEAN) / IMAGENET_STD


@dataclass
class DetectionInfo:
    frame_idx: int
    box: Optional[Tuple[int, int, int, int, float]]
    embedding: Optional[np.ndarray]
    conf: float

BALL_CLASS_NAMES = {"ball", "0"}


def is_ball_class(class_name: str) -> bool:
    return class_name.lower() in BALL_CLASS_NAMES


def load_detections_from_log(log_path: Path) -> Dict[int, Tuple[int, int, int, int, float]]:
    if not log_path.exists():
        raise FileNotFoundError(f"Detection log not found: {log_path}")
    detections: Dict[int, Tuple[int, int, int, int, float]] = {}
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if ":" not in line:
                continue
            frame_str, rest = line.split(":", 1)
            try:
                frame_idx = int(frame_str)
            except ValueError:
                continue

            best_conf = -1.0
            best_box = None
            for det_str in rest.split(";"):
                det_str = det_str.strip()
                if not det_str:
                    continue
                parts = det_str.split(",")
                if len(parts) < 6:
                    continue
                class_name = parts[0].strip()
                if not is_ball_class(class_name):
                    continue
                try:
                    x1 = int(float(parts[1]))
                    y1 = int(float(parts[2]))
                    x2 = int(float(parts[3]))
                    y2 = int(float(parts[4]))
                    conf = float(parts[5])
                except ValueError:
                    continue
                if conf > best_conf:
                    best_conf = conf
                    best_box = (x1, y1, x2, y2, conf)

            if best_box is not None:
                detections[frame_idx] = best_box
    return detections


def build_detection_entry(
    frame: np.ndarray,
    box: Optional[Tuple[int, int, int, int, float]],
    shot_model: nn.Module,
    model_type: str,
    device: torch.device,
    context: float,
    crop_size: int,
    frame_idx: int,
) -> DetectionInfo:
    embedding = None
    conf = 0.0
    if box is not None:
        conf = box[4]
        crop = crop_ball(frame, box, context=context, out_size=crop_size)
        crop_tensor = preprocess_crop(crop)
        # Only ResNet-based models expose .resnet; ViT path skips per-frame embedding
        if model_type != "vit":
            with torch.no_grad():
                feat = shot_model.resnet(crop_tensor.unsqueeze(0).to(device))
            embedding = feat.view(-1).cpu().numpy().astype(np.float32)
        else:
            # Provide a placeholder embedding so tracking that expects embeddings can operate
            embedding = np.ones(512, dtype=np.float32)
            embedding /= np.linalg.norm(embedding) + 1e-6
    return DetectionInfo(frame_idx=frame_idx, box=box, embedding=embedding, conf=conf)


def draw_detection(
    frame: np.ndarray,
    box: Optional[Tuple[int, int, int, int, float]],
    status: str,
    show_shot: bool,
    shot_time_text: Optional[str] = None,
    shot_score_text: Optional[str] = None,
    shot_prob_text: Optional[str] = None,
    allow_ball_last: bool = True,
    shot_label_override: Optional[str] = None,
) -> np.ndarray:
    """Draw bounding box + label depending on status."""
    annotated = frame.copy()
    if box is not None:
        if status == "ball_last" and not allow_ball_last:
            pass
        else:
            x1, y1, x2, y2, conf = box
            if status == "removed":
                color = (0, 0, 255)  # red
                label = "ball_removed"
            elif status == "interpolated":
                color = (255, 0, 0)  # blue
                label = "ball_inter"
            elif status == "ball_last":
                color = (128, 0, 128)  # purple
                label = "ball_last"
            else:
                color = (0, 255, 0)  # green
                label = f"ball {conf:.2f}"

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                annotated,
                label,
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )
    if show_shot:
        if shot_label_override is not None:
            text = shot_label_override
        else:
            extra = ""
            if shot_time_text:
                extra += f" @ {shot_time_text}s"
            if shot_score_text:
                extra += f" | frame {shot_score_text}"
            if shot_prob_text:
                extra += f" | win {shot_prob_text}"
            text = f"SHOT DETECTED{extra}"
        cv2.putText(
            annotated,
            text,
            (40, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (0, 0, 255),
            3,
            cv2.LINE_AA,
        )
    return annotated


def rounded_imgsz_for_crop(crop: np.ndarray, fallback: int = 256) -> int:
    """Return a stride-aligned square size (multiple of 32) based on crop dimensions."""
    side = max(crop.shape[0], crop.shape[1])
    target = max(fallback, ((side + 31) // 32) * 32)
    return int(target)


def crop_around_ball(frame: np.ndarray, ball_box: Tuple[int, int, int, int, float], crop_size: int):
    """Return crop and its top-left offset into the original frame."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2, _ = ball_box
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    half = crop_size / 2.0
    left = int(max(0, cx - half))
    top = int(max(0, cy - half))
    right = int(min(w, left + crop_size))
    bottom = int(min(h, top + crop_size))
    if right - left < crop_size and right == w:
        left = max(0, w - crop_size)
    if bottom - top < crop_size and bottom == h:
        top = max(0, h - crop_size)
    crop = frame[top:bottom, left:right]
    return crop, left, top


def ball_is_inside_player(ball_bbox: Tuple[str, int, int, int, int, float], player_bbox: Tuple[str, int, int, int, int, float]) -> bool:
    # Treat possession condition as any intersection between ball bbox and player bbox.
    return box_iou(ball_bbox, player_bbox) > 0.0


def box_iou(a: Tuple[str, int, int, int, int, float], b: Tuple[str, int, int, int, int, float]) -> float:
    _, ax1, ay1, ax2, ay2, _ = a
    _, bx1, by1, bx2, by2, _ = b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    denom = area_a + area_b - inter + 1e-6
    return float(inter / denom) if denom > 0 else 0.0


def match_by_iou(prev_bbox: Optional[Tuple[str, int, int, int, int, float]], detections: List[Tuple[str, int, int, int, int, float]], iou_thresh: float) -> Optional[Tuple[str, int, int, int, int, float]]:
    if prev_bbox is None or not detections:
        return None
    best = None
    best_iou = -1.0
    for d in detections:
        i = box_iou(prev_bbox, d)
        if i > best_iou:
            best_iou = i
            best = d
    return best if best is not None and best_iou >= iou_thresh else None


def choose_best_containing_player(ball_bbox: Tuple[str, int, int, int, int, float], player_bboxes: List[Tuple[str, int, int, int, int, float]]) -> Optional[Tuple[str, int, int, int, int, float]]:
    candidates = [pb for pb in player_bboxes if ball_is_inside_player(ball_bbox, pb)]
    if not candidates:
        return None

    def area(pb):
        _, x1, y1, x2, y2, _ = pb
        return (x2 - x1) * (y2 - y1)

    return min(candidates, key=area)


def get_player_class_ids(names: Dict[int, str]) -> List[int]:
    player_ids = [idx for idx, name in names.items() if "player" in name.lower() or name.lower() == "person"]
    if not player_ids:
        raise RuntimeError("No class containing 'player' or 'person' found in player model names.")
    return player_ids


def annotate_players(
    frame: np.ndarray,
    player_boxes: List[Tuple[str, int, int, int, int, float]],
    possession_box: Optional[Tuple[str, int, int, int, int, float]] = None,
    possessor_label: Optional[str] = None,
) -> np.ndarray:
    """Draw players (green) and possessor (red)."""
    annotated = frame.copy()

    def _draw(boxes, color, override_name: Optional[str] = None):
        for name, x1, y1, x2, y2, conf in boxes:
            label_name = override_name if override_name is not None else name
            label = f"{label_name} {conf:.2f}"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                annotated,
                label,
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )

    for pb in player_boxes:
        is_possessor = possession_box is not None and pb == possession_box
        color = (0, 0, 255) if is_possessor else (0, 255, 0)
        _draw([pb], color, override_name=possessor_label if is_possessor else None)
    return annotated


def _expand_bbox_for_samurai(
    bbox: Tuple[int, int, int, int],
    scale: float,
    height: int,
    width: int,
) -> Tuple[int, int, int, int]:
    """Expand bbox by scale from center; clamp to image. bbox is (x1, y1, x2, y2)."""
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    w = (x2 - x1) * scale
    h = (y2 - y1) * scale
    x1_new = int(max(0, cx - w / 2))
    y1_new = int(max(0, cy - h / 2))
    x2_new = int(min(width, cx + w / 2))
    y2_new = int(min(height, cy + h / 2))
    return (x1_new, y1_new, x2_new, y2_new)


def _apply_possessor_mask(
    frame_bgr: np.ndarray,
    mask: Optional[np.ndarray],
    color_bgr: Tuple[int, int, int],
    alpha: float = 0.5,
) -> np.ndarray:
    """Overlay possessor mask on frame. Returns copy if mask is valid, else original."""
    if mask is None or not mask.any():
        return frame_bgr
    out = frame_bgr.copy()
    mask_img = np.zeros((*mask.shape, 3), dtype=np.uint8)
    mask_img[mask] = color_bgr
    out = cv2.addWeighted(out, 1.0, mask_img, alpha, 0)
    return out


def _ball_in_reach_by_center_distance(
    ball_bbox: Tuple[str, int, int, int, int, float],
    possessor_bbox: Tuple[int, int, int, int],
    max_distance_px: float,
) -> bool:
    """True if the distance from ball center to possessor bbox center is <= max_distance_px."""
    _, bx1, by1, bx2, by2, _ = ball_bbox
    bc_x = (bx1 + bx2) / 2.0
    bc_y = (by1 + by2) / 2.0
    px1, py1, px2, py2 = possessor_bbox
    pc_x = (px1 + px2) / 2.0
    pc_y = (py1 + py2) / 2.0
    dist = float(np.hypot(bc_x - pc_x, bc_y - pc_y))
    return dist <= max_distance_px


def _resolve_samurai_device(device_str: str) -> str:
    """Resolve device string for SAMURAI (cuda:0, mps, cpu)."""
    if device_str != "auto":
        return device_str
    if torch.cuda.is_available():
        return "cuda:0"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def crop_around_box_center(frame: np.ndarray, box: Tuple[int, int, int, int, float], crop_size: int):
    """Crop around a bbox center with fixed square size."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2, _ = box
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    half = crop_size / 2.0
    left = int(max(0, cx - half))
    top = int(max(0, cy - half))
    right = int(min(w, left + crop_size))
    bottom = int(min(h, top + crop_size))
    if right - left < crop_size and right == w:
        left = max(0, w - crop_size)
    if bottom - top < crop_size and bottom == h:
        top = max(0, h - crop_size)
    crop = frame[top:bottom, left:right]
    return crop, left, top


def detect_players(
    frame: np.ndarray,
    detectors: List[Tuple["YOLO", List[int]]],
    ball_box: Optional[Tuple[int, int, int, int, float]],
    possessor_box: Optional[Tuple[str, int, int, int, int, float]],
    ball_conditioned: bool,
    ball_crop_size: int,
    conf: float,
    iou: float,
    device: str,
    candidate_only: bool = False,
) -> List[Tuple[str, int, int, int, int, float]]:
    """Run player detectors, optionally inside a crop around ball or possessor."""
    boxes: List[Tuple[str, int, int, int, int, float]] = []

    def _run_on_image(img, off_x: int = 0, off_y: int = 0):
        imgsz_local = rounded_imgsz_for_crop(img, fallback=ball_crop_size)
        for det_model, det_classes in detectors:
            # If candidate_only is True, skip any detector whose names lack "player"/"players"/"basketball player"
            if candidate_only:
                if not any("player" in name.lower() for name in det_model.names.values()):
                    continue
            yolo_res = det_model.predict(
                source=img,
                imgsz=imgsz_local,
                conf=conf,
                iou=iou,
                device=device,
                classes=det_classes,
                verbose=False,
            )
            det_names = det_model.names
            for r in yolo_res:
                if r.boxes is None or len(r.boxes) == 0:
                    continue
                for b in r.boxes:
                    x1, y1, x2, y2 = b.xyxy[0].tolist()
                    conf_val = float(b.conf[0])
                    cls_id = int(b.cls[0])
                    name = det_names[cls_id]
                    boxes.append((name, int(x1) + off_x, int(y1) + off_y, int(x2) + off_x, int(y2) + off_y, conf_val))

    # Possessor-first: if possessor exists, always center crop on possessor (ignore ball for detection)
    if ball_conditioned and possessor_box is not None:
        crop, off_x, off_y = crop_around_box_center(frame, possessor_box[1:], ball_crop_size)
        _run_on_image(crop, off_x=off_x, off_y=off_y)
    elif ball_conditioned and ball_box is not None:
        crop, off_x, off_y = crop_around_ball(frame, ball_box, ball_crop_size)
        _run_on_image(crop, off_x=off_x, off_y=off_y)
    else:
        _run_on_image(frame, off_x=0, off_y=0)

    return boxes


def create_writer(path: Path, fps: float, width: int, height: int):
    """Create an MP4 writer."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    return writer


# ------------------------------------------------------------------------------
# Tracking utilities
# ------------------------------------------------------------------------------


def _box_to_state(box: Tuple[int, int, int, int, float]) -> np.ndarray:
    x1, y1, x2, y2, _ = box
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    w = x2 - x1
    h = y2 - y1
    return np.array([cx, cy, w, h], dtype=np.float32)


def _state_to_box(state: np.ndarray, conf: float) -> Tuple[int, int, int, int, float]:
    cx, cy, w, h = state
    x1 = int(cx - w / 2)
    y1 = int(cy - h / 2)
    x2 = int(cx + w / 2)
    y2 = int(cy + h / 2)
    return x1, y1, x2, y2, conf


def run_kalman_gated(
    detections: List[Optional[Tuple[int, int, int, int, float]]],
    fps: float,
    window_sec: float,
) -> List[Optional[Tuple[int, int, int, int, float]]]:
    """Kalman-style tracker with heuristic gating to reject outliers and fill gaps."""
    dt = 1.0 / max(fps, 1e-3)
    state: Optional[np.ndarray] = None  # [cx, cy, w, h, vx, vy, vw, vh]
    boxes_trk: List[Optional[Tuple[int, int, int, int, float]]] = []

    # Motion / update matrices
    F = np.eye(8, dtype=np.float32)
    for i in range(4):
        F[i, i + 4] = dt
    H = np.zeros((4, 8), dtype=np.float32)
    H[0, 0] = H[1, 1] = H[2, 2] = H[3, 3] = 1.0
    Q = np.eye(8, dtype=np.float32) * 0.01  # process noise
    R = np.eye(4, dtype=np.float32) * 1.0   # measurement noise
    P = np.eye(8, dtype=np.float32)

    max_jump = 120.0  # pixels; gating for outliers

    for det in detections:
        # Predict
        if state is not None:
            state = F @ state
            P = F @ P @ F.T + Q

        if det is None:
            # No measurement, use prediction if exists
            if state is None:
                boxes_trk.append(None)
            else:
                boxes_trk.append(_state_to_box(state[:4], conf=0.0))
            continue

        z = _box_to_state(det)  # measurement

        if state is None:
            # Initialize
            state = np.concatenate([z, np.zeros(4, dtype=np.float32)])
            boxes_trk.append(det)
            continue

        # Innovation
        y = z - (H @ state)
        jump = float(np.linalg.norm(y[:2]))
        conf = det[4]
        alpha = 1.0
        if jump > max_jump:
            alpha *= 0.2
        if conf < 0.2:
            alpha *= 0.5

        # Kalman update with gating
        S = H @ P @ H.T + R
        K = P @ H.T @ np.linalg.inv(S)
        state = state + alpha * (K @ y)
        P = (np.eye(8, dtype=np.float32) - K @ H) @ P

        boxes_trk.append(_state_to_box(state[:4], conf=conf))

    # Simple smoothing over a window to reduce jitter
    smooth = int(max(1, round(window_sec * fps / 6)))
    if smooth > 1:
        cx, cy, w, h, confs = [], [], [], [], []
        for b in boxes_trk:
            if b is None:
                cx.append(np.nan); cy.append(np.nan); w.append(np.nan); h.append(np.nan); confs.append(0.0)
            else:
                c = _box_to_state(b)
                cx.append(c[0]); cy.append(c[1]); w.append(c[2]); h.append(c[3]); confs.append(b[4])
        def _filt(arr):
            out = []
            for i in range(len(arr)):
                lo = max(0, i - smooth)
                hi = min(len(arr), i + smooth + 1)
                window = [v for v in arr[lo:hi] if not np.isnan(v)]
                out.append(np.median(window) if window else np.nan)
            return out
        cx_f, cy_f, w_f, h_f = _filt(cx), _filt(cy), _filt(w), _filt(h)
        boxes_trk = []
        for i in range(len(cx_f)):
            if np.isnan(cx_f[i]) or np.isnan(cy_f[i]) or np.isnan(w_f[i]) or np.isnan(h_f[i]):
                boxes_trk.append(None)
            else:
                boxes_trk.append(_state_to_box(np.array([cx_f[i], cy_f[i], w_f[i], h_f[i]]), confs[i]))

    return boxes_trk


def run_neural_smoother(
    infos: List[DetectionInfo],
    fps: float,
    window_sec: float,
    interp_gap_sec: float,
    similarity_threshold: float = 0.65,
) -> Tuple[List[Optional[Tuple[int, int, int, int, float]]], List[Optional[np.ndarray]], List[str]]:
    """Keep detections from the largest embedding cluster and interpolate between them."""
    max_gap = max(1, int(round(interp_gap_sec * fps)))
    embed_indices = [i for i, info in enumerate(infos) if info.embedding is not None]

    if not embed_indices:
        statuses = ["detected" if info.box is not None else "none" for info in infos]
        return [info.box for info in infos], [info.embedding for info in infos], statuses

    # Build similarity graph
    neighbors: Dict[int, List[int]] = {i: [] for i in embed_indices}
    for idx in embed_indices:
        for jdx in embed_indices:
            if jdx <= idx:
                continue
            emb_i = infos[idx].embedding
            emb_j = infos[jdx].embedding
            if emb_i is None or emb_j is None:
                continue
            sim = float(
                np.dot(emb_i, emb_j)
                / (np.linalg.norm(emb_i) * np.linalg.norm(emb_j) + 1e-6)
            )
            if sim >= similarity_threshold:
                neighbors[idx].append(jdx)
                neighbors[jdx].append(idx)

    # Find largest connected component via BFS (clusters include self)
    visited = set()
    clusters: List[List[int]] = []
    for idx in embed_indices:
        if idx in visited:
            continue
        stack = [idx]
        component = []
        while stack:
            node = stack.pop()
            if node in visited:
                continue
            visited.add(node)
            component.append(node)
            for nbr in neighbors.get(node, []):
                if nbr not in visited:
                    stack.append(nbr)
        clusters.append(component)

    if not clusters:
        accepted = []
    else:
        largest = max(clusters, key=len)
        accepted = sorted(largest)

    statuses: List[str] = ["none"] * len(infos)
    boxes: List[Optional[Tuple[int, int, int, int, float]]] = [None] * len(infos)
    embeddings: List[Optional[np.ndarray]] = [None] * len(infos)
    for i in accepted:
        info = infos[i]
        if info.box is not None:
            boxes[i] = info.box
            embeddings[i] = info.embedding
            statuses[i] = "accepted"

    for i, info in enumerate(infos):
        if info.box is not None and statuses[i] == "none":
            statuses[i] = "removed"

    # Interpolate between accepted detections up to gap limit
    for k in range(len(accepted) - 1):
        i1 = accepted[k]
        i2 = accepted[k + 1]
        gap = i2 - i1 - 1
        if gap <= 0 or gap > max_gap:
            continue
        box1 = boxes[i1]
        box2 = boxes[i2]
        if box1 is None or box2 is None:
            continue
        state1 = _box_to_state(box1)
        state2 = _box_to_state(box2)
        for j in range(i1 + 1, i2):
            t = (j - i1) / (i2 - i1)
            interp_state = state1 * (1 - t) + state2 * t
            conf = box1[4] * (1 - t) + box2[4] * t
            boxes[j] = _state_to_box(interp_state, conf)
            emb1 = embeddings[i1]
            emb2 = embeddings[i2]
            if emb1 is not None and emb2 is not None:
                embeddings[j] = emb1 * (1 - t) + emb2 * t
                statuses[j] = "interpolated"

    return boxes, embeddings, statuses


def apply_tracking(
    infos: List[DetectionInfo],
    fps: float,
    mode: str,
    window_sec: float,
    interp_gap_sec: float,
    similarity_threshold: float,
) -> Tuple[List[Optional[Tuple[int, int, int, int, float]]], List[Optional[np.ndarray]], List[str], dict]:
    empty_stats = {}
    if mode == "none":
        boxes = [info.box for info in infos]
        embeddings = [info.embedding for info in infos]
        statuses = ["detected" if info.box is not None else "none" for info in infos]
        return boxes, embeddings, statuses, empty_stats
    if mode == "kalman":
        logging.info("Stage 2: Tracking (Kalman + gate)")
        boxes = run_kalman_gated([info.box for info in infos], fps=fps, window_sec=window_sec)
        embeddings = [info.embedding if box is not None else None for info, box in zip(infos, boxes)]
        statuses = ["accepted" if box is not None else "none" for box in boxes]
        return boxes, embeddings, statuses, empty_stats
    if mode == "neural":
        logging.info("Stage 2: Tracking (neural smoothing + embeddings)")
        boxes, embeddings, statuses = run_neural_smoother(
            infos,
            fps=fps,
            window_sec=window_sec,
            interp_gap_sec=interp_gap_sec,
            similarity_threshold=similarity_threshold,
        )
        return boxes, embeddings, statuses, empty_stats
    if mode == "window":
        # Note: This function is called per window when tracking_mode == "window"
        # window_sec is the size of the current window being processed
        track_dets = [
            TrackDet(frame_idx=i, box=info.box, embedding=info.embedding)
            for i, info in enumerate(infos)
        ]
        gap_max = int(max(1, round(window_sec * fps)))  # gap_max is based on window size
        gap_fill_max = int(max(1, round(interp_gap_sec * fps)))
        # Reasonable defaults; can be surfaced later if needed
        v_max = 80.0  # pixels per frame
        v_max = 30.0
        similarity_threshold = 0.4
        gap_max = 20
        boxes, statuses, stats = track_window(
            track_dets,
            fps=fps,
            v_max=v_max,
            gap_max=gap_max,
            gap_fill_max=gap_fill_max,
            sim_min=similarity_threshold,
        )
        embeddings = [info.embedding if box is not None else None for info, box in zip(infos, boxes)]
        return boxes, embeddings, statuses, stats
    raise ValueError(f"Unknown tracking mode: {mode}")


def sample_to_length(seq: List[np.ndarray], target_len: int) -> np.ndarray:
    """Uniformly sample or pad a list of vectors to target length."""
    if not seq:
        return np.zeros((target_len, 512), dtype=np.float32)
    if len(seq) >= target_len:
        idx = np.linspace(0, len(seq) - 1, target_len).astype(int)
        return np.stack([seq[i] for i in idx], axis=0)
    # Pad by repeating last embedding
    pad_count = target_len - len(seq)
    return np.concatenate([np.stack(seq, axis=0), np.repeat(seq[-1][None, :], pad_count, axis=0)], axis=0)


def sample_crops_to_length(crops: List[torch.Tensor], target_len: int) -> torch.Tensor:
    """Uniformly sample or pad a list of crop tensors to target length."""
    if not crops:
        return torch.zeros((target_len, 3, 224, 224), dtype=torch.float32)
    if len(crops) >= target_len:
        idx = np.linspace(0, len(crops) - 1, target_len).astype(int)
        return torch.stack([crops[i] for i in idx], dim=0)
    pad_count = target_len - len(crops)
    return torch.cat([torch.stack(crops, dim=0), crops[-1].unsqueeze(0).repeat(pad_count, 1, 1, 1)], dim=0)


def extract_embeddings(
    model: ShotDetectorResNetLSTM,
    crops: List[torch.Tensor],
    device: torch.device,
) -> List[np.ndarray]:
    """Run ResNet once per frame to get 512D embeddings."""
    embeddings = []
    with tqdm(total=len(crops), desc="Extracting embeddings", unit="frame") as bar:
        for crop in crops:
            with torch.no_grad():
                feat = model.resnet(crop.unsqueeze(0).to(device))  # (1,512,1,1)
            embeddings.append(feat.view(-1).cpu().numpy().astype(np.float32))
            bar.update(1)
    return embeddings


def run_windows(
    embeddings: List[np.ndarray],
    fps: float,
    window_sec: float,
    stride_sec: float,
    target_len: int,
    model: ShotDetectorResNetLSTM,
    device: torch.device,
    shot_threshold: float,
) -> List[dict]:
    """Slide over embeddings and run LSTM classifier."""
    window_frames = max(1, int(window_sec * fps))
    stride_frames = max(1, int(stride_sec * fps))

    results = []
    total_frames = len(embeddings)
    windows = []
    start = 0
    while start < total_frames:
        end = min(total_frames, start + window_frames)
        windows.append((start, end))
        start += stride_frames

    logging.info("Stage 3: Classifying %d sliding windows", len(windows))
    with tqdm(total=len(windows), desc="Classifying windows", unit="window") as bar:
        for start_idx, end_idx in windows:
            window_embeds = embeddings[start_idx:end_idx]
            window_resampled = sample_to_length(window_embeds, target_len)  # (T,512)
            with torch.no_grad():
                feats = torch.from_numpy(window_resampled).unsqueeze(0).to(device)  # (1,T,512)
                lstm_out, _ = model.lstm(feats)
                logits = model.classifier(lstm_out[:, -1, :])
                prob = torch.softmax(logits, dim=1)[0, 1].item()

            results.append(
                {
                    "start_frame": int(start_idx),
                    "end_frame": int(end_idx - 1),
                    "start_time": start_idx / fps,
                    "end_time": end_idx / fps,
                    "shot_prob": prob,
                    "is_shot": prob >= shot_threshold,
                }
            )
            bar.update(1)

    return results


def run_windows_vit(
    crops: List[torch.Tensor],
    fps: float,
    window_sec: float,
    stride_sec: float,
    target_len: int,
    model: ViTTemporalShotClassifier,
    device: torch.device,
    shot_threshold: float,
    mil_pooling: str,
    mil_alpha: float,
    mil_topk: int,
) -> List[dict]:
    """Slide over crops and run ViT temporal classifier."""
    window_frames = max(1, int(window_sec * fps))
    stride_frames = max(1, int(stride_sec * fps))

    results = []
    total_frames = len(crops)
    windows = []
    start = 0
    while start < total_frames:
        end = min(total_frames, start + window_frames)
        windows.append((start, end))
        start += stride_frames

    logging.info("Stage 3: Classifying %d sliding windows (ViT)", len(windows))
    with tqdm(total=len(windows), desc="Classifying windows", unit="window") as bar:
        for start_idx, end_idx in windows:
            window_crops = crops[start_idx:end_idx]
            window_resampled = sample_crops_to_length(window_crops, target_len)  # (T,3,H,W)
            with torch.no_grad():
                feats = window_resampled.unsqueeze(0).to(device)  # (1,T,3,H,W)
                clip_logit, frame_weights = model(feats)  # frame_weights: (1,T), softmax over T
                weights = frame_weights[0]  # (T,)

                # Clip score from attention-pooled clip vector
                prob = torch.sigmoid(clip_logit)[0, 0].item()

                # Choose shot time using center of the best consecutive top-k frames (k ≈ mil_topk)
                k = max(1, min(mil_topk, weights.shape[0]))
                # sliding window sum
                cumsum = torch.cumsum(torch.cat([torch.zeros(1, device=weights.device), weights], dim=0), dim=0)
                window_sums = cumsum[k:] - cumsum[:-k]  # (T-k+1)
                best_start = int(window_sums.argmax().item())
                t_star = best_start + k // 2  # center of best window

                shot_score_frame = weights[t_star].item()

            results.append(
                {
                    "start_frame": int(start_idx),
                    "end_frame": int(end_idx - 1),
                    "start_time": start_idx / fps,
                    "end_time": end_idx / fps,
                    "shot_prob": prob,
                    "is_shot": prob >= shot_threshold,
                    "shot_frame_in_window": t_star,
                    "shot_time": (start_idx + t_star) / fps,
                    "shot_score_frame": shot_score_frame,
                }
            )
            bar.update(1)

    return results


def run_windows_slowfast(
    crops_bgr: List[np.ndarray],
    fps: float,
    window_sec: float,
    stride_sec: float,
    model: nn.Module,
    device: torch.device,
    made_threshold: float,
    fast_frames: int = FAST_FRAMES,
    alpha: int = 4,
    resize: int = 112,
    shot_results: Optional[List[dict]] = None,
) -> List[dict]:
    """Slide over rim crops and run SlowFast made/missed classifier; only run on shot windows if provided."""
    window_frames = max(1, int(window_sec * fps))
    stride_frames = max(1, int(stride_sec * fps))

    results = []
    total_frames = len(crops_bgr)
    windows = []
    start = 0
    while start < total_frames:
        end = min(total_frames, start + window_frames)
        windows.append((start, end))
        start += stride_frames

    logging.info("Stage 4: Classifying %d sliding windows (SlowFast made/missed)", len(windows))
    with tqdm(total=len(windows), desc="Made/missed (SlowFast)", unit="window") as bar:
        for idx, (start_idx, end_idx) in enumerate(windows):
            is_shot = shot_results[idx]["is_shot"] if shot_results and idx < len(shot_results) else True
            if is_shot:
                window_crops = crops_bgr[start_idx:end_idx]
                clip = preprocess_slowfast_from_crops(
                    window_crops,
                    resize=resize,
                    fast_frames=fast_frames,
                    alpha=alpha,
                )
                clip = [v.unsqueeze(0).to(device) for v in clip]  # batch size 1
                with torch.no_grad():
                    logits = model(clip)
                    probs = torch.softmax(logits, dim=1)
                    made_prob = probs[0, 1].item()
            else:
                made_prob = 0.0

            results.append(
                {
                    "start_frame": int(start_idx),
                    "end_frame": int(end_idx - 1),
                    "start_time": start_idx / fps,
                    "end_time": end_idx / fps,
                    "shot_prob": made_prob,
                    "is_shot": bool(is_shot),
                }
            )
            bar.update(1)

    return results


def _banner_frames_from_three_consecutive(results: List[dict], total_frames: int) -> Set[int]:
    """
    Mark frames for SHOT_DETECTED banner using non-overlapping triplets of consecutive shot windows.
    For any sequence of consecutive shot windows, split into chunks of size 3 in order
    (e.g., windows 1-3, then 4-6) and mark the overlap of each full chunk.
    """
    shot_frames: Set[int] = set()
    n = len(results)
    i = 0
    while i < n:
        if not results[i]["is_shot"]:
            i += 1
            continue
        run = []
        j = i
        while j < n and results[j]["is_shot"]:
            run.append(results[j])
            j += 1
        # process run in non-overlapping chunks of size 3
        chunk_start = 0
        while chunk_start + 3 <= len(run):
            trio = run[chunk_start : chunk_start + 3]
            overlap_start = max(r["start_frame"] for r in trio)
            overlap_end = min(r["end_frame"] for r in trio)
            if overlap_start <= overlap_end:
                for f in range(overlap_start, min(overlap_end + 1, total_frames)):
                    shot_frames.add(f)
            chunk_start += 3
        i = j
    return shot_frames


# ------------------------------------------------------------------------------
# Main pipeline
# ------------------------------------------------------------------------------


def process_video(
    video_path: Path,
    yolo_model_path: Path,
    yolo_rim_model_path: Optional[Path],
    shot_model_path: Path,
    device_str: str,
    window_sec: float,
    stride_sec: float,
    conf_thres: float,
    context: float,
    crop_size: int,
    rim_crop_size: int,
    shot_threshold: float,
    output_json: Optional[Path],
    output_video: Optional[Path],
    output_video_clean: Optional[Path],
    tracking_mode: str,
    tracking_window: float,
    tracking_window_stride: float,
    tracking_interp_gap: float,
    tracking_similarity_threshold: float,
    fill_no_detection_frames_with_last: bool,
    yolo_detections_log: Optional[Path] = None,
    made_missed_model_path: Optional[Path] = None,
    made_missed_threshold: float = 0.5,
    made_window_sec: float = 6.0,
    tracking_output_log: Optional[Path] = None,
    player_model_path: Optional[Path] = None,
    player_yolo_model_path: Optional[Path] = None,
    ball_conditioned_players: bool = True,
    ball_crop_size: int = 256,
    possession_window: float = 0.3,
    possession_lost_window: float = 0.3,
    track_iou_threshold: float = 0.25,
    player_conf: Optional[float] = None,
    player_iou: float = 0.5,
    samurai_model_path: Optional[Path] = None,
    samurai_mask_color: Tuple[int, int, int] = (255, 0, 0),
    samurai_mask_alpha: float = 0.5,
    possession_lost_distance: float = 250.0,
) -> List[dict]:
    device = select_device(device_str)
    logging.info("Using device: %s", device)

    if tracking_mode != "window":
        logging.warning("Forcing tracking_mode to 'window'.")
        tracking_mode = "window"

    yolo = None
    rim_yolo = None
    if yolo_detections_log is None:
        yolo = load_yolo(yolo_model_path, device)
    if yolo_rim_model_path is not None:
        rim_yolo = load_yolo(yolo_rim_model_path, device)
    shot_model, model_type, model_config = load_shot_model(shot_model_path, device)
    made_model = None
    made_model_type = None
    made_model_config: dict = {}
    if made_missed_model_path:
        made_model = load_slowfast(made_missed_model_path, device, num_classes=2)
        made_model_type = "slowfast"
        made_model_config = {"fast_frames": FAST_FRAMES, "alpha": 4, "resize": 112}

    player_model = None
    player_detectors: List[Tuple["YOLO", List[int]]] = []
    if player_model_path is not None:
        player_model = YOLO(str(player_model_path))
        player_class_ids = get_player_class_ids(player_model.names)
        player_detectors.append((player_model, player_class_ids))
        logging.info("Loaded player model with class ids: %s", player_class_ids)
    else:
        raise ValueError("player_model_path is required for combined pipeline.")

    player_person_model: Optional["YOLO"] = None
    if player_yolo_model_path is not None:
        player_person_model = YOLO(str(player_yolo_model_path))
        person_ids = [idx for idx, name in player_person_model.names.items() if name.lower() == "person"]
        if not person_ids:
            raise RuntimeError("Provided player_yolo_model has no 'person' class.")
        player_detectors.append((player_person_model, person_ids))
        logging.info("Loaded secondary player detector with person ids: %s", person_ids)
    player_conf_val = player_conf if player_conf is not None else conf_thres

    use_samurai = samurai_model_path is not None
    samurai_predictor: Any = None
    samurai_device_str: str = "cpu"
    if use_samurai:
        if load_samurai_predictor is None or track_possessor_with_samurai is None:
            raise ImportError(
                "SAMURAI is required when --samurai-model-path is set. "
                "See INSTALL_SAMURAI.md or install the samurai_player_tracker dependency."
            )
        samurai_device_str = _resolve_samurai_device(device_str)
        logging.info("Loading SAMURAI predictor from %s (device=%s)...", samurai_model_path, samurai_device_str)
        samurai_predictor = load_samurai_predictor(str(samurai_model_path), samurai_device_str)
        logging.info("SAMURAI predictor loaded.")

    if model_type == "vit":
        crop_size = int(model_config.get("crop_size", crop_size))
        logging.info("Detected ViT model; using crop_size=%d from checkpoint.", crop_size)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    logging.info("Video: %s | fps=%.2f | frames=%d", video_path.name, fps, total_frames)

    frame_idx = 0

    detection_bar = tqdm(total=total_frames, desc="Detecting frames", unit="frame")
    detection_info: List[DetectionInfo] = []
    rim_boxes: List[Optional[Tuple[int, int, int, int, float]]] = []

    if yolo_detections_log is not None:
        logging.info("Stage 1: Loading detections from log %s", yolo_detections_log)
        detection_map = load_detections_from_log(yolo_detections_log)
        logging.info("Loaded %d logged detections (%d frames without detections)", len(detection_map), max(0, total_frames - len(detection_map)))
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            box = detection_map.get(frame_idx)
            rim_box = None
            if rim_yolo is not None:
                rim_result = rim_yolo(frame, conf=conf_thres, verbose=False)[0]
                rim_box = extract_box_for_class(rim_result, class_id=4)
            detection_info.append(
                build_detection_entry(
                    frame=frame,
                    box=box,
                    shot_model=shot_model,
                    model_type=model_type,
                    device=device,
                    context=context,
                    crop_size=crop_size,
                    frame_idx=frame_idx,
                )
            )
            rim_boxes.append(rim_box)
            detection_bar.update(1)
            frame_idx += 1
    else:
        logging.info("Stage 1: Running YOLO ball detection on %d frames", total_frames)
        batch_size = 32
        frames_batch = []
        frame_indices_batch = []
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frames_batch.append(frame)
            frame_indices_batch.append(frame_idx)
            frame_idx += 1

            if len(frames_batch) >= batch_size:
                batch_results = yolo(frames_batch, conf=conf_thres, verbose=False)
                rim_batch_results = None
                if rim_yolo is not None:
                    rim_batch_results = rim_yolo(frames_batch, conf=conf_thres, verbose=False)
                for i, (frame_item, result) in enumerate(zip(frames_batch, batch_results)):
                    idx = frame_indices_batch[i]
                    box = extract_box_from_result(result, conf_thres)
                    rim_box = None
                    if rim_batch_results is not None:
                        rim_box = extract_box_for_class(rim_batch_results[i], class_id=4)
                    detection_info.append(
                        build_detection_entry(
                            frame=frame_item,
                            box=box,
                            shot_model=shot_model,
                            model_type=model_type,
                            device=device,
                            context=context,
                            crop_size=crop_size,
                            frame_idx=idx,
                        )
                    )
                    rim_boxes.append(rim_box)
                    detection_bar.update(1)
                frames_batch = []
                frame_indices_batch = []

        if frames_batch:
            batch_results = yolo(frames_batch, conf=conf_thres, verbose=False)
            rim_batch_results = None
            if rim_yolo is not None:
                rim_batch_results = rim_yolo(frames_batch, conf=conf_thres, verbose=False)
            for i, (frame_item, result) in enumerate(zip(frames_batch, batch_results)):
                idx = frame_indices_batch[i]
                box = extract_box_from_result(result, conf_thres)
                rim_box = None
                if rim_batch_results is not None:
                    rim_box = extract_box_for_class(rim_batch_results[i], class_id=4)
                detection_info.append(
                    build_detection_entry(
                        frame=frame_item,
                        box=box,
                        shot_model=shot_model,
                        model_type=model_type,
                        device=device,
                        context=context,
                        crop_size=crop_size,
                        frame_idx=idx,
                    )
                )
                rim_boxes.append(rim_box)
                detection_bar.update(1)

    detection_bar.close()
    cap.release()

    total_frames = len(detection_info)

    logging.info("Frames detected: %d", len(detection_info))

    # Tracking stage - apply per window if using windowed tracking
    if tracking_mode == "window":
        logging.info("Stage 2: Tracking (windowed DP tracker) - processing per window")
        window_frames = max(1, int(tracking_window * fps))
        stride_frames = max(1, int(stride_sec * fps))
        tracking_window_stride_frames = max(1, int(tracking_window_stride * fps))
        
        # Create windows (same logic as run_windows)
        windows = []
        start = 0
        while start < total_frames:
            end = min(total_frames, start + window_frames)
            windows.append((start, end))
            start += tracking_window_stride_frames
        
        logging.info("Processing %d tracking windows", len(windows))
        
        # Initialize output arrays
        tracked_boxes = [None] * total_frames
        tracked_embeddings = [None] * total_frames
        tracked_statuses = ["none"] * total_frames
        frame_centrality = [-float('inf')] * total_frames  # Track which window is most central for each frame
        
        # Aggregate statistics across all windows
        aggregate_stats = {
            'total_detections': 0,
            'accepted': 0,
            'removed': 0,
            'interpolated': 0,
            'removed_no_edge_to_accepted': 0,
            'removed_failed_velocity_to_accepted': 0,
            'removed_failed_similarity_to_accepted': 0,
        }
        
        # Process each window
        with tqdm(total=len(windows), desc="Tracking windows", unit="window") as bar:
            for win_start, win_end in windows:
                # Extract window data
                window_infos = detection_info[win_start:win_end]
                # Adjust frame indices to be relative to window start
                window_infos_adjusted = [
                    DetectionInfo(
                        frame_idx=i - win_start,
                        box=info.box,
                        embedding=info.embedding,
                        conf=info.conf,
                    )
                    for i, info in enumerate(window_infos, start=win_start)
                ]
                
                # Apply tracking to this window
                win_boxes, win_embeddings, win_statuses, win_stats = apply_tracking(
                    window_infos_adjusted,
                    fps=fps,
                    mode=tracking_mode,
                    window_sec=tracking_window,
                    interp_gap_sec=tracking_interp_gap,
                    similarity_threshold=tracking_similarity_threshold,
                )
                
                # Aggregate statistics
                aggregate_stats['total_detections'] += win_stats.get('total_detections', 0)
                aggregate_stats['accepted'] += win_stats.get('accepted', 0)
                aggregate_stats['removed'] += win_stats.get('removed', 0)
                aggregate_stats['interpolated'] += win_stats.get('interpolated', 0)
                aggregate_stats['removed_no_edge_to_accepted'] += win_stats.get('removed_no_edge_to_accepted', 0)
                aggregate_stats['removed_failed_velocity_to_accepted'] += win_stats.get('removed_failed_velocity_to_accepted', 0)
                aggregate_stats['removed_failed_similarity_to_accepted'] += win_stats.get('removed_failed_similarity_to_accepted', 0)
                
                # For overlapping regions, use the result from the window where the frame is more central
                win_center = (win_start + win_end) / 2
                for i in range(win_start, win_end):
                    frame_in_window = i - win_start
                    if frame_in_window < len(win_boxes):
                        # Calculate centrality: negative distance from window center (higher = more central)
                        centrality = -abs(i - win_center)
                        
                        # Only update if this window is more central than previous assignment
                        if tracked_boxes[i] is None or centrality > frame_centrality[i]:
                            tracked_boxes[i] = win_boxes[frame_in_window]
                            tracked_embeddings[i] = win_embeddings[frame_in_window] if frame_in_window < len(win_embeddings) else None
                            tracked_statuses[i] = win_statuses[frame_in_window] if frame_in_window < len(win_statuses) else "none"
                            frame_centrality[i] = centrality
                
                bar.update(1)
        
        # Print aggregate statistics
        if aggregate_stats['total_detections'] > 0:
            logging.info(
                f"Tracking aggregate stats (across all windows): "
                f"{aggregate_stats['total_detections']:,} total detections | "
                f"Accepted: {aggregate_stats['accepted']:,} ({100*aggregate_stats['accepted']/aggregate_stats['total_detections']:.1f}%) | "
                f"Removed: {aggregate_stats['removed']:,} ({100*aggregate_stats['removed']/aggregate_stats['total_detections']:.1f}%) | "
                f"Interpolated: {aggregate_stats['interpolated']:,} frames"
            )
            if aggregate_stats['removed'] > 0:
                logging.info(
                    f"  Removed detections analysis: "
                    f"{aggregate_stats['removed_no_edge_to_accepted']:,} had no valid edge to accepted path | "
                    f"{aggregate_stats['removed_failed_velocity_to_accepted']:,} failed velocity constraint to accepted | "
                    f"{aggregate_stats['removed_failed_similarity_to_accepted']:,} failed similarity constraint to accepted"
                )
    else:
        # For non-windowed tracking modes, apply to entire video
        tracked_boxes, tracked_embeddings, tracked_statuses, _ = apply_tracking(
            detection_info,
            fps=fps,
            mode=tracking_mode,
            window_sec=tracking_window,
            interp_gap_sec=tracking_interp_gap,
            similarity_threshold=tracking_similarity_threshold,
        )

    if tracking_output_log is not None:
        tracking_output_log.parent.mkdir(parents=True, exist_ok=True)
        with open(tracking_output_log, "w", encoding="utf-8") as f:
            for idx in range(total_frames):
                status = tracked_statuses[idx] if idx < len(tracked_statuses) else "none"
                if status not in ("accepted", "interpolated"):
                    f.write(f"{idx}:\n")
                    continue
                box = tracked_boxes[idx]
                if box is None:
                    f.write(f"{idx}:\n")
                    continue
                x1, y1, x2, y2, conf = box
                class_name = "ball" if status == "accepted" else "ball_inter"
                f.write(f"{idx}:{class_name},{x1},{y1},{x2},{y2},{conf:.3f}\n")

    if fill_no_detection_frames_with_last:
        last_box: Optional[Tuple[int, int, int, int, float]] = None
        last_embedding: Optional[np.ndarray] = None
        for idx in range(total_frames):
            if tracked_boxes[idx] is not None:
                last_box = tracked_boxes[idx]
                last_embedding = tracked_embeddings[idx]
                continue
            if tracked_statuses[idx] == "none" and last_box is not None:
                tracked_boxes[idx] = last_box
                tracked_embeddings[idx] = last_embedding
                tracked_statuses[idx] = "ball_last"

    # Player detection / possession state
    player_boxes_all: List[List[Tuple[str, int, int, int, int, float]]] = []
    possession_boxes_all: List[Optional[Tuple[str, int, int, int, int, float]]] = []
    possession_frames_needed = max(1, int(round(possession_window * fps)))
    possession_lost_needed = max(1, int(round(possession_lost_window * fps)))
    state_possession: str = "NONE"  # NONE | CANDIDATE | POSSESSOR
    cand_bbox: Optional[Tuple[str, int, int, int, int, float]] = None
    cand_inside_count = 0
    pos_bbox: Optional[Tuple[str, int, int, int, int, float]] = None
    pos_miss_count = 0  # consecutive frames we failed to IoU-track possessor
    pos_ball_out_count = 0  # consecutive frames with ball detected outside possessor
    last_ball_for_players: Optional[Tuple[str, int, int, int, int, float]] = None

    # SAMURAI possessor tracking (optional)
    samurai_gen: Optional[Generator[Tuple[int, Optional[np.ndarray], Optional[Tuple[int, int, int, int]]], None, None]] = None
    samurai_mask_all: List[Optional[np.ndarray]] = []
    samurai_bbox_all: List[Optional[Tuple[int, int, int, int]]] = []

    # Re-open video to extract crops using tracked boxes (ball-centered) and rim boxes (rim-centered)
    logging.info("Stage 3: Extracting crops from tracked boxes")
    cap = cv2.VideoCapture(str(video_path))
    crops: List[torch.Tensor] = []            # ball-centered crops for shot model
    rim_crops: List[torch.Tensor] = []        # rim-centered crops for made/missed model (normalized)
    rim_crops_bgr: List[np.ndarray] = []      # rim-centered crops (BGR, resized) for SlowFast
    rim_crop_boxes: List[Tuple[int, int, int, int]] = []  # boxes used for rim crops
    crop_bar = tqdm(total=total_frames, desc="Cropping frames", unit="frame")
    idx = 0
    last_crop: Optional[torch.Tensor] = None
    last_detection_box: Optional[Tuple[int, int, int, int, float]] = None
    recent_rim_centers: List[Tuple[float, float]] = []

    while True:
        ret, frame = cap.read()
        if not ret or idx >= len(tracked_boxes):
            break

        # Ball crop (tracked)
        box = tracked_boxes[idx]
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
        if box is None and last_crop is not None:
            crop_tensor = last_crop
        crops.append(crop_tensor)
        last_crop = crop_tensor

        # Player detection + possession tracking
        player_boxes: List[Tuple[str, int, int, int, int, float]] = []
        ball_for_players: Optional[Tuple[str, int, int, int, int, float]] = None
        if box is not None:
            bx1, by1, bx2, by2, bconf = box
            ball_for_players = ("ball", bx1, by1, bx2, by2, bconf)
            last_ball_for_players = ball_for_players
        else:
            ball_for_players = last_ball_for_players

        player_boxes_candidate: List[Tuple[str, int, int, int, int, float]] = []
        player_boxes_tracking: List[Tuple[str, int, int, int, int, float]] = []
        if player_detectors:
            # Tracking detections: use all detectors (player + person)
            player_boxes_tracking = detect_players(
                frame,
                detectors=player_detectors,
                ball_box=box,
                possessor_box=pos_bbox,
                ball_conditioned=ball_conditioned_players,
                ball_crop_size=ball_crop_size,
                conf=player_conf_val,
                iou=player_iou,
                device=device_str,
                candidate_only=False,
            )
            # Candidate detections: only from player detectors (filter inside detect_players)
            player_boxes_candidate = detect_players(
                frame,
                detectors=player_detectors,
                ball_box=box,
                possessor_box=pos_bbox,
                ball_conditioned=ball_conditioned_players,
                ball_crop_size=ball_crop_size,
                conf=player_conf_val,
                iou=player_iou,
                device=device_str,
                candidate_only=True,
            )
            player_boxes = player_boxes_tracking

        possession_box: Optional[Tuple[str, int, int, int, int, float]] = None
        if ball_for_players is not None:
            if state_possession == "POSSESSOR":
                # Track possessor purely by IoU with player boxes; use ball only to detect loss.
                if player_boxes:
                    matched = match_by_iou(pos_bbox, player_boxes, track_iou_threshold)
                    if matched is not None:
                        pos_bbox = matched
                        pos_miss_count = 0
                    else:
                        pos_miss_count += 1
                else:
                    pos_miss_count += 1

                # Ball-based loss check: increment only when ball detected outside possessor.
                # When use_samurai, pos_ball_out_count is updated in the SAMURAI block below.
                if pos_bbox is not None and not use_samurai:
                    if ball_is_inside_player(ball_for_players, pos_bbox):
                        pos_ball_out_count = 0
                    else:
                        pos_ball_out_count += 1

                if pos_miss_count >= possession_lost_needed or pos_ball_out_count >= possession_lost_needed:
                    state_possession = "NONE"
                    pos_bbox = None
                    pos_miss_count = 0
                    pos_ball_out_count = 0
                possession_box = pos_bbox
            else:
                if state_possession == "CANDIDATE" and player_boxes_tracking:
                    matched = match_by_iou(cand_bbox, player_boxes_tracking, track_iou_threshold)
                    if matched is not None:
                        cand_bbox = matched
                    else:
                        state_possession = "NONE"
                        cand_bbox = None
                        cand_inside_count = 0

                if state_possession == "NONE":
                    chosen = choose_best_containing_player(ball_for_players, player_boxes_candidate)
                    if chosen is not None:
                        state_possession = "CANDIDATE"
                        cand_bbox = chosen
                        cand_inside_count = 0

                if state_possession == "CANDIDATE" and cand_bbox is not None:
                    if ball_is_inside_player(ball_for_players, cand_bbox):
                        cand_inside_count += 1
                        if cand_inside_count >= possession_frames_needed:
                            state_possession = "POSSESSOR"
                            pos_bbox = cand_bbox
                            pos_miss_count = 0
                            pos_ball_out_count = 0
                            cand_bbox = None
                            cand_inside_count = 0
                    else:
                        state_possession = "NONE"
                        cand_bbox = None
                        cand_inside_count = 0
                possession_box = pos_bbox if state_possession == "POSSESSOR" else None

        # SAMURAI: advance generator when in CANDIDATE/POSSESSOR; override possession_box and ball-in-reach loss when used
        samurai_mask_this: Optional[np.ndarray] = None
        samurai_bbox_this: Optional[Tuple[int, int, int, int]] = None
        if use_samurai:
            if state_possession in ("CANDIDATE", "POSSESSOR"):
                if samurai_gen is None:
                    init_bbox = None
                    if state_possession == "CANDIDATE" and cand_bbox is not None:
                        _, x1, y1, x2, y2, _ = cand_bbox
                        init_bbox = _expand_bbox_for_samurai((x1, y1, x2, y2), 1.5, frame.shape[0], frame.shape[1])
                    elif state_possession == "POSSESSOR" and pos_bbox is not None:
                        _, x1, y1, x2, y2, _ = pos_bbox
                        init_bbox = _expand_bbox_for_samurai((x1, y1, x2, y2), 1.5, frame.shape[0], frame.shape[1])
                    if init_bbox is not None:
                        try:
                            samurai_gen = track_possessor_with_samurai(
                                video_path,
                                idx,
                                init_bbox,
                                device=samurai_device_str,
                                predictor=samurai_predictor,
                                max_frames=100,
                            )
                        except Exception as e:
                            logging.warning("SAMURAI init at frame %s: %s", idx, e, exc_info=False)
                            samurai_gen = None
                if samurai_gen is not None:
                    try:
                        _yielded_frame, samurai_mask_this, samurai_bbox_this = next(samurai_gen)
                    except StopIteration:
                        samurai_gen = None
                        remaining = (total_frames - idx) if total_frames else 0
                        if state_possession in ("CANDIDATE", "POSSESSOR") and remaining >= 2:
                            last_bbox: Optional[Tuple[int, int, int, int]] = None
                            if samurai_bbox_all:
                                last_bbox = samurai_bbox_all[-1]
                            if last_bbox is None and pos_bbox is not None:
                                last_bbox = (pos_bbox[1], pos_bbox[2], pos_bbox[3], pos_bbox[4])
                            if last_bbox is None and cand_bbox is not None:
                                last_bbox = (cand_bbox[1], cand_bbox[2], cand_bbox[3], cand_bbox[4])
                            if last_bbox is not None:
                                try:
                                    expanded = _expand_bbox_for_samurai(last_bbox, 1.5, frame.shape[0], frame.shape[1])
                                    samurai_gen = track_possessor_with_samurai(
                                        video_path, idx, expanded,
                                        device=samurai_device_str, predictor=samurai_predictor, max_frames=100,
                                    )
                                    _yielded_frame, samurai_mask_this, samurai_bbox_this = next(samurai_gen)
                                except (StopIteration, Exception) as e:
                                    if not isinstance(e, StopIteration):
                                        logging.warning("SAMURAI re-seed at frame %s: %s", idx, e, exc_info=False)
                                    samurai_gen = None
                    except Exception as e:
                        logging.warning("SAMURAI tracker error at frame %s: %s", idx, e, exc_info=False)
                        try:
                            if samurai_gen is not None:
                                samurai_gen.close()
                        except Exception:
                            pass
                        samurai_gen = None
                if samurai_bbox_this is not None and state_possession in ("CANDIDATE", "POSSESSOR"):
                    possession_box = ("possessor", samurai_bbox_this[0], samurai_bbox_this[1], samurai_bbox_this[2], samurai_bbox_this[3], 1.0)
                    if state_possession == "POSSESSOR" and ball_for_players is not None:
                        if _ball_in_reach_by_center_distance(ball_for_players, samurai_bbox_this, possession_lost_distance):
                            pos_ball_out_count = 0
                        else:
                            pos_ball_out_count += 1
                        if pos_ball_out_count >= possession_lost_needed:
                            state_possession = "NONE"
                            pos_bbox = None
                            pos_miss_count = 0
                            pos_ball_out_count = 0
                            if samurai_gen is not None:
                                try:
                                    samurai_gen.close()
                                except Exception:
                                    pass
                                samurai_gen = None
                            samurai_mask_this = None
                            samurai_bbox_this = None
                            possession_box = None
            else:
                samurai_gen = None
            samurai_mask_all.append(samurai_mask_this)
            samurai_bbox_all.append(samurai_bbox_this)

        player_boxes_all.append(player_boxes)
        possession_boxes_all.append(possession_box)

        # Rim crop (highest-confidence rim detection, no tracking)
        rim_box = rim_boxes[idx] if idx < len(rim_boxes) else None
        h, w = frame.shape[:2]
        if rim_box is not None:
            cx = (rim_box[0] + rim_box[2]) / 2.0
            cy = (rim_box[1] + rim_box[3]) / 2.0
            recent_rim_centers.append((cx, cy))
            if len(recent_rim_centers) > 5:
                recent_rim_centers.pop(0)
        else:
            if recent_rim_centers:
                cx = float(np.mean([c[0] for c in recent_rim_centers]))
                cy = float(np.mean([c[1] for c in recent_rim_centers]))
            else:
                cx = w / 2.0
                cy = h / 2.0
        half_side = max(1, rim_crop_size // 2)
        x1_r = int(max(0, math.floor(cx - half_side)))
        y1_r = int(max(0, math.floor(cy - half_side)))
        x2_r = int(min(w, math.ceil(cx + half_side)))
        y2_r = int(min(h, math.ceil(cy + half_side)))
        rim_crop = frame[y1_r:y2_r, x1_r:x2_r]
        if rim_crop.size == 0:
            rim_crop = frame
        rim_crop = cv2.resize(rim_crop, (rim_crop_size, rim_crop_size), interpolation=cv2.INTER_LINEAR)
        rim_crops_bgr.append(rim_crop)
        rim_crop_boxes.append((x1_r, y1_r, x2_r, y2_r))
        rim_crop_tensor = preprocess_crop(rim_crop)
        rim_crops.append(rim_crop_tensor)

        idx += 1
        crop_bar.update(1)
    crop_bar.close()
    cap.release()

    embeddings = []
    if model_type != "vit":
        embeddings = extract_embeddings(shot_model, crops, device)
        results = run_windows(
            embeddings=embeddings,
            fps=fps,
            window_sec=window_sec,
            stride_sec=stride_sec,
            target_len=150,
            model=shot_model,
            device=device,
            shot_threshold=shot_threshold,
        )
    else:
        target_len = int(model_config.get("target_frames", 150))
        results = run_windows_vit(
            crops=crops,
            fps=fps,
            window_sec=window_sec,
            stride_sec=stride_sec,
            target_len=target_len,
            model=shot_model,
            device=device,
            shot_threshold=shot_threshold,
            mil_pooling=model_config.get("mil_pooling", "logsumexp"),
            mil_alpha=model_config.get("mil_alpha", 10.0),
            mil_topk=model_config.get("mil_topk", 8),
        )

    # Banner frames: only if there are >=3 consecutive shot windows, span their overlap
    shot_frames = _banner_frames_from_three_consecutive(results, total_frames)

    # Optional made/missed pass: run for each banner segment start, window forward made_window_sec
    mm_text_by_frame: Dict[int, str] = {}
    mm_text_by_frame_clean: Dict[int, str] = {}
    mm_segments: List[int] = []
    if made_model is not None and shot_frames:
        shot_frames_sorted = sorted(list(shot_frames))
        segments = []
        prev = None
        start_seg = None
        for f in shot_frames_sorted:
            if prev is None or f != prev + 1:
                if start_seg is not None:
                    segments.append(start_seg)
                start_seg = f
            prev = f
        if start_seg is not None:
            segments.append(start_seg)

        mm_segments = segments
        for seg_start in segments:
            mm_start = max(0, seg_start - 3 * int(round(fps)))
            mm_end = min(total_frames, mm_start + int(round(made_window_sec * fps)))
            window_crops = rim_crops_bgr[mm_start:mm_end]
            if not window_crops:
                logging.warning("Made/missed window crops empty at %d; skipping.", mm_start)
                continue
            clip = preprocess_slowfast_from_crops(
                window_crops,
                resize=made_model_config.get("resize", 112),
                fast_frames=made_model_config.get("fast_frames", FAST_FRAMES),
                alpha=made_model_config.get("alpha", 4),
            )
            clip = [v.unsqueeze(0).to(device) for v in clip]
            with torch.no_grad():
                logits = made_model(clip)
                probs = torch.softmax(logits, dim=1)
                made_prob = probs[0, 1].item()
            is_made = made_prob >= made_missed_threshold
            mm_label = "MADE" if is_made else "MISSED"
            mm_text = f"WINDOW_MADE_MISSED {mm_label} ({made_prob:.2f})"
            for f in range(mm_start, mm_end):
                mm_text_by_frame[f] = mm_text
            # For clean video: delay 1s from shot banner, show for 2s
            clean_delay = int(round(fps))          # 1 second
            clean_duration = int(round(2 * fps))   # 2 seconds
            clean_start = seg_start + clean_delay
            clean_end = min(total_frames, clean_start + clean_duration)
            for ff in range(clean_start, clean_end):
                mm_text_by_frame_clean[ff] = mm_text
            logging.info(
                "Made/missed window: frames %d-%d | %s",
                mm_start,
                mm_end - 1,
                mm_text,
            )
    shot_time_by_frame: Dict[int, str] = {}
    shot_score_by_frame: Dict[int, str] = {}
    shot_prob_by_frame: Dict[int, str] = {}
    if shot_frames:
        for idx_win, r in enumerate(results, start=1):
            if not r["is_shot"]:
                continue
            center = (r["start_frame"] + r["end_frame"]) // 2
            label = "SHOT MADE" if r.get("is_made") else "SHOT MISSED"
            prob_txt = f"win {idx_win} {label} ({r.get('made_prob', 0.0):.2f})"
            for f in range(center, min(center + int(max(1, round(fps))), total_frames)):
                shot_prob_by_frame[f] = prob_txt

    # Map frames to covering window indices (1-based)
    window_frames_len = max(1, int(window_sec * fps))
    stride_frames_len = max(1, int(stride_sec * fps))
    window_indices_for_frame: List[List[int]] = [[] for _ in range(total_frames)]
    win_start = 0
    win_idx = 1
    while win_start < total_frames:
        win_end = min(total_frames, win_start + window_frames_len)
        for f in range(win_start, win_end):
            window_indices_for_frame[f].append(win_idx)
        win_start += stride_frames_len
        win_idx += 1

    if output_json:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, "w") as f:
            json.dump(results, f, indent=2)
        logging.info("Saved results to %s", output_json)

    if output_video:
        output_video.parent.mkdir(parents=True, exist_ok=True)
        width = int(frame_width)
        height = int(frame_height)
        writer = create_writer(output_video, fps, width, height)
        if output_video_clean is None:
            output_video_clean = output_video.with_name(output_video.stem + "_clean" + output_video.suffix)
        output_video_clean.parent.mkdir(parents=True, exist_ok=True)
        writer_clean = create_writer(output_video_clean, fps, width, height)
        cap = cv2.VideoCapture(str(video_path))
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret or idx >= len(tracked_boxes):
                break
            status = tracked_statuses[idx] if idx < len(tracked_statuses) else "none"
            shot_time_text = None
            shot_score_text = None
            shot_prob_text = None
            if idx in shot_frames:
                shot_time_text = shot_time_by_frame.get(idx)
                shot_score_text = shot_score_by_frame.get(idx)
                shot_prob_text = shot_prob_by_frame.get(idx)
            if status == "removed":
                render_box = detection_info[idx].box
            else:
                render_box = tracked_boxes[idx]

            frame_to_draw = frame
            if use_samurai and idx < len(samurai_mask_all) and samurai_mask_all[idx] is not None and samurai_mask_all[idx].any():
                frame_to_draw = _apply_possessor_mask(frame, samurai_mask_all[idx], tuple(samurai_mask_color), samurai_mask_alpha)

            annotated = draw_detection(frame_to_draw, render_box, status, idx in shot_frames, shot_time_text, shot_score_text, shot_prob_text)

            # Clean shot text logic: show for 2s; first second plain, second second with made/missed if available
            clean_shot_label = None
            show_clean_shot = False
            # Determine shot window start frames from mm_segments (same as shot banner starts)
            if mm_segments:
                for seg_start in mm_segments:
                    first_phase_end = seg_start + int(round(fps))
                    second_phase_end = seg_start + int(round(2 * fps))
                    if seg_start <= idx < first_phase_end:
                        show_clean_shot = True
                        clean_shot_label = "SHOT DETECTED"
                        break
                    if first_phase_end <= idx < second_phase_end:
                        show_clean_shot = True
                        mm_txt = mm_text_by_frame_clean.get(idx)
                        if mm_txt:
                            # mm_txt format: "WINDOW_MADE_MISSED MADE (0.xx)"
                            clean_shot_label = f"SHOT DETECTED - {mm_txt.replace('WINDOW_MADE_MISSED ', '')}"
                        else:
                            clean_shot_label = "SHOT DETECTED"
                        break

            clean = draw_detection(
                frame_to_draw,
                render_box,
                status,
                show_clean_shot,
                None,
                None,
                None,
                allow_ball_last=False,
                shot_label_override=clean_shot_label,
            )

            # Overlay player boxes and possessor
            player_boxes_frame = player_boxes_all[idx] if idx < len(player_boxes_all) else []
            possession_box = possession_boxes_all[idx] if idx < len(possession_boxes_all) else None
            annotated = annotate_players(annotated, player_boxes_frame, possession_box=possession_box)
            clean_players = [possession_box] if possession_box is not None else []
            clean = annotate_players(clean, clean_players, possession_box=possession_box, possessor_label="possessor")
            win_list = window_indices_for_frame[idx] if idx < len(window_indices_for_frame) else []
            if win_list:
                win_text = "win " + ",".join(str(w) for w in win_list)
                cv2.putText(
                    annotated,
                    win_text,
                    (max(10, width - 200), 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
            if idx in mm_text_by_frame:
                if idx < len(rim_crop_boxes):
                    x1r, y1r, x2r, y2r = rim_crop_boxes[idx]
                    cv2.rectangle(annotated, (x1r, y1r), (x2r, y2r), (0, 255, 255), 2)
            if idx in mm_text_by_frame_clean:
                if idx < len(rim_crop_boxes):
                    x1r, y1r, x2r, y2r = rim_crop_boxes[idx]
                    cv2.rectangle(clean, (x1r, y1r), (x2r, y2r), (0, 255, 255), 2)
            writer.write(annotated)
            writer_clean.write(clean)
            idx += 1
        cap.release()
        writer.release()
        writer_clean.release()
        logging.info("Saved annotated video to %s", output_video)
        logging.info("Saved clean annotated video to %s", output_video_clean)

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Basketball event pipeline (YOLO -> ResNet embeddings -> LSTM).")
    parser.add_argument("--video", "-v", required=True, type=Path, help="Path to input video.")
    parser.add_argument(
        "--yolo-model",
        default=Path("/Users/eden/projects/BED/basketball_detector/train_big_nba_ball_fast_small_model2/weights/best.pt"),
        type=Path,
        help="Path to YOLO weights (.pt).",
    )
    parser.add_argument(
        "--shot-model",
        default=Path("/Users/eden/projects/BED/shot_detection_models/resnet_lstm_shot_new.pt"),
        type=Path,
        help="Path to shot detection ResNet+LSTM weights (.pt).",
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"], help="Device selection.")
    parser.add_argument("--window", type=float, default=6.0, help="Window size in seconds.")
    parser.add_argument("--stride", type=float, default=2.0, help="Stride in seconds.")
    parser.add_argument("--conf", type=float, default=0.25, help="YOLO confidence threshold.")
    parser.add_argument("--context", type=float, default=3.0, help="Context multiplier around ball box.")
    parser.add_argument("--crop-size", type=int, default=112, help="Crop size for ResNet input.")
    parser.add_argument("--shot-threshold", type=float, default=0.5, help="Shot probability threshold.")
    parser.add_argument("--output-video-clean", type=Path, default=None, help="Optional path to save clean annotated video (ball + possessor + shot/made text).")
    parser.add_argument(
        "--yolo-detections-log",
        type=Path,
        default=None,
        help="Optional log as produced by predict_video.py (frame:class,x1,y1,x2,y2,conf).",
    )
    parser.add_argument(
        "--made-model",
        type=Path,
        default=None,
        help="Optional path to made/missed classifier checkpoint (same architecture family as shot model).",
    )
    parser.add_argument(
        "--made-threshold",
        type=float,
        default=0.5,
        help="Probability threshold for shot-made decision (default 0.5).",
    )
    parser.add_argument(
        "--made-window",
        type=float,
        default=6.0,
        help="Duration (seconds) of made/missed SlowFast window starting at SHOT banner frame.",
    )
    parser.add_argument(
        "--yolo-rim-model",
        type=Path,
        default=None,
        help="Optional YOLO model that predicts rim as class 4 for rim-centered crops.",
    )
    parser.add_argument(
        "--rim-crop-size",
        type=int,
        default=112,
        help="Crop size for rim-centered crops fed to made/missed model.",
    )
    parser.add_argument(
        "--tracking-output-log",
        type=Path,
        default=None,
        help="Optional path to save tracked detections (accepted + interpolated) in detection-log format.",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Optional path to save window predictions.")
    parser.add_argument("--output-video", type=Path, default=None, help="Optional path to save annotated video.")
    parser.add_argument(
        "--tracking-mode",
        type=str,
        default="window",
        choices=["window"],
        help="Post-detection tracking/filtering: window (DP tracker enforced)",
    )
    parser.add_argument(
        "--tracking-window",
        type=float,
        default=1.0,
        help="Window (seconds) for tracking smoother/gating context (default 1s).",
    )
    parser.add_argument(
        "--tracking-window-stride",
        type=float,
        default=0.5,
        help="Stride (seconds) between windowed tracker passes; defaults to 0.5s.",
    )
    parser.add_argument(
        "--tracking-interp-gap",
        type=float,
        default=0.1,
        help="Max gap duration (seconds) to interpolate between accepted tracks (default 0.1).",
    )
    parser.add_argument(
        "--tracking-similarity-threshold",
        type=float,
        default=0.65,
        help="Cosine similarity threshold for the neural tracker cluster (default 0.65).",
    )
    parser.add_argument(
        "--fill-no-detection-frames-with-last",
        dest="fill_no_detection_frames_with_last",
        action="store_true",
        help="Pad frames that track no detections with the last successful box (default).",
    )
    parser.add_argument(
        "--no-fill-no-detection-frames-with-last",
        dest="fill_no_detection_frames_with_last",
        action="store_false",
        help="Skip injecting the last known box for frames that had no detection.",
    )
    parser.set_defaults(fill_no_detection_frames_with_last=True)
    parser.add_argument("--player-model", type=Path, required=True, help="Path to YOLO weights (.pt) for players (expects player/person class).")
    parser.add_argument(
        "--player-yolo-model",
        type=Path,
        default=None,
        help="Optional secondary YOLO model for players (expects 'person' class).",
    )
    parser.add_argument("--ball-conditioned-players", dest="ball_conditioned_players", action="store_true", help="Detect players inside a crop around the tracked ball (default on).")
    parser.add_argument("--no-ball-conditioned-players", dest="ball_conditioned_players", action="store_false", help="Disable ball-conditioned player detection.")
    parser.set_defaults(ball_conditioned_players=True)
    parser.add_argument("--ball-crop-size", type=int, default=256, help="Crop size around ball center for player detection when ball-conditioned.")
    parser.add_argument("--possession-window", type=float, default=0.3, help="Seconds ball center must stay inside a player bbox to mark possession.")
    parser.add_argument("--possession-lost-window", type=float, default=0.3, help="Seconds with ball outside to clear possession.")
    parser.add_argument("--possession-lost-distance", type=float, default=250.0, help="Max pixel distance from ball center to possessor center to consider ball in reach (used with SAMURAI).")
    parser.add_argument("--track-iou-threshold", type=float, default=0.25, help="IoU threshold to track possessor across frames.")
    parser.add_argument("--samurai-model-path", type=Path, default=None, help="Path to SAM 2.1 checkpoint for SAMURAI possessor tracking (e.g. sam2.1_hiera_tiny.pt). If set, overlays possessor mask and uses distance-based possession loss.")
    parser.add_argument("--samurai-mask-color", type=int, nargs=3, default=[255, 0, 0], metavar=("B", "G", "R"), help="BGR color for possessor mask overlay (default: 255 0 0 = blue).")
    parser.add_argument("--samurai-mask-alpha", type=float, default=0.5, help="Opacity of possessor mask overlay 0-1 (default: 0.5).")
    parser.add_argument("--player-conf", type=float, default=None, help="Player detector confidence threshold (defaults to --conf if not set).")
    parser.add_argument("--player-iou", type=float, default=0.5, help="Player detector IOU threshold.")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s - %(levelname)s - %(message)s")

    results = process_video(
        video_path=args.video,
        yolo_model_path=args.yolo_model,
        yolo_rim_model_path=args.yolo_rim_model,
        shot_model_path=args.shot_model,
        device_str=args.device,
        window_sec=args.window,
        stride_sec=args.stride,
        conf_thres=args.conf,
        context=args.context,
        crop_size=args.crop_size,
        rim_crop_size=args.rim_crop_size,
        shot_threshold=args.shot_threshold,
        output_json=args.output_json,
        output_video=args.output_video,
        output_video_clean=args.output_video_clean,
        tracking_mode=args.tracking_mode,
        tracking_window=args.tracking_window,
        tracking_window_stride=args.tracking_window_stride or args.stride,
        tracking_interp_gap=args.tracking_interp_gap,
        tracking_similarity_threshold=args.tracking_similarity_threshold,
        fill_no_detection_frames_with_last=args.fill_no_detection_frames_with_last,
        yolo_detections_log=args.yolo_detections_log,
        made_missed_model_path=args.made_model,
        made_missed_threshold=args.made_threshold,
        made_window_sec=args.made_window,
        tracking_output_log=args.tracking_output_log,
        player_model_path=args.player_model,
        player_yolo_model_path=args.player_yolo_model,
        ball_conditioned_players=args.ball_conditioned_players,
        ball_crop_size=args.ball_crop_size,
        possession_window=args.possession_window,
        possession_lost_window=args.possession_lost_window,
        track_iou_threshold=args.track_iou_threshold,
        player_conf=args.player_conf,
        player_iou=args.player_iou,
        samurai_model_path=args.samurai_model_path,
        samurai_mask_color=tuple(args.samurai_mask_color),
        samurai_mask_alpha=args.samurai_mask_alpha,
        possession_lost_distance=args.possession_lost_distance,
    )

    for r in results:
        label = "SHOT" if r["is_shot"] else "no_shot"
        logging.info(
            "Window %.2f-%.2fs | prob=%.3f | %s",
            r["start_time"],
            r["end_time"],
            r["shot_prob"],
            label,
        )


if __name__ == "__main__":
    main()

