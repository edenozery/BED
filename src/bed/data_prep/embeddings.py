"""Ball-centric crop extraction and sequence-resampling utilities.

Feeds both `bed.tracking.windowed_dp_strategy` (which needs a per-detection
appearance embedding to gate transitions) and `bed.shot_classification.resnet_lstm`
(which classifies a window of embeddings with a BiLSTM).

`crop_ball_context` intentionally does NOT use `bed.common.geometry.crop_square`'s
box-relative sizing: it reproduces the original prototype's frame-relative
`crop_ball` (a fixed square = half the frame's shorter side, centered on the ball),
because that is the exact crop distribution the currently-deployed ResNet-LSTM
checkpoint (`shot_detection_models/resnet_lstm_shot_new.pt`) was trained on --
changing it would silently degrade that checkpoint's accuracy without retraining.
The original prototype exposed a `--context` flag on this crop that was silently
ignored (crop size never actually depended on it); rather than perpetuate a
configurable knob that does nothing, this port simply doesn't expose one here.
`crop_square`'s `context` parameter is fully functional for other callers that
define their own crop distribution (e.g. future rim-centric data prep).
"""
from __future__ import annotations

import math
from typing import List, Optional

import cv2
import numpy as np
import torch

from bed.common.detections import Detection

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def crop_ball_context(frame: np.ndarray, detection: Optional[Detection], out_size: int = 224) -> np.ndarray:
    """Crop a fixed-size square (half the frame's shorter side) centered on
    `detection`'s center, or the frame center if there's no detection."""
    h, w = frame.shape[:2]
    side = max(1, min(h, w) // 2)
    cx, cy = detection.center if detection is not None else (w / 2.0, h / 2.0)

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
        crop = frame
    return cv2.resize(crop, (out_size, out_size), interpolation=cv2.INTER_LINEAR)


def preprocess_crop(crop_bgr: np.ndarray) -> torch.Tensor:
    """BGR -> RGB, float, ImageNet-normalized CHW tensor."""
    crop_rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(crop_rgb).permute(2, 0, 1).float() / 255.0
    return (tensor - IMAGENET_MEAN) / IMAGENET_STD


def sample_to_length(seq: List[np.ndarray], target_len: int, dim: int = 512) -> np.ndarray:
    """Uniformly sample (if too long) or pad-by-repeating-the-last-element (if too
    short) a sequence of feature vectors to exactly `target_len` entries."""
    if not seq:
        return np.zeros((target_len, dim), dtype=np.float32)
    if len(seq) >= target_len:
        idx = np.linspace(0, len(seq) - 1, target_len).astype(int)
        return np.stack([seq[i] for i in idx], axis=0)
    pad_count = target_len - len(seq)
    return np.concatenate([np.stack(seq, axis=0), np.repeat(seq[-1][None, :], pad_count, axis=0)], axis=0)
