"""Rim-centric clip loading for the video-based made/missed classifiers.

The prototype pivoted from ball-centric to rim/basket-centric crops partway through
(January 2026) for the made-vs-missed task: whether a shot goes in is decided
entirely at the hoop, so a crop that stays locked on the rim shows the outcome,
while a ball-centric crop wanders off with the rebound.

`datasets/shot_vs_noshot_clips/shot_{made,missed}_small_rim_centric*` hold the
already-cropped clips this reads. Producing *new* rim crops from raw footage needs
the rim detector plus a temporal-smoothing fallback for frames where the rim isn't
detected (`_mean_box_from_recent` in the prototype) -- that generation path is not
ported yet; this module covers loading the existing crops for training.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

VIDEO_SUFFIXES = (".mp4", ".avi", ".mov", ".mkv")


def uniform_sample_indices(length: int, target: int) -> List[int]:
    """Indices that uniformly sample (or repeat, when short) `length` items to `target`."""
    if length <= 0:
        return [0] * target
    if length >= target:
        return np.linspace(0, length - 1, target).round().astype(int).tolist()
    idx = list(range(length))
    idx += [length - 1] * (target - length)
    return idx


def read_clip(
    path: Path,
    num_frames: int,
    resize: int = 112,
    normalize: bool = True,
) -> torch.Tensor:
    """Decode a clip to a fixed-length (T, 3, resize, resize) tensor.

    Missing/undecodable clips yield zeros rather than raising, matching the
    prototype -- one corrupt file shouldn't abort a multi-hour training run.
    """
    import cv2

    frames: List[np.ndarray] = []
    cap = cv2.VideoCapture(str(path))
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()

    if not frames:
        return torch.zeros((num_frames, 3, resize, resize), dtype=torch.float32)

    sampled = [frames[i] for i in uniform_sample_indices(len(frames), num_frames)]
    rgb = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in sampled], axis=0)
    x = torch.from_numpy(rgb).permute(0, 3, 1, 2).float() / 255.0  # (T, 3, H, W)

    if x.shape[-1] != resize or x.shape[-2] != resize:
        x = F.interpolate(x, size=(resize, resize), mode="bilinear", align_corners=False)
    if normalize:
        x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return x


def discover_labeled_clips(
    data_root: Path,
    class_dirs: Sequence[Tuple[str, int]] = (("missed", 0), ("made", 1)),
) -> List[Tuple[Path, int]]:
    """Collect `(clip_path, label)` from per-class subdirectories of `data_root`."""
    data_root = Path(data_root)
    items: List[Tuple[Path, int]] = []
    for dirname, label in class_dirs:
        directory = data_root / dirname
        if not directory.is_dir():
            continue
        for path in sorted(directory.iterdir()):
            if path.suffix.lower() in VIDEO_SUFFIXES:
                items.append((path, label))
    return items


class RimClipDataset(torch.utils.data.Dataset):
    """Fixed-length rim-centric clips for SlowFast / TimeSformer training."""

    def __init__(self, items: Sequence[Tuple[Path, int]], num_frames: int = 32, resize: int = 112):
        self.items = list(items)
        self.num_frames = num_frames
        self.resize = resize

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.items[idx]
        return read_clip(path, self.num_frames, self.resize), int(label)
