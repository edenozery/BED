"""SlowFast video classifier for made-vs-missed shots.

Ported from `training_scripts/train_slowfast_made_missed.py`. Uses the genuine
two-pathway SlowFast design from PyTorchVideo: a *fast* pathway sees every frame at
low channel capacity (motion), a *slow* pathway sees every alpha-th frame at high
capacity (appearance), and the two are fused inside the network.

Unlike the ball-centric backends, this one consumes **raw rim-centric RGB clips** --
no ball location, no embeddings. (The prototype's notes suggested ball position fed
this model; reading the code shows it does not.) Its input therefore comes from
`bed.data_prep.rim_centric`, not `bed.data_prep.embeddings`.

Documented val_acc ~0.83-0.85 across the 32- and 64-frame configurations. One
64-frame run reported 0.92 after only 7 epochs; `configs/models_registry.yaml`
flags that as unconfirmed rather than treating it as the headline number.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from bed.common.config import resolve_device
from bed.common.registry import ModelRegistry
from bed.shot_classification.base import ShotResult

DEFAULT_ALPHA = 4


def pack_pathway(frames_cthw: torch.Tensor, alpha: int = DEFAULT_ALPHA) -> List[torch.Tensor]:
    """Split (C, T, H, W) into SlowFast's `[slow, fast]` inputs.

    fast = every frame; slow = T/alpha frames sampled uniformly from it.
    """
    if frames_cthw.ndim != 4:
        raise ValueError(f"Expected (C, T, H, W), got {tuple(frames_cthw.shape)}")
    t = frames_cthw.shape[1]
    slow_t = max(1, t // alpha)
    idx = torch.linspace(0, t - 1, steps=slow_t).round().long().to(frames_cthw.device)
    return [frames_cthw.index_select(dim=1, index=idx), frames_cthw]


def _replace_global_avgpool_with_adaptive(module: nn.Module) -> None:
    """Swap fixed-size 3D average pools for adaptive ones.

    SlowFast's pretrained head pools a fixed 8x7x7, which assumes 224px input and
    hard-crashes on the 112px rim crops this project trains on. Adaptive pooling
    makes the network resolution-agnostic. Preserved from the prototype, which hit
    exactly this problem.
    """
    for name, child in module.named_children():
        if isinstance(child, nn.AvgPool3d):
            setattr(module, name, nn.AdaptiveAvgPool3d((1, 1, 1)))
        else:
            _replace_global_avgpool_with_adaptive(child)


def load_slowfast(pretrained_name: str = "slowfast_r50", num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """Load a PyTorchVideo SlowFast and swap in a fresh `num_classes` head."""
    model = torch.hub.load("facebookresearch/pytorchvideo", pretrained_name, pretrained=pretrained)

    head = getattr(model, "blocks", [None])[-1]
    if head is not None and isinstance(getattr(head, "proj", None), nn.Linear):
        head.proj = nn.Linear(head.proj.in_features, num_classes)
        _replace_global_avgpool_with_adaptive(model)
        return model

    # fall back to replacing the last Linear anywhere in the graph
    last_name, last_linear = None, None
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            last_name, last_linear = name, module
    if last_linear is None:
        raise RuntimeError("Could not find a Linear head to replace in the SlowFast model.")

    parent = model
    parts = last_name.split(".")
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], nn.Linear(last_linear.in_features, num_classes))
    _replace_global_avgpool_with_adaptive(model)
    return model


class SlowFastWrapper(nn.Module):
    """Adapts SlowFast's two-input signature to the single-tensor form the shared
    training loop feeds every model."""

    def __init__(self, model: nn.Module, alpha: int = DEFAULT_ALPHA):
        super().__init__()
        self.model = model
        self.alpha = alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, 3, H, W) -> logits (B, num_classes)."""
        if x.ndim != 5:
            raise ValueError(f"Expected (B, T, 3, H, W); got {tuple(x.shape)}")
        cthw = x.permute(0, 2, 1, 3, 4)  # (B, C, T, H, W)
        slow, fast = [], []
        for sample in cthw:
            s, f = pack_pathway(sample, self.alpha)
            slow.append(s)
            fast.append(f)
        return self.model([torch.stack(slow), torch.stack(fast)])


class SlowFastShotClassifier:
    def __init__(self, version: str = "latest", device: Optional[str] = None):
        entry = ModelRegistry().get("shot_classification", "slowfast", version)
        if entry.path is None or not entry.path.exists():
            raise FileNotFoundError(
                f"SlowFast weights not available ({entry.path}). Train with `bed train slowfast`."
            )
        self.device = torch.device(resolve_device(device))
        checkpoint = torch.load(entry.path, map_location=self.device, weights_only=False)
        config = checkpoint.get("config", {}) or {}

        self.alpha = config.get("alpha", DEFAULT_ALPHA)
        self.num_frames = config.get("fast_frames", 32)
        self.resize = config.get("resize", 112)

        model = load_slowfast(
            config.get("pretrained_name", "slowfast_r50"),
            num_classes=config.get("num_classes", 2),
            pretrained=False,
        )
        self.model = SlowFastWrapper(model, alpha=self.alpha)
        state = checkpoint.get("model_state_dict", checkpoint)
        self.model.load_state_dict(state, strict=False)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def classify_clip(self, clip: torch.Tensor, threshold: float = 0.5) -> float:
        """clip: (T, 3, H, W) rim-centric frames -> probability of the positive class."""
        logits = self.model(clip.unsqueeze(0).to(self.device))
        return torch.softmax(logits, dim=1)[0, 1].item()

    @torch.no_grad()
    def classify_windows(
        self,
        frames: Sequence["np.ndarray"],
        ball_track: Sequence[Optional["object"]],
        fps: float,
        window_sec: float = 5.0,
        stride_sec: float = 1.0,
        threshold: float = 0.5,
        crop_px: int = 560,
    ) -> List[ShotResult]:
        """Slide a window over a video and score each one for a shot.

        Each window is turned into the same input the model was trained on: frames
        cropped to `crop_px` around the tracked ball, resized, and sampled to
        `num_frames`. Feeding raw uncropped frames instead would be out of
        distribution -- the model has only ever seen ball-centered crops.

        `frames` are BGR arrays and `ball_track[i]` is the resolved ball for frame i
        (or None). Frames with no ball hold the last known position, matching how
        the training clips were rendered.
        """
        import torch as _torch

        from bed.data_prep.crop_clips import crop_around
        from bed.data_prep.rim_centric import IMAGENET_MEAN, IMAGENET_STD, uniform_sample_indices

        window = max(1, int(window_sec * fps))
        stride = max(1, int(stride_sec * fps))

        results: List[ShotResult] = []
        for start in range(0, max(1, len(frames) - window + 1), stride):
            end = min(len(frames), start + window)
            idx = [start + i for i in uniform_sample_indices(end - start, self.num_frames)]

            last = None
            crops = []
            for i in idx:
                det = ball_track[i] if i < len(ball_track) else None
                if det is not None:
                    last = det.center
                centre = last or (frames[i].shape[1] / 2, frames[i].shape[0] / 2)
                crops.append(crop_around(frames[i], centre, crop_px, self.resize))

            x = _torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).float() / 255.0
            x = ((x[:, [2, 1, 0]] - IMAGENET_MEAN) / IMAGENET_STD)  # BGR -> RGB, normalize
            prob = float(_torch.softmax(self.model(x.unsqueeze(0).to(self.device)), dim=1)[0, 1])

            results.append(ShotResult(
                start_frame=start, end_frame=end - 1,
                start_time=start / fps, end_time=end / fps,
                shot_prob=prob, is_shot=prob >= threshold,
            ))
        return results

    def classify_from_embeddings(
        self,
        embeddings: Sequence[np.ndarray],
        fps: float,
        window_sec: float = 6.0,
        stride_sec: float = 2.0,
        threshold: float = 0.5,
    ) -> List[ShotResult]:
        raise NotImplementedError(
            "slowfast reads pixels, not precomputed embeddings. Use classify_windows() "
            "with video frames and a ball track, or classify_clip() for a single clip."
        )
