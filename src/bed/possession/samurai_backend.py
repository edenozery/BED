"""SAM2 / SAMURAI video-object-tracking wrapper.

Ported from `bed_pipeline/samurai_player_tracker.py`, with the predictor-reuse idea
taken from the diverged `bed_pose_pipeline/` fork (which added a `load_samurai_
predictor()` so the checkpoint isn't reloaded once per possession segment).

**Verified working on Apple Silicon / MPS** during the Phase 3 port, at roughly
0.39 s/frame with the `tiny` checkpoint on 1280x720 footage. This contradicts
`bed_pipeline/INSTALL_SAMURAI.md`, which assumed SAM2 wouldn't run reliably outside
CUDA. Two caveats found while verifying:

- SAM2's `setup.py` declares `python_requires>=3.10`, but the package imports and
  runs fine on this machine's Python 3.9 -- so it's used via `sys.path` rather than
  `pip install -e`, which would refuse on the version check alone.
- The optional C++ post-processing extension isn't built, so SAM2 logs a warning
  and skips mask hole-filling. SAM2's own INSTALL.md says this is safe to ignore
  and doesn't affect results in most cases.

Requires `hydra-core`, `iopath`, and `eva-decord` (the macOS-compatible `decord`
fork) -- see the `samurai` extra in pyproject.toml.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from bed.common.config import get_settings, resolve_device

Bbox = Tuple[float, float, float, float]

#: vendored SAMURAI checkout, added to sys.path on demand (see module docstring)
_SAMURAI_SUBDIR = Path("SAMURAI") / "sam2"

_CONFIG_BY_CHECKPOINT = {
    "large": "configs/samurai/sam2.1_hiera_l.yaml",
    "base_plus": "configs/samurai/sam2.1_hiera_b+.yaml",
    "small": "configs/samurai/sam2.1_hiera_s.yaml",
    "tiny": "configs/samurai/sam2.1_hiera_t.yaml",
}


def _determine_model_cfg(checkpoint_path: str) -> str:
    name = Path(checkpoint_path).name.lower()
    for key, cfg in _CONFIG_BY_CHECKPOINT.items():
        if key in name or (key == "base_plus" and "base+" in name):
            return cfg
    raise ValueError(
        f"Cannot determine SAMURAI config from checkpoint '{checkpoint_path}'. "
        f"Its filename should contain one of: {sorted(_CONFIG_BY_CHECKPOINT)}."
    )


def _ensure_importable() -> None:
    root = get_settings().paths.project_root / _SAMURAI_SUBDIR
    if not root.exists():
        raise ImportError(
            f"Vendored SAMURAI checkout not found at {root}. "
            "See bed_pipeline/INSTALL_SAMURAI.md for how to obtain it."
        )
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def mask_to_bbox(mask: np.ndarray) -> Optional[Bbox]:
    """Tight (x1, y1, x2, y2) around a boolean mask, or None if the mask is empty."""
    non_zero = np.argwhere(mask)
    if len(non_zero) == 0:
        return None
    y_min, x_min = non_zero.min(axis=0).tolist()
    y_max, x_max = non_zero.max(axis=0).tolist()
    return (float(x_min), float(y_min), float(x_max + 1), float(y_max + 1))


class SamuraiTracker:
    """Tracks one object through a video from a single seed box.

    The predictor is built once and reused across `track()` calls, so refining many
    possession spans doesn't reload the checkpoint each time.
    """

    def __init__(self, checkpoint: Optional[str] = None, device: Optional[str] = None):
        _ensure_importable()
        from sam2.build_sam import build_sam2_video_predictor

        if checkpoint is None:
            checkpoint = str(
                get_settings().paths.project_root
                / _SAMURAI_SUBDIR
                / "checkpoints"
                / "sam2.1_hiera_tiny.pt"
            )
        if not Path(checkpoint).exists():
            raise FileNotFoundError(
                f"SAM2 checkpoint not found: {checkpoint}. "
                "Run SAMURAI/sam2/checkpoints/download_ckpts.sh to fetch them."
            )

        self.checkpoint = checkpoint
        self.device = resolve_device(device)
        self.predictor = build_sam2_video_predictor(
            _determine_model_cfg(checkpoint), checkpoint, device=self.device
        )

    def track(
        self,
        video_path: str,
        init_bbox: Bbox,
        init_frame_idx: int = 0,
        max_frames: Optional[int] = None,
    ) -> Dict[int, Bbox]:
        """Propagate `init_bbox` forward through the video, returning a tight box per frame.

        Frames where the object is lost (empty mask) are simply absent from the result.
        `video_path` must be an .mp4 -- SAM2 reads it with decord.
        """
        import torch

        if not str(video_path).lower().endswith(".mp4"):
            raise ValueError("SamuraiTracker expects an .mp4 video path.")

        boxes: Dict[int, Bbox] = {}
        with torch.inference_mode():
            state = self.predictor.init_state(str(video_path), offload_video_to_cpu=True)
            self.predictor.add_new_points_or_box(
                state, box=tuple(init_bbox), frame_idx=init_frame_idx, obj_id=0
            )
            for frame_idx, object_ids, masks in self.predictor.propagate_in_video(state):
                if frame_idx < init_frame_idx:
                    continue
                if max_frames is not None and frame_idx - init_frame_idx >= max_frames:
                    break
                if 0 not in list(object_ids):
                    continue
                mask = masks[list(object_ids).index(0)]
                if hasattr(mask, "__getitem__") and len(mask) > 0:
                    mask = mask[0]
                bbox = mask_to_bbox(mask.cpu().numpy() > 0.0)
                if bbox is not None:
                    boxes[frame_idx] = bbox
        return boxes
