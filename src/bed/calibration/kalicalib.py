"""KaliCalib court-keypoint detection.

Loads the vendored KaliCalib network (`third_party/KaliCalib`) and turns a broadcast
frame into court keypoint locations, from which `bed.calibration.homography` fits a
court-to-image homography.

**Uses the vendored model definition, not a reimplementation.** The prototype's
`top_view_pipeline/top_view_pipeline.py` contains a from-scratch `KaliCalibNet` that
loads the same checkpoints -- except it doesn't: its own loader raises
"Checkpoint/model mismatch looks large", because the checkpoint has `deconv1..4`
layers and a deeper `layer3` than that reimplementation defines. That approach never
worked. Importing the real definition loads the same checkpoint with **zero** missing
or unexpected keys.

Two things that are easy to get wrong, both found while porting:

- **The network already applies softmax internally** (see `_forward_impl`). Applying
  another one to its output flattens every peak to near-uniform and makes the model
  look like it detects nothing.
- **Input size is constrained.** A hardcoded `x[:, :, :-1]` slice in the skip
  connections means only certain input dimensions survive the concatenation;
  960x540 works, while 480x270 (the config's nominal size), 480x288 and 640x352 all
  fail with a size-mismatch. `DEFAULT_INPUT_SIZE` is a verified-working size.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from bed.calibration.court import NUM_HEATMAP_CHANNELS, NUM_KEYPOINTS
from bed.common.config import get_settings, resolve_device

#: (width, height) -- see the module docstring on why this isn't freely choosable
DEFAULT_INPUT_SIZE = (960, 540)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

_VENDORED_SUBDIR = Path("third_party") / "KaliCalib"


def _ensure_importable() -> None:
    root = get_settings().paths.project_root / _VENDORED_SUBDIR
    if not root.exists():
        raise ImportError(f"Vendored KaliCalib checkout not found at {root}.")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


class KaliCalibKeypointDetector:
    """Predicts court keypoints from a broadcast frame."""

    def __init__(
        self,
        checkpoint: Optional[str] = None,
        device: Optional[str] = None,
        input_size: Tuple[int, int] = DEFAULT_INPUT_SIZE,
    ):
        import torch

        _ensure_importable()
        from kalicalib.model_resnet import makeModel

        from bed.common.registry import ModelRegistry

        if checkpoint is None:
            entry = ModelRegistry().get("calibration", "kalicalib")
            if entry.path is None or not entry.path.exists():
                raise FileNotFoundError(f"KaliCalib checkpoint not found: {entry.path}")
            checkpoint = str(entry.path)

        self.device = resolve_device(device)
        self.input_size = input_size

        self.model = makeModel()
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        state = state.get("state_dict", state) if isinstance(state, dict) else state
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"KaliCalib checkpoint does not match the vendored model "
                f"({len(missing)} missing, {len(unexpected)} unexpected keys). "
                "Expected an exact match -- check the checkpoint is a KaliCalib one."
            )
        self.model.to(self.device).eval()

    def heatmaps(self, frame: np.ndarray) -> np.ndarray:
        """Return the (94, H, W) per-channel probability maps for a BGR frame."""
        import cv2
        import torch

        resized = cv2.resize(frame, self.input_size)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(rgb).permute(2, 0, 1).float()[None] / 255.0
        mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)

        with torch.no_grad():
            # NOTE: no softmax here -- the model already applies one internally
            out = self.model(((x - mean) / std).to(self.device))
        return out[0].cpu().numpy()

    def detect(self, frame: np.ndarray, min_confidence: float = 0.5) -> Dict[int, Tuple[float, float]]:
        """Map keypoint index -> (x, y) in the *original frame's* pixel coordinates.

        Only channels whose peak clears `min_confidence` are returned, so an
        occluded or off-screen landmark is absent rather than reported at a
        meaningless location.
        """
        maps = self.heatmaps(frame)
        if maps.shape[0] != NUM_HEATMAP_CHANNELS:
            raise RuntimeError(f"Expected {NUM_HEATMAP_CHANNELS} channels, got {maps.shape[0]}")

        frame_h, frame_w = frame.shape[:2]
        _, map_h, map_w = maps.shape
        scale_x, scale_y = frame_w / map_w, frame_h / map_h

        found: Dict[int, Tuple[float, float]] = {}
        for index in range(NUM_KEYPOINTS):  # excludes the trailing background channel
            heatmap = maps[index]
            peak = float(heatmap.max())
            if peak < min_confidence:
                continue
            iy, ix = np.unravel_index(int(heatmap.argmax()), heatmap.shape)
            found[index] = (float(ix) * scale_x, float(iy) * scale_y)
        return found
