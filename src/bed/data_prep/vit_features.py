"""Cache frozen-ViT per-frame features from the ball-centered crop clips.

Same trick that made ResNet-LSTM tuning practical: run the expensive backbone once,
store the vectors, and train only the temporal head afterwards. A trial then takes
seconds instead of re-encoding every frame of 3441 clips per epoch.

The trade is that the ViT cannot be fine-tuned, so this measures "how much does a
temporal transformer over frozen ViT features see in a shot", not the ceiling of the
architecture. It is the same constraint the ResNet-LSTM comparison ran under, which
is what makes the two directly comparable -- both are frozen-backbone results on the
identical grouped split.

`vit_tiny_patch16_224` by default: on 224px crops it is ~5x faster than
`vit_base` and, with the backbone frozen either way, the head sees a comparable
feature sequence. Pass a larger model if the cheap one turns out to be the limit.
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_VIT = "vit_tiny_patch16_224"
DEFAULT_TARGET_FRAMES = 150


def _frozen_vit(name: str, device: str):
    import timm
    import torch

    model = timm.create_model(name, pretrained=True, num_classes=0)
    model.eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad = False
    dim = getattr(model, "num_features", None) or getattr(model, "embed_dim", 192)
    return model, int(dim)


def build_vit_feature_cache(
    crop_clips_root: Path,
    out_root: Path,
    vit_name: str = DEFAULT_VIT,
    target_frames: int = DEFAULT_TARGET_FRAMES,
    batch_size: int = 64,
    limit: Optional[int] = None,
    device: Optional[str] = None,
) -> Dict[str, int]:
    """Encode every crop clip with a frozen ViT, one vector per sampled frame."""
    import cv2
    import torch

    from bed.common.config import resolve_device
    from bed.data_prep.embeddings import IMAGENET_MEAN, IMAGENET_STD, sample_to_length

    device = resolve_device(device)
    model, dim = _frozen_vit(vit_name, device)
    logger.info("frozen %s -> %d-D features on %s", vit_name, dim, device)

    crop_clips_root, out_root = Path(crop_clips_root), Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    rows = (crop_clips_root / "labels.csv").read_text().splitlines()[1:]
    if limit:
        seen: Dict[str, int] = {}
        kept = []
        for row in rows:
            d = row.split(",")[0]
            seen[d] = seen.get(d, 0) + 1
            if seen[d] <= limit:
                kept.append(row)
        rows = kept

    written = skipped = failed = 0
    started = time.time()

    for position, row in enumerate(rows, 1):
        dirname, stem, _label = row.split(",")
        dst = out_root / dirname / f"{stem}.npy"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            skipped += 1
            continue

        clip = crop_clips_root / dirname / f"{stem}.mp4"
        if not clip.exists():
            failed += 1
            continue

        try:
            frames: List[np.ndarray] = []
            capture = cv2.VideoCapture(str(clip))
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            capture.release()
            if not frames:
                failed += 1
                continue

            vectors: List[np.ndarray] = []
            with torch.no_grad():
                for start in range(0, len(frames), batch_size):
                    chunk = np.stack(frames[start:start + batch_size])
                    x = torch.from_numpy(chunk).permute(0, 3, 1, 2).float() / 255.0
                    x = (x - IMAGENET_MEAN) / IMAGENET_STD
                    feats = model(x.to(device))
                    if feats.ndim == 3:  # some timm models return tokens
                        feats = feats[:, 0]
                    vectors.extend(feats.cpu().numpy().astype(np.float32))

            np.save(dst, sample_to_length(vectors, target_frames, dim=dim))
            written += 1
        except Exception as exc:  # noqa: BLE001 - one bad clip must not kill the run
            logger.warning("vit features failed on %s/%s: %s", dirname, stem, exc)
            failed += 1

        if position % 200 == 0:
            logger.info("  %d/%d | %.2fs/clip", position, len(rows),
                        (time.time() - started) / max(written, 1))

    import json

    (out_root / "labels.csv").write_text((crop_clips_root / "labels.csv").read_text())
    manifest = json.loads((crop_clips_root / "manifest.json").read_text()) \
        if (crop_clips_root / "manifest.json").exists() else {}
    (out_root / "manifest.json").write_text(json.dumps({
        "stage": "vit_features", "vit_name": vit_name, "feature_dim": dim,
        "target_frames": target_frames,
        **{k: v for k, v in manifest.items() if k != "stage"},
    }, indent=2))

    logger.info("vit features done in %.1f min: %d written, %d cached, %d failed",
                (time.time() - started) / 60, written, skipped, failed)
    return {"written": written, "skipped": skipped, "failed": failed, "dim": dim}
