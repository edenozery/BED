"""Train the raw-clip video classifiers (SlowFast, TimeSformer) on rim-centric data.

Both backends take the same input -- fixed-length rim-centric RGB clips labeled
made/missed -- and differ only in the model they build, so they share one trainer
here instead of the two near-duplicate scripts the prototype had.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import torch.nn as nn

from bed.data_prep.rim_centric import RimClipDataset, discover_labeled_clips
from bed.training.common import TrainingConfig, fit, group_shuffle_split, infer_group_id

logger = logging.getLogger(__name__)


#: Spatial input size each architecture requires.
#: SlowFast is made resolution-agnostic by swapping its fixed pools for adaptive ones
#: (see slowfast._replace_global_avgpool_with_adaptive), so the prototype's 112px rim
#: crops work. TimeSformer is not: its patch grid is baked into the pretrained
#: position embeddings, and feeding 112px fails with an opaque reshape error
#: ("shape '[B, 3, 14, T, 768]' is invalid...") rather than a clear message.
ARCH_INPUT_SIZE = {"slowfast": 112, "timesformer": 224}


def default_resize(arch: str) -> int:
    try:
        return ARCH_INPUT_SIZE[arch]
    except KeyError as exc:
        raise ValueError(f"Unknown video architecture '{arch}'. Choices: {sorted(ARCH_INPUT_SIZE)}") from exc


def build_model(arch: str, num_frames: int, num_classes: int = 2) -> nn.Module:
    if arch == "slowfast":
        from bed.shot_classification.slowfast import DEFAULT_ALPHA, SlowFastWrapper, load_slowfast

        return SlowFastWrapper(load_slowfast(num_classes=num_classes), alpha=DEFAULT_ALPHA)
    if arch == "timesformer":
        from bed.shot_classification.timesformer import TimeSformerWrapper, load_timesformer

        return TimeSformerWrapper(load_timesformer(num_frames=num_frames, num_classes=num_classes))
    raise ValueError(f"Unknown video architecture '{arch}'. Choices: {sorted(ARCH_INPUT_SIZE)}")


def train_video_clip_model(
    arch: str,
    data_root: Path,
    output_dir: Path,
    config: Optional[TrainingConfig] = None,
    num_frames: int = 32,
    resize: Optional[int] = None,
    class_dirs=None,
    group_max_gap: int = 5,
    device: Optional[str] = None,
) -> Dict[str, Any]:
    """Fit `arch` on `data_root/{made,missed}/*.mp4`.

    `resize` defaults to whatever the architecture requires (see `ARCH_INPUT_SIZE`).

    Clips are split with `group_shuffle_split` so near-duplicate crops of one play
    can't straddle train/val. Note this only helps when filenames actually encode the
    source play: on
    `datasets/shot_vs_noshot_clips/shot_made_missed_small_rim_centric_small` every
    clip infers its own group, so the split degenerates to a random one -- which is
    also what the prototype did, and is why the resulting 1136/284 sizes reproduce
    its recorded runs exactly.
    """
    config = config or TrainingConfig(epochs=40, batch_size=4, lr=1e-4)
    resize = default_resize(arch) if resize is None else resize

    items = discover_labeled_clips(Path(data_root), **({"class_dirs": class_dirs} if class_dirs else {}))
    if not items:
        raise FileNotFoundError(
            f"No clips found under {data_root}. Expected 'made/' and 'missed/' subdirectories "
            "of video files (e.g. datasets/shot_vs_noshot_clips/shot_made_small_rim_centric)."
        )

    # clip-ID proximity, not infer_group_id: these filenames carry no play
    # identifier, so infer_group_id yields one group per clip and the "grouped"
    # split silently degenerates into a random one
    from bed.training.common import group_by_id_proximity

    groups = group_by_id_proximity([path for path, _ in items], max_gap=group_max_gap)
    train_items, val_items = group_shuffle_split(items, groups, config.val_split, seed=config.seed)

    n_pos = sum(1 for _, label in items if label == 1)
    logger.info(
        "%d clips (%d made / %d missed) -> %d train / %d val over %d groups",
        len(items), n_pos, len(items) - n_pos, len(train_items), len(val_items), len(set(groups)),
    )

    model = build_model(arch, num_frames=num_frames)
    config.model_config = {
        "arch": arch,
        "num_frames": num_frames,
        "fast_frames": num_frames,
        "resize": resize,
        "num_classes": 2,
    }

    return fit(
        model,
        RimClipDataset(train_items, num_frames=num_frames, resize=resize),
        RimClipDataset(val_items, num_frames=num_frames, resize=resize),
        config,
        Path(output_dir),
        device=device,
    )
