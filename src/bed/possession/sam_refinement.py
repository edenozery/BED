"""Refine possessor bounding boxes into pixel-accurate boxes using SAM.

The bbox state machine carries possessor identity across frames with greedy IoU
matching, which can drift or jump to the wrong player during screens and occlusion.
Both refiners here tighten (and, for SAM2, re-derive) the possessor box from an
actual segmentation mask instead.

Two backends, both verified on Apple Silicon / MPS during the Phase 3 port:

- ``sam1`` -- vanilla Meta ``segment-anything``. Single-frame: needs a box prompt
  for *every* frame, and re-encodes the image each time (~1.5 s/frame). Ported from
  the ``--segment-players`` path in ``bed_pipeline/pipeline_players.py``, which is
  what the 2.5 GB ``sam_vit_h`` / 375 MB ``sam_vit_b`` checkpoints in the repo are for.
- ``sam2_samurai`` -- SAM2 with SAMURAI's motion-aware memory. Seeded once per span
  and propagated (~0.39 s/frame with the ``tiny`` checkpoint), so it both runs
  ~4x faster than SAM1 *and* provides real temporal association rather than
  independent per-frame masks. Prefer this one.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from bed.common.config import resolve_device
from bed.common.video_io import VideoReader
from bed.possession.spans import PossessionSpan

Bbox = Tuple[float, float, float, float]


def _sam1_model_type(checkpoint_path: str) -> str:
    """Infer SAM1 architecture from the checkpoint filename.

    Getting this wrong doesn't fail cleanly -- `sam_model_registry` builds the wrong
    architecture and `load_state_dict` emits a wall of shape-mismatch errors -- so
    it's inferred rather than left to a default that silently disagrees with
    whichever checkpoint the registry points at.
    """
    name = Path(checkpoint_path).name.lower()
    for key, model_type in (("vit_h", "vit_h"), ("vit_l", "vit_l"), ("vit_b", "vit_b")):
        if key in name:
            return model_type
    raise ValueError(
        f"Cannot infer SAM1 model type from checkpoint '{checkpoint_path}'. "
        "Its filename should contain 'vit_h', 'vit_l', or 'vit_b'; "
        "otherwise pass model_type= explicitly."
    )


class Sam1Refiner:
    """Per-frame mask tightening with vanilla SAM."""

    def __init__(self, checkpoint: Optional[str] = None, model_type: Optional[str] = None, device: Optional[str] = None):
        from segment_anything import SamPredictor, sam_model_registry

        from bed.common.registry import ModelRegistry

        if checkpoint is None:
            entry = ModelRegistry().get("possession", "sam1_single_frame")
            if entry.path is None or not entry.path.exists():
                raise FileNotFoundError(f"SAM1 checkpoint not found: {entry.path}")
            checkpoint = str(entry.path)

        self.device = resolve_device(device)
        sam = sam_model_registry[model_type or _sam1_model_type(checkpoint)](checkpoint)
        sam.to(self.device)
        self.predictor = SamPredictor(sam)

    def refine_frame(self, frame: np.ndarray, box: Bbox) -> Optional[Bbox]:
        import cv2

        from bed.possession.samurai_backend import mask_to_bbox

        self.predictor.set_image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        masks, _scores, _ = self.predictor.predict(
            box=np.array(box, dtype=np.float32)[None, :], multimask_output=False
        )
        return mask_to_bbox(masks[0])

    def refine_span(
        self,
        video_path: str,
        span: PossessionSpan,
        per_frame_boxes: Optional[Dict[int, Bbox]] = None,
    ) -> Dict[int, Bbox]:
        """Tighten the possessor box on every frame of `span`.

        `per_frame_boxes` supplies the prompt box per frame (normally the tracked
        possessor box); frames without one fall back to the span's seed box, which
        gets progressively less accurate as the player moves -- the main reason to
        prefer the SAM2 backend.
        """
        per_frame_boxes = per_frame_boxes or {}
        refined: Dict[int, Bbox] = {}
        with VideoReader(video_path) as reader:
            for idx, frame in enumerate(reader.frames()):
                if idx < span.start_frame:
                    continue
                if idx > span.end_frame:
                    break
                prompt = per_frame_boxes.get(idx, span.bbox)
                box = self.refine_frame(frame, prompt)
                if box is not None:
                    refined[idx] = box
        return refined


class Sam2SamuraiRefiner:
    """Segment-level mask tracking with SAM2 + SAMURAI motion-aware memory."""

    def __init__(self, checkpoint: Optional[str] = None, device: Optional[str] = None):
        from bed.possession.samurai_backend import SamuraiTracker

        self.tracker = SamuraiTracker(checkpoint=checkpoint, device=device)

    def refine_span(
        self,
        video_path: str,
        span: PossessionSpan,
        per_frame_boxes: Optional[Dict[int, Bbox]] = None,
    ) -> Dict[int, Bbox]:
        """Seed SAM2 with the span's box at its start frame and propagate forward.

        `per_frame_boxes` is accepted for interface parity with `Sam1Refiner` but
        deliberately unused: the whole point of this backend is that it needs one
        seed box, not a per-frame prompt.
        """
        boxes = self.tracker.track(
            video_path,
            init_bbox=span.bbox,
            init_frame_idx=span.start_frame,
            max_frames=span.num_frames,
        )
        return {f: b for f, b in boxes.items() if span.start_frame <= f <= span.end_frame}


_BACKENDS = {
    "sam1": Sam1Refiner,
    "sam2_samurai": Sam2SamuraiRefiner,
}


def get_refiner(backend: str = "sam2_samurai", **kwargs):
    try:
        cls = _BACKENDS[backend]
    except KeyError as exc:
        raise ValueError(f"Unknown SAM backend '{backend}'. Choices: {sorted(_BACKENDS)}") from exc
    return cls(**kwargs)


def refine_spans(
    video_path: str,
    spans: List[PossessionSpan],
    backend: str = "sam2_samurai",
    **kwargs,
) -> List[PossessionSpan]:
    """Populate `refined_boxes` on each span in place, returning the same list.

    A span whose refinement fails is left with its original seed box rather than
    aborting the whole run -- mask tracking is a best-effort enhancement over the
    bbox state machine's answer, never a prerequisite for it.
    """
    import logging

    refiner = get_refiner(backend, **kwargs)
    for span in spans:
        try:
            span.refined_boxes = refiner.refine_span(video_path, span)
        except Exception as exc:  # noqa: BLE001 - see docstring
            logging.warning("SAM refinement failed for span %s-%s: %s", span.start_frame, span.end_frame, exc)
    return spans
