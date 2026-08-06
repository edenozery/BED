"""Unit tests for the SAM refinement plumbing.

Deliberately avoids loading real SAM/SAM2 checkpoints (multi-GB, seconds per frame)
-- the backends themselves were verified manually against real footage during the
Phase 3 port. These cover the selection, inference, and error-handling logic that
sits around them.
"""
import numpy as np
import pytest

from bed.possession.sam_refinement import _sam1_model_type, get_refiner, refine_spans
from bed.possession.samurai_backend import _determine_model_cfg, mask_to_bbox
from bed.possession.spans import PossessionSpan


@pytest.mark.parametrize(
    "filename,expected",
    [
        ("sam_vit_h_4b8939.pth", "vit_h"),
        ("sam_vit_b_01ec64.pth", "vit_b"),
        ("/abs/path/sam_vit_l_0b3195.pth", "vit_l"),
    ],
)
def test_sam1_model_type_inferred_from_filename(filename, expected):
    assert _sam1_model_type(filename) == expected


def test_sam1_model_type_rejects_unrecognized_filename():
    # inferring wrong would produce a wall of shape-mismatch errors, so it must raise
    with pytest.raises(ValueError, match="Cannot infer SAM1 model type"):
        _sam1_model_type("some_random_checkpoint.pth")


@pytest.mark.parametrize(
    "filename,expected_key",
    [
        ("sam2.1_hiera_tiny.pt", "hiera_t"),
        ("sam2.1_hiera_small.pt", "hiera_s"),
        ("sam2.1_hiera_base_plus.pt", "hiera_b+"),
        ("sam2.1_hiera_large.pt", "hiera_l"),
    ],
)
def test_samurai_config_inferred_from_checkpoint(filename, expected_key):
    assert expected_key in _determine_model_cfg(filename)


def test_samurai_config_rejects_unrecognized_checkpoint():
    with pytest.raises(ValueError, match="Cannot determine SAMURAI config"):
        _determine_model_cfg("mystery_model.pt")


def test_get_refiner_rejects_unknown_backend():
    with pytest.raises(ValueError, match="Unknown SAM backend"):
        get_refiner("not_a_backend")


def test_mask_to_bbox_returns_tight_box():
    mask = np.zeros((100, 100), dtype=bool)
    mask[20:41, 30:51] = True
    assert mask_to_bbox(mask) == (30.0, 20.0, 51.0, 41.0)


def test_mask_to_bbox_returns_none_for_empty_mask():
    assert mask_to_bbox(np.zeros((10, 10), dtype=bool)) is None


def test_refine_spans_survives_backend_failure(monkeypatch):
    """A refiner blowing up must not lose the possession spans themselves --
    refinement is an enhancement over the state machine's answer, not a
    prerequisite for it."""

    class BoomRefiner:
        def refine_span(self, video_path, span, per_frame_boxes=None):
            raise RuntimeError("checkpoint exploded")

    monkeypatch.setattr("bed.possession.sam_refinement.get_refiner", lambda *a, **k: BoomRefiner())

    span = PossessionSpan(start_frame=0, end_frame=5, bbox=(1.0, 2.0, 3.0, 4.0))
    out = refine_spans("video.mp4", [span], backend="sam2_samurai")

    assert out[0] is span
    assert out[0].bbox == (1.0, 2.0, 3.0, 4.0)  # seed box preserved
    assert out[0].refined_boxes == {}  # simply unrefined
