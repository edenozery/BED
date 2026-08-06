import numpy as np
import pytest

from bed.common.detections import Detection
from bed.detection.yolo_backend import get_tiles, non_max_suppression


def test_tiles_cover_the_whole_frame():
    tiles = get_tiles(1280, 720, tile_size=640, overlap=100)
    assert tiles, "expected at least one tile"
    # every pixel of the frame must fall inside some tile
    assert min(t[0] for t in tiles) == 0
    assert min(t[1] for t in tiles) == 0
    assert max(t[2] for t in tiles) == 1280
    assert max(t[3] for t in tiles) == 720


def test_single_tile_when_frame_fits():
    assert get_tiles(400, 300, tile_size=640, overlap=100) == [(0, 0, 400, 300)]


def test_tiles_terminate_when_overlap_exceeds_tile_size():
    """overlap >= tile_size would make the step non-positive and loop forever."""
    tiles = get_tiles(2000, 2000, tile_size=640, overlap=700)
    assert len(tiles) < 100


def _det(x1, y1, x2, y2, conf, cls=0):
    return Detection(frame=0, cls=cls, x1=x1, y1=y1, x2=x2, y2=y2, conf=conf)


def test_nms_keeps_highest_confidence_of_overlapping_pair():
    kept = non_max_suppression([_det(0, 0, 10, 10, 0.5), _det(1, 1, 11, 11, 0.9)], iou_threshold=0.3)
    assert len(kept) == 1
    assert kept[0].conf == 0.9


def test_nms_keeps_disjoint_detections():
    kept = non_max_suppression([_det(0, 0, 10, 10, 0.5), _det(90, 90, 100, 100, 0.4)], iou_threshold=0.3)
    assert len(kept) == 2


def test_nms_does_not_suppress_across_classes():
    """Overlapping boxes of different classes are both real (a ball in front of a player)."""
    kept = non_max_suppression(
        [_det(0, 0, 10, 10, 0.9, cls=0), _det(0, 0, 10, 10, 0.8, cls=1)], iou_threshold=0.3
    )
    assert len(kept) == 2


def test_nms_on_empty_input():
    assert non_max_suppression([], iou_threshold=0.5) == []
