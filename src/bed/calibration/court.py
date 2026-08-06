"""Court model: the keypoint grid KaliCalib predicts, in real court coordinates.

Ported from `getFieldPoints()` in the vendored KaliCalib
(`third_party/KaliCalib/data/datasets/viewds.py`). The layout is 7 rows x 13
columns of points spanning the court plane, plus the two basket centres.

The row spacing is deliberately *not* uniform: it starts at 175cm and grows by
30cm per row. That's the "perspective-aware" part of KaliCalib -- rows further from
the camera are spaced further apart in world units so they end up roughly evenly
spaced in the image, which keeps heatmap peaks separable at the far end of the court.

Coordinates are centimetres, origin at one corner of the court, x along the length.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

COURT_LENGTH_CM = 2800.0
COURT_WIDTH_CM = 1500.0

GRID_ROWS = 7
GRID_COLS = 13
FIRST_ROW_SPACING_CM = 175.0
ROW_SPACING_INCREMENT_CM = 30.0

#: basket centre offset from the baseline, and its height above the floor
BASKET_X_OFFSET_CM = 120.0 + 15.0 + 45.0 / 2
BASKET_Z_CM = -305.0

NUM_GRID_POINTS = GRID_ROWS * GRID_COLS          # 91 points on the court plane
NUM_KEYPOINTS = NUM_GRID_POINTS + 2              # + 2 basket centres = 93
NUM_HEATMAP_CHANNELS = NUM_KEYPOINTS + 1         # + 1 background = 94


@dataclass(frozen=True)
class CourtDims:
    length_cm: float = COURT_LENGTH_CM
    width_cm: float = COURT_WIDTH_CM


def court_keypoints_3d() -> np.ndarray:
    """All 93 keypoints as (N, 3) court coordinates, matching KaliCalib's channel order."""
    points = []
    spacing = FIRST_ROW_SPACING_CM
    offset = 0.0
    for _row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            points.append([col * COURT_LENGTH_CM / (GRID_COLS - 1), COURT_WIDTH_CM - offset, 0.0])
        offset += spacing
        spacing += ROW_SPACING_INCREMENT_CM

    points.append([BASKET_X_OFFSET_CM, COURT_WIDTH_CM / 2, BASKET_Z_CM])
    points.append([COURT_LENGTH_CM - BASKET_X_OFFSET_CM, COURT_WIDTH_CM / 2, BASKET_Z_CM])
    return np.asarray(points, dtype=np.float64)


def court_keypoints_2d() -> np.ndarray:
    """The 91 on-plane grid points as (N, 2).

    The two basket centres are excluded: they sit 305cm above the floor, so they are
    not on the court plane and would corrupt a planar homography fit.
    """
    return court_keypoints_3d()[:NUM_GRID_POINTS, :2]


def is_planar_keypoint(index: int) -> bool:
    return 0 <= index < NUM_GRID_POINTS
