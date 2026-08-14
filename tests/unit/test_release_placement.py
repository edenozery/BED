"""Guards on the shot-release placement rule, which was chosen by hand and is easy to
silently regress.

Placement is the whole ballgame for release *timing*: detection finds 25 of 25 random
hand-labelled releases, and every apparent timing miss is the placement rule stamping the
frame outside the +/-5 tolerance. See CLAUDE.md, "Release timing measured on 50
hand-labelled clips".
"""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str):
    """Import a `scripts/` module by path -- `scripts/` is not a package."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_shipped_placement_is_middle():
    """`middle` ships by the owner's explicit choice, NOT because it scores best.

    On the 25 random hand-labelled clips halfmax reaches 0.76 within +/-5 frames against
    middle's 0.52. Middle was preferred after inspecting
    outputs/release_placement_compare.mp4, where the two agree on 4 of 7 finals2025 shots
    and middle is 0.9 frames better. Reproduce the table with
    `python3 scripts/optimize_release_rule.py`.

    If this default changes, it should be because the user asked -- not as a side effect.
    """
    import inspect

    source = inspect.getsource(_load("release_detect").parse_args)
    assert '"--placement", type=str, default="middle"' in source


@pytest.fixture
def placements():
    return _load("optimize_release_rule")


def test_every_estimator_lands_inside_its_run(placements):
    """A run spans [cs[i], cs[j-1]]; only the rising-side estimators may exceed it, and
    only by the half-window offset they add on purpose."""
    cs = list(range(100, 200, 5))          # 20 windows, 5 frames apart
    ps = [0.6, 0.7, 0.9, 0.95, 0.9] + [0.8] * 15
    half = 45
    for name in placements.PLACEMENTS:
        frame = placements.place(cs, ps, 0, len(ps), name, thr=0.5, half=half)
        assert cs[0] <= frame <= cs[-1] + half, f"{name} placed {frame} outside the run"


def test_midpoint_is_the_run_centre(placements):
    cs = list(range(0, 100, 10))
    ps = [0.9] * len(cs)
    assert placements.place(cs, ps, 0, len(cs), "middle", thr=0.5, half=7) == cs[len(cs) // 2 - 1]


def test_halfmax_scales_to_the_runs_own_height(placements):
    """The point of halfmax: the crossing level tracks each run's peak, so a tall run and
    a short one are timed the same way. Run length varies 4-34 windows in the real data,
    and that variation is what smears estimators anchored to both endpoints."""
    cs = list(range(0, 100, 10))
    tall = [0.55, 0.6, 0.75, 0.99, 0.99, 0.9, 0.8, 0.7, 0.6, 0.55]
    short = [0.51, 0.52, 0.55, 0.60, 0.60, 0.58, 0.56, 0.54, 0.52, 0.51]
    a = placements.place(cs, tall, 0, len(cs), "halfmax", thr=0.5, half=0)
    b = placements.place(cs, short, 0, len(cs), "halfmax", thr=0.5, half=0)
    assert a == b, "halfmax should not depend on absolute run height"


def test_start_and_edge_differ_by_exactly_one_half_window(placements):
    """The half-window offset is geometry, not tuning: the model starts responding when
    its window END reaches the release. Adding it takes the raw run start from 0.04 to
    0.64 recall -- the single largest effect in the placement table."""
    cs = list(range(0, 100, 10))
    ps = [0.9] * len(cs)
    start = placements.place(cs, ps, 0, len(cs), "start", thr=0.5, half=45)
    edge = placements.place(cs, ps, 0, len(cs), "edge", thr=0.5, half=45)
    assert edge - start == 45
