"""Guards on detection defaults that were measured, not assumed."""
from bed.detection.yolo_backend import TiledYoloDetector, get_tiles


def test_tiling_is_off_by_default():
    """Tiling was the inherited default and, measured against the 478 held-out
    labeled test images, more than halved F1 (0.906 -> 0.441) while producing ~9x
    the false positives. The detector is trained at imgsz=1280 on whole frames, so a
    640px tile shows the ball at a scale it never saw.

    If this ever flips back to True, re-run scripts/eval_ball_detector.py first --
    it silently degrades every pipeline that constructs a detector without arguments
    (`bed detect`, `classify-shots`, `track-possession`).
    """
    import inspect

    signature = inspect.signature(TiledYoloDetector.__init__)
    assert signature.parameters["tiled"].default is False


def test_tiled_path_is_still_reachable_when_explicitly_requested():
    """Kept available for resolutions well beyond the training distribution, where
    it may genuinely help -- that case is unvalidated, not disproven."""
    signature_ok = "tiled" in TiledYoloDetector.__init__.__code__.co_varnames
    assert signature_ok
    # the tiling geometry itself is unaffected by the default and must still work
    assert get_tiles(1920, 1080, tile_size=640, overlap=100)
