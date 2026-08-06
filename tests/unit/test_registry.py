import pytest

from bed.common.registry import ModelRegistry


def test_resolves_ball_detector_to_existing_weights():
    entry = ModelRegistry().get("detection", "ball_detector")
    assert entry.status == "production"
    assert entry.path.exists()


def test_resolves_player_detector_to_existing_weights():
    entry = ModelRegistry().get("detection", "player_detector")
    assert entry.status == "production"
    assert entry.path.exists()


def test_unknown_entry_raises_keyerror():
    with pytest.raises(KeyError):
        ModelRegistry().get("detection", "does_not_exist")


def test_trajectory_lstm_metrics_are_flagged_untrustworthy():
    """Its 0.928 came from an ungrouped split over a clip set full of overlapping
    windows from the same plays, so it is very likely inflated by leakage. The
    number stays recorded for history, but must not read as a trustworthy result."""
    entry = ModelRegistry().get("shot_classification", "trajectory_lstm")

    assert entry.metrics["val_acc"] == pytest.approx(0.928)  # still recorded
    assert entry.status == "unverified"
    assert entry.data["metrics_trustworthy"] is False


def test_production_shot_classifier_is_the_one_actually_wired_in():
    entry = ModelRegistry().get("shot_classification", "resnet_lstm")
    assert entry.status == "production"
    assert entry.path is not None
