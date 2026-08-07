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


def test_trajectory_lstm_metrics_are_unverified_but_not_claimed_inflated():
    """Its 0.928 has never been reproduced here, so it is `unverified`.

    It is deliberately NOT flagged as inflated: the leakage hypothesis that once
    justified that label was tested on the ResNet-LSTM (random vs grouped split,
    identical recipe, 3 seeds) and found to make no measurable difference. This test
    guards against the claim being quietly reinstated from the ID-adjacency
    statistic alone.
    """
    entry = ModelRegistry().get("shot_classification", "trajectory_lstm")

    assert entry.metrics["val_acc"] == pytest.approx(0.928)  # still recorded
    assert entry.status == "unverified"
    assert entry.data["metrics_trustworthy"] == "unknown"
    notes = entry.data["notes"]
    assert "NOT known to be inflated" in notes
    assert "NOT SUPPORTED" in notes  # the ablation result, recorded in full


def test_production_shot_classifier_is_the_one_actually_wired_in():
    entry = ModelRegistry().get("shot_classification", "resnet_lstm")
    assert entry.status == "production"
    assert entry.path is not None
