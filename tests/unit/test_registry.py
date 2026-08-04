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


def test_shot_classification_entries_document_pending_migration_status():
    entry = ModelRegistry().get("shot_classification", "trajectory_lstm")
    assert entry.status == "candidate"
    assert entry.metrics["val_acc"] == pytest.approx(0.928)
