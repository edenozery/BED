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
    """The registry's production entry must be the CLI's default backend.

    These drifted once already: `slowfast` beat `resnet_lstm` 0.9265 to 0.8917 (paired,
    3/3 seeds) and became the CLI default, but the registry still called resnet_lstm
    production, so two "production" entries existed for one task. This test now reads the
    CLI signature rather than hardcoding a name, so the two cannot separate again.
    """
    import inspect

    from bed.cli.__main__ import classify_shots

    default_backend = inspect.signature(classify_shots).parameters["backend"].default
    name = getattr(default_backend, "default", default_backend)

    entry = ModelRegistry().get("shot_classification", name)
    assert entry.status == "production", f"CLI defaults to {name}, which is {entry.status}"
    assert entry.path is not None


def test_exactly_one_production_entry_per_task():
    """Two production checkpoints for one task means nobody knows which is 'the' one."""
    import yaml

    registry = yaml.safe_load(open("configs/models_registry.yaml"))
    by_task = {}
    for category, models in registry.items():
        for model, versions in models.items():
            for version, data in versions.items():
                if version == "latest" or not isinstance(data, dict):
                    continue
                if data.get("status") == "production":
                    by_task.setdefault(f"{category}.{data.get('task', model)}", []).append(
                        f"{model}.{version}")
    duplicated = {k: v for k, v in by_task.items() if len(v) > 1}
    assert not duplicated, f"more than one production entry: {duplicated}"
