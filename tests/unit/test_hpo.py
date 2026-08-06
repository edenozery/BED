import json
import random
from pathlib import Path

import pytest

from bed.training.common import group_by_id_proximity, group_shuffle_split
from bed.training.hpo import SearchSpace, random_search, summarize


# ---- clip-ID-proximity grouping -------------------------------------------


def test_adjacent_ids_share_a_group():
    paths = [Path(f"shot/{i}_cropped.mp4") for i in (14, 15, 18, 20, 21, 22)]
    groups = group_by_id_proximity(paths, max_gap=5)
    assert len(set(groups)) == 1  # one contiguous run of near-duplicate windows


def test_distant_ids_are_separated():
    paths = [Path(f"shot/{i}_cropped.mp4") for i in (1, 2, 500, 501)]
    groups = group_by_id_proximity(paths, max_gap=5)
    assert len(set(groups)) == 2
    assert groups[0] == groups[1]
    assert groups[2] == groups[3]


def test_grouping_is_namespaced_by_class_directory():
    """72 clip IDs appear in both shot/ and no_shot/, so the ID spaces are per-class
    and a bare ID is ambiguous."""
    paths = [Path("shot/250_cropped.mp4"), Path("no_shot/250_cropped.mp4")]
    groups = group_by_id_proximity(paths, max_gap=5)
    assert groups[0] != groups[1]


def test_max_gap_controls_granularity():
    paths = [Path(f"shot/{i}_c.mp4") for i in (0, 4, 12, 16)]
    assert len(set(group_by_id_proximity(paths, max_gap=0))) == 4   # every clip alone
    assert len(set(group_by_id_proximity(paths, max_gap=5))) == 2   # {0,4} {12,16}
    assert len(set(group_by_id_proximity(paths, max_gap=20))) == 1  # all one run


def test_files_without_numeric_ids_get_their_own_group():
    """Falling back to a shared group would silently merge unrelated clips."""
    paths = [Path("shot/alpha.mp4"), Path("shot/beta.mp4"), Path("shot/10_c.mp4")]
    groups = group_by_id_proximity(paths, max_gap=5)
    assert len(set(groups)) == 3


def test_group_order_matches_input_order():
    paths = [Path("shot/900_c.mp4"), Path("shot/1_c.mp4"), Path("shot/901_c.mp4")]
    groups = group_by_id_proximity(paths, max_gap=5)
    assert len(groups) == 3
    assert groups[0] == groups[2]   # 900 and 901 cluster despite being non-adjacent inputs
    assert groups[1] != groups[0]


def test_grouping_actually_prevents_split_leakage():
    """The point of all of this: near-duplicate clips must not straddle train/val."""
    paths = [Path(f"shot/{i}_c.mp4") for i in list(range(0, 20)) + list(range(500, 520))]
    groups = group_by_id_proximity(paths, max_gap=5)

    train, val = group_shuffle_split(list(range(len(paths))), groups, val_fraction=0.5, seed=0)
    train_groups = {groups[i] for i in train}
    val_groups = {groups[i] for i in val}
    assert train_groups & val_groups == set()


# ---- random search ---------------------------------------------------------


def test_search_space_samples_only_declared_values():
    space = SearchSpace(hidden_dim=[64], num_layers=[2], dropout=[0.1], pooling=["last"],
                        lr=[1e-3], weight_decay=[0.0], batch_size=[16], label_smoothing=[0.0])
    params = space.sample(random.Random(0))
    assert params == {
        "hidden_dim": 64, "num_layers": 2, "dropout": 0.1, "pooling": "last",
        "lr": 1e-3, "weight_decay": 0.0, "batch_size": 16, "label_smoothing": 0.0,
    }
    assert space.size() == 1


def test_random_search_runs_every_trial_and_ranks_by_accuracy():
    calls = []

    def fake_train(trial_dir, **params):
        calls.append(params)
        return {"best_val_acc": params["hidden_dim"] / 1000.0}

    space = SearchSpace(hidden_dim=[100, 900], num_layers=[1], dropout=[0.1],
                        pooling=["last"], lr=[1e-3], weight_decay=[0.0],
                        batch_size=[16], label_smoothing=[0.0])
    results = random_search(fake_train, num_trials=2, space=space, seed=1)

    assert len(calls) == 2
    assert results[0]["best_val_acc"] >= results[1]["best_val_acc"]  # sorted best-first


def test_a_failing_trial_does_not_abort_the_search():
    def flaky_train(trial_dir, **params):
        if params["hidden_dim"] == 64:
            raise RuntimeError("bad config")
        return {"best_val_acc": 0.7}

    space = SearchSpace(hidden_dim=[64, 128], num_layers=[1], dropout=[0.1], pooling=["last"],
                        lr=[1e-3], weight_decay=[0.0], batch_size=[16], label_smoothing=[0.0])
    results = random_search(flaky_train, num_trials=6, space=space, seed=3)

    assert len(results) == 6
    assert any("error" in r for r in results)
    assert any(r.get("best_val_acc") == 0.7 for r in results)


def test_results_are_written_after_every_trial(tmp_path: Path):
    """An interrupted multi-hour search must still leave a usable leaderboard."""
    def fake_train(trial_dir, **params):
        return {"best_val_acc": 0.5}

    random_search(fake_train, num_trials=3, seed=0, output_dir=tmp_path)
    saved = json.loads((tmp_path / "results.json").read_text())
    assert len(saved) == 3


def test_random_search_is_reproducible():
    def fake_train(trial_dir, **params):
        return {"best_val_acc": 0.5}

    a = random_search(fake_train, num_trials=5, seed=11)
    b = random_search(fake_train, num_trials=5, seed=11)
    assert [r["params"] for r in a] == [r["params"] for r in b]


def test_summarize_renders_a_leaderboard():
    results = [
        {"trial": 1, "params": {"hidden_dim": 64}, "best_val_acc": 0.6},
        {"trial": 2, "params": {"hidden_dim": 128}, "best_val_acc": 0.9},
    ]
    text = summarize(results)
    assert "0.9000" in text
    assert text.index("0.9000") < text.index("0.6000")  # best first
