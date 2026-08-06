import json
from pathlib import Path

import pytest
import torch
from torch.utils.data import TensorDataset

from bed.training.common import (
    TrainingConfig,
    fit,
    group_shuffle_split,
    infer_group_id,
    run_epoch,
)


# ---- group inference -------------------------------------------------------


@pytest.mark.parametrize(
    "filename,expected",
    [
        ("play12_clip001.mp4", "play12"),
        ("play12_clip002.mp4", "play12"),
        ("game5-window12.mp4", "game5"),
        ("source_seg_03.mp4", "source"),
        ("abc_000123.mp4", "abc"),
    ],
)
def test_infer_group_id_strips_clip_indices(filename, expected):
    assert infer_group_id(Path(filename)) == expected


def test_infer_group_id_parent_mode():
    assert infer_group_id(Path("shot/clip1.mp4"), mode="parent") == "shot"


def test_infer_group_id_regex_mode_and_fallback():
    assert infer_group_id(Path("game7_q3_clip1.mp4"), mode="regex", regex=r"^(game\d+)") == "game7"
    # no regex match falls back to auto rather than returning nothing
    assert infer_group_id(Path("weird_clip1.mp4"), mode="regex", regex=r"^(zzz)") == "weird"


# ---- grouped splitting -----------------------------------------------------


def test_group_split_keeps_groups_intact():
    items = [f"item{i}" for i in range(20)]
    groups = [f"g{i // 4}" for i in range(20)]  # 5 groups of 4

    train, val = group_shuffle_split(items, groups, val_fraction=0.4, seed=1)

    train_groups = {groups[items.index(i)] for i in train}
    val_groups = {groups[items.index(i)] for i in val}
    assert train_groups & val_groups == set()  # no leakage
    assert len(train) + len(val) == len(items)


def test_group_split_is_reproducible():
    """The prototype passed random_state=None and used an unseeded shuffle, so no two
    runs were comparable. Seeding is the fix, so it needs a test."""
    items = list(range(50))
    groups = [f"g{i // 5}" for i in range(50)]

    a = group_shuffle_split(items, groups, 0.3, seed=7)
    b = group_shuffle_split(items, groups, 0.3, seed=7)
    c = group_shuffle_split(items, groups, 0.3, seed=8)

    assert a == b
    assert a != c  # a different seed really does give a different split


def test_group_split_rejects_bad_fraction_and_length_mismatch():
    with pytest.raises(ValueError):
        group_shuffle_split([1, 2], ["a", "b"], val_fraction=0.0)
    with pytest.raises(ValueError):
        group_shuffle_split([1, 2], ["a"], val_fraction=0.5)


# ---- training loop ---------------------------------------------------------


class _TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(4, 2)

    def forward(self, x):
        return self.linear(x)


def _separable_dataset(n=32):
    x = torch.cat([torch.zeros(n // 2, 4), torch.ones(n // 2, 4)])
    y = torch.cat([torch.zeros(n // 2, dtype=torch.long), torch.ones(n // 2, dtype=torch.long)])
    return TensorDataset(x, y)


def test_fit_writes_checkpoint_and_history(tmp_path: Path):
    result = fit(
        _TinyModel(),
        _separable_dataset(),
        _separable_dataset(),
        TrainingConfig(epochs=2, batch_size=8, lr=1e-2),
        tmp_path / "run",
    )
    assert (tmp_path / "run" / "best_model.pt").exists()
    assert (tmp_path / "run" / "history.json").exists()
    assert len(result["history"]) == 2


def test_checkpoint_carries_the_fields_inference_backends_read(tmp_path: Path):
    config = TrainingConfig(epochs=1, batch_size=8, model_config={"arch": "tiny", "hidden_dim": 4})
    fit(_TinyModel(), _separable_dataset(), _separable_dataset(), config, tmp_path / "run")

    checkpoint = torch.load(tmp_path / "run" / "best_model.pt", map_location="cpu", weights_only=False)
    assert set(checkpoint) >= {"model_state_dict", "config", "best_val_acc"}
    assert checkpoint["config"]["arch"] == "tiny"


def test_checkpoint_written_even_when_val_accuracy_never_exceeds_zero(tmp_path: Path):
    """Regression: best_val_acc initialized to 0.0 meant a degenerate run finished
    with no weights on disk at all."""

    class AlwaysWrong(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(4, 2)

        def forward(self, x):
            # always predicts class 0 (plus a no-op term to keep grads flowing)
            base = torch.tensor([9.0, -9.0], device=x.device).expand(len(x), 2)
            return base + 0.0 * self.linear(x).sum()

    x = torch.randn(8, 4)
    y = torch.ones(8, dtype=torch.long)  # every label is class 1
    dataset = TensorDataset(x, y)

    result = fit(AlwaysWrong(), dataset, dataset, TrainingConfig(epochs=1, batch_size=4), tmp_path / "run")
    assert result["best_val_acc"] == 0.0
    assert (tmp_path / "run" / "best_model.pt").exists()


def test_history_json_is_written_every_epoch(tmp_path: Path):
    """The prototype's runs often left no metrics at all, making several of its
    architectures unevaluatable after the fact."""
    fit(
        _TinyModel(),
        _separable_dataset(),
        _separable_dataset(),
        TrainingConfig(epochs=3, batch_size=8),
        tmp_path / "run",
    )
    with open(tmp_path / "run" / "history.json") as f:
        payload = json.load(f)
    assert len(payload["history"]) == 3
    assert {"train_loss", "val_loss", "train_acc", "val_acc", "lr"} <= set(payload["history"][0])


def test_run_epoch_without_optimizer_does_not_change_weights():
    model = _TinyModel()
    before = model.linear.weight.detach().clone()
    loader = torch.utils.data.DataLoader(_separable_dataset(), batch_size=8)

    run_epoch(model, loader, torch.device("cpu"), label_smoothing=0.0)

    assert torch.equal(before, model.linear.weight)


def test_early_stopping_halts_before_all_epochs(tmp_path: Path):
    class Frozen(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(4, 2)

        def forward(self, x):
            return self.linear(x) * 0.0  # constant output -> accuracy never improves

    result = fit(
        Frozen(),
        _separable_dataset(),
        _separable_dataset(),
        TrainingConfig(epochs=20, batch_size=8, early_stopping_patience=2),
        tmp_path / "run",
    )
    assert len(result["history"]) < 20
