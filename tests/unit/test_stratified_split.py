"""Unit tests for made/missed splitting.

Two properties matter and neither is optional: groups must never straddle the split (or
near-duplicate clips leak), and composition must be preserved (or prevalence drift moves
accuracy with no model change, and the ID-region confound detector goes blind).
"""
from __future__ import annotations

from pathlib import Path

import pytest

from bed.training.common import (
    group_by_id_proximity,
    group_shuffle_split,
    stratified_group_split,
)


def paths(directory: str, ids):
    return [Path(f"{directory}/{i}_cropped.mp4") for i in ids]


def test_union_id_axis_groups_a_miss_with_its_putback():
    """made and missed share one ID space; a miss and the putback 2 IDs later are the
    same possession and must not straddle the split."""
    items = paths("missed", [100]) + paths("made", [102])

    namespaced = group_by_id_proximity(items, max_gap=5, namespace_by_dir=True)
    union = group_by_id_proximity(items, max_gap=5, namespace_by_dir=False)

    assert namespaced[0] != namespaced[1], "per-directory namespacing separates them"
    assert union[0] == union[1], "union axis must keep the possession together"


def test_namespacing_default_is_unchanged():
    """shot/no_shot behaviour must not shift -- 72 IDs appear in both directories."""
    items = paths("shot", [10, 12]) + paths("no_shot", [10, 12])
    groups = group_by_id_proximity(items, max_gap=5)
    assert groups[0] == groups[1]
    assert groups[2] == groups[3]
    assert groups[0] != groups[2]


def test_far_apart_ids_stay_in_different_groups():
    groups = group_by_id_proximity(paths("made", [10, 200, 5000]), max_gap=5,
                                   namespace_by_dir=False)
    assert len(set(groups)) == 3


def test_stratified_split_keeps_groups_whole():
    items = list(range(60))
    groups = [f"g{i // 3}" for i in range(60)]     # 20 groups of 3
    strata = [i % 2 for i in range(60)]

    train, val = stratified_group_split(items, groups, strata, 0.25, seed=0)

    assert set(train).isdisjoint(val)
    assert len(train) + len(val) == 60
    train_groups = {groups[i] for i in train}
    val_groups = {groups[i] for i in val}
    assert train_groups.isdisjoint(val_groups), "a group straddled the split"


def test_stratified_split_preserves_prevalence():
    """The made/missed pool is 63/37; the held-out set must look like it."""
    items = list(range(1000))
    groups = [f"g{i}" for i in range(1000)]
    labels = [1 if i < 368 else 0 for i in range(1000)]

    train, val = stratified_group_split(items, groups, labels, 0.15, seed=0)

    val_prevalence = sum(labels[i] for i in val) / len(val)
    assert val_prevalence == pytest.approx(0.368, abs=0.03)
    assert len(val) == pytest.approx(150, abs=20)


def test_stratified_split_spans_both_id_regions():
    """A test set missing one ID region cannot detect the confound."""
    items = list(range(400))
    groups = [f"g{i}" for i in range(400)]
    labels = [i % 2 for i in range(400)]
    regions = [0 if i < 200 else 1 for i in range(400)]
    strata = list(zip(labels, regions))

    _, val = stratified_group_split(items, groups, strata, 0.2, seed=1)

    assert {regions[i] for i in val} == {0, 1}
    assert {labels[i] for i in val} == {0, 1}
    low = sum(1 for i in val if regions[i] == 0)
    assert low == pytest.approx(len(val) / 2, abs=0.2 * len(val))


def test_stratified_split_is_deterministic_and_seed_sensitive():
    items = list(range(200))
    groups = [f"g{i // 2}" for i in range(200)]
    strata = [i % 2 for i in range(200)]

    a = stratified_group_split(items, groups, strata, 0.2, seed=7)
    b = stratified_group_split(items, groups, strata, 0.2, seed=7)
    c = stratified_group_split(items, groups, strata, 0.2, seed=8)

    assert a == b
    assert a[1] != c[1]


def test_stratified_split_validates_arguments():
    with pytest.raises(ValueError):
        stratified_group_split([1, 2], ["a", "b"], [0, 1], 0.0)
    with pytest.raises(ValueError):
        stratified_group_split([1, 2], ["a"], [0, 1], 0.2)


def test_group_shuffle_split_still_respects_groups():
    """Existing behaviour used by every other trainer must be untouched."""
    items = list(range(40))
    groups = [f"g{i // 4}" for i in range(40)]
    train, val = group_shuffle_split(items, groups, 0.25, seed=3)
    assert {groups[i] for i in train}.isdisjoint({groups[i] for i in val})
