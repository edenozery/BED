"""Unit tests for deriving made/missed labels for the shot/no-shot caches.

A silent error here mislabels the whole control arm, so the mapping refuses to guess.
"""
from __future__ import annotations

import csv

import pytest

from bed.data_prep.made_missed import outcome_by_stem, write_made_missed_labels


def make_pools(root, made, missed):
    for name, stems in (("shot_made", made), ("shot_missed", missed)):
        directory = root / name
        directory.mkdir(parents=True, exist_ok=True)
        for stem in stems:
            (directory / f"{stem}.mp4").write_bytes(b"")
    return root


def test_outcome_mapping_is_made_1_missed_0(tmp_path):
    make_pools(tmp_path, ["10_cropped", "11_cropped"], ["20_cropped"])
    mapping = outcome_by_stem(tmp_path)
    assert mapping == {"10_cropped": 1, "11_cropped": 1, "20_cropped": 0}


def test_overlapping_pools_raise_rather_than_guess(tmp_path):
    make_pools(tmp_path, ["7_cropped"], ["7_cropped"])
    with pytest.raises(ValueError, match="both made and missed"):
        outcome_by_stem(tmp_path)


def test_missing_pool_raises(tmp_path):
    (tmp_path / "shot_made").mkdir()
    with pytest.raises(FileNotFoundError):
        outcome_by_stem(tmp_path)


def test_writes_one_row_per_cached_clip(tmp_path):
    clips = make_pools(tmp_path / "clips", ["1_cropped", "2_cropped"], ["3_cropped"])
    cache = tmp_path / "cache"
    (cache / "shot").mkdir(parents=True)
    for stem in ("1_cropped", "2_cropped", "3_cropped"):
        (cache / "shot" / f"{stem}.npy").write_bytes(b"")

    counts = write_made_missed_labels(cache, clips_root=clips)
    assert counts == {"made": 2, "missed": 1, "unmatched": 0}

    with (cache / "labels_made_missed.csv").open() as handle:
        rows = list(csv.reader(handle))
    assert rows[0] == ["class_dir", "stem", "label"]
    assert sorted(rows[1:]) == [["shot", "1_cropped", "1"],
                                ["shot", "2_cropped", "1"],
                                ["shot", "3_cropped", "0"]]


def test_cached_clips_outside_the_pools_are_counted_not_labelled(tmp_path):
    clips = make_pools(tmp_path / "clips", ["1_cropped"], ["2_cropped"])
    cache = tmp_path / "cache"
    (cache / "shot").mkdir(parents=True)
    for stem in ("1_cropped", "2_cropped", "999_cropped"):
        (cache / "shot" / f"{stem}.npy").write_bytes(b"")

    counts = write_made_missed_labels(cache, clips_root=clips)
    assert counts["unmatched"] == 1
    with (cache / "labels_made_missed.csv").open() as handle:
        assert len(list(csv.reader(handle))) == 3  # header + 2 labelled


def test_missing_class_subdirectory_raises(tmp_path):
    clips = make_pools(tmp_path / "clips", ["1_cropped"], ["2_cropped"])
    with pytest.raises(FileNotFoundError, match="No 'shot' subdirectory"):
        write_made_missed_labels(tmp_path / "cache", clips_root=clips)
