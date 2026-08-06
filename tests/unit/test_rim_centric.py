import numpy as np
import pytest
import torch

from bed.data_prep.rim_centric import (
    RimClipDataset,
    discover_labeled_clips,
    read_clip,
    uniform_sample_indices,
)


def test_uniform_sample_repeats_last_when_clip_is_short():
    idx = uniform_sample_indices(3, 6)
    assert len(idx) == 6
    assert idx[:3] == [0, 1, 2]
    assert idx[3:] == [2, 2, 2]  # padded by repeating the final frame


def test_uniform_sample_subsamples_long_clip_across_full_range():
    idx = uniform_sample_indices(100, 5)
    assert len(idx) == 5
    assert idx[0] == 0
    assert idx[-1] == 99  # spans the whole clip, not just the head


def test_uniform_sample_handles_empty_clip():
    assert uniform_sample_indices(0, 4) == [0, 0, 0, 0]


def test_missing_clip_yields_zeros_rather_than_raising(tmp_path):
    """One corrupt file shouldn't abort a multi-hour training run."""
    clip = read_clip(tmp_path / "does_not_exist.mp4", num_frames=4, resize=32)
    assert clip.shape == (4, 3, 32, 32)
    assert torch.count_nonzero(clip) == 0


def test_discover_labeled_clips_reads_class_subdirectories(tmp_path):
    (tmp_path / "made").mkdir()
    (tmp_path / "missed").mkdir()
    (tmp_path / "made" / "a.mp4").touch()
    (tmp_path / "made" / "b.mp4").touch()
    (tmp_path / "missed" / "c.mp4").touch()
    (tmp_path / "missed" / "notes.txt").touch()  # non-video is ignored

    items = discover_labeled_clips(tmp_path)
    labels = {path.name: label for path, label in items}

    assert labels == {"a.mp4": 1, "b.mp4": 1, "c.mp4": 0}


def test_discover_labeled_clips_tolerates_missing_class_dir(tmp_path):
    (tmp_path / "made").mkdir()
    (tmp_path / "made" / "a.mp4").touch()
    assert len(discover_labeled_clips(tmp_path)) == 1


def test_dataset_returns_fixed_shape_tensors(tmp_path):
    (tmp_path / "made").mkdir()
    (tmp_path / "made" / "a.mp4").touch()  # unreadable -> zeros, still correct shape

    dataset = RimClipDataset(discover_labeled_clips(tmp_path), num_frames=6, resize=64)
    clip, label = dataset[0]

    assert len(dataset) == 1
    assert clip.shape == (6, 3, 64, 64)
    assert label == 1
