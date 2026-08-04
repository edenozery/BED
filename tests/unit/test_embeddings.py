import numpy as np

from bed.data_prep.embeddings import sample_to_length


def test_sample_to_length_empty_sequence_returns_zeros():
    result = sample_to_length([], target_len=5, dim=4)
    assert result.shape == (5, 4)
    assert np.all(result == 0)


def test_sample_to_length_pads_short_sequence_by_repeating_last():
    seq = [np.array([1.0, 2.0]), np.array([3.0, 4.0])]
    result = sample_to_length(seq, target_len=4, dim=2)
    assert result.shape == (4, 2)
    np.testing.assert_array_equal(result[0], [1.0, 2.0])
    np.testing.assert_array_equal(result[1], [3.0, 4.0])
    np.testing.assert_array_equal(result[2], [3.0, 4.0])
    np.testing.assert_array_equal(result[3], [3.0, 4.0])


def test_sample_to_length_downsamples_long_sequence():
    seq = [np.array([float(i)]) for i in range(10)]
    result = sample_to_length(seq, target_len=5, dim=1)
    assert result.shape == (5, 1)
    # first and last elements of the original sequence must be preserved
    assert result[0, 0] == 0.0
    assert result[-1, 0] == 9.0
