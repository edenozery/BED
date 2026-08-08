"""Guards on the hand-written attention pooling.

It replaced nn.MultiheadAttention because that module's backward crashes on MPS
with a length-1 query, so these check the maths it now has to get right itself.
"""
import pytest
import torch

from bed.shot_classification.vit_temporal import TemporalAttnPool


def test_output_shapes():
    pool = TemporalAttnPool(64, n_heads=8)
    clip, weights = pool(torch.randn(3, 40, 64))
    assert clip.shape == (3, 64)
    assert weights.shape == (3, 40)


def test_frame_weights_are_a_distribution_over_time():
    pool = TemporalAttnPool(64, n_heads=8)
    pool.eval()
    _, weights = pool(torch.randn(4, 25, 64))
    torch.testing.assert_close(weights.sum(dim=1), torch.ones(4), atol=1e-5, rtol=1e-5)
    assert (weights >= 0).all()


def test_backward_works():
    """The whole reason this is hand-written: nn.MultiheadAttention's backward
    crashes on MPS with a length-1 query, and forward alone doesn't reveal it."""
    pool = TemporalAttnPool(64, n_heads=8)
    clip, _ = pool(torch.randn(2, 30, 64))
    clip.sum().backward()
    assert pool.query.grad is not None
    assert torch.isfinite(pool.query.grad).all()


def test_weights_can_be_skipped():
    pool = TemporalAttnPool(64, n_heads=8)
    clip, weights = pool(torch.randn(2, 10, 64), need_weights=False)
    assert clip.shape == (2, 64)
    assert weights is None


def test_padding_mask_zeroes_masked_frames():
    pool = TemporalAttnPool(64, n_heads=4)
    pool.eval()
    mask = torch.zeros(2, 12, dtype=torch.bool)
    mask[:, 6:] = True  # mask out the second half
    _, weights = pool(torch.randn(2, 12, 64), key_padding_mask=mask)
    assert torch.allclose(weights[:, 6:], torch.zeros(2, 6), atol=1e-6)


def test_rejects_head_count_that_does_not_divide_d_model():
    with pytest.raises(ValueError):
        TemporalAttnPool(65, n_heads=8)
