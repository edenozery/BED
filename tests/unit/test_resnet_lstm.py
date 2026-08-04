import torch

from bed.shot_classification.resnet_lstm import ShotDetectorResNetLSTM


def _tiny_model(pooling: str) -> ShotDetectorResNetLSTM:
    return ShotDetectorResNetLSTM(hidden_dim=4, num_layers=1, num_classes=2, dropout=0.0, pooling=pooling)


def test_last_pooling_matches_manual_slice():
    model = _tiny_model("last")
    h = torch.randn(2, 5, 8)  # (B, T, 2*hidden_dim)
    pooled = model._pool(h)
    torch.testing.assert_close(pooled, h[:, -1, :])


def test_mean_pooling_matches_manual_mean():
    model = _tiny_model("mean")
    h = torch.randn(2, 5, 8)
    torch.testing.assert_close(model._pool(h), h.mean(dim=1))


def test_max_pooling_matches_manual_max():
    model = _tiny_model("max")
    h = torch.randn(2, 5, 8)
    torch.testing.assert_close(model._pool(h), h.max(dim=1).values)


def test_attn_pooling_output_shape():
    model = _tiny_model("attn")
    h = torch.randn(2, 5, 8)
    pooled = model._pool(h)
    assert pooled.shape == (2, 8)


def test_classify_lstm_out_respects_configured_pooling():
    # regression test for the bug found while porting: the original prototype's
    # run_windows() always did lstm_out[:, -1, :] regardless of the model's
    # configured pooling, silently misclassifying any non-"last"-pooling checkpoint.
    h = torch.randn(1, 6, 8)
    last_model = _tiny_model("last")
    mean_model = _tiny_model("mean")
    # copy weights so only pooling differs
    mean_model.load_state_dict(last_model.state_dict())

    last_logits = last_model._classify_lstm_out(h)
    mean_logits = mean_model._classify_lstm_out(h)
    assert not torch.allclose(last_logits, mean_logits)


def test_mil_pooling_returns_log_probabilities():
    model = _tiny_model("mil")
    h = torch.randn(2, 5, 8)
    logits = model._classify_lstm_out(h)
    probs = torch.exp(logits)
    torch.testing.assert_close(probs.sum(dim=-1), torch.ones(2), atol=1e-5, rtol=1e-5)
