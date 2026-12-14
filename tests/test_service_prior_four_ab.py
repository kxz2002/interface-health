import copy
import math

import pytest
import torch

from src.service.modeling.prior_four_ab import CrossStitchCorrection, KalmanCorrection


def _kalman(robust):
    return KalmanCorrection(16, 0.05, 1.0, 1.0, 1.5, 1e-8, robust)


def _history(*rows):
    context = torch.zeros(len(rows), 4, 28, dtype=torch.float64)
    for batch, row in enumerate(rows):
        for step, measurement in enumerate(row):
            if measurement is not None:
                context[batch, step, -1] = 1
                if measurement != "missing":
                    context[batch, step, 0] = measurement
                    context[batch, step, 12] = 1
    return context


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(lambda: CrossStitchCorrection(32, 16, 0.9, True), id="cross-stitch"),
        pytest.param(lambda: CrossStitchCorrection(32, 16, 0.9, False), id="split"),
        pytest.param(lambda: _kalman(True), id="robust-kalman"),
        pytest.param(lambda: _kalman(False), id="kalman"),
    ],
)
def test_zero_initialization_and_active_gradients_after_reload(factory):
    model = factory().double()
    context = _history([None, 0, 1, 10], [None, None, None, None]).requires_grad_()
    hidden = torch.ones(2, 32, dtype=context.dtype, requires_grad=True)
    values, logits = model(context, hidden)
    torch.testing.assert_close(values, context.new_zeros(2, 12), rtol=0, atol=0)
    torch.testing.assert_close(logits, context.new_zeros(2, 3), rtol=0, atol=0)
    with torch.no_grad():
        model.value_head.weight.fill_(0.5)
        model.value_head.bias.fill_(0.5)
        if isinstance(model, CrossStitchCorrection):
            model.availability_head.weight.fill_(0.5)
            model.availability_head.bias.fill_(0.5)
    restored = factory().double()
    restored.load_state_dict(copy.deepcopy(model.state_dict()))
    values, logits = model(context, hidden)
    for actual, expected in zip(restored(context, hidden), (values, logits)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert actual[1].count_nonzero() == 0
    assert values[0].count_nonzero() > 0
    (values.sum() + logits.sum()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.value_head.weight.grad.abs().sum() > 0
    if isinstance(model, CrossStitchCorrection):
        assert hidden.grad is not None and torch.isfinite(hidden.grad).all()
        if model.exchange_logits is not None:
            assert model.exchange_logits.grad.abs().sum() > 0
    else:
        assert context.grad is not None and torch.isfinite(context.grad).all()
        assert model.branch.weight.grad.abs().sum() > 0
        assert logits.count_nonzero() == 0


@pytest.mark.parametrize("destination", ["value", "availability"])
def test_cross_stitch_transfers_only_in_exchange_arm(destination):
    exchange = CrossStitchCorrection(2, 3, 0.9, True).double()
    split = CrossStitchCorrection(2, 3, 0.9, False).double()
    identity = torch.eye(2, dtype=torch.float64).expand(3, 2, 2)
    torch.testing.assert_close(exchange.exchange_coefficients(), 0.8 * identity + 0.1)
    torch.testing.assert_close(split.exchange_coefficients(), identity, rtol=0, atol=0)
    assert not split.exchange_coefficients().requires_grad
    assert (
        sum(p.numel() for p in exchange.parameters()) - sum(p.numel() for p in split.parameters())
        == 12
    )
    context = _history([None, None, None, 0])
    hidden = torch.ones(1, 2, dtype=context.dtype)
    output_index = 0 if destination == "value" else 1
    source = "availability" if destination == "value" else "value"
    for arm in (exchange, split):
        target_head = getattr(arm, f"{destination}_head")
        source_branch = getattr(arm, f"{source}_branch")
        with torch.no_grad():
            target_head.weight.fill_(1)
            before = arm(context, hidden)[output_index]
            source_branch.bias.add_(4)
            after = arm(context, hidden)[output_index]
        if arm is exchange:
            assert not torch.allclose(before, after)
        else:
            torch.testing.assert_close(before, after, rtol=0, atol=0)


@pytest.mark.parametrize("robust", [False, True])
def test_kalman_manual_gain_through_missing_and_padded_windows(robust):
    context = _history([None, 2, "missing", 12], [2, "missing", 12, None])
    context[..., 0].masked_fill_(context[..., 12] == 0, float("nan"))
    context[0, 0, 12] = 1  # A padded step is ignored even with a dirty mask.
    history = _kalman(robust).filter_history(context)
    weight = 1.5 * math.sqrt(2.1) / 10 if robust else 1.0
    gain = weight * 1.1 / 2.1
    for actual, expected in (
        (history.state[:, 0], 2 + gain * 10),
        (history.variance[:, 0], (1 - gain) ** 2 * 1.1 + gain**2),
        (history.last_observed[:, 0], 12),
        (history.innovation_weight[history.updated], weight),
    ):
        torch.testing.assert_close(actual, actual.new_full((2,), expected))
    assert history.eligible[:, 0].all()
    assert not history.eligible[:, 1:].any()
    assert history.updated[..., 0].nonzero().tolist() == [[0, 3], [1, 2]]


def test_kalman_clipping_and_per_field_mask_with_active_head():
    context = _history([None, 0, 1e6, "missing"], [None, None, None, 2], [None] * 4)
    context[:, -1, 1] = 1
    context[:2, -1, 13] = 1
    robust = _kalman(True).double()
    plain = _kalman(False).double()
    filtered = robust.filter_history(context)
    assert filtered.innovation_weight[0, 2, 0] < 1e-5
    assert abs(filtered.state[0, 0]) < 2
    assert plain.filter_history(context).state[0, 0] > 1e5
    with torch.no_grad():
        robust.value_head.bias.fill_(1)
    hidden = context.new_zeros(3, 32)
    values, logits = robust(context, hidden)
    assert values.nonzero().tolist() == [[0, 0]]
    assert logits.count_nonzero() == 0
    order = [2, 0, 1]
    torch.testing.assert_close(robust(context[order], hidden[order])[0], values[order])
    torch.testing.assert_close(robust(context[:1], hidden[:1])[0], values[:1])
