import pytest
import torch
from torch.nn import functional as F

from src.service.modeling.prior_lbp import LBPCorrection

VARIANTS = ("LBP", "LBP-Add", "LBP-Mask", "LBP-Shift")


def _put(context, row, time, modality, values):
    start = (0, 3, 8)[modality]
    for offset, value in enumerate(values):
        if value is not None:
            context[row, time, start + offset] = value
            context[row, time, 12 + start + offset] = 1
    context[row, time, 24 + modality] = 1
    context[row, time, 27] = 1


@torch.no_grad()
def _controlled_model(variant):
    model = LBPCorrection(variant)
    for projection in model.projections:
        projection.weight.zero_()
        projection.weight[0, :2] = torch.tensor([1.0, 2.0])
        projection.weight[1, 1] = 1
    model.readout[0].weight.fill_(0.01)
    model.readout[0].bias.fill_(0.1)
    return model


@torch.no_grad()
def _pair_inputs(model, context):
    captured = []
    with model.readout[0].register_forward_pre_hook(lambda _, inputs: captured.append(inputs[0])):
        model(context, torch.zeros(context.shape[0], 32))
    return captured[0].reshape(context.shape[0], 3, 8)


@pytest.fixture
def mixed_context():
    context = torch.zeros(1, 4, 28)
    for time, modalities in enumerate(
        [
            ((2, 1), (1, 2), (3, 1)),
            ((7, None), None, (1, 4)),
            (None, (2, 5), (2, 3)),
            ((6, 2), (4, 3), None),
        ]
    ):
        for modality, values in enumerate(modalities):
            if values is not None:
                _put(context, 0, time, modality, values)
    return context


@pytest.mark.parametrize(
    ("variant", "expected"),
    [
        ("LBP", [[60, 4], [41.5, 0.5], [60.5, 8.5]]),
        ("LBP-Add", [[7.25, 2], [6.25, 1.5], [7.5, 2.75]]),
        ("LBP-Mask", [[9, 1], [6, 0.5], [9, 1]]),
        ("LBP-Shift", [[45, 3.5], [35.5, 2], [50, 5.5]]),
    ],
)
def test_hand_computed_pair_features_and_readout(variant, expected, mixed_context):
    model = _controlled_model(variant)
    with torch.no_grad():
        model.readout[2].weight.fill_(0.02)
        model.readout[2].bias.copy_(torch.arange(15) / 10)
    expected_pairs = F.pad(torch.tensor(expected, dtype=torch.float32), (0, 6))
    torch.testing.assert_close(_pair_inputs(model, mixed_context)[0], expected_pairs)

    expected_output = 0.6 * F.gelu(0.01 * expected_pairs.sum() + 0.1) + torch.arange(15) / 10
    torch.testing.assert_close(model(mixed_context, torch.zeros(1, 32)), expected_output[None])


@pytest.mark.parametrize("variant", VARIANTS)
def test_unavailable_unobserved_and_padded_values_do_not_leak(variant):
    model = _controlled_model(variant)
    with torch.no_grad():
        model.readout[2].weight.fill_(0.02)
    clean = torch.zeros(1, 4, 28)
    _put(clean, 0, 0, 0, (0,))
    _put(clean, 0, 0, 1, (4,))
    clean[0, 0, 20] = 1
    _put(clean, 0, 1, 0, (0,))
    _put(clean, 0, 1, 1, (4,))
    clean[0, 1, 27] = 0
    poisoned = clean.clone()
    poisoned[0, 0, 1] = torch.nan
    poisoned[0, 0, 8] = torch.inf
    poisoned[0, 1, :12] = -torch.inf
    if variant == "LBP-Mask":
        poisoned[0, 0, [0, 3]] = torch.tensor([13.0, -7.0])

    snapshot = poisoned.clone()
    hidden = torch.zeros(1, 32)
    torch.testing.assert_close(model(poisoned, hidden + 100), model(clean, hidden))
    torch.testing.assert_close(poisoned, snapshot, equal_nan=True)
    features = _pair_inputs(model, poisoned)[0]
    torch.testing.assert_close(features[1:], torch.zeros(2, 8))
    assert torch.count_nonzero(model(poisoned, hidden)) == 15


@pytest.mark.parametrize("variant", VARIANTS)
def test_partial_pairs_and_no_overlap_gate_nonzero_bias(variant):
    model = _controlled_model(variant)
    with torch.no_grad():
        model.readout[2].bias.fill_(2)
    context = torch.zeros(3, 4, 28)
    _put(context, 0, 0, 0, (2,))
    _put(context, 0, 0, 1, (4,))
    _put(context, 0, 0, 2, (None,))
    _put(context, 0, 1, 2, (8,))
    for time in range(3):
        _put(context, 1, time, time, (time + 1,))
    context[2, :, 12:27] = 1

    features = _pair_inputs(model, context)
    assert features[0, 0, 0] > 0
    assert torch.count_nonzero(features[0, 1:]) == 0
    assert torch.count_nonzero(features[1:]) == 0
    expected = torch.zeros(3, 15)
    expected[0] = 2
    torch.testing.assert_close(model(context, torch.zeros(3, 32)), expected)


def test_shift_uses_next_joint_window_and_wraps_within_each_sample():
    context = torch.zeros(3, 4, 28)
    for time, left, right in [(0, 1, (10, 0, 0)), (2, 2, (0, 20, 0)), (3, 3, (0, 0, 40))]:
        _put(context, 0, time, 0, (left,))
        _put(context, 0, time, 1, right)
    _put(context, 0, 1, 1, (999,))
    _put(context, 1, 1, 0, (5,))
    _put(context, 1, 1, 1, (7,))
    _put(context, 2, 1, 1, (11,))
    model = _controlled_model("LBP-Shift")
    with torch.no_grad():
        model.projections[1].weight.zero_()
        model.projections[1].weight[:3, :3].copy_(torch.eye(3))
        model.projections[0].weight[:3, 0] = 1

    features = _pair_inputs(model, context)
    expected = torch.zeros_like(features)
    expected[0, 0, :3] = torch.tensor([3 * 10, 1 * 20, 2 * 40]) / 3
    expected[1, 0, :3] = torch.tensor([5 * 7, 0, 0])
    torch.testing.assert_close(features, expected)
    torch.testing.assert_close(features[1:2], _pair_inputs(model, context[1:2]))


def test_parameter_counts_and_same_seed_initialization(mixed_context):
    with torch.random.fork_rng(devices=[]):
        models = []
        for variant in VARIANTS:
            torch.random.default_generator.manual_seed(7)
            models.append(LBPCorrection(variant))

    for model in models:
        assert sum(param.numel() for param in model.parameters() if param.requires_grad) == 1311
        assert all(projection.bias is None for projection in model.projections)
        assert torch.count_nonzero(model.readout[0].bias) == 0
        for name, parameter in model.state_dict().items():
            torch.testing.assert_close(parameter, models[0].state_dict()[name], rtol=0, atol=0)
        torch.testing.assert_close(model(mixed_context, torch.zeros(1, 32)), torch.zeros(1, 15))


@pytest.mark.parametrize("variant", VARIANTS)
def test_zero_readout_and_nonzero_readout_gradients(variant, mixed_context):
    model = _controlled_model(variant)
    hidden = torch.zeros(1, 32, requires_grad=True)
    model(mixed_context, hidden).sum().backward()
    assert torch.count_nonzero(model.readout[2].weight.grad) > 0
    assert torch.count_nonzero(model.readout[2].bias.grad) == 15
    assert torch.count_nonzero(model.readout[0].weight.grad) == 0
    assert all(torch.count_nonzero(projection.weight.grad) == 0 for projection in model.projections)
    assert hidden.grad is None

    model.zero_grad(set_to_none=True)
    with torch.no_grad():
        model.readout[2].weight.fill_(0.02)
    model(mixed_context, hidden).sum().backward()
    assert torch.count_nonzero(model.readout[0].weight.grad) > 0
    assert all(torch.count_nonzero(projection.weight.grad) > 0 for projection in model.projections)
    assert hidden.grad is None


def test_unknown_variant_is_rejected():
    with pytest.raises(ValueError, match="variant"):
        LBPCorrection("LBP-Full")
