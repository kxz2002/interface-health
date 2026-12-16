import pytest
import torch
from torch import nn

from src.service.modeling.prior_node import NODECorrection, _sparsemax

VARIANTS = ("NODE", "NODE-Fixed", "NODE-Stump")


def _context(batch: int) -> torch.Tensor:
    context = torch.zeros(batch, 4, 28, dtype=torch.float64)
    context[:, -1, -1] = 1.0
    return context


def test_sparsemax_projects_onto_the_simplex():
    logits = torch.tensor(
        [[3.0, 2.6, 1.0], [-2.0, -2.0, -2.0], [0.0, 2.0, -10.0]],
        dtype=torch.float64,
    )
    expected = torch.tensor(
        [[0.7, 0.3, 0.0], [1 / 3, 1 / 3, 1 / 3], [0.0, 1.0, 0.0]],
        dtype=torch.float64,
    )
    projected = _sparsemax(logits)
    torch.testing.assert_close(projected, expected)
    torch.testing.assert_close(projected.sum(dim=-1), logits.new_ones(3))
    torch.testing.assert_close(_sparsemax(logits + 1000), expected)


def test_node_uses_one_split_per_depth_and_orders_leaves_from_most_significant_bit():
    node = NODECorrection("NODE").double()
    hidden = torch.zeros(2, 32, dtype=torch.float64)
    hidden[:, :3] = 0.25 * hidden.new_tensor([0.25, 0.60, 0.75]).logit()
    hidden[1, 0] = -hidden[0, 0]
    with torch.no_grad():
        node.selection_logits.fill_(-2)
        node.selection_logits[..., 3] = 2
        node.selection_logits[0].fill_(-2)
        node.selection_logits[0, range(3), range(3)] = 2
        node.thresholds.zero_()
        node.leaf_values[0, :, :8] = torch.eye(8, dtype=hidden.dtype)

    tree_zero = hidden.new_tensor([0.075, 0.225, 0.1125, 0.3375, 0.025, 0.075, 0.0375, 0.1125])
    expected = torch.stack((tree_zero, torch.cat((tree_zero[4:], tree_zero[:4]))))
    probabilities = node._leaf_probabilities(hidden)
    torch.testing.assert_close(probabilities[:, 0], expected)
    torch.testing.assert_close(probabilities[:, 1:], hidden.new_full((2, 5, 8), 1 / 8))
    torch.testing.assert_close(probabilities.sum(dim=-1), hidden.new_ones(2, 6))
    context = _context(2)
    output = node(context, hidden)
    torch.testing.assert_close(output[:, :8], expected / 6)
    torch.testing.assert_close(output[:, 8:], hidden.new_zeros(2, 7), rtol=0, atol=0)
    context[..., :-1] = 12
    torch.testing.assert_close(node(context, hidden), output, rtol=0, atol=0)


def test_stumps_route_each_of_the_eighteen_splits_independently():
    node = NODECorrection("NODE-Stump").double()
    right = torch.linspace(0.1, 0.9, 18, dtype=torch.float64)
    heights = torch.arange(1, 19, dtype=torch.float64)
    with torch.no_grad():
        node.thresholds.copy_(-0.25 * right.logit().reshape(6, 3))
        node.leaf_values[:, 1, 0] = heights
    hidden = right.new_zeros(1, 32)
    torch.testing.assert_close(
        node._leaf_probabilities(hidden), torch.stack((1 - right, right), dim=-1)[None]
    )
    expected = right.new_zeros(1, 15)
    expected[0, 0] = (right * heights).mean()
    torch.testing.assert_close(node(_context(1), hidden), expected)


@pytest.mark.parametrize("variant", VARIANTS)
def test_saturated_routes_and_constant_leaves_keep_probability_mass(variant):
    node = NODECorrection(variant).double()
    context = _context(4)
    hidden = context.new_tensor([-1e6, 0, 1e6, 0])[:, None].expand(-1, 32)
    probabilities = node._leaf_probabilities(hidden)
    assert torch.isfinite(probabilities).all()
    expected_edges = torch.zeros_like(probabilities[::2])
    expected_edges[0, :, 0] = 1
    expected_edges[1, :, -1] = 1
    torch.testing.assert_close(probabilities[::2], expected_edges, rtol=0, atol=0)
    torch.testing.assert_close(probabilities.sum(dim=-1), torch.ones_like(probabilities[..., 0]))

    values = torch.linspace(-3, 2, 15, dtype=hidden.dtype)
    with torch.no_grad():
        node.leaf_values.copy_(values.expand_as(node.leaf_values))
    context[3, :, :-1] = 12
    context[3, :, -1] = 0
    expected = values.expand(4, -1).clone()
    expected[3] = 0
    torch.testing.assert_close(node(context, hidden), expected)


def test_variant_sizes_and_initial_splits_match_at_the_same_seed():
    expected_trainable = {"NODE": 1314, "NODE-Fixed": 738, "NODE-Stump": 1134}
    with torch.random.fork_rng(devices=[]):
        models = {}
        for variant in VARIANTS:
            torch.manual_seed(23)
            models[variant] = NODECorrection(variant)

    reference = models["NODE"]
    for variant, node in models.items():
        trainable = sum(param.numel() for param in node.parameters() if param.requires_grad)
        assert trainable == expected_trainable[variant]
        assert node.thresholds.numel() == 18
        assert node.selection_logits.shape == (6, 3, 32)
        torch.testing.assert_close(node.thresholds, reference.thresholds, rtol=0, atol=0)
        torch.testing.assert_close(
            node.selection_logits, reference.selection_logits, rtol=0, atol=0
        )
        assert sum(buffer.numel() for buffer in node.buffers()) == (
            576 if variant == "NODE-Fixed" else 0
        )
        assert node.selection_logits.requires_grad == (variant != "NODE-Fixed")
        assert "selection_logits" in node.state_dict()


@pytest.mark.parametrize("variant", VARIANTS)
def test_zero_leaves_delay_route_gradients_then_allow_upstream_training(variant):
    node = NODECorrection(variant).double()
    upstream = nn.Linear(1, 32, bias=False, dtype=torch.float64)
    with torch.no_grad():
        node.selection_logits.zero_()
        node.thresholds.zero_()
        upstream.weight[:, 0] = torch.linspace(0.1, 0.3, 32, dtype=torch.float64)
    context = _context(2)
    context[1, -1, -1] = 0
    upstream_input = context.new_ones(2, 1)
    optimizer = torch.optim.SGD([*node.parameters(), *upstream.parameters()], lr=0.1)

    delta = node(context, upstream(upstream_input))
    torch.testing.assert_close(delta, context.new_zeros(2, 15), rtol=0, atol=0)
    delta.sum().backward()
    assert torch.all(node.leaf_values.grad > 0)
    assert node.thresholds.grad.count_nonzero() == 0
    assert upstream.weight.grad.count_nonzero() == 0
    if variant != "NODE-Fixed":
        assert node.selection_logits.grad.count_nonzero() == 0

    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        offsets = torch.arange(node.leaf_values.shape[1], dtype=torch.float64)
        node.leaf_values.copy_(offsets[None, :, None].expand_as(node.leaf_values))
    hidden = upstream(upstream_input)
    hidden.retain_grad()
    node(context, hidden).sum().backward()
    assert torch.isfinite(hidden.grad).all()
    assert hidden.grad[0].count_nonzero() == 32
    assert hidden.grad[1].count_nonzero() == 0
    assert torch.isfinite(node.thresholds.grad).all()
    assert node.thresholds.grad.count_nonzero() == 18
    if variant == "NODE-Fixed":
        assert node.selection_logits.grad is None
    else:
        assert torch.isfinite(node.selection_logits.grad).all()
        assert torch.all(node.selection_logits.grad.abs().sum(dim=-1) > 0)

    before = [
        tensor.detach().clone()
        for tensor in (node.selection_logits, node.thresholds, upstream.weight)
    ]
    optimizer.step()
    assert torch.equal(before[0], node.selection_logits) == (variant == "NODE-Fixed")
    assert not torch.equal(before[1], node.thresholds)
    assert not torch.equal(before[2], upstream.weight)


def test_node_rejects_unknown_arm_and_incompatible_inputs():
    with pytest.raises(ValueError, match="NODE-Full"):
        NODECorrection("NODE-Full")
    node = NODECorrection("NODE")
    with pytest.raises(ValueError, match="context"):
        node(torch.zeros(1, 4, 27), torch.zeros(1, 32))
    with pytest.raises(ValueError, match="hidden"):
        node(_context(1), torch.zeros(2, 32))
