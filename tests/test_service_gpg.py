import pytest
import torch

from src.service.modeling.temporal import GPGPredictor, TemporalPredictor, verify_gpg_metadata

SHA = "ab" * 32
OTHER_SHA = "cd" * 32


def make(mode="history", sha=SHA, **kwargs):
    return GPGPredictor(neighbor_mode=mode, neighbors_sha256=sha, **kwargs)


def synthetic_inputs(batch=5, seed=7):
    generator = torch.Generator().manual_seed(seed)
    context = torch.randn(batch, 4, 28, generator=generator)
    prior = torch.randn(batch, 3, generator=generator)
    availability = (torch.rand(batch, 9, generator=generator) > 0.5).float()
    present = (torch.rand(batch, 3, generator=generator) > 0.3).float()
    neighbors = torch.cat(
        [(availability.view(batch, 3, 3) * present[..., None]).flatten(1), present], 1
    )
    return context, prior, neighbors


def parent_with_same_weights(model):
    parent = TemporalPredictor().eval()
    shared = {key: value for key, value in model.state_dict().items() if key in parent.state_dict()}
    parent.load_state_dict(shared)
    return parent


def randomize_extra_layers(model, seed=11):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for layer in (model.neighbor_encoder, model.gate, model.correction):
            layer.weight.copy_(torch.randn(layer.weight.shape, generator=generator))
            layer.bias.copy_(torch.randn(layer.bias.shape, generator=generator))


def test_architecture_name():
    assert GPGPredictor.architecture == "gpg_gru"


def test_gate_in_open_unit_interval_and_mostly_closed_at_initialization():
    means = []
    for seed in range(8):
        torch.manual_seed(seed)
        model = make().eval()
        context, prior, neighbors = synthetic_inputs(batch=64, seed=seed)
        with torch.no_grad():
            model(context, prior, neighbor_features=neighbors)
        gate = model.last_gate
        assert gate.shape == (64, 3)
        assert ((gate > 0) & (gate < 1)).all()
        means.append(gate.mean().item())
    assert max(means) < 0.2


def test_zero_initialization_equals_parent_with_same_weights():
    torch.manual_seed(3)
    model = make().eval()
    parent = parent_with_same_weights(model)
    context, prior, neighbors = synthetic_inputs()
    for prior_logits in (prior, None):
        expected = parent(context, prior_logits)
        actual = model(context, prior_logits, neighbor_features=neighbors)
        torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
        torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)


def test_correction_branch_is_zero_and_gate_bias_is_minus_two():
    model = make()
    assert not model.correction.weight.any() and not model.correction.bias.any()
    assert torch.all(model.gate.bias == -2.0)
    assert model.gate.weight.any()


def test_neighbor_features_required_and_validated():
    model = make().eval()
    context, prior, neighbors = synthetic_inputs()
    with pytest.raises(ValueError):
        model(context, prior)
    with pytest.raises(ValueError):
        model(context, prior, neighbor_features=neighbors[:, :9])
    with pytest.raises(ValueError):
        model(context, prior, neighbor_features=neighbors[:3])
    with pytest.raises(ValueError):
        model(context, prior, neighbor_features=neighbors.flatten())
    for bad in (float("nan"), float("inf")):
        broken = neighbors.clone()
        broken[0, 0] = bad
        with pytest.raises(ValueError):
            model(context, prior, neighbor_features=broken)
    with pytest.raises(ValueError):
        model(context, prior, neighbor_features=neighbors.double())


def test_missing_neighbors_stay_finite_even_with_active_branch():
    model = make().eval()
    randomize_extra_layers(model)
    context, prior, _ = synthetic_inputs()
    empty = torch.zeros(5, 12)
    with torch.no_grad():
        prediction, logits = model(context, prior, neighbor_features=empty)
    assert torch.isfinite(prediction).all() and torch.isfinite(logits).all()
    assert torch.isfinite(model.last_gate).all()


def test_numeric_head_equals_parent_even_with_active_correction_branch():
    model = make().eval()
    randomize_extra_layers(model)
    parent = parent_with_same_weights(model)
    context, prior, neighbors = synthetic_inputs()
    expected, _ = parent(context, prior)
    for scale in (0.0, 1.0, 5.0):
        prediction, _ = model(context, prior, neighbor_features=neighbors * scale)
        torch.testing.assert_close(prediction, expected, rtol=0, atol=0)


def test_logit_responds_to_neighbors_only_through_correction():
    model = make().eval()
    randomize_extra_layers(model)
    context, prior, neighbors = synthetic_inputs()
    with torch.no_grad():
        _, first = model(context, prior, neighbor_features=neighbors)
        _, second = model(context, prior, neighbor_features=1 - neighbors)
    assert not torch.allclose(first, second)


def test_closed_gate_removes_correction():
    model = make().eval()
    randomize_extra_layers(model)
    parent = parent_with_same_weights(model)
    with torch.no_grad():
        model.gate.weight.zero_()
        model.gate.bias.fill_(-1e4)
    context, prior, neighbors = synthetic_inputs()
    with torch.no_grad():
        _, logits = model(context, prior, neighbor_features=neighbors)
        _, expected = parent(context, prior)
    assert model.last_gate.max().item() == 0.0
    torch.testing.assert_close(logits, expected, rtol=0, atol=0)


def test_metadata_contains_hash_and_frozen_hyperparameters():
    metadata = make("same_window").architecture_metadata()
    assert metadata == dict(
        architecture="gpg_gru",
        neighbor_mode="same_window",
        neighbors_sha256=SHA,
        neighbor_dim=12,
        encoder_dim=16,
        gate_bias_init=-2.0,
    )


def test_verify_metadata_accepts_match_and_rejects_mismatch():
    model = make("history")
    verify_gpg_metadata(model, model.architecture_metadata())
    with pytest.raises(ValueError):
        verify_gpg_metadata(model, make("history", OTHER_SHA).architecture_metadata())
    with pytest.raises(ValueError):
        verify_gpg_metadata(model, make("same_window").architecture_metadata())
    wrong_arch = dict(model.architecture_metadata(), architecture="gaf_gru")
    with pytest.raises(ValueError):
        verify_gpg_metadata(model, wrong_arch)
    incomplete = model.architecture_metadata()
    del incomplete["neighbors_sha256"]
    with pytest.raises(ValueError):
        verify_gpg_metadata(model, incomplete)


@pytest.mark.parametrize("sha", [None, "", "abc", "AB" * 32, "zz" * 32, "ab" * 33, 123])
def test_invalid_sha256_rejected(sha):
    with pytest.raises(ValueError):
        make(sha=sha)


def test_invalid_constructor_arguments_rejected():
    with pytest.raises(ValueError):
        make(mode="future")
    with pytest.raises(ValueError):
        make(value_prediction="past_observed_residual")
    with pytest.raises(ValueError):
        make(text_dim=8)
    with pytest.raises(ValueError):
        make(input_dim=29)


def test_parameter_increment_is_406():
    delta = sum(p.numel() for p in make().parameters()) - sum(
        p.numel() for p in TemporalPredictor().parameters()
    )
    assert delta == (12 * 16 + 16) + (48 * 3 + 3) + (16 * 3 + 3) == 406


def test_gradients_at_zero_initialization():
    # With a zero correction branch dL/dg and dL/de are exactly zero, so the gate and
    # encoder only start learning after the correction weights have moved.
    model = make()
    context, prior, neighbors = synthetic_inputs()
    _, logits = model(context, prior, neighbor_features=neighbors)
    logits.sum().backward()
    assert model.correction.weight.grad.abs().sum() > 0
    assert model.correction.bias.grad.abs().sum() > 0
    assert model.gate.weight.grad.abs().sum() == 0
    assert model.gate.bias.grad.abs().sum() == 0
    assert model.neighbor_encoder.weight.grad.abs().sum() == 0


def test_all_branches_receive_gradient_once_correction_is_nonzero():
    model = make()
    with torch.no_grad():
        model.correction.weight.normal_(generator=torch.Generator().manual_seed(5))
    context, prior, neighbors = synthetic_inputs()
    _, logits = model(context, prior, neighbor_features=neighbors)
    logits.sum().backward()
    for layer in (model.neighbor_encoder, model.gate, model.correction):
        assert layer.weight.grad.abs().sum() > 0
        assert layer.bias.grad.abs().sum() > 0


def test_last_gate_attribute():
    model = make().eval()
    assert model.last_gate is None
    context, prior, neighbors = synthetic_inputs()
    randomize_extra_layers(model)
    model(context, prior, neighbor_features=neighbors)
    gate = model.last_gate
    assert gate.shape == (5, 3)
    assert not gate.requires_grad
    with torch.no_grad():
        _, hidden = model.recurrent(context)
        encoded = torch.relu(model.neighbor_encoder(neighbors))
        expected = torch.sigmoid(model.gate(torch.cat([hidden[-1], encoded], dim=-1)))
    torch.testing.assert_close(gate, expected)


def test_output_shapes():
    context, prior, neighbors = synthetic_inputs()
    prediction, logits = make()(context, prior, neighbor_features=neighbors)
    assert prediction.shape == (5, 12)
    assert logits.shape == (5, 3)


def test_prior_logits_shape_validated():
    context, prior, neighbors = synthetic_inputs()
    with pytest.raises(ValueError):
        make()(context, prior[:, :2], neighbor_features=neighbors)
