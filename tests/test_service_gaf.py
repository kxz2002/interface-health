from pathlib import Path

import numpy as np
import pytest
import torch

from src.service.modeling.temporal import (
    GAFPredictor,
    TemporalPredictor,
    gaf_condition,
    mean_gaf_condition,
)

REFERENCE = Path(__file__).parent / "fixtures" / "temporal_predictor_reference_head5313a80.npz"


def synthetic_inputs():
    generator = torch.Generator().manual_seed(7)
    context = torch.randn(5, 4, 28, generator=generator)
    prior = torch.randn(5, 3, generator=generator)
    return context, prior


def history(valid, availability=None):
    """One sample, four windows; `valid` marks which history windows are valid."""
    context = torch.zeros(1, 4, 28)
    context[0, :, 27] = torch.tensor(valid, dtype=torch.float32)
    if availability is not None:
        for position, bits in availability.items():
            context[0, position, 24:27] = torch.tensor(bits, dtype=torch.float32)
    return context


def test_parent_output_unchanged_against_reference_generated_before_modification():
    # The reference npz was generated from the unmodified HEAD (5313a80) code with
    # torch.manual_seed(20261207) before GAFPredictor was added.
    reference = np.load(REFERENCE)
    torch.manual_seed(20261207)
    model = TemporalPredictor().eval()
    context, prior = synthetic_inputs()
    with torch.no_grad():
        prediction, logits = model(context, prior)
        prediction_noprior, logits_noprior = model(context)
    np.testing.assert_allclose(prediction.numpy(), reference["prediction"], rtol=1e-6)
    np.testing.assert_allclose(logits.numpy(), reference["logits"], rtol=1e-6)
    np.testing.assert_allclose(
        prediction_noprior.numpy(), reference["prediction_noprior"], rtol=1e-6
    )
    np.testing.assert_allclose(logits_noprior.numpy(), reference["logits_noprior"], rtol=1e-6)


def test_architecture_name():
    assert GAFPredictor.architecture == "gaf_gru"


def test_zero_initialization_equals_parent_with_same_weights():
    torch.manual_seed(3)
    parent = TemporalPredictor().eval()
    gaf = GAFPredictor().eval()
    missing = gaf.load_state_dict(parent.state_dict(), strict=False)
    assert all(name.startswith("film_") for name in missing.missing_keys)
    assert not missing.unexpected_keys
    context, prior = synthetic_inputs()
    for prior_logits in (prior, None):
        expected = parent(context, prior_logits)
        actual = gaf(context, prior_logits)
        torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
        torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)


def test_output_shapes():
    context, prior = synthetic_inputs()
    prediction, logits = GAFPredictor()(context, prior)
    assert prediction.shape == (5, 12)
    assert logits.shape == (5, 3)


def test_parameter_increment_is_512_and_film_is_zero_initialized():
    delta = sum(p.numel() for p in GAFPredictor().parameters()) - sum(
        p.numel() for p in TemporalPredictor().parameters()
    )
    assert delta == 2 * (7 * 32 + 32) == 512
    model = GAFPredictor()
    for layer in (model.film_gamma, model.film_beta):
        assert not layer.weight.any() and not layer.bias.any()


def test_condition_uses_latest_valid_window_count_and_prior_probability():
    context = history([1, 1, 0, 0], {0: (1, 0, 0), 1: (0, 1, 1)})
    prior = torch.tensor([[0.0, 2.0, -2.0]])
    condition = gaf_condition(context, prior)
    assert condition.shape == (1, 7)
    torch.testing.assert_close(condition[:, :3], torch.sigmoid(prior))
    # latest valid is position 1 even though later positions are invalid
    torch.testing.assert_close(condition[:, 3:6], torch.tensor([[0.0, 1.0, 1.0]]))
    torch.testing.assert_close(condition[:, 6], torch.tensor([2 / 4]))


def test_condition_non_contiguous_valid_windows_takes_latest_valid():
    context = history([1, 0, 1, 0], {0: (1, 1, 1), 2: (0, 0, 1), 1: (1, 0, 0), 3: (1, 1, 0)})
    condition = gaf_condition(context, None)
    torch.testing.assert_close(condition[:, 3:6], torch.tensor([[0.0, 0.0, 1.0]]))
    torch.testing.assert_close(condition[:, 6], torch.tensor([0.5]))


def test_condition_without_valid_history_is_zero_and_missing_prior_is_zero():
    context = history([0, 0, 0, 0], {0: (1, 1, 1), 3: (1, 1, 1)})
    condition = gaf_condition(context, None)
    torch.testing.assert_close(condition, torch.zeros(1, 7))
    with_prior = gaf_condition(context, torch.zeros(1, 3))
    torch.testing.assert_close(with_prior[:, :3], torch.full((1, 3), 0.5))
    torch.testing.assert_close(with_prior[:, 3:], torch.zeros(1, 4))


def test_condition_ignores_invalid_window_content():
    base = history([0, 1, 0, 1], {1: (1, 0, 1), 3: (0, 1, 0)})
    perturbed = base.clone()
    for position in (0, 2):
        perturbed[0, position, :27] = torch.randn(27) * 5
    perturbed[0, 0, 24:27] = 1.0
    prior = torch.randn(1, 3)
    torch.testing.assert_close(gaf_condition(perturbed, prior), gaf_condition(base, prior))
    # also the full model: invalid windows with perturbed values and availability
    # cannot change the condition; the GRU path still sees them, so compare conditions only
    assert gaf_condition(base, prior).shape == (1, 7)


def test_condition_depends_only_on_history_context_and_prior():
    context, prior = synthetic_inputs()
    model = GAFPredictor()
    with torch.no_grad():
        for layer in (model.film_gamma, model.film_beta):
            layer.weight.normal_()
            layer.bias.normal_()
    assert model(context, prior)[0].shape == (5, 12)
    torch.testing.assert_close(
        gaf_condition(context, prior), gaf_condition(context.clone(), prior.clone())
    )
    # the numeric-slot values/masks of a window do not enter the condition
    changed = context.clone()
    changed[..., :24] += 3.0
    torch.testing.assert_close(gaf_condition(changed, prior), gaf_condition(context, prior))


def test_nonzero_film_changes_numeric_head_but_not_availability_logits():
    torch.manual_seed(5)
    parent = TemporalPredictor().eval()
    gaf = GAFPredictor().eval()
    gaf.load_state_dict(parent.state_dict(), strict=False)
    context, prior = synthetic_inputs()
    context[:, :, 27] = 1.0
    with torch.no_grad():
        for layer in (gaf.film_gamma, gaf.film_beta):
            layer.weight.normal_(0, 0.5)
            layer.bias.normal_(0, 0.5)
        expected_prediction, expected_logits = parent(context, prior)
        prediction, logits = gaf(context, prior)
    assert not torch.allclose(prediction, expected_prediction)
    torch.testing.assert_close(logits, expected_logits, rtol=0, atol=0)


def test_constant_mode_condition_is_sample_independent_and_same_parameter_count():
    constant = [0.2, 0.4, 0.6, 1.0, 1.0, 0.0, 0.75]
    actual = GAFPredictor()
    model = GAFPredictor(condition_mode="constant", constant_condition=constant)
    assert sum(p.numel() for p in model.parameters()) == sum(p.numel() for p in actual.parameters())
    assert "constant_condition" not in dict(model.named_parameters())
    assert "constant_condition" in dict(model.named_buffers())
    with torch.no_grad():
        for layer in (model.film_gamma, model.film_beta):
            layer.weight.normal_()
            layer.bias.normal_()
    context, prior = synthetic_inputs()
    observed = []

    def capture(_module, inputs):
        observed.append(inputs[0].detach().clone())

    handle = model.film_gamma.register_forward_pre_hook(capture)
    model(context, prior)
    model(torch.randn_like(context), torch.randn_like(prior))
    handle.remove()
    for tensor in observed:
        assert tensor.shape == (5, 7)
        torch.testing.assert_close(tensor, torch.tensor(constant).expand(5, 7))


def test_constant_mode_validation():
    with pytest.raises(ValueError):
        GAFPredictor(condition_mode="constant")
    with pytest.raises(ValueError):
        GAFPredictor(condition_mode="actual", constant_condition=[0.0] * 7)
    with pytest.raises(ValueError):
        GAFPredictor(condition_mode="constant", constant_condition=[0.0] * 6)
    with pytest.raises(ValueError):
        GAFPredictor(condition_mode="other")


def test_unsupported_configurations_raise():
    with pytest.raises(ValueError):
        GAFPredictor(value_prediction="past_observed_residual")
    with pytest.raises(ValueError):
        GAFPredictor(text_dim=8)
    with pytest.raises(ValueError):
        GAFPredictor()(torch.zeros(2, 4, 28), torch.zeros(2, 3), torch.zeros(2, 4, 8))
    with pytest.raises(ValueError):
        GAFPredictor()(torch.zeros(2, 4, 28), torch.zeros(2, 2))


def test_mean_condition_matches_mean_of_condition_and_feeds_constant_mode():
    context, prior = synthetic_inputs()
    mean = mean_gaf_condition(context, prior)
    assert mean.shape == (7,)
    torch.testing.assert_close(mean, gaf_condition(context, prior).mean(0))
    GAFPredictor(condition_mode="constant", constant_condition=mean)


def test_film_layers_receive_nonzero_gradient_at_zero_initialization():
    torch.manual_seed(11)
    model = GAFPredictor()
    context, prior = synthetic_inputs()
    context[:, :, 27] = 1.0
    prediction, logits = model(context, prior)
    (prediction.square().sum() + logits.sum()).backward()
    for layer in (model.film_gamma, model.film_beta):
        assert layer.weight.grad is not None
        assert layer.bias.grad is not None
    assert model.film_beta.bias.grad.abs().sum() > 0
    assert model.film_beta.weight.grad.abs().sum() > 0
    assert model.film_gamma.bias.grad.abs().sum() > 0
