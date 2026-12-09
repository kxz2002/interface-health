import copy
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.service_temporal_model import validate_temporal_config
from src.service.modeling.temporal import (
    MaskedARPredictor,
    ServiceConditionedPredictor,
    ShortLongPredictor,
    TemporalPredictor,
    build_temporal_model,
    restore_temporal_model,
    score_temporal,
    temporal_inputs,
    temporal_model_metadata,
    train_temporal,
)
from tests.test_service_model_temporal import fixture

VALUE_CANDIDATES = {
    "masked_ar": ("masked_ar_gru", "service-temporal-prior-masked-ar-v1", "lag_weights"),
    "rbf": ("rbf_gru", "service-temporal-prior-rbf-v1", "coefficients"),
    "unordered_history": (
        "unordered_history_gru",
        "service-temporal-prior-unordered-history-v1",
        "lag_weights",
    ),
}


def _candidate_config(name):
    if name in {"rbf", "unordered_history"}:
        architecture, schema, _ = VALUE_CANDIDATES[name]
        config = _candidate_config("masked_ar")
        config["schema_version"] = schema
        config["training"]["architecture"] = architecture
        return config
    return json.loads(
        Path(f"configs/service/tt_temporal_prior_gru_{name}_gpu_b_v1.json").read_text()
    )


def test_service_bias_zero_initialization_unknown_and_prior():
    torch.manual_seed(42)
    original = TemporalPredictor()
    torch.manual_seed(42)
    conditioned = ServiceConditionedPredictor(["a"])
    context = torch.randn(2, 4, 28)
    prior = torch.randn(2, 3)
    expected, expected_logits = original(context, prior)
    actual, logits = conditioned(context, prior, service_indices=torch.tensor([0, -1]))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(logits, expected_logits, rtol=0, atol=0)
    with torch.no_grad():
        conditioned.service_bias.fill_(2)
    actual, logits = conditioned(context, prior, service_indices=torch.tensor([0, -1]))
    torch.testing.assert_close(actual[0], expected[0] + 2)
    torch.testing.assert_close(actual[1], expected[1])
    torch.testing.assert_close(logits, expected_logits)


def test_masked_ar_starts_at_baseline_and_only_reads_valid_field_lags():
    torch.manual_seed(42)
    baseline = TemporalPredictor()
    torch.manual_seed(42)
    augmented = MaskedARPredictor()
    context = torch.zeros(2, 4, 28)
    context[..., :12] = 100
    context[0, 1:, 12] = 1
    context[0, :3, -1] = 1
    context[0, 1:3, 0] = torch.tensor([2.0, 5.0])
    prior = torch.randn(2, 3)
    expected, logits = baseline(context, prior)
    initial, initial_logits = augmented(context, prior)
    torch.testing.assert_close(initial, expected, rtol=0, atol=0)
    torch.testing.assert_close(initial_logits, logits, rtol=0, atol=0)
    with torch.no_grad():
        augmented.lag_weights.copy_(torch.arange(1, 5)[:, None].expand(4, 12))
    actual, actual_logits = augmented(context, prior)
    correction = torch.zeros_like(expected)
    correction[0, 0] = 2 * 2 + 3 * 5
    torch.testing.assert_close(actual, expected + correction)
    torch.testing.assert_close(actual_logits, logits, rtol=0, atol=0)
    actual.sum().backward()
    gradient = torch.zeros_like(augmented.lag_weights)
    gradient[1:3, 0] = torch.tensor([2.0, 5.0])
    torch.testing.assert_close(augmented.lag_weights.grad, gradient)


@pytest.mark.parametrize("seed", [1, 2, 42])
def test_paired_models_share_parameters_outputs_and_batch_rng(seed, monkeypatch):
    torch.set_num_threads(1)
    prepared, _ = fixture()
    inputs = temporal_inputs(prepared)
    context = torch.from_numpy(inputs["context"])
    prior = torch.arange(len(context) * 3, dtype=context.dtype).reshape(-1, 3) / 10
    settings = {**_candidate_config("masked_ar")["training"], "seed": seed, "device": "cpu"}
    settings.update(epochs=3, batch_size=2)
    settings.pop("architecture")
    torch.manual_seed(seed)
    baseline = build_temporal_model(inputs, settings)
    baseline_rng = torch.get_rng_state()
    expected_prediction, expected_logits = baseline(context, prior)
    permutations = []
    randperm = torch.randperm

    def capture_randperm(*args, **kwargs):
        result = randperm(*args, **kwargs)
        permutations.append(result.tolist())
        return result

    monkeypatch.setattr(torch, "randperm", capture_randperm)
    train_temporal(prepared, inputs, settings)
    baseline_order = permutations.copy()
    assert len(baseline_order) == settings["epochs"]
    generator = torch.Generator().set_state(baseline_rng)
    assert baseline_order == [
        randperm(len(prepared.lists.fit), generator=generator).tolist()
        for _ in range(settings["epochs"])
    ]

    for architecture, _, parameter_name in VALUE_CANDIDATES.values():
        paired_settings = {**settings, "architecture": architecture}
        torch.manual_seed(seed)
        model = build_temporal_model(inputs, paired_settings)
        prediction, logits = model(context, prior)
        assert torch.equal(torch.get_rng_state(), baseline_rng)
        assert torch.equal(prediction, expected_prediction)
        assert torch.equal(logits, expected_logits)
        common = dict(baseline.named_parameters())
        augmented = dict(model.named_parameters())
        assert augmented.keys() - common.keys() == {parameter_name}
        assert augmented[parameter_name].numel() == 48
        assert augmented[parameter_name].requires_grad
        assert torch.count_nonzero(augmented[parameter_name]) == 0
        for key, parameter in common.items():
            assert torch.equal(parameter, augmented[key])
        permutations.clear()
        trained, _ = train_temporal(prepared, inputs, paired_settings)
        assert permutations == baseline_order
        assert torch.count_nonzero(dict(trained.named_parameters())[parameter_name]) > 0


def test_unordered_history_sorts_only_masked_branch_without_mixing_fields():
    context = torch.zeros(1, 4, 28)
    context[0, :, :2] = torch.tensor([[3, -2], [2, 99], [-4, 7], [99, 99]])
    context[0, :, 12:14] = torch.tensor([[1, 1], [1, 0], [1, 1], [1, 1]])
    context[0, :3, -1] = 1
    weights = torch.tensor([1, 2, 3, 4])[:, None].expand(4, 12)
    permutation = [2, 0, 3, 1]
    received = []
    torch.manual_seed(1)
    baseline = TemporalPredictor()
    for name, expected in [
        ("masked_ar", torch.tensor([[3, -2], [2, 0], [-4, 7], [0, 0]])),
        ("unordered_history", torch.tensor([[-4, -2], [0, 0], [2, 0], [3, 7]])),
    ]:
        torch.manual_seed(1)
        model = build_temporal_model({"context": context}, _candidate_config(name)["training"])
        model.recurrent.register_forward_pre_hook(lambda _, args: received.append(args[0].clone()))
        with torch.no_grad():
            model.lag_weights.copy_(weights)
        prediction, logits = model(context)
        baseline_prediction, baseline_logits = baseline(context)
        expected_correction = torch.zeros_like(prediction)
        expected_correction[:, :2] = (expected * weights[:, :2]).sum(0)
        torch.testing.assert_close(prediction, baseline_prediction + expected_correction)
        assert torch.equal(logits, baseline_logits)
        prediction.sum().backward()
        expected_grad = torch.zeros_like(model.lag_weights)
        expected_grad[:, :2] = expected
        torch.testing.assert_close(model.lag_weights.grad, expected_grad)
        permuted = context[:, permutation]
        permuted_prediction, _ = model(permuted)
        permuted_baseline, _ = baseline(permuted)
        if name == "unordered_history":
            torch.testing.assert_close(permuted_prediction, permuted_baseline + expected_correction)
        else:
            assert not torch.allclose(permuted_prediction, permuted_baseline + expected_correction)
        assert torch.equal(received[-2], context)
        assert torch.equal(received[-1], permuted)


def test_rbf_matches_fixed_gaussian_formula_and_backpropagates_through_gru():
    torch.manual_seed(42)
    context = torch.randn(2, 4, 28)
    prior = torch.randn(2, 3)
    torch.manual_seed(1)
    baseline = TemporalPredictor()
    torch.manual_seed(1)
    model = build_temporal_model({"context": context}, _candidate_config("rbf")["training"])
    uncorrected, expected_logits = baseline(context, prior)
    coefficients = torch.linspace(-0.3, 0.9, 48).reshape(12, 4)
    with torch.no_grad():
        model.coefficients.copy_(coefficients)
    centers = torch.tensor([-1.5, -0.5, 0.5, 1.5])
    displacement = uncorrected.detach().unsqueeze(-1) - centers
    gaussian = torch.exp(-displacement.square() / 2)
    prediction, logits = model(context, prior)
    torch.testing.assert_close(prediction, uncorrected + (coefficients * gaussian).sum(-1))
    assert torch.equal(logits, expected_logits)
    prediction.sum().backward()
    torch.testing.assert_close(model.coefficients.grad, gaussian.sum(0))
    expected_bias_gradient = (1 - (gaussian * coefficients * displacement).sum(-1)).sum(0)
    torch.testing.assert_close(model.output.bias.grad[:12], expected_bias_gradient)
    assert torch.count_nonzero(model.output.bias.grad[12:]) == 0
    assert torch.count_nonzero(model.recurrent.weight_ih_l0.grad) > 0


@pytest.mark.parametrize("name", VALUE_CANDIDATES)
def test_value_candidate_rejects_incompatible_configuration_and_inputs(name):
    config = _candidate_config(name)
    validate_temporal_config(config)
    validate_temporal_config({**config, "feature_mode": "base"})
    for key, value in [("context_windows", 8), ("feature_mode", "multiscale")]:
        with pytest.raises(ValueError):
            validate_temporal_config({**config, key: value})
    wrong = copy.deepcopy(config)
    wrong["availability_prior"]["source"] = "normal_fit_global"
    with pytest.raises(ValueError, match="protocol"):
        validate_temporal_config(wrong)
    for length, fields, text_dim in [(8, 28, 0), (4, 29, 0), (4, 28, 1)]:
        with pytest.raises(ValueError, match="four numeric history windows"):
            build_temporal_model(
                {"context": torch.zeros(1, length, fields), "text_embedding_dim": text_dim},
                config["training"],
            )


def test_checkpoint_rejects_swapping_ar_and_unordered_history():
    context = {"context": torch.zeros(1, 4, 28)}
    config = _candidate_config("masked_ar")
    model = build_temporal_model(context, config["training"])
    checkpoint = dict(
        config=config,
        model_state=model.state_dict(),
        architecture_metadata=temporal_model_metadata(model),
    )
    assert (
        temporal_model_metadata(restore_temporal_model(checkpoint, context))
        == checkpoint["architecture_metadata"]
    )
    checkpoint["settings"] = _candidate_config("unordered_history")["training"]
    with pytest.raises(ValueError, match="settings/config architecture mismatch"):
        restore_temporal_model(checkpoint, context)
    checkpoint.pop("settings")
    checkpoint["config"] = _candidate_config("unordered_history")
    with pytest.raises(ValueError, match="metadata mismatch"):
        restore_temporal_model(checkpoint, context)
    checkpoint["config"]["schema_version"] = config["schema_version"]
    checkpoint["architecture_metadata"]["architecture"] = "unordered_history_gru"
    with pytest.raises(ValueError, match="schema/architecture mismatch"):
        restore_temporal_model(checkpoint, context)


@pytest.mark.parametrize(
    "name,length",
    [("service_bias", 4), ("short_long", 8)] + [(name, 4) for name in VALUE_CANDIDATES],
)
@pytest.mark.parametrize("seed", [1, 2, 42])
def test_architecture_fit_only_and_checkpoint_roundtrip(name, length, seed):
    torch.set_num_threads(1)
    prepared, _ = fixture()
    config = _candidate_config(name)
    validate_temporal_config(config)
    settings = {**config["training"], "seed": seed, "device": "cpu", "epochs": 2}
    inputs = temporal_inputs(prepared, length)
    model, _ = train_temporal(prepared, inputs, settings)
    changed = copy.deepcopy(prepared)
    changed.numeric["values"].loc[6, "cpu_cores"] = 9999
    changed.identity.loc[changed.identity.sample_id.eq("test"), "canonical_service_id"] = "unseen"
    changed_inputs = temporal_inputs(changed, length)
    repeat, _ = train_temporal(changed, changed_inputs, settings)
    for key, parameter in model.state_dict().items():
        assert torch.equal(parameter, repeat.state_dict()[key])
    metadata = temporal_model_metadata(model)
    assert metadata["architecture"] == settings["architecture"]
    assert "unseen" not in metadata["service_vocabulary"]
    buffer = io.BytesIO()
    torch.save(
        dict(
            model_state=model.state_dict(),
            architecture_metadata=metadata,
            config=config,
            settings=settings,
        ),
        buffer,
    )
    buffer.seek(0)
    checkpoint = torch.load(buffer, weights_only=True)
    restored = restore_temporal_model(checkpoint, inputs)
    for key, parameter in model.state_dict().items():
        assert torch.equal(restored.state_dict()[key], parameter)
    score_ids = {"test", "fit-004"}
    np.testing.assert_array_equal(
        score_temporal(restored, inputs, score_ids).score,
        score_temporal(model, inputs, score_ids).score,
    )
    assert np.isfinite(score_temporal(model, changed_inputs, {"test"}).score).all()
    checkpoint["architecture_metadata"]["architecture"] = "shared_gru"
    with pytest.raises(ValueError, match="metadata mismatch"):
        restore_temporal_model(checkpoint, inputs)
    wrong = copy.deepcopy(config)
    wrong["schema_version"] = "service-temporal-prior-v1"
    with pytest.raises(ValueError, match="configuration keys"):
        validate_temporal_config(wrong)


def test_short_long_branches_receive_frozen_history_lengths():
    model = ShortLongPredictor()
    seen = {}
    model.short_recurrent.register_forward_pre_hook(
        lambda module, args: seen.update(short=args[0].clone())
    )
    model.long_recurrent.register_forward_pre_hook(
        lambda module, args: seen.update(long=args[0].clone())
    )
    context = torch.randn(2, 8, 28)
    model(context)
    torch.testing.assert_close(seen["short"], context[:, -4:])
    torch.testing.assert_close(seen["long"], context)
    with pytest.raises(ValueError, match="eight"):
        model(context[:, :4])


def test_legacy_checkpoint_without_architecture_metadata_restores():
    prepared, config = fixture()
    inputs = temporal_inputs(prepared)
    model, _ = train_temporal(prepared, inputs, config["training"])
    restored = restore_temporal_model(dict(config=config, model_state=model.state_dict()), inputs)
    for key, parameter in model.state_dict().items():
        assert torch.equal(parameter, restored.state_dict()[key])
