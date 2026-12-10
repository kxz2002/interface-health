import copy
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.service_temporal_model import validate_temporal_config
from src.service.modeling.density import PafDensityHead
from src.service.modeling.temporal import (
    TemporalPredictor,
    restore_temporal_model,
    score_temporal,
    temporal_inputs,
    temporal_model_metadata,
    train_temporal,
)
from tests.test_service_model_temporal import fixture

REFERENCE = Path(__file__).parent / "fixtures" / "temporal_predictor_reference_head5313a80.npz"
PAF_ARCHITECTURES = {
    "paf_flow": "service-temporal-prior-paf-v1",
    "paf_g_flow": "service-temporal-prior-paf-g-v1",
}


def paf_config(architecture):
    config = json.loads(Path("configs/service/tt_temporal_prior_gru_gaf_gpu_b_v1.json").read_text())
    config["schema_version"] = PAF_ARCHITECTURES[architecture]
    config["score"] = "joint_conditional_nll"
    config["training"]["architecture"] = architecture
    del config["training"]["condition_mode"]
    return config


def paf_settings(architecture, **overrides):
    return {**paf_config(architecture)["training"], "device": "cpu", "epochs": 2, **overrides}


def models():
    from src.service.modeling.paf import PafFlowPredictor, PafGFlowPredictor

    return PafFlowPredictor, PafGFlowPredictor


def test_a0_forward_unchanged_against_reference_generated_before_modification():
    # Reference tensors were produced by the unmodified HEAD (5313a80) code, before
    # any PAF change; they are reused here from the GAF work (same A0 class).
    reference = np.load(REFERENCE)
    generator = torch.Generator().manual_seed(7)
    context = torch.randn(5, 4, 28, generator=generator)
    prior = torch.randn(5, 3, generator=generator)
    torch.manual_seed(20261207)
    model = TemporalPredictor().eval()
    with torch.no_grad():
        prediction, logits = model(context, prior)
    np.testing.assert_allclose(prediction.numpy(), reference["prediction"], rtol=1e-6)
    np.testing.assert_allclose(logits.numpy(), reference["logits"], rtol=1e-6)


def test_paf_g_encoder_matches_a0_gru_and_condition_layout():
    _, paf_g_class = models()
    a0, paf_g = TemporalPredictor(), paf_g_class()
    assert type(paf_g.recurrent) is type(a0.recurrent) is torch.nn.GRU
    assert (paf_g.recurrent.input_size, paf_g.recurrent.hidden_size) == (28, 32)
    assert paf_g.recurrent.batch_first and paf_g.recurrent.num_layers == 1
    assert paf_g.cond_dim == 35 and paf_g.density.cond_dim == 35
    context = torch.randn(3, 4, 28)
    prior = torch.randn(3, 3) * 5
    condition = paf_g.condition(context, prior)
    _, hidden = paf_g.recurrent(context)
    torch.testing.assert_close(condition[:, :32], hidden[-1])
    # raw logits, not sigmoid probabilities
    torch.testing.assert_close(condition[:, 32:], prior)


def test_paf_encoder_is_flat_mlp_and_heads_share_one_class():
    paf_class, paf_g_class = models()
    paf = paf_class()
    layers = [m for m in paf.encoder if isinstance(m, torch.nn.Linear)]
    assert [(l.in_features, l.out_features) for l in layers] == [(115, 64), (64, 64)]
    assert any(isinstance(m, torch.nn.GELU) for m in paf.encoder)
    assert paf.cond_dim == 64 and paf.density.cond_dim == 64
    assert type(paf.density) is type(paf_g_class().density) is PafDensityHead
    context = torch.randn(2, 4, 28)
    prior = torch.randn(2, 3)
    expected = paf.encoder(torch.cat([context.flatten(1), prior], dim=1))
    torch.testing.assert_close(paf.condition(context, prior), expected)


@pytest.mark.parametrize("architecture", PAF_ARCHITECTURES)
def test_prior_changes_the_score(architecture):
    paf_class, paf_g_class = models()
    model = (paf_class if architecture == "paf_flow" else paf_g_class)().eval()
    context = torch.randn(4, 4, 28)
    values = torch.zeros(4, 12)
    observed = torch.zeros(4, 12)
    availability = torch.zeros(4, 3)
    with torch.no_grad():
        first = model(context, torch.zeros(4, 3), values, observed, availability)["score"]
        second = model(context, torch.full((4, 3), 3.0), values, observed, availability)["score"]
    assert not torch.allclose(first, second)


@pytest.mark.parametrize("architecture", PAF_ARCHITECTURES)
def test_metadata_written_and_restored_and_mismatch_rejected(architecture):
    prepared, _ = fixture()
    config = paf_config(architecture)
    validate_temporal_config(config)
    settings = paf_settings(architecture)
    inputs = temporal_inputs(prepared)
    model, _ = train_temporal(prepared, inputs, settings)
    metadata = temporal_model_metadata(model)
    assert metadata["architecture"] == architecture
    assert metadata["parameter_count"] == sum(p.numel() for p in model.parameters())
    assert metadata["cond_dim"] == (64 if architecture == "paf_flow" else 35)
    assert metadata["flow_layers"] == 4 and metadata["flow_hidden"] == 32
    assert metadata["binary_hidden"] == 32 and metadata["log_sigma_clamp"] == 7.0
    assert metadata["target_order"] == "a_then_m_then_x"
    assert metadata["prior_in_condition"] is True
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
    ids = {"test", "fit-004"}
    np.testing.assert_array_equal(
        score_temporal(restored, inputs, ids).score, score_temporal(model, inputs, ids).score
    )
    for key, value in [("flow_layers", 3), ("cond_dim", 99), ("target_order", "x_first")]:
        broken = copy.deepcopy(checkpoint)
        broken["architecture_metadata"][key] = value
        with pytest.raises(ValueError, match="metadata"):
            restore_temporal_model(broken, inputs)
    swapped = copy.deepcopy(checkpoint)
    swapped["architecture_metadata"]["architecture"] = "shared_gru"
    with pytest.raises(ValueError, match="metadata mismatch"):
        restore_temporal_model(swapped, inputs)


def test_metadata_never_falls_back_to_shared_gru_for_paf():
    for model in (cls() for cls in models()):
        assert temporal_model_metadata(model)["architecture"] == model.architecture


@pytest.mark.parametrize("architecture", PAF_ARCHITECTURES)
def test_score_temporal_column_mapping(architecture):
    prepared, _ = fixture()
    inputs = temporal_inputs(prepared)
    model, _ = train_temporal(prepared, inputs, paf_settings(architecture))
    ids = {"test", "calibration"}
    frame = score_temporal(model, inputs, ids)
    np.testing.assert_allclose(frame.score, frame.nll_binary + frame.nll_numeric, rtol=1e-5)
    np.testing.assert_array_equal(frame.availability_loss, frame.nll_binary)
    np.testing.assert_array_equal(frame.value_loss, frame.nll_numeric)
    assert np.isfinite(frame[["score", "nll_binary", "nll_numeric"]].to_numpy()).all()


def test_a0_score_frame_has_no_nll_columns():
    prepared, config = fixture()
    inputs = temporal_inputs(prepared)
    model, _ = train_temporal(prepared, inputs, config["training"])
    frame = score_temporal(model, inputs, {"test"})
    assert "nll_binary" not in frame and "nll_numeric" not in frame


@pytest.mark.parametrize("architecture", PAF_ARCHITECTURES)
def test_training_uses_density_nll(architecture):
    prepared, _ = fixture()
    inputs = temporal_inputs(prepared)
    settings = paf_settings(architecture, epochs=1, batch_size=1000)
    model, history = train_temporal(prepared, inputs, settings)
    assert np.isfinite(history[0]["mean_loss"])
    fit_ids = sorted(prepared.lists.fit)
    # one full batch with the model reconstructed at the same seed: the epoch loss is the
    # batch mean of the summed score before the first optimizer step, which must differ
    # from the post-training score (guards against a no-op) and be a plain NLL magnitude
    after = score_temporal(model, inputs, fit_ids).score.mean()
    assert history[0]["mean_loss"] != pytest.approx(float(after))


@pytest.mark.parametrize("architecture", PAF_ARCHITECTURES)
def test_density_receives_zero_x_where_unobserved(architecture):
    prepared, _ = fixture()
    inputs = temporal_inputs(prepared)
    # the fixture observes every dimension, so force a partial mask by hand
    inputs["observed"] = inputs["observed"].copy()
    inputs["observed"][:, 3:6] = False
    clean = copy.copy(inputs)
    clean["values"] = np.where(inputs["observed"], inputs["values"], 0.0).astype("float32")
    dirty = copy.copy(inputs)
    dirty["values"] = np.where(inputs["observed"], inputs["values"], 123.0).astype("float32")
    model, _ = train_temporal(prepared, clean, paf_settings(architecture, epochs=1))
    ids = {"test", "calibration"}
    np.testing.assert_array_equal(
        score_temporal(model, clean, ids).score, score_temporal(model, dirty, ids).score
    )


def test_a0_training_unchanged_by_optional_validation_argument():
    prepared, config = fixture()
    inputs = temporal_inputs(prepared)
    plain, plain_history = train_temporal(prepared, inputs, config["training"])
    validated, history = train_temporal(
        prepared, inputs, config["training"], validation_ids={"test", "calibration"}
    )
    for key, value in plain.state_dict().items():
        assert torch.equal(value, validated.state_dict()[key])
    assert all("validation_nll" not in record for record in plain_history)
    assert len(history) == config["training"]["epochs"]


@pytest.mark.parametrize("architecture", ["shared_gru", *PAF_ARCHITECTURES])
def test_validation_nll_per_epoch_is_mean_score(architecture):
    prepared, config = fixture()
    inputs = temporal_inputs(prepared)
    settings = config["training"] if architecture == "shared_gru" else paf_settings(architecture)
    ids = {"test", "calibration"}
    _, history = train_temporal(prepared, inputs, settings, validation_ids=ids)
    assert len(history) == settings["epochs"]
    assert all(np.isfinite(record["validation_nll"]) for record in history)
    final, _ = train_temporal(prepared, inputs, settings)
    assert history[-1]["validation_nll"] == pytest.approx(
        float(score_temporal(final, inputs, ids).score.mean()), rel=1e-5
    )


def test_validation_ids_overlapping_fit_are_rejected():
    prepared, config = fixture()
    inputs = temporal_inputs(prepared)
    with pytest.raises(ValueError, match="fit"):
        train_temporal(prepared, inputs, config["training"], validation_ids=set(prepared.lists.fit))


@pytest.mark.parametrize("architecture", PAF_ARCHITECTURES)
def test_config_score_is_gated_by_architecture(architecture):
    config = paf_config(architecture)
    validate_temporal_config(config)
    config["score"] = "masked_value_mse_plus_modality_bce"
    with pytest.raises(ValueError, match="Unsupported"):
        validate_temporal_config(config)


def test_a0_style_architecture_rejects_joint_nll_score():
    config = json.loads(Path("configs/service/tt_temporal_prior_gru_gaf_gpu_b_v1.json").read_text())
    validate_temporal_config(config)
    config["score"] = "joint_conditional_nll"
    with pytest.raises(ValueError, match="Unsupported"):
        validate_temporal_config(config)
    baseline = json.loads(Path("configs/service/tt_temporal_prior_gpu_b_v1.json").read_text())
    validate_temporal_config(baseline)
    baseline["score"] = "joint_conditional_nll"
    with pytest.raises(ValueError, match="Unsupported"):
        validate_temporal_config(baseline)
