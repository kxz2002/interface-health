"""OPL 头（观测模式似然头，spec-v2 §5 / §10）：掩码 Bernoulli 头只吃 GRU 隐状态。"""

import copy
import inspect
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.service_temporal_model import validate_temporal_config
from src.service.modeling.temporal import (
    OplPredictor,
    TemporalPredictor,
    build_temporal_model,
    opl_loss,
    restore_temporal_model,
    score_temporal,
    temporal_inputs,
    temporal_loss,
    temporal_model_metadata,
    train_temporal,
)
from tests.test_service_model_temporal import fixture

REFERENCE = Path(__file__).parent / "fixtures" / "temporal_predictor_reference_head5313a80.npz"
CONFIG_DIR = Path("configs/service")
BASELINE = CONFIG_DIR / "tt_temporal_prior_gpu_b_v1.json"
GAF_CONFIG = CONFIG_DIR / "tt_temporal_prior_gru_gaf_gpu_b_v1.json"
OPL_CONFIG = CONFIG_DIR / "tt_temporal_prior_opl_gpu_b_v1.json"
A0_SCORE = "masked_value_mse_plus_modality_bce"
OPL_SCORE = "masked_value_mse_plus_modality_bce_plus_mask_bce"
IDS = {"test", "calibration"}
A0_PARAMETERS = 6447
OPL_PARAMETERS = 6843


def load(path):
    return json.loads(Path(path).read_text())


def flatten(value, prefix=""):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from flatten(child, f"{prefix}{key}.")
    else:
        yield prefix.rstrip("."), value


def differing_keys(left, right):
    a, b = dict(flatten(left)), dict(flatten(right))
    return {key for key in a.keys() | b.keys() if a.get(key, KeyError) != b.get(key, KeyError)}


def opl_settings(**overrides):
    return {**load(OPL_CONFIG)["training"], "device": "cpu", "epochs": 2, **overrides}


def a0_settings(**overrides):
    return {**load(BASELINE)["training"], "device": "cpu", "epochs": 2, **overrides}


def roundtrip(model, settings):
    buffer = io.BytesIO()
    torch.save(
        dict(
            model_state=model.state_dict(),
            architecture_metadata=temporal_model_metadata(model),
            config=dict(training=settings),
            settings=settings,
        ),
        buffer,
    )
    buffer.seek(0)
    return torch.load(buffer, weights_only=True)


def batch(inputs, ids=IDS):
    index = [inputs["ids"].index(sample_id) for sample_id in sorted(ids)]
    tensors = {
        name: torch.as_tensor(inputs[name][index])
        for name in ["context", "values", "observed", "availability", "prior_logits"]
    }
    return tensors


def test_a0_forward_unchanged_against_reference_generated_before_modification():
    # 参考张量由未改动的 HEAD（5313a80）代码生成，A0 前向必须逐元素不变。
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


def test_opl_reuses_the_a0_gru_and_adds_only_a_mask_head():
    a0, opl = TemporalPredictor(), OplPredictor()
    assert type(opl.recurrent) is type(a0.recurrent) is torch.nn.GRU
    assert (opl.recurrent.input_size, opl.recurrent.hidden_size) == (28, 32)
    assert opl.recurrent.batch_first and opl.recurrent.num_layers == 1
    assert (opl.output.in_features, opl.output.out_features) == (32, 15)
    assert (opl.mask_head.in_features, opl.mask_head.out_features) == (32, 12)
    assert opl.output(torch.zeros(3, 32)).shape == (3, 15)
    context = torch.randn(3, 4, 28)
    prior = torch.randn(3, 3)
    with torch.no_grad():
        prediction, logits, mask_logits = opl(context, prior)
    assert prediction.shape == (3, 12) and logits.shape == (3, 3)
    assert mask_logits.shape == (3, 12)
    assert sum(p.numel() for p in a0.parameters()) == A0_PARAMETERS
    assert sum(p.numel() for p in opl.parameters()) == OPL_PARAMETERS


def test_loss_decomposition_keeps_parent_terms_and_adds_mask_bce():
    prepared, _ = fixture()
    inputs = temporal_inputs(prepared)
    model, _ = train_temporal(prepared, inputs, opl_settings())
    frame = score_temporal(model, inputs, IDS)
    np.testing.assert_allclose(
        frame.score,
        frame.value_loss + frame.availability_loss + frame.mask_loss,
        rtol=1e-5,
    )
    tensors = batch(inputs)
    with torch.no_grad():
        prediction, logits, mask_logits = model(tensors["context"], tensors["prior_logits"])
    score, value_loss, availability_loss, mask_loss = opl_loss(
        prediction,
        logits,
        mask_logits,
        tensors["values"],
        tensors["observed"],
        tensors["availability"],
    )
    parent_score, parent_value, parent_availability = temporal_loss(
        prediction, logits, tensors["values"], tensors["observed"], tensors["availability"]
    )
    torch.testing.assert_close(value_loss, parent_value)
    torch.testing.assert_close(availability_loss, parent_availability)
    torch.testing.assert_close(score, parent_score + mask_loss)
    np.testing.assert_allclose(frame.score.to_numpy(), score.numpy(), rtol=1e-5)
    np.testing.assert_allclose(frame.mask_loss.to_numpy(), mask_loss.numpy(), rtol=1e-5)


def test_mask_logits_depend_on_history_only():
    prepared, _ = fixture()
    inputs = temporal_inputs(prepared)
    model = OplPredictor().eval()
    # forward 不得接受当前窗观测：只允许历史 context 与先验。
    assert list(inspect.signature(OplPredictor.forward).parameters) == [
        "self",
        "context",
        "prior_logits",
        "text_context",
    ]
    context = torch.as_tensor(inputs["context"])
    prior = torch.as_tensor(inputs["prior_logits"])
    with torch.no_grad():
        prediction, logits, mask_logits = model(context, prior)
        _, hidden = model.recurrent(context)
        torch.testing.assert_close(mask_logits, model.mask_head(hidden[-1]))
    perturbed = {
        **inputs,
        "values": inputs["values"] + 5.0,
        "observed": ~inputs["observed"],
        "availability": 1.0 - inputs["availability"],
    }
    with torch.no_grad():
        other = model(
            torch.as_tensor(perturbed["context"]), torch.as_tensor(perturbed["prior_logits"])
        )
    for expected, actual in zip((prediction, logits, mask_logits), other):
        torch.testing.assert_close(expected, actual)
    # 反向对照：扰动历史窗必须改变 mask_logits，否则该头对历史无响应。
    shifted = context.clone()
    shifted[:, -1, :12] += 3.0
    with torch.no_grad():
        assert not torch.allclose(model(shifted, prior)[2], mask_logits)


def test_scoring_path_ignores_current_window_observations():
    prepared, _ = fixture()
    inputs = temporal_inputs(prepared)
    model, _ = train_temporal(prepared, inputs, opl_settings())
    clean = {**inputs}
    perturbed = {
        **inputs,
        "values": inputs["values"] + 5.0,
        "observed": ~inputs["observed"],
        "availability": 1.0 - inputs["availability"],
    }
    recorded = []
    handles = [
        model.mask_head.register_forward_hook(lambda module, args, out: recorded.append(out)),
        model.output.register_forward_hook(lambda module, args, out: recorded.append(out)),
    ]
    try:
        score_temporal(model, clean, IDS)
        first = [tensor.clone() for tensor in recorded]
        recorded.clear()
        score_temporal(model, perturbed, IDS)
        second = [tensor.clone() for tensor in recorded]
    finally:
        for handle in handles:
            handle.remove()
    assert first and len(first) == len(second)
    for expected, actual in zip(first, second):
        torch.testing.assert_close(expected, actual)


def test_prior_logits_only_enter_the_availability_logits():
    model = OplPredictor().eval()
    context = torch.randn(4, 4, 28)
    offset = torch.full((4, 3), 2.5)
    with torch.no_grad():
        plain = model(context, torch.zeros(4, 3))
        shifted = model(context, offset)
    torch.testing.assert_close(plain[2], shifted[2])
    torch.testing.assert_close(plain[0], shifted[0])
    assert not torch.allclose(plain[1], shifted[1])
    torch.testing.assert_close(shifted[1] - plain[1], offset)


def test_mask_loss_is_near_zero_for_certain_observations_and_positive_otherwise():
    zeros = torch.zeros(2, 12)
    availability = torch.zeros(2, 3)
    _, _, _, present = opl_loss(
        zeros,
        availability,
        torch.full((2, 12), 30.0),
        zeros,
        torch.ones(2, 12, dtype=torch.bool),
        availability,
    )
    assert float(present.max()) < 1e-6
    _, _, _, absent = opl_loss(
        zeros, availability, zeros, zeros, torch.zeros(2, 12, dtype=torch.bool), availability
    )
    assert torch.isfinite(absent).all() and bool((absent > 0).all())


def test_checkpoint_metadata_roundtrip_mismatch_rejected_and_old_checkpoint_restorable():
    prepared, _ = fixture()
    inputs = temporal_inputs(prepared)
    settings = opl_settings()
    model, _ = train_temporal(prepared, inputs, settings)
    metadata = temporal_model_metadata(model)
    assert metadata["architecture"] == "opl_gru"
    assert metadata["mask_head"] is True
    assert metadata["parameter_count"] == sum(p.numel() for p in model.parameters())
    checkpoint = roundtrip(model, settings)
    restored = restore_temporal_model(checkpoint, inputs)
    assert type(restored) is OplPredictor
    np.testing.assert_array_equal(
        score_temporal(restored, inputs, IDS).score, score_temporal(model, inputs, IDS).score
    )
    for key, value in [("mask_head", False), ("parameter_count", 1)]:
        broken = copy.deepcopy(checkpoint)
        broken["architecture_metadata"][key] = value
        with pytest.raises(ValueError, match="metadata"):
            restore_temporal_model(broken, inputs)
    swapped = copy.deepcopy(checkpoint)
    swapped["architecture_metadata"]["architecture"] = "shared_gru"
    with pytest.raises(ValueError, match="metadata mismatch"):
        restore_temporal_model(swapped, inputs)
    a0_settings_value = a0_settings()
    a0, _ = train_temporal(prepared, inputs, a0_settings_value)
    legacy = roundtrip(a0, a0_settings_value)
    legacy.pop("architecture_metadata")
    restored_a0 = restore_temporal_model(legacy, inputs)
    assert type(restored_a0) is TemporalPredictor
    np.testing.assert_array_equal(
        score_temporal(restored_a0, inputs, IDS).score, score_temporal(a0, inputs, IDS).score
    )


def test_metadata_never_falls_back_to_shared_gru_for_opl():
    assert temporal_model_metadata(OplPredictor())["architecture"] == "opl_gru"


def test_score_frame_exposes_mask_loss_and_a0_frame_does_not():
    prepared, _ = fixture()
    inputs = temporal_inputs(prepared)
    opl, _ = train_temporal(prepared, inputs, opl_settings())
    a0, _ = train_temporal(prepared, inputs, a0_settings())
    frame = score_temporal(opl, inputs, IDS)
    assert {"score", "value_loss", "availability_loss", "mask_loss"} <= set(frame)
    np.testing.assert_allclose(
        frame.score,
        frame.value_loss + frame.availability_loss + frame.mask_loss,
        rtol=1e-5,
    )
    assert np.isfinite(
        frame[["score", "value_loss", "availability_loss", "mask_loss"]].to_numpy()
    ).all()
    a0_frame = score_temporal(a0, inputs, IDS)
    assert "mask_loss" not in a0_frame
    np.testing.assert_allclose(
        a0_frame.score, a0_frame.value_loss + a0_frame.availability_loss, rtol=1e-5
    )


def test_opl_config_differs_from_baseline_only_in_the_three_spec_keys():
    baseline, opl = load(BASELINE), load(OPL_CONFIG)
    assert differing_keys(baseline, opl) == {"schema_version", "score", "training.architecture"}
    assert opl["schema_version"] == "service-temporal-prior-opl-v1"
    assert opl["score"] == OPL_SCORE
    assert opl["training"]["architecture"] == "opl_gru"
    validate_temporal_config(opl)
    validate_temporal_config(baseline)


def test_score_string_is_gated_by_architecture():
    opl = load(OPL_CONFIG)
    opl["score"] = A0_SCORE
    with pytest.raises(ValueError, match="Unsupported"):
        validate_temporal_config(opl)
    for path in (BASELINE, GAF_CONFIG):
        config = load(path)
        validate_temporal_config(config)
        config["score"] = OPL_SCORE
        with pytest.raises(ValueError, match="Unsupported"):
            validate_temporal_config(config)


def test_build_requires_the_plain_numeric_history_gru():
    prepared, _ = fixture()
    inputs = temporal_inputs(prepared)
    settings = opl_settings()
    assert type(build_temporal_model(inputs, settings)) is OplPredictor
    with pytest.raises(ValueError, match="text"):
        build_temporal_model({**inputs, "text_embedding_dim": 8}, settings)
    with pytest.raises(ValueError, match="hidden"):
        build_temporal_model(inputs, {**settings, "hidden_dim": 16})
    with pytest.raises(ValueError, match="four numeric history windows"):
        build_temporal_model({**inputs, "context": inputs["context"][:, :3]}, settings)
    model = OplPredictor().eval()
    with pytest.raises(ValueError, match="text"):
        model(torch.as_tensor(inputs["context"]), None, torch.zeros(len(inputs["ids"]), 4, 8))
