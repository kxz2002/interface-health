import numpy as np
import pandas as pd
import pytest
import torch

from src.service.modeling.temporal import (
    PriorFourPredictor,
    TemporalPredictor,
    _model_forward,
    build_temporal_model,
    score_temporal,
    train_temporal,
)


def _settings(seed=7):
    return {
        "architecture": "prior_four_gru",
        "hidden_dim": 32,
        "seed": seed,
        "value_prediction": "absolute",
        "paired_order": True,
        "correction": {
            "arm": "A-split",
            "parameters": {"branch_dim": 16, "own_weight": 0.9, "exchange": False},
        },
    }


def _inputs(count=4):
    generator = np.random.default_rng(11)
    ids = [f"id-{index}" for index in range(count)]
    return {
        "ids": ids,
        "identity": pd.DataFrame(
            {
                "sample_id": ids,
                "case_id": ["normal"] * count,
                "canonical_service_id": ["service-a"] * count,
                "window_start_ms": np.arange(count, dtype=np.int64) * 15000,
            }
        ),
        "context": generator.normal(size=(count, 4, 28)).astype(np.float32),
        "values": generator.normal(size=(count, 12)).astype(np.float32),
        "observed": np.ones((count, 12), dtype=bool),
        "availability": np.ones((count, 3), dtype=np.float32),
        "prior_logits": generator.normal(size=(count, 3)).astype(np.float32),
    }


def _model():
    model = PriorFourPredictor(32, _settings()["correction"], seed=7)
    with torch.no_grad():
        for parameter in model.correction.parameters():
            if parameter.ndim:
                parameter.fill_(0.03)
    return model


def test_zero_correction_full_and_off_match_a0_and_prior_is_added_once():
    model = PriorFourPredictor(32, _settings()["correction"], seed=7)
    context = torch.randn(3, 4, 28)
    prior = torch.randn(3, 3)
    full = model(context, prior, correction_mode="full")
    off = model(context, prior, correction_mode="off")
    parent = TemporalPredictor(input_dim=28, hidden_dim=32)
    parent.recurrent.load_state_dict(model.recurrent.state_dict())
    parent.output.load_state_dict(model.output.state_dict())
    expected = parent(context, prior)
    torch.testing.assert_close(full, expected)
    torch.testing.assert_close(off, expected)


def test_nonzero_correction_is_present_only_in_full():
    model = _model()
    context = torch.randn(3, 4, 28)
    prior = torch.randn(3, 3)
    full = model(context, prior, correction_mode="full")
    off = model(context, prior, correction_mode="off")
    assert not torch.equal(full[0], off[0])
    assert not torch.equal(full[1], off[1])
    assert torch.allclose(
        full[0] - off[0], model.correction(context, model.recurrent(context)[1][-1])[0]
    )


def test_off_does_not_call_correction_and_exported_backbone_matches():
    model = _model()
    context = torch.randn(2, 4, 28)
    prior = torch.randn(2, 3)

    def fail(*args, **kwargs):
        raise AssertionError("correction branch was called")

    model.correction.forward = fail
    off = model(context, prior, correction_mode="off")
    exported = model.export_backbone()
    torch.testing.assert_close(off, exported(context, prior))


def test_stop_matches_full_forward_but_blocks_backbone_gradient():
    model = _model()
    context = torch.randn(2, 4, 28)
    full = model(context, correction_mode="full")
    stop = model(context, correction_mode="stop")
    torch.testing.assert_close(full, stop)

    model.zero_grad(set_to_none=True)
    stop = model(context, correction_mode="stop")
    off = model(context, correction_mode="off")
    stop_loss = stop[0].sum() + stop[1].sum()
    off_loss = off[0].sum() + off[1].sum()
    stop_backbone = torch.autograd.grad(
        stop_loss, tuple(model.recurrent.parameters()), retain_graph=True
    )
    off_backbone = torch.autograd.grad(off_loss, tuple(model.recurrent.parameters()))
    for stop_gradient, off_gradient in zip(stop_backbone, off_backbone):
        torch.testing.assert_close(stop_gradient, off_gradient)
    correction_gradients = torch.autograd.grad(
        stop_loss, tuple(model.correction.parameters()), allow_unused=True
    )
    assert any(
        gradient is not None and torch.count_nonzero(gradient) > 0
        for gradient in correction_gradients
    )

    model.zero_grad(set_to_none=True)
    full = model(context, correction_mode="full")
    off = model(context, correction_mode="off")
    ((full[0] - off[0]).sum() + (full[1] - off[1]).sum()).backward()
    assert any(
        parameter.grad is not None and torch.count_nonzero(parameter.grad) > 0
        for parameter in model.recurrent.parameters()
    )


def test_invalid_modes_and_non_prior_models_are_rejected():
    model = _model()
    with pytest.raises(ValueError, match="correction_mode"):
        model(torch.randn(1, 4, 28), correction_mode="bogus")
    with pytest.raises(ValueError, match="only supported"):
        _model_forward(
            TemporalPredictor(32),
            _inputs(),
            {"context": torch.randn(1, 4, 28), "prior_logits": torch.zeros(1, 3)},
            [0],
            correction_mode="off",
        )


def test_train_rejects_off_mode_before_training():
    prepared = type("Prepared", (), {})()
    prepared.lists = type("Lists", (), {"fit": ("id-0",)})()
    prepared.labels = pd.DataFrame({"sample_id": ["id-0"], "label": [0]})
    prepared.splits = pd.DataFrame({"sample_id": ["id-0"], "split": ["fit"]})
    inputs = _inputs(1)
    settings = _settings()
    settings["device"] = "cpu"
    settings["epochs"] = 1
    settings["batch_size"] = 1
    settings["lr"] = 0.001
    settings["weight_decay"] = 0.0
    settings["gradient_clip"] = 1.0
    settings["correction_mode"] = "off"
    with pytest.raises(ValueError, match="cannot use"):
        train_temporal(prepared, inputs, settings)


def test_score_temporal_forwards_off_mode_without_mixing_paths():
    model = _model()
    inputs = _inputs()
    full = score_temporal(model, inputs, inputs["ids"], correction_mode="full")
    off = score_temporal(model, inputs, inputs["ids"], correction_mode="off")
    assert not np.array_equal(full.score.to_numpy(), off.score.to_numpy())
    assert list(full.sample_id) == sorted(inputs["ids"])
