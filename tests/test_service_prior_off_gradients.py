import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from src.service.modeling import temporal


def _fixture(mode=None, device="cpu", count=131):
    rng = np.random.default_rng(11)
    fit_ids = [f"fit-{i:03}" for i in range(count)]
    ids = ["calibration", *reversed(fit_ids), "test"]
    size = len(ids)
    prepared = SimpleNamespace(
        lists=SimpleNamespace(fit=tuple(reversed(fit_ids))),
        labels=pd.DataFrame({"sample_id": ids, "label": [0] * (count + 1) + [1]}),
        splits=pd.DataFrame(
            {"sample_id": ids, "split": ["calibration"] + ["fit"] * count + ["test"]}
        ),
    )
    inputs = dict(
        ids=ids,
        identity=pd.DataFrame(
            {
                "sample_id": ids,
                "canonical_service_id": ["service-a"] * size,
            }
        ),
        context=rng.normal(size=(size, 4, 28)).astype(np.float32),
        values=rng.normal(size=(size, 12)).astype(np.float32),
        observed=rng.random((size, 12)) > 0.2,
        availability=rng.integers(0, 2, (size, 3)).astype(np.float32),
        prior_logits=rng.normal(size=(size, 3)).astype(np.float32),
    )
    inputs["context"][..., -1] = 1
    settings = dict(
        seed=7,
        device=device,
        hidden_dim=32,
        epochs=2,
        batch_size=64,
        lr=0.01,
        weight_decay=0.0001,
        gradient_clip=1.0,
        paired_order=True,
    )
    if mode is not None:
        settings.update(
            architecture="prior_four_gru",
            correction_mode=mode,
            correction={
                "arm": "A-split",
                "parameters": {"branch_dim": 16, "own_weight": 0.9, "exchange": False},
            },
        )
    return prepared, inputs, settings


def _reference(model, inputs, fit_ids, mode):
    indices = [inputs["ids"].index(sample_id) for sample_id in fit_ids]
    device = next(model.parameters()).device
    context, prior, values, observed, availability = (
        torch.as_tensor(inputs[key][indices], device=device)
        for key in ("context", "prior_logits", "values", "observed", "availability")
    )
    kwargs = {} if mode is None else {"correction_mode": mode}
    prediction, logits = model(context, prior, **kwargs)
    _, value, bce = temporal.temporal_loss(prediction, logits, values, observed, availability)
    params = tuple(model.recurrent.parameters())
    numeric = torch.autograd.grad(value.mean(), params, retain_graph=True)
    binary = torch.autograd.grad(bce.mean(), params)
    left, right = (
        torch.cat([part.flatten() for part in grad]).double() for grad in (numeric, binary)
    )
    return [left.norm().item(), right.norm().item()], (
        torch.nn.functional.cosine_similarity(left, right, dim=0).item()
    )


@pytest.mark.parametrize("mode", [None, "full", "stop"])
def test_fit_gradients_match_training_graph(mode):
    prepared, inputs, settings = _fixture(mode)
    updates = []
    model, history = temporal.train_temporal(
        prepared, inputs, settings, progress=updates.append, record_fit_gradients=True
    )

    fit_ids = sorted(prepared.lists.fit)[:128]
    assert [row["fit_gradients"]["fit_ids"] for row in history] == [fit_ids, fit_ids]
    assert updates == history
    norms, cosine = _reference(model, inputs, fit_ids, mode)
    probe = history[-1]["fit_gradients"]
    assert probe["shared_gru_gradient_norms"] == pytest.approx(norms)
    assert probe["shared_gru_gradient_cosine"] == pytest.approx(cosine)
    if mode is not None:
        other_mode = "full" if mode == "stop" else "stop"
        other_norms, _ = _reference(model, inputs, fit_ids, other_mode)
        assert not np.allclose(norms, other_norms)
    json.dumps(history, allow_nan=False)


def test_fit_gradients_do_not_change_training_or_rng(monkeypatch):
    prepared, inputs, settings = _fixture("stop")
    forward = temporal._model_forward

    def consume_rng_on_probe(model, inputs, tensors, selected, correction_mode=None):
        if len(selected) == 128:
            torch.rand(3, device=tensors["context"].device)
        return forward(model, inputs, tensors, selected, correction_mode=correction_mode)

    monkeypatch.setattr(temporal, "_model_forward", consume_rng_on_probe)
    baseline, baseline_history = temporal.train_temporal(
        prepared, inputs, settings, record_clip_rate=True
    )
    rng = torch.get_rng_state()
    recorded, history = temporal.train_temporal(
        prepared, inputs, settings, record_clip_rate=True, record_fit_gradients=True
    )
    assert torch.equal(torch.get_rng_state(), rng)
    for name, tensor in baseline.state_dict().items():
        assert torch.equal(recorded.state_dict()[name], tensor)
    for a, b in zip(baseline.parameters(), recorded.parameters()):
        assert torch.equal(a.grad, b.grad)
    for expected, actual in zip(baseline_history, history):
        assert "fit_gradients" not in expected
        keys = ("mean_loss", "clip_rate", "initial_backbone_sha256", "ordered_fit_ids_sha256")
        assert [actual[k] for k in keys] == [expected[k] for k in keys]


def test_fit_gradients_use_null_cosine_for_zero_norm():
    prepared, inputs, settings = _fixture(count=5)
    inputs["observed"][:] = False
    _, history = temporal.train_temporal(prepared, inputs, settings, record_fit_gradients=True)
    probe = history[-1]["fit_gradients"]
    assert probe["fit_ids"] == sorted(prepared.lists.fit)
    assert probe["shared_gru_gradient_norms"][0] == 0.0
    assert probe["shared_gru_gradient_norms"][1] > 0.0
    assert probe["shared_gru_gradient_cosine"] is None
    assert json.loads(json.dumps(probe, allow_nan=False))["shared_gru_gradient_cosine"] is None


@pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.backends.cudnn.is_available()),
    reason="CUDA with cuDNN is required",
)
def test_fit_gradients_run_with_cuda_cudnn():
    prepared, inputs, settings = _fixture("stop", device="cuda", count=8)
    model, history = temporal.train_temporal(
        prepared, inputs, settings, record_fit_gradients=True, validation_ids=["calibration"]
    )
    assert model.training and model.recurrent.training
    probe = history[-1]["fit_gradients"]
    assert min(probe["shared_gru_gradient_norms"]) > 0
    assert -1 <= probe["shared_gru_gradient_cosine"] <= 1
    json.dumps(history, allow_nan=False)
