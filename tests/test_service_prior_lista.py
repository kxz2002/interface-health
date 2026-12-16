from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from torch.nn import functional as F

from src.service.modeling.prior_lista import ListaCorrection
from src.service.modeling.temporal import EXECUTION, RESOURCE, TemporalPredictor, temporal_inputs

PARAMETER_COUNTS = {"L3": 1311, "L1": 1311, "L3-Dense": 1311, "L3-Linear": 1284}


def _context(batch):
    context = torch.zeros(batch, 4, 28, dtype=torch.float64)
    context[:, -1, -1] = 1
    return context


def _controlled(variant):
    model = ListaCorrection(variant).double()
    with torch.no_grad():
        model.dictionary_raw.copy_(torch.eye(32, 27, dtype=torch.float64))
        model.head.weight[:, :15].copy_(torch.eye(15, dtype=torch.float64))
    return model


@pytest.mark.parametrize("variant,count", PARAMETER_COUNTS.items())
def test_parameter_counts_shared_initial_values_and_zero_correction(variant, count):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        model = ListaCorrection(variant).double()
        torch.manual_seed(31)
        reference = ListaCorrection("L3").double()
    assert sum(param.numel() for param in model.parameters() if param.requires_grad) == count
    assert torch.equal(model.dictionary_raw, reference.dictionary_raw)
    assert torch.equal(model.head.weight, reference.head.weight)
    assert torch.equal(model.head.bias, reference.head.bias)
    hidden = torch.ones(2, 32, dtype=torch.float64)
    context = _context(len(hidden))
    result = model(context, hidden)
    assert result.shape == (2, 15)
    assert result.count_nonzero() == 0
    diagnostics = model.diagnostics(context, hidden)
    if variant == "L3-Linear":
        assert "threshold_raw" not in model.state_dict()
        assert diagnostics.thresholds is None
    else:
        assert torch.equal(model.threshold_raw, reference.threshold_raw)
        torch.testing.assert_close(diagnostics.thresholds, hidden.new_full((27,), 0.05))


@pytest.mark.parametrize("variant,steps", [("L1", 1), ("L3", 3)])
def test_orthogonal_dictionary_soft_threshold_by_hand(variant, steps):
    model = _controlled(variant)
    hidden = torch.zeros(1, 32, dtype=torch.float64)
    hidden[0, :4] = hidden.new_tensor([0.2, -0.1, 0.04, -0.04])
    with torch.no_grad():
        model.dictionary_raw.mul_(3)
    context = _context(1)
    diagnostics = model.diagnostics(context, hidden)
    assert diagnostics.step_size.item() == pytest.approx(0.95)
    assert diagnostics.codes.shape == (1, steps, 27)
    torch.testing.assert_close(diagnostics.gram, torch.eye(27, dtype=hidden.dtype))
    for step in range(1, steps + 1):
        expected = hidden.new_zeros(27)
        expected[:2] = hidden.new_tensor([0.15, -0.05]) * (1 - 0.05**step)
        torch.testing.assert_close(diagnostics.codes[0, step - 1], expected)
    torch.testing.assert_close(model(context, hidden), diagnostics.codes[:, -1, :15])


def test_nonorthogonal_dictionary_respects_bound_and_decreases_proximal_objective():
    model = _controlled("L3")
    hidden = torch.zeros(1, 32, dtype=torch.float64)
    hidden[0, :3] = hidden.new_tensor([1.0, -0.5, 0.02])
    context = _context(1)
    assert model.diagnostics(context, hidden).step_size.item() == pytest.approx(0.95)
    with torch.no_grad():
        model.dictionary_raw[:2, 1] = hidden.new_tensor([0.6, 0.8])
    dictionary = model.dictionary_raw.detach()
    diagnostics = model.diagnostics(context, hidden)
    eta = 0.95 / 1.6
    assert diagnostics.step_size.item() == pytest.approx(eta)
    expected = []
    left = right = 0.0
    for _ in range(3):
        left_input = left + eta * (1 - left - 0.6 * right)
        right_input = right + eta * (0.2 - 0.6 * left - right)
        left = max(left_input - eta * 0.05, 0) + min(left_input + eta * 0.05, 0)
        right = max(right_input - eta * 0.05, 0) + min(right_input + eta * 0.05, 0)
        expected.append([left, right])
    torch.testing.assert_close(diagnostics.codes[0, :, :2], hidden.new_tensor(expected))
    assert diagnostics.codes[..., 2:].count_nonzero() == 0

    codes = torch.cat((hidden.new_zeros(1, 27), diagnostics.codes[0]))
    objective = (hidden - codes @ dictionary.T).square().sum(-1) / 2 + 0.05 * codes.abs().sum(-1)
    assert torch.all(objective[1:] <= objective[:-1] + 1e-12)
    assert torch.all(objective[1:] < objective[:-1])


def test_dense_matches_manual_shrinkage_inside_soft_dead_zone():
    model = _controlled("L3-Dense")
    hidden = torch.zeros(1, 32, dtype=torch.float64)
    hidden[0, :2] = hidden.new_tensor([0.01, -0.01])
    context = _context(1)
    diagnostics = model.diagnostics(context, hidden)
    expected = 0.0
    for actual in diagnostics.codes[0]:
        proposal = expected + 0.95 * (0.01 - expected)
        expected = proposal * abs(proposal) / (abs(proposal) + 0.95 * 0.05)
        torch.testing.assert_close(actual[:2], hidden.new_tensor([expected, -expected]))
        assert actual[:2].count_nonzero() == 2
        assert actual[2:].count_nonzero() == 0
    assert _controlled("L3")(context, hidden).count_nonzero() == 0


def test_linear_matches_three_unshrunk_steps_and_superposition():
    model = _controlled("L3-Linear")
    first = torch.linspace(-0.1, 0.1, 32, dtype=torch.float64).reshape(1, -1)
    second = first.flip(-1).square()
    context = _context(1)
    diagnostics = model.diagnostics(context, first)
    for step in range(1, 4):
        torch.testing.assert_close(diagnostics.codes[:, step - 1], first[:, :27] * (1 - 0.05**step))
    torch.testing.assert_close(
        model(context, 2 * first - second), 2 * model(context, first) - model(context, second)
    )


@pytest.mark.parametrize("invalid", [0.0, 1e-9, float("nan"), float("inf")])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float16])
def test_degenerate_or_nonfinite_dictionary_column_raises(invalid, dtype):
    model = _controlled("L3").to(dtype)
    with torch.no_grad():
        model.dictionary_raw[:, 0].zero_()
        model.dictionary_raw[0, 0] = invalid
    with pytest.raises(ValueError, match="dictionary column norms"):
        model(_context(1).to(dtype), torch.ones(1, 32, dtype=dtype))


def test_invalid_variant_and_input_shapes_raise():
    with pytest.raises(ValueError, match="Unsupported LISTA variant"):
        ListaCorrection("L3-Full")
    model = ListaCorrection("L3")
    with pytest.raises(ValueError, match="context"):
        model(torch.zeros(1, 4, 27), torch.zeros(1, 32))
    with pytest.raises(ValueError, match="hidden"):
        model(_context(1), torch.zeros(2, 32))


@pytest.mark.parametrize("variant", PARAMETER_COUNTS)
def test_no_history_masks_bias_and_padding_and_batch_neighbors_do_not_affect_result(variant):
    model = _controlled(variant)
    context = _context(3)
    context[0, :, :-1] = 1_000
    context[0, :, -1] = 0
    context[1, :-1, :-1] = -100
    context[1, [0, -1], -1] = context.new_tensor([1, 0])
    context[2, -1, [1, 13, 24]] = 1
    hidden = torch.stack((torch.arange(32, dtype=context.dtype),) * 3)
    with torch.no_grad():
        model.head.bias.fill_(2)
    actual = model(context, hidden)
    assert actual[0].count_nonzero() == 0
    assert actual[1].count_nonzero() == 15
    torch.testing.assert_close(actual[1], actual[2])
    torch.testing.assert_close(actual[1:2], model(context[1:2], hidden[1:2]))
    order = [2, 0, 1]
    torch.testing.assert_close(actual[order], model(context[order], hidden[order]))
    diagnostics = model.diagnostics(context, hidden)
    assert diagnostics.has_history.tolist() == [False, True, True]
    torch.testing.assert_close(diagnostics.correction, actual)
    assert not diagnostics.correction.requires_grad


@pytest.mark.parametrize("variant", PARAMETER_COUNTS)
def test_zero_head_initially_blocks_internal_gradients_then_all_paths_learn(variant):
    model = ListaCorrection(variant).double()
    with torch.no_grad():
        model.dictionary_raw.copy_(torch.eye(32, 27, dtype=torch.float64))
    context = _context(2)
    context[0, -1, -1] = 0
    hidden = torch.ones(2, 32, dtype=torch.float64, requires_grad=True)
    model(context, hidden).sum().backward()
    assert model.head.weight.grad.count_nonzero() > 0
    assert torch.equal(model.head.bias.grad, hidden.new_ones(15))
    assert model.dictionary_raw.grad.count_nonzero() == hidden.grad.count_nonzero() == 0
    if model.threshold_raw is not None:
        assert model.threshold_raw.grad.count_nonzero() == 0

    model.zero_grad(set_to_none=True)
    hidden.grad = None
    with torch.no_grad():
        model.head.weight.fill_(0.1)
    model(context, hidden).sum().backward()
    gradients = [model.dictionary_raw.grad, hidden.grad]
    if model.threshold_raw is not None:
        gradients.append(model.threshold_raw.grad)
    for gradient in gradients:
        assert torch.isfinite(gradient).all() and gradient.count_nonzero() > 0
    assert hidden.grad[0].count_nonzero() == 0


def test_only_step_size_is_detached_from_dictionary_gradient():
    model = _controlled("L3")
    hidden = torch.ones(1, 32, dtype=torch.float64, requires_grad=True)
    with torch.no_grad():
        model.dictionary_raw[:2, 1] = hidden.new_tensor([0.6, 0.8])
    context = _context(1)
    parameters = (model.dictionary_raw, model.threshold_raw, hidden)
    actual = torch.autograd.grad(model(context, hidden).sum(), parameters)
    dictionary = F.normalize(model.dictionary_raw, dim=0)
    fixed_eta = 0.95 / 1.6
    code = hidden.new_zeros(1, 27)
    for _ in range(3):
        proposal = code + fixed_eta * ((hidden - code @ dictionary.T) @ dictionary)
        code = proposal.sign() * F.relu(
            proposal.abs() - fixed_eta * (F.softplus(parameters[1]) + 1e-6)
        )
    expected = torch.autograd.grad(code[:, :15].sum(), parameters)
    for gradient, reference in zip(actual, expected):
        torch.testing.assert_close(gradient, reference)


def test_temporal_inputs_enforce_causality_before_lista():
    ids = ["a0", "a1", "a2", "a4", "b1"]
    columns = RESOURCE + EXECUTION
    values = pd.DataFrame(1.0, index=ids, columns=columns).rename_axis("sample_id")
    masks = values.notna()
    masks.loc["a0", columns[0]] = False
    log_columns = ["log0", "log1", "log2", "log3"]
    log_values = pd.DataFrame(1.0, index=ids, columns=log_columns).rename_axis("sample_id")
    prepared = SimpleNamespace(
        sample_ids=ids,
        identity=pd.DataFrame(
            {
                "sample_id": ids,
                "case_id": ["c"] * len(ids),
                "canonical_service_id": ["a", "a", "a", "a", "b"],
                "window_start_ms": [0, 15000, 30000, 60000, 15000],
            }
        ),
        splits=pd.DataFrame({"sample_id": ids, "split": ["fit", "fit", "cal", "fit", "fit"]}),
        lists=SimpleNamespace(fit=["a0", "a1", "a4", "b1"]),
        numeric={"values": values.reset_index(), "masks": masks.reset_index()},
        logs={
            "statistics": {
                "state_hash": "test",
                "feature_order": log_columns,
                "values": log_values.reset_index(),
                "masks": log_values.notna().reset_index(),
            },
            "masks": dict.fromkeys(ids, True),
        },
        provenance={"log_statistics_state_hash": "test"},
    )
    backbone = TemporalPredictor().double()
    model = _controlled("L3")
    with torch.no_grad():
        model.head.bias.fill_(2)

    def predict(inputs):
        context = torch.from_numpy(inputs["context"]).double()
        hidden = backbone.recurrent(context)[1][-1]
        correction = model(context, hidden)
        return backbone.output(hidden) + correction, correction

    original = temporal_inputs(prepared)
    prediction, correction = predict(original)
    assert original["history_ids"] == {"a0": [], "a1": ["a0"], "a2": [], "a4": [], "b1": []}
    np.testing.assert_array_equal(original["context"][1, :, -1], [0, 0, 0, 1])
    np.testing.assert_array_equal(original["context"][1, -1, [0, 12]], [0, 0])
    assert correction[[0, 2, 3, 4]].count_nonzero() == 0
    assert correction[1].count_nonzero() > 0

    prepared.numeric["values"].loc[1, columns[0]] = 100
    prepared.numeric["masks"].loc[1, columns[1]] = False
    changed = temporal_inputs(prepared)
    assert not np.array_equal(changed["values"][1], original["values"][1])
    torch.testing.assert_close(predict(changed)[0][1], prediction[1], rtol=0, atol=0)
