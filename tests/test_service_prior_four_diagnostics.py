import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from src.service.modeling.prior_four import ARMS
from src.service.modeling.prior_four_diagnostics import _matched_donors, diagnose
from src.service.modeling.temporal import PriorFourPredictor, TemporalPredictor


@pytest.fixture
def synthetic():
    fit_ids = [f"fit-{i}" for i in range(8)]
    evaluation = ["normal-a", "normal-b", "fault", "pre", "missing"]
    ids = fit_ids + evaluation
    cases = ["fit-a"] * 4 + ["fit-b"] * 4 + ["normal"] * 2 + ["fault"] * 2 + ["other"]
    label_source = ["normal_run_reference"] * 10 + [
        "controlled_positive",
        "pre_intervention_reference",
        "normal_run_reference",
    ]
    labels = pd.DataFrame(
        dict(
            sample_id=ids,
            case_id=cases,
            canonical_service_id="svc",
            window_start_ms=np.arange(len(ids)) * 15_000,
            label_source=label_source,
            label=[0] * 10 + [1, 0, 0],
        )
    )
    context = np.zeros((len(ids), 4, 28), dtype=np.float32)
    context[:-1, -2:, 12:27] = 1
    context[:-1, -2:, 27] = 1
    context[:, :, 14] = 0  # No history for process_count.
    for index in range(8):
        context[index, -2:, 3] = [index, index + 1]
    context[:4, -1, 1] = 7  # Memory coordinate saturates only in fit.
    for index, count in enumerate((20, 30, 40, 50), start=8):
        context[index, -1, 3] = count
        context[index, -2:, 0] = [0.1 * index, 0.2 * index]
    values = np.zeros((len(ids), 12), dtype=np.float32)
    values[:8, 0] = np.arange(8)
    values[8:, 0] = -90  # Evaluation targets must not enter the fit direction.
    observed = np.ones_like(values, dtype=bool)
    observed[-1] = False
    observed[7, 0] = False
    inputs = dict(
        ids=ids,
        identity=labels,
        context=context,
        values=values,
        observed=observed,
        availability=np.ones((len(ids), 3), np.float32),
        prior_logits=np.full((len(ids), 3), 0.25, np.float32),
        history_ids={
            sid: [f"{sid}-older", f"{sid}-latest"] if sid != "missing" else [] for sid in ids
        },
    )
    prepared = SimpleNamespace(
        lists=SimpleNamespace(fit=fit_ids[::-1]),
        labels=labels,
        splits=pd.DataFrame(dict(sample_id=ids, split=["fit"] * 8 + ["test"] * 5)),
    )
    main = pd.DataFrame(dict(sample_id=["normal-a", "normal-b", "fault"], score=[1.0, 2.0, 3.0]))
    local = pd.DataFrame(dict(sample_id=["normal-a", "pre", "missing"], score=[1.0, 4.0, 0.5]))
    return inputs, prepared, main, local


def _model(arm):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(12)
        if arm == "A0":
            return TemporalPredictor(hidden_dim=8)
        model = PriorFourPredictor(8, dict(arm=arm, parameters=ARMS[arm][1]), seed=12)
    with torch.no_grad():
        if arm.startswith("C-"):
            for head in model.correction.output_projections:
                head.weight.fill_(0.25)
                head.bias.fill_(0.5)
        elif arm.startswith("D-"):
            sign = 1 if arm == "D-DLN" else -1
            model.correction.vertices.copy_(sign * torch.arange(4.0)[:, None])
    return model


@pytest.mark.parametrize("arm", ["A0", "A-CS", "A-split"])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CUDA required for cuDNN GRU backward"
            ),
        ),
    ],
)
def test_cross_stitch_reports_fit_losses_and_gradients_without_mutating_model(
    synthetic, arm, device
):
    inputs, _, _, _ = synthetic
    model = _model(arm).to(device).eval()
    model.output.train()  # Verify that mixed submodule modes are restored.
    first = next(model.parameters())
    first.grad = torch.full_like(first, 3)
    checkpoint = {key: value.clone() for key, value in model.state_dict().items()}
    modes = [layer.training for layer in model.modules()]
    with torch.no_grad():
        report, trajectory = diagnose(model, arm, *synthetic, q99=1.0)
        prediction, logits = model(
            torch.as_tensor(inputs["context"][:8], device=device),
            torch.as_tensor(inputs["prior_logits"][:8], device=device),
        )
        error = (prediction.cpu().numpy() - inputs["values"][:8]) ** 2
        mask = inputs["observed"][:8]
        expected_value = ((error * mask).sum(1) / mask.sum(1)).mean()
        expected_availability = np.logaddexp(0, -logits.cpu().numpy()).mean()
    assert trajectory is None
    assert report["fit_ids"] == inputs["ids"][:8]
    assert report["value_loss"] == pytest.approx(expected_value)
    assert report["availability_loss"] == pytest.approx(expected_availability)
    assert all(norm > 0 for norm in report["shared_gru_gradient_norms"])
    assert -1 <= report["shared_gru_gradient_cosine"] <= 1
    if arm == "A0":
        assert "exchange_coefficients" not in report
    else:
        own, other = (0.9, 0.1) if arm == "A-CS" else (1.0, 0.0)
        np.testing.assert_allclose(
            report["exchange_coefficients"],
            np.broadcast_to([[own, other], [other, own]], (16, 2, 2)),
        )
    assert [layer.training for layer in model.modules()] == modes
    assert all(torch.equal(value, checkpoint[key]) for key, value in model.state_dict().items())
    assert torch.all(first.grad == 3)
    assert all(param.grad is None for param in list(model.parameters())[1:])
    json.dumps(report, allow_nan=False)


def test_gradient_failure_preserves_cause_and_restores_mode(synthetic, monkeypatch):
    model = _model("A0").eval()

    def fail(*args, **kwargs):
        raise RuntimeError("gradient backend failed")

    monkeypatch.setattr(torch.autograd, "grad", fail)
    with pytest.raises(RuntimeError, match="gradient backend failed"):
        diagnose(model, "A0", *synthetic, q99=1.0)
    assert not model.recurrent.training


@pytest.mark.parametrize("arm", ["B-RKF", "B-KF"])
def test_kalman_reports_updates_trajectory_and_normal_step_fpr(synthetic, arm):
    model = _model(arm).eval()
    report, trajectory = diagnose(model, arm, *synthetic, q99=1.0)
    assert report["updates"][3] == 4
    assert report["updates"][2] == 0
    assert sum(report["clipped"]) == (4 if arm == "B-RKF" else 0)
    assert report["clipped_fraction"] == pytest.approx((1 / 11) if arm == "B-RKF" else 0.0)
    assert report["normal_step_fit_q90"] == 1.0
    assert report["normal_step_rows"] == 2
    assert report["normal_step_fpr"] == 0.5  # The score equal to q99 is not an alert.
    assert set(trajectory.sample_id) == {"normal-a", "normal-b", "fault", "pre"}
    assert not trajectory.duplicated(["sample_id", "field_index"]).any()
    item = trajectory.set_index(["sample_id", "field_index"]).loc[("normal-a", 3)]
    weight = 1.5 * np.sqrt(2.05) / 20 if arm == "B-RKF" else 1.0
    gain = 1.05 / 2.05 * weight
    assert item.previous_ids == ["normal-a-older", "normal-a-latest"]
    assert item.actual_history == [None, None, 0.0, 20.0]
    assert item.update_weights[:3] == [None] * 3
    assert item.update_weights[-1] == pytest.approx(weight)
    assert item.filtered_state == pytest.approx(gain * 20)
    assert item.filtered_variance == pytest.approx((1 - gain) ** 2 * 1.05 + gain**2)
    assert item.actual == 0.0 and np.isfinite(item.predicted)
    no_history = trajectory.set_index(["sample_id", "field_index"]).loc[("normal-a", 2)]
    assert pd.isna(no_history.filtered_state) and no_history.actual_history == [None] * 4
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("arm", ["C-CA", "C-all"])
def test_cross_modal_reports_isolation_and_nontrivial_donor_changes(synthetic, arm):
    report, trajectory = diagnose(_model(arm), arm, *synthetic, q99=1.0)
    assert trajectory is None
    for target, entry in enumerate(report):
        assert entry["target"] == target
        assert (entry["rows"], entry["source_rows"], entry["matched"], entry["matched_normal"]) == (
            5,
            4,
            4,
            2,
        )
        if arm == "C-CA":
            assert entry["perturbation_max_abs"] == 0.0
        else:
            assert entry["perturbation_max_abs"] > 0.0
        assert entry["mean_absolute_adjustment_change"]["all"] > 0.0
        assert entry["mean_absolute_adjustment_change"]["normal"] > 0.0
    json.dumps(report, allow_nan=False)


def test_donors_find_every_eligible_row_and_respect_service_split_and_availability(synthetic):
    inputs, prepared, _, _ = synthetic
    ids = inputs["ids"][8:]
    history = inputs["history_ids"]
    # normal-a overlaps the opposite and preceding candidates, leaving only its immediate successor.
    history[ids[0]], history[ids[2]], history[ids[3]] = ["shared"], ["shared"], ["shared"]
    splits = prepared.splits.set_index("sample_id").split.copy()
    selected = np.arange(8, 13)
    donors = _matched_donors(inputs, selected, splits)
    assert donors[8] == 9 and 12 not in donors
    splits.at[ids[1]] = "calibration"
    assert 8 not in _matched_donors(inputs, selected, splits)
    splits.at[ids[1]] = "test"
    inputs["identity"].loc[9, "canonical_service_id"] = "different"
    assert 8 not in _matched_donors(inputs, selected, splits)
    inputs["identity"].loc[9, "canonical_service_id"] = "svc"
    inputs["context"][9, -1, 25] = 0
    assert 8 not in _matched_donors(inputs, selected, splits)


def test_cross_modal_excludes_matched_windows_without_allowed_sources(synthetic):
    inputs, _, _, _ = synthetic
    inputs["context"][8:12, -2:, 25:27] = 0
    report, _ = diagnose(_model("C-CA"), "C-CA", *synthetic, q99=1.0)
    assert report[0]["source_rows"] == report[0]["matched"] == 0
    assert report[0]["mean_absolute_adjustment_change"] == {"all": None, "normal": None}
    assert report[1]["matched"] == 4


@pytest.mark.parametrize("arm", ["D-DLN", "D-free"])
def test_lattice_uses_normal_fit_for_coverage_saturation_and_direction(synthetic, arm):
    report, trajectory = diagnose(_model(arm), arm, *synthetic, q99=1.0)
    assert trajectory is None
    assert report["min_count_step"] == (1.0 if arm == "D-DLN" else -1.0)
    fields = report["fields"]
    cpu = fields["cpu_cores"]
    assert (cpu["pair_rows"], cpu["rows"]) == (8, 8)
    assert list(cpu["normal_fit"]["svc"].values()) == [dict(rows=7, spearman=1.0)]
    leave_one = cpu["leave_one_fit_case"]
    for case, rows in (("fit-a", 3), ("fit-b", 4)):
        [band] = leave_one[case]["svc"].values()
        assert band["rows"] == rows
        assert band["spearman"] == pytest.approx(1.0)
    assert fields["memory_usage_ratio"]["saturation_fraction"] == [0.5, 0.5]
    assert fields["process_count"]["pair_rows"] == 0
    assert fields["process_count"]["saturation_fraction"] is None
    assert fields["process_count"]["normal_fit"] == {}
    json.dumps(report, allow_nan=False)


def test_lattice_rejects_invalid_checkpoint_and_restores_training_mode(synthetic):
    model = _model("D-DLN")
    with torch.no_grad():
        model.correction.vertices[0, 0, 0] = 2.0
    with pytest.raises(ValueError, match="monotonicity"):
        diagnose(model, "D-DLN", *synthetic, q99=1.0)
    assert model.training


def test_diagnostics_handle_absent_local_and_empty_evaluation(synthetic):
    inputs, prepared, main, _ = synthetic
    empty = main.iloc[:0]
    b, trajectory = diagnose(_model("B-KF"), "B-KF", inputs, prepared, empty, None, 1.0)
    assert b["clipped_fraction"] is b["normal_step_fpr"] is None
    assert trajectory.empty and {"sample_id", "filtered_state"} <= set(trajectory.columns)
    c, _ = diagnose(_model("C-CA"), "C-CA", inputs, prepared, empty, None, 1.0)
    assert all(row["rows"] == row["matched"] == 0 for row in c)


def test_diagnostics_reject_conflicting_scores_for_same_sample(synthetic):
    inputs, prepared, main, local = synthetic
    local.loc[0, "score"] = 9.0
    with pytest.raises(ValueError, match="Conflicting.*normal-a"):
        diagnose(_model("B-KF"), "B-KF", inputs, prepared, main, local, 1.0)
