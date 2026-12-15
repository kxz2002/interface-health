import itertools
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from scripts import service_a_temporal
from scripts.service_a_temporal import _overall_status, _summary_delta_validity, run_synthetic_gate
from src.service.modeling.a_temporal import SUMMARY_WIDTH, ATemporalPredictor, temporal_summary


def _context():
    context = torch.zeros((1, 4, 28), dtype=torch.float32)
    context[0, :, :2] = torch.tensor([[1.0, 2.0], [2.0, 5.0], [4.0, 9.0], [8.0, 14.0]])
    context[0, :, 12:14] = 1
    context[0, :, 24:27] = 1
    context[0, :, 27] = 1
    return context


def test_temporal_summary_has_frozen_width_and_recent_delta():
    summary = temporal_summary(_context())
    assert summary.shape == (1, SUMMARY_WIDTH)
    assert summary[0, 0].item() == 8
    assert summary[0, 1].item() == 14
    assert summary[0, 12].item() == 4
    assert summary[0, 13].item() == 5


def test_unordered_summary_is_invariant_to_all_history_permutations():
    context = _context()
    expected = temporal_summary(context, "unordered")
    for permutation in itertools.permutations(range(4)):
        actual = temporal_summary(context[:, permutation], "unordered")
        assert torch.equal(expected, actual)


def test_temporal_summary_is_order_sensitive_and_no_delta_is_zero():
    context = _context()
    assert not torch.equal(temporal_summary(context), temporal_summary(context.flip(1)))
    no_delta = temporal_summary(context, "no_delta")
    assert torch.count_nonzero(no_delta[:, 12:24]).item() == 0


def test_missing_history_produces_zero_correction():
    model = ATemporalPredictor()
    empty = torch.zeros((2, 4, 28))
    correction = model.correction(empty)
    assert torch.count_nonzero(correction).item() == 0


def test_full_and_off_are_equal_before_nonzero_correction_training():
    model = ATemporalPredictor()
    context = _context()
    prior = torch.tensor([[0.1, -0.2, 0.3]])
    full = model(context, prior, "full")
    off = model(context, prior, "off")
    assert torch.equal(full[0], off[0])
    assert torch.equal(full[1], off[1])


def test_prior_logits_are_added_once_and_off_does_not_call_branch(monkeypatch):
    model = ATemporalPredictor()
    context = _context()
    prior = torch.tensor([[0.1, -0.2, 0.3]])
    calls = []
    original = model.correction.forward

    def tracked(value):
        calls.append(True)
        return original(value)

    monkeypatch.setattr(model.correction, "forward", tracked)
    values, logits = model(context, prior, "off")
    _, backbone_logits = model.backbone(context, prior)
    assert torch.equal(logits, backbone_logits)
    assert not calls
    _, full_logits = model(context, prior, "full")
    assert len(calls) == 1
    assert torch.equal(full_logits, backbone_logits)


def test_synthetic_gate_passes_without_gpu():
    report = run_synthetic_gate()
    assert report["status"] == "pass"
    assert report["device"] == "cpu"


def test_overall_status_cannot_pass_without_a_passing_real_gate():
    synthetic = {"status": "pass"}
    assert _overall_status(synthetic, {"status": "not_run"}) == "not_run"
    assert _overall_status(synthetic, {"status": "fail"}) == "fail"
    assert _overall_status(synthetic, {"status": "pass"}) == "not_run"
    assert (
        _overall_status(
            synthetic,
            {"status": "pass", "unordered_control": {"status": "not_run"}},
        )
        == "not_run"
    )
    assert (
        _overall_status(
            synthetic,
            {"status": "pass", "unordered_control": {"status": "pass"}},
        )
        == "pass"
    )
    assert _overall_status({"status": "fail"}, {"status": "pass"}) == "fail"


def test_zero_change_rows_still_count_as_valid_delta_coverage():
    context = torch.zeros((3, 4, 28), dtype=torch.float32)
    context[0, [0, 2], 12] = 1
    context[0, [0, 2], 27] = 1
    context[1, :2, 12] = 1
    context[1, 1, 27] = 1
    context[2, 0, [12, 27]] = 1
    context[2, 1, [13, 27]] = 1
    validity = _summary_delta_validity(context)
    assert validity.nonzero().tolist() == [[0, 0]]
    assert not temporal_summary(context)[:, 12:24].any()


@pytest.mark.parametrize("prepared_status", [None, "fail", "not_run"])
def test_gate_exit_code_and_report_follow_real_status(tmp_path, monkeypatch, prepared_status):
    monkeypatch.setattr(service_a_temporal, "CONFIG_DIR", tmp_path)
    (tmp_path / "m0_protocol.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(service_a_temporal, "run_synthetic_gate", lambda: {"status": "pass"})
    output = tmp_path / "gate.json"
    args = ["gate", "--output", str(output)]
    if prepared_status is not None:
        args += ["--prepared", "mock-prepared"]
        monkeypatch.setattr(
            service_a_temporal, "_normal_fit_gate", lambda _: {"status": prepared_status}
        )
    assert service_a_temporal.main(args) == 2
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["status"] == report["normal_fit"]["status"] == (prepared_status or "not_run")


@pytest.mark.parametrize("target, status", [(4.0, "not_run"), (-1.0, "fail")])
def test_reverse_diagnostic_cannot_replace_unordered_control(monkeypatch, target, status):
    cases = [f"normal-{i}" for i in range(3) for _ in range(100)]
    ids = [f"sample-{i:03d}" for i in range(len(cases))]
    context = torch.zeros((len(ids), 4, 28))
    context[:, :, 0] = torch.arange(4)
    context[:, :, [12, 27]] = 1
    # Exactly 80% have two observed history values, including rows with zero delta.
    context[::5, :3, 12] = 0
    context[1::5, :, 0] = 1
    values = torch.full((len(ids), 12), target)
    observed = torch.zeros_like(values, dtype=torch.bool)
    observed[:, 0] = True
    prepared = SimpleNamespace(lists=SimpleNamespace(fit=ids))
    monkeypatch.setattr(service_a_temporal, "read_prepared", lambda _: (None, prepared, None))
    monkeypatch.setattr(
        service_a_temporal,
        "temporal_inputs",
        lambda *args, **kwargs: {
            "ids": ids,
            "identity": pd.DataFrame({"sample_id": ids, "case_id": cases}),
            "history_ids": {sample_id: [] for sample_id in ids},
            "context": context,
            "values": values,
            "observed": observed,
        },
    )
    report = service_a_temporal._normal_fit_gate(Path("mock-prepared"))
    assert report["status"] == status
    assert report["unordered_control"]["status"] == "not_run"
    assert all(fold["summary_coverage"] == 0.8 for fold in report["folds"])
    assert report["reverse_order_diagnostic_signal_folds"] == (3 if target == 4.0 else 0)


@pytest.mark.parametrize("mode", ["bad", "temporal"])
def test_invalid_mode_is_explicit(mode):
    if mode == "temporal":
        return
    with pytest.raises(ValueError, match="summary mode"):
        temporal_summary(_context(), mode)
