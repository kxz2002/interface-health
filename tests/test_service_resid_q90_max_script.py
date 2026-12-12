import copy
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts import service_resid_q90_max as script
from src.service.modeling.resid_q90 import fit_q90_reference
from tests.test_service_resid_q90_script import synthetic_cache

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (1, 2, 42)


def test_score_arms_m1_is_max_excess_plus_availability():
    cache, label, case = synthetic_cache(0)
    evaluation = np.asarray(cache["split"]) == "test"
    core = script.score_arms(cache, label, case, evaluation)
    fit = np.asarray(cache["split"]) == "fit"
    reference = fit_q90_reference(cache["r"], cache["observed"], cache["service"], fit)
    bounds = np.stack([reference.q90[name] for name in cache["service"].tolist()])
    excess = np.where(cache["observed"], np.maximum(cache["r"] - bounds, 0.0), 0.0)
    expected = excess.max(1) + cache["availability_loss"]
    assert np.allclose(core["scores"]["M1"], expected, rtol=0, atol=1e-12)


def test_score_arms_shares_reference_and_calibration_threshold_with_b1():
    cache, label, case = synthetic_cache(1)
    evaluation = np.asarray(cache["split"]) == "test"
    core = script.score_arms(cache, label, case, evaluation)
    calibration = np.asarray(cache["split"]) == "calibration"
    assert np.allclose(core["scores"]["A0"], cache["a0_score"])
    assert (core["max_excess"] >= core["excess"] - 1e-12).all()
    for arm, values in core["scores"].items():
        expected = np.quantile(values[calibration], 0.99, method="linear")
        assert core["thresholds"][arm] == pytest.approx(expected, abs=1e-12)


def test_preserve_recalls_counts_only_evaluation_positives():
    scores = np.array([1.0, 2.0, 3.0, 4.0, 9.0])
    label = np.array([1.0, 1.0, 1.0, 0.0, 1.0])
    case = np.array(
        ["x_CPU_preserve", "x_CPU_preserve", "y_DISKIO_preserve", "n", "x_CPU_preserve"]
    )
    evaluation = np.array([True, True, True, True, False])
    out = script.preserve_recalls(scores, 1.5, label, case, evaluation)
    assert out["CPU_preserve"] == dict(hits=1, positives=2, recall=0.5)
    assert out["DISKIO_preserve"] == dict(hits=1, positives=1, recall=1.0)


def test_preserve_recalls_rejects_missing_case():
    scores, label = np.ones(2), np.array([1.0, 0.0])
    with pytest.raises(ValueError, match="preserve"):
        script.preserve_recalls(scores, 0.5, label, np.array(["a", "b"]), np.ones(2, dtype=bool))


def test_argmax_field_counts_separates_all_zero_rows():
    matrix = np.zeros((3, 12))
    matrix[0, script.FIELDS.index("process_count")] = 1.0
    matrix[2, script.FIELDS.index("observation_count")] = 2.0
    out = script.argmax_field_counts(matrix, np.ones(3, dtype=bool))
    assert out["counts"]["process_count"] == 1
    assert out["counts"]["observation_count"] == 1
    assert out["counts"]["cpu_cores"] == 0
    assert out["counts"]["none"] == 1
    assert out["constant_fields_share"] == 0.5
    assert out["count_fields_share"] == 0.5


def test_argmax_field_counts_without_any_driver_has_no_share():
    out = script.argmax_field_counts(np.zeros((2, 12)), np.ones(2, dtype=bool))
    assert out["counts"]["none"] == 2
    assert out["constant_fields_share"] is None and out["count_fields_share"] is None


def test_argmax_field_counts_on_empty_selection():
    out = script.argmax_field_counts(np.zeros((2, 12)), np.zeros(2, dtype=bool))
    assert out["windows"] == 0 and out["counts"]["none"] == 0


def test_case_window_changes_splits_gains_and_losses_per_case():
    new = np.array([True, True, True, False, False, True])
    old = np.array([False, True, False, True, True, True])
    label = np.array([1.0, 1.0, 0.0, 1.0, 0.0, 0.0])
    case = np.array(["c1", "c1", "c1", "c2", "c2", "c2"])
    ids = np.array([f"s{i}" for i in range(6)])
    out = script.case_window_changes(new, old, label, case, np.ones(6, dtype=bool), ids)
    assert out["c1"]["new_detections"]["sample_ids"] == ["s0"]
    assert out["c1"]["new_false_alarms"]["sample_ids"] == ["s2"]
    assert out["c1"]["lost_detections"]["count"] == 0
    assert out["c2"]["lost_detections"]["sample_ids"] == ["s3"]
    assert out["c2"]["dropped_false_alarms"]["sample_ids"] == ["s4"]
    assert out["c2"]["new_false_alarms"]["count"] == 0


def test_availability_share_of_top_calibration_windows():
    score = np.arange(1.0, 101.0)
    availability = np.full(100, 10.0)
    out = script.availability_share(score, availability, np.ones(100, dtype=bool))
    assert out["windows"] == 1
    assert out["share"] == pytest.approx(0.1)


def test_false_alarm_overlap_counts_normal_evaluation_windows_only():
    ids = np.array(list("abcdef"))
    label = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    evaluation = np.array([True, True, True, True, True, False])
    alerts = {
        "M1": np.array([True, True, False, False, True, True]),
        "B1": np.array([True, False, True, False, True, True]),
        "A0": np.zeros(6, dtype=bool),
    }
    out = script.false_alarm_overlap(alerts, label, evaluation, ids)
    assert (out["M1"], out["B1"], out["A0"]) == (2, 2, 0)
    assert out["M1_vs_B1"] == dict(both=1, m1_only=["b"], other_only=["c"])
    assert out["M1_vs_A0"] == dict(both=0, m1_only=["a", "b"], other_only=[])


def test_alarm_rate_by_observed_groups_full_and_partial_windows():
    observed = np.ones((4, 12), dtype=bool)
    observed[2:, 0] = False
    scores = {"X": np.array([1.0, 2.0, 3.0, 4.0])}
    out = script.alarm_rate_by_observed(scores, {"X": 1.5}, observed, {"g": np.ones(4, dtype=bool)})
    entry = out["g"]["X"]
    assert entry["n_obs_full"] == dict(windows=2, alerts=1, rate=0.5)
    assert entry["n_obs_partial"] == dict(windows=2, alerts=2, rate=1.0)
    assert entry["by_n_obs"]["11"]["windows"] == 2


def gate_fixture():
    def seed_entry():
        return dict(
            headline={
                arm: dict(ap=0.5, auroc=0.9, q99_false_alarms=fa)
                for arm, fa in (("A0", 10), ("B1", 8), ("M1", 12))
            },
            preserve_recall={
                arm: {
                    "CPU_preserve": dict(recall=recall),
                    "DISKIO_preserve": dict(recall=recall),
                }
                for arm, recall in (("A0", 0.1), ("B1", 0.2), ("M1", 0.5))
            },
            per_case_q99={
                arm: {
                    name: dict(recall=0.8)
                    for name in (
                        "tt_CPU_preserve",
                        "tt_TRANSACTION_x",
                        "tt_HTTPABORT_x",
                        "tt_other",
                    )
                }
                for arm in script.ARMS
            },
        )

    return {seed: seed_entry() for seed in SEEDS}


def test_gate_passes_on_clean_fixture():
    out = script.evaluate_gate(gate_fixture())
    assert out["passed"] and out["failed_criteria"] == []
    assert set(out["details"]["guard.other_cases"]["reported"]) == {
        "tt_TRANSACTION_x",
        "tt_HTTPABORT_x",
    }


def test_gate_needs_the_three_frozen_seeds():
    fixture = gate_fixture()
    del fixture[42]
    with pytest.raises(ValueError, match="seeds"):
        script.evaluate_gate(fixture)


def _failed(mutate):
    fixture = gate_fixture()
    mutate(fixture)
    return script.evaluate_gate(fixture)["failed_criteria"]


def test_gate_recall_tie_with_a0_fails():
    def mutate(f):
        f[2]["preserve_recall"]["M1"]["CPU_preserve"]["recall"] = 0.1
        f[2]["preserve_recall"]["B1"]["CPU_preserve"]["recall"] = 0.0

    assert _failed(mutate) == ["vs_a0.preserve_recall"]


def test_gate_recall_tie_with_b1_fails():
    def mutate(f):
        f[42]["preserve_recall"]["B1"]["DISKIO_preserve"]["recall"] = 0.5

    assert _failed(mutate) == ["vs_b1.preserve_recall"]


def test_gate_false_alarm_limit_is_inclusive_at_1_25x():
    def at_limit(f):
        f[1]["headline"]["A0"]["q99_false_alarms"] = 8
        f[1]["headline"]["M1"]["q99_false_alarms"] = 10

    def over(f):
        f[1]["headline"]["M1"]["q99_false_alarms"] = 13

    assert _failed(at_limit) == []
    assert _failed(over) == ["vs_a0.false_alarms"]


def test_gate_mean_ap_drop_over_limit_fails_both_baselines():
    def mutate(f):
        for seed in f:
            f[seed]["headline"]["M1"]["ap"] = 0.48

    assert _failed(mutate) == ["vs_a0.redline", "vs_b1.redline"]


def test_gate_single_seed_ap_drop_over_limit_fails_even_if_mean_ok():
    def mutate(f):
        f[1]["headline"]["M1"]["ap"] = 0.47

    assert _failed(mutate) == ["vs_a0.redline", "vs_b1.redline"]
    details = script.evaluate_gate({**gate_fixture(), 1: _with_ap(0.47)})["details"]
    assert details["vs_a0.redline"]["ap_mean_drop"] <= script.AP_MEAN_DROP + script.EPS


def _with_ap(value):
    entry = copy.deepcopy(gate_fixture()[1])
    entry["headline"]["M1"]["ap"] = value
    return entry


def test_gate_auroc_mean_drop_over_limit_fails():
    def mutate(f):
        for seed in f:
            f[seed]["headline"]["M1"]["auroc"] = 0.896

    assert _failed(mutate) == ["vs_a0.redline", "vs_b1.redline"]


def test_gate_ap_improvement_is_not_a_drop():
    def mutate(f):
        for seed in f:
            f[seed]["headline"]["M1"]["ap"] = 0.9

    assert _failed(mutate) == []


def test_gate_other_case_guard_boundary_and_preserve_exemption():
    def at_limit(f):
        for seed in f:
            f[seed]["per_case_q99"]["M1"]["tt_other"]["recall"] = 0.7

    def over(f):
        for seed in f:
            f[seed]["per_case_q99"]["M1"]["tt_TRANSACTION_x"]["recall"] = 0.6

    def preserve_only(f):
        for seed in f:
            f[seed]["per_case_q99"]["M1"]["tt_CPU_preserve"]["recall"] = 0.0

    assert _failed(at_limit) == []
    assert _failed(over) == ["guard.other_cases"]
    assert _failed(preserve_only) == []


def test_gate_guard_skips_cases_without_positives():
    def mutate(f):
        for seed in f:
            for arm in script.ARMS:
                f[seed]["per_case_q99"][arm]["tt_other"]["recall"] = None

    assert _failed(mutate) == []


def test_parse_runs_accepts_exactly_the_frozen_seeds():
    runs = script._parse_runs(["1=/a", "2=/b", "42=/c"])
    assert runs == {1: Path("/a"), 2: Path("/b"), 42: Path("/c")}


@pytest.mark.parametrize(
    "entries",
    [
        ["1=/a", "2=/b"],
        ["1=/a", "1=/b", "42=/c"],
        ["/a", "2=/b", "42=/c"],
        ["1=/a", "2=/b", "7=/c"],
    ],
)
def test_parse_runs_rejects_bad_input(entries):
    with pytest.raises(ValueError, match="b-run"):
        script._parse_runs(entries)


def test_close_uses_tolerance_and_requires_same_keys():
    assert script._close({"a": [1.0, None]}, {"a": [1.0 + 1e-14, None]})
    assert not script._close({"a": 1.0}, {"a": 1.1})
    assert not script._close({"a": 1.0}, {"b": 1.0})
    assert not script._close([1.0], [1.0, 2.0])


def _argv(tmp_path, output, runs=("1=a", "2=b", "42=c")):
    return [
        *[f"--{name}={tmp_path / name}" for name in ("prepared", "preparation", "label-bundle")],
        f"--output={output}",
        *[f"--b-run={entry}" for entry in runs],
    ]


def test_existing_output_directory_raises_before_any_input_is_read(tmp_path):
    output = tmp_path / "out"
    output.mkdir()
    with pytest.raises(FileExistsError):
        script.main(_argv(tmp_path, output))


def test_missing_seed_run_raises_before_any_input_is_read(tmp_path):
    with pytest.raises(ValueError, match="b-run"):
        script.main(_argv(tmp_path, tmp_path / "out", runs=("1=a", "2=b")))
    assert not (tmp_path / "out").exists()


def test_help_runs_as_a_script():
    result = subprocess.run(
        [sys.executable, "scripts/service_resid_q90_max.py", "--help"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert "--b-run" in result.stdout
