import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from scripts import service_resid_q90 as b_script
from scripts import service_resid_q90_postdiag as script
from src.service.modeling.resid_q90 import excess_loss, fit_q90_reference

ROOT = Path(__file__).resolve().parents[1]
CONSTANT_INDEX = [2, 7, 9, 11]
DEGENERATE_INDEX = [2, 7, 11]
N_FIELDS = 12


def synthetic(seed=0, fit=80, cal=60, test=40):
    """Two services; A0 residuals are halved on fit so the reference is biased low there."""
    rng = np.random.default_rng(seed)
    rows = [
        (f"{name}-{part}-{i:03}", name, part, i)
        for name, scale in (("svc-a", 1.0), ("svc-b", 3.0))
        for part, count in (("fit", fit), ("calibration", cal), ("test", test))
        for i in range(count)
    ]
    sample_id = np.array([row[0] for row in rows])
    service = np.array([row[1] for row in rows])
    split = np.array([row[2] for row in rows])
    order = np.array([row[3] for row in rows])
    scale = np.array([1.0 if row[1] == "svc-a" else 3.0 for row in rows])
    size = len(rows)
    label = np.where(split == "test", (order % 3 == 0).astype(float), 0.0)
    positive = label == 1.0
    case = np.where(
        split != "test",
        "normal_run",
        np.where(
            positive,
            np.where(service == "svc-a", "tt_CPU_preserve_a", "tt_DISKIO_preserve_b"),
            "normal_test",
        ),
    )
    values = rng.normal(size=(size, N_FIELDS)) * scale[:, None] + (order // 10)[:, None]
    values[:, CONSTANT_INDEX] = 0.0
    observed = rng.random((size, N_FIELDS)) > 0.05
    observed[:, CONSTANT_INDEX] = True
    r = (0.5 * values) ** 2 + 0.1 * rng.chisquare(1.0, size=(size, N_FIELDS))
    r[split == "fit"] *= 0.5
    r[:, CONSTANT_INDEX] = 1e-14
    r[positive, 0] = 50.0
    r[positive, 2] = 5.0
    r = np.where(observed, r, 0.0)
    value_loss = r.sum(1) / np.maximum(observed.sum(1), 1)
    availability = rng.uniform(0.05, 0.2, size)
    cache = dict(
        sample_id=sample_id,
        service=service,
        split=split,
        r=r,
        observed=observed,
        availability_loss=availability,
        a0_score=value_loss + availability,
        hidden=rng.normal(size=(size, 32)),
        value_loss=value_loss,
    )
    context = np.zeros((size, 4, 28), dtype=np.float32)
    for index, row in enumerate(rows):
        if row[3] > 0:
            context[index, -1, :N_FIELDS] = values[index - 1]
            context[index, -1, N_FIELDS : 2 * N_FIELDS] = observed[index - 1]
            context[index, -1, -1] = 1.0
    return cache, label, case, values, context


def published(cache, label, case, evaluation=None):
    split = cache["split"]
    reference = fit_q90_reference(cache["r"], cache["observed"], cache["service"], split == "fit")
    excess = excess_loss(cache["r"], cache["observed"], cache["service"], reference)
    calibration = split == "calibration"
    scores = {"A0": cache["a0_score"], "B1": excess + cache["availability_loss"]}
    thresholds = {
        name: float(np.quantile(values[calibration], 0.99, method="linear"))
        for name, values in scores.items()
    }
    evaluation = split == "test" if evaluation is None else evaluation
    return dict(
        reference_state=b_script._reference_state(reference),
        thresholds={name: {"thresholds": {"0.99": value}} for name, value in thresholds.items()},
        excess=excess,
        per_case={
            name: b_script.per_case_table(values, label, case, evaluation, thresholds[name])
            for name, values in scores.items()
        },
    )


def run(cache, label, case, values, context, evaluation=None, published_override=None):
    published_data = published(cache, label, case, evaluation)
    if published_override:
        published_data.update(published_override)
    return script.run_seed(cache, label, case, evaluation, values, context, published_data)


def test_help_is_available():
    result = subprocess.run(
        [sys.executable, "scripts/service_resid_q90_postdiag.py", "--help"],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    for flag in ["--prepared", "--preparation", "--label-bundle", "--b-run-root", "--tag", "--out"]:
        assert flag in result.stdout


def test_existing_output_is_refused_before_any_input_is_read(tmp_path):
    out = tmp_path / "postdiag.json"
    out.write_text("{}")
    with pytest.raises(FileExistsError):
        script.main(
            [
                f"--prepared={tmp_path / 'prepared'}",
                f"--preparation={tmp_path / 'preparation'}",
                f"--label-bundle={tmp_path / 'bundle'}",
                f"--b-run-root={tmp_path / 'runs'}",
                f"--out={out}",
            ]
        )


def test_coverage_counts_observed_positions_at_or_below_the_bound():
    r = np.tile(np.arange(1.0, 11.0), (N_FIELDS, 1)).T
    observed = np.ones_like(r, dtype=bool)
    observed[0, :] = False
    r[0, :] = 1e9
    bounds = np.full_like(r, 9.0)
    result = script.coverage(r, observed, bounds, np.ones(len(r), dtype=bool))
    assert result["windows"] == 10
    assert result["observed_positions"] == 9 * N_FIELDS
    assert result["overall"] == pytest.approx(8 / 9)
    assert set(result["per_field"]) == set(script.FIELDS)
    assert result["per_field"]["cpu_cores"] == pytest.approx(8 / 9)


def test_coverage_is_none_without_observed_positions():
    r = np.zeros((3, N_FIELDS))
    observed = np.zeros_like(r, dtype=bool)
    bounds = np.zeros_like(r)
    result = script.coverage(r, observed, bounds, np.ones(3, dtype=bool))
    assert result["overall"] is None
    assert all(value is None for value in result["per_field"].values())


def test_reference_table_drops_ratio_below_floor_but_keeps_difference():
    r = np.zeros((4, N_FIELDS))
    r[:, 0] = [1.0, 2.0, 3.0, 4.0]
    r[:, 2] = 1e-30
    observed = np.ones_like(r, dtype=bool)
    service = np.array(["svc-a"] * 4)
    reference = fit_q90_reference(r, observed, service, np.ones(4, dtype=bool))
    table = script.reference_table(r, observed, service, reference, np.ones(4, dtype=bool))
    entry = table["by_service"]["svc-a"]
    assert entry["calibration_q90"][0] == pytest.approx(np.quantile(r[:, 0], 0.9))
    assert entry["ratio"][0] == pytest.approx(
        reference.q90["svc-a"][0] / entry["calibration_q90"][0]
    )
    assert entry["below_floor"][0] is False
    assert entry["ratio"][2] is None
    assert entry["below_floor"][2] is True
    assert entry["diff"][2] == pytest.approx(1e-30 - reference.q90["svc-a"][2])
    assert table["by_field"]["process_count"]["services_with_ratio"] == 0
    assert table["by_field"]["process_count"]["services_below_floor"] == 1
    assert table["by_field"]["cpu_cores"]["services_with_ratio"] == 1


def test_rank_within_is_the_fraction_strictly_below():
    reference = np.array([1.0, 2.0, 3.0, 4.0])
    ranks = script.rank_within(np.array([1.0, 2.5, 4.0, 9.0]), reference)
    np.testing.assert_allclose(ranks, [0.0, 0.5, 0.75, 1.0])


def test_control_reference_separates_split_shift_from_in_sample_fit():
    size = 40
    values = np.zeros((2 * size, N_FIELDS))
    fit_values = np.tile(np.linspace(-1.0, 1.0, size), (N_FIELDS, 1)).T
    values[:size] = fit_values
    values[size:] = 5.0 * fit_values
    observed = np.ones_like(values, dtype=bool)
    service = np.array(["svc-a"] * (2 * size))
    rows_fit = np.arange(2 * size) < size
    rows_cal = ~rows_fit
    context = np.zeros((2 * size, 4, 28), dtype=np.float32)
    context[1:, -1, :N_FIELDS] = values[:-1]
    context[1:, -1, N_FIELDS : 2 * N_FIELDS] = 1.0
    context[1:, -1, -1] = 1.0
    context[size, -1, -1] = 0.0
    result = script.control_reference(
        values, observed, context, service, rows_fit, rows_cal, ("svc-a",)
    )
    entry = result["cpu_cores"]
    assert entry["median_predictor"]["median_ratio"] == pytest.approx(1 / 25)
    assert entry["persistence_predictor"]["median_ratio"] == pytest.approx(1 / 25)
    assert entry["median_level_shift"] == pytest.approx(0.0)
    assert entry["median_iqr_ratio"] == pytest.approx(5.0)


def test_control_reference_ratio_is_one_for_identical_splits():
    size = 40
    fit_values = np.tile(np.linspace(-1.0, 1.0, size), (N_FIELDS, 1)).T
    values = np.concatenate([fit_values, fit_values])
    observed = np.ones_like(values, dtype=bool)
    service = np.array(["svc-a"] * (2 * size))
    rows_fit = np.arange(2 * size) < size
    context = np.zeros((2 * size, 4, 28), dtype=np.float32)
    result = script.control_reference(
        values, observed, context, service, rows_fit, ~rows_fit, ("svc-a",)
    )
    entry = result["cpu_cores"]
    assert entry["median_predictor"]["median_ratio"] == pytest.approx(1.0)
    assert entry["persistence_predictor"]["services"] == 0
    assert entry["median_iqr_ratio"] == pytest.approx(1.0)


def test_preserve_exceedance_can_be_read_without_degenerate_fields():
    cache, label, case, values, context = synthetic()
    positive = label == 1.0
    cache["r"][positive] = 0.0
    cache["r"][positive, 2] = 5.0
    out = run(cache, label, case, values, context)
    cpu = out["preserve"]["CPU_preserve"]
    assert cpu["any_field_exceed_rate"] == 1.0
    assert cpu["any_field_exceed_rate_excluding_degenerate"] == 0.0
    assert cpu["any_field_exceed_rate_excluding_constant"] == 0.0
    assert cpu["field_exceed_rate"]["process_count"] == 1.0
    assert cpu["field_exceed_rate"]["error_rate"] == 0.0


def test_single_field_table_thresholds_each_field_on_its_own_calibration_q99():
    cache, label, case, values, context = synthetic()
    out = run(cache, label, case, values, context)
    table = out["single_field"]
    assert set(table) == set(script.FIELDS)
    assert table["process_count"]["CPU_preserve_recall"] == 1.0
    assert table["process_count"]["DISKIO_preserve_recall"] == 1.0
    assert table["error_rate"]["CPU_preserve_recall"] == 0.0
    assert table["process_count"]["test_normal_false_alarms"] == 0
    for entry in table.values():
        assert entry["threshold"] >= 0.0


def test_run_seed_reproduces_published_reference_excess_and_thresholds():
    cache, label, case, values, context = synthetic()
    out = run(cache, label, case, values, context)
    assert out["windows"] == {"fit": 160, "calibration": 120, "test": 80}
    reference = fit_q90_reference(
        cache["r"], cache["observed"], cache["service"], cache["split"] == "fit"
    )
    expected = (
        excess_loss(cache["r"], cache["observed"], cache["service"], reference)
        + cache["availability_loss"]
    )
    assert out["thresholds"]["B1"] == pytest.approx(
        np.quantile(expected[cache["split"] == "calibration"], 0.99)
    )
    json.dumps(out, allow_nan=False)
    assert set(out["coverage"]) == {"fit", "calibration", "calibration_by_service"}
    assert 0.0 <= out["coverage"]["fit"]["overall"] <= 1.0
    assert set(out["reference_table"]) == {"by_service", "by_field"}
    assert set(out["shape_ratios"]) == set(script.FIELDS)
    assert set(out["control_reference"]) == set(script.FIELDS)
    assert set(out["preserve"]) == set(script.PRESERVE_CASES)
    assert set(out["excess_by_group"]) == {
        "calibration_normal",
        "test_normal",
        "test_positive_other",
        "preserve_positive",
    }


def test_run_seed_rejects_tampered_published_excess():
    cache, label, case, values, context = synthetic()
    bad = published(cache, label, case)["excess"] + 1e-6
    with pytest.raises(ValueError, match="excess"):
        run(cache, label, case, values, context, published_override={"excess": bad})


def test_run_seed_rejects_tampered_published_threshold():
    cache, label, case, values, context = synthetic()
    data = published(cache, label, case)
    data["thresholds"]["B1"]["thresholds"]["0.99"] += 1e-3
    with pytest.raises(ValueError, match="threshold"):
        script.run_seed(cache, label, case, None, values, context, data)


def test_run_seed_rejects_tampered_published_reference():
    cache, label, case, values, context = synthetic()
    data = published(cache, label, case)
    data["reference_state"]["q90"]["svc-a"][0] *= 1.01
    with pytest.raises(ValueError, match="reference"):
        script.run_seed(cache, label, case, None, values, context, data)


def test_run_seed_rejects_tampered_published_per_case_recall():
    cache, label, case, values, context = synthetic()
    data = published(cache, label, case)
    key = next(k for k in data["per_case"]["B1"] if "CPU_preserve" in k)
    data["per_case"]["B1"][key]["recall"] = 0.123456
    with pytest.raises(ValueError, match="per-case"):
        script.run_seed(cache, label, case, None, values, context, data)


def test_labels_never_change_reference_coverage_or_thresholds():
    cache, label, case, values, context = synthetic()
    base = run(cache, label, case, values, context)
    flipped = label.copy()
    flipped[cache["split"] == "test"] = 1.0 - flipped[cache["split"] == "test"]
    other = run(cache, flipped, case, values, context)
    assert other["thresholds"] == base["thresholds"]
    assert other["coverage"] == base["coverage"]
    assert other["reference_table"] == base["reference_table"]
    assert other["control_reference"] == base["control_reference"]
    assert other["excess_by_group"] != base["excess_by_group"]


def test_inputs_must_align_with_the_cache():
    cache, label, case, values, context = synthetic()
    with pytest.raises(ValueError, match="values"):
        run(cache, label, case, values[:-1], context)
    with pytest.raises(ValueError, match="context"):
        run(cache, label, case, values, context[:, :, :-1])


def test_evaluation_must_select_test_windows_only():
    cache, label, case, values, context = synthetic()
    evaluation = cache["split"] != "fit"
    with pytest.raises(ValueError, match="test"):
        run(cache, label, case, values, context, evaluation=evaluation)


def test_cross_seed_table_has_one_row_per_field_and_seed():
    cache, label, case, values, context = synthetic()
    seeds = {str(seed): run(cache, label, case, values, context) for seed in (1, 2)}
    table = script.cross_seed(seeds)
    assert set(table) == {
        "calibration_coverage",
        "median_ratio",
        "median_predictor_ratio",
        "persistence_predictor_ratio",
    }
    for block in table.values():
        assert set(block) == set(script.FIELDS)
        for row in block.values():
            assert set(row) == {"1", "2"}


def test_synthetic_cache_passes_the_b_arm_verifier():
    cache, _, _, _, _ = synthetic()
    b_script.verify_cache(copy.deepcopy(cache))
