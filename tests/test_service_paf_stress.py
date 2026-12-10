import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.service.labeling.evaluation import evaluation_table
from src.service.modeling.data import SampleLists
from src.service.modeling.paf_stress import (
    apply_masking,
    mask_seed,
    run_missing_stress,
    v3_evaluator,
)
from tests.test_service_model_baselines import hashed

MODALITY_DIMS = [slice(0, 3), slice(3, 8), slice(8, 12)]


def make_inputs(n=400, seed=0):
    rng = np.random.default_rng(seed)
    observed = rng.random((n, 12)) < 0.8
    log = rng.random(n) < 0.7
    observed[:, 8:12] &= log[:, None]
    availability = np.stack([observed[:, 0:3].any(1), observed[:, 3:8].any(1), log], axis=1).astype(
        np.float32
    )
    values = np.where(observed, rng.normal(size=(n, 12)), 0.0).astype(np.float32)
    context = np.zeros((n, 4, 28), dtype=np.float32)
    for lag in range(4):
        h_obs = rng.random((n, 12)) < 0.8
        h_log = rng.random(n) < 0.7
        h_obs[:, 8:12] &= h_log[:, None]
        h_av = np.stack([h_obs[:, 0:3].any(1), h_obs[:, 3:8].any(1), h_log], 1)
        context[:, lag, :12] = np.where(h_obs, rng.normal(size=(n, 12)), 0.0)
        context[:, lag, 12:24] = h_obs
        context[:, lag, 24:27] = h_av
        context[:, lag, 27] = 1.0
    ids = [f"s{i:04d}" for i in range(n)]
    identity = pd.DataFrame(
        dict(
            sample_id=ids,
            case_id=[f"case{i % 5}" for i in range(n)],
            canonical_service_id=[f"svc{i % 3}" for i in range(n)],
            window_start_ms=[1_000_000 + 15000 * i for i in range(n)],
        )
    )
    return dict(
        ids=ids,
        identity=identity,
        context=context,
        values=values,
        observed=observed,
        availability=availability,
        features=np.concatenate([values, observed.astype(np.float32), availability], axis=1),
        prior_logits=rng.normal(size=(n, 3)).astype(np.float32),
    )


def permute(inputs, order):
    out = dict(inputs)
    for name in ["context", "values", "observed", "availability", "features", "prior_logits"]:
        out[name] = inputs[name][order]
    out["ids"] = [inputs["ids"][i] for i in order]
    out["identity"] = inputs["identity"].iloc[order].reset_index(drop=True)
    return out


def assert_consistent(masked):
    assert not masked["values"][~masked["observed"]].any()
    for j, dims in enumerate(MODALITY_DIMS):
        if j < 2:
            assert np.array_equal(
                masked["availability"][:, j] > 0, masked["observed"][:, dims].any(1)
            )
        else:
            assert not masked["observed"][masked["availability"][:, 2] == 0][:, dims].any()
    np.testing.assert_array_equal(
        masked["features"],
        np.concatenate(
            [masked["values"], masked["observed"].astype(np.float32), masked["availability"]],
            axis=1,
        ),
    )


def test_seed_depends_on_key_fraction_mode_only():
    base = mask_seed("c", "s", 15000, 0.5, "modality", 0)
    assert base == mask_seed("c", "s", 15000, 0.5, "modality", 0)
    others = [
        mask_seed("c2", "s", 15000, 0.5, "modality", 0),
        mask_seed("c", "s2", 15000, 0.5, "modality", 0),
        mask_seed("c", "s", 30000, 0.5, "modality", 0),
        mask_seed("c", "s", 15000, 0.25, "modality", 0),
        mask_seed("c", "s", 15000, 0.5, "dimension", 0),
        mask_seed("c", "s", 15000, 0.5, "modality", 1),
    ]
    assert len({base, *others}) == 7


@pytest.mark.parametrize("mode", ["modality", "dimension", "history"])
def test_masking_is_independent_of_row_order_and_repeatable(mode):
    inputs = make_inputs()
    first, _ = apply_masking(inputs, 0.5, mode, seed=0)
    again, _ = apply_masking(inputs, 0.5, mode, seed=0)
    order = np.random.default_rng(3).permutation(len(inputs["ids"]))
    shuffled, _ = apply_masking(permute(inputs, order), 0.5, mode, seed=0)
    for name in ["values", "observed", "availability", "context"]:
        np.testing.assert_array_equal(first[name], again[name])
        np.testing.assert_array_equal(first[name][order], shuffled[name])


@pytest.mark.parametrize("mode", ["modality", "dimension"])
def test_current_window_masking_keeps_a_m_x_consistent(mode):
    inputs = make_inputs()
    masked, report = apply_masking(inputs, 0.5, mode, seed=0)
    assert_consistent(masked)
    assert (masked["observed"] <= inputs["observed"]).all()
    np.testing.assert_array_equal(masked["context"], inputs["context"])
    assert report["masked"] > 0


def test_modality_mode_zeroes_whole_modality():
    inputs = make_inputs()
    masked, _ = apply_masking(inputs, 0.5, "modality", seed=0)
    dropped = (inputs["availability"] == 1) & (masked["availability"] == 0)
    assert dropped.any()
    for j, dims in enumerate(MODALITY_DIMS):
        rows = dropped[:, j]
        assert not masked["observed"][rows][:, dims].any()
        kept = ~rows
        np.testing.assert_array_equal(
            masked["observed"][kept][:, dims], inputs["observed"][kept][:, dims]
        )


def test_dimension_mode_recomputes_availability_only_when_modality_emptied():
    inputs = make_inputs()
    masked, _ = apply_masking(inputs, 0.5, "dimension", seed=0)
    emptied = (inputs["availability"] == 1) & (masked["availability"] == 0)
    assert emptied.any()
    for j, dims in enumerate(MODALITY_DIMS):
        assert not masked["observed"][emptied[:, j]][:, dims].any()


def test_log_availability_without_observed_stats_survives_zero_fraction():
    inputs = make_inputs()
    inputs["observed"][:, 8:12] = False
    inputs["values"][:, 8:12] = 0
    inputs["availability"][:, 2] = 1.0
    inputs["features"] = np.concatenate(
        [inputs["values"], inputs["observed"].astype(np.float32), inputs["availability"]], axis=1
    )
    masked, report = apply_masking(inputs, 0.0, "dimension", seed=0)
    np.testing.assert_array_equal(masked["availability"], inputs["availability"])
    assert report["masked"] == 0


@pytest.mark.parametrize("mode", ["modality", "dimension", "history"])
def test_prior_identity_and_ids_never_change(mode):
    inputs = make_inputs()
    masked, _ = apply_masking(inputs, 0.75, mode, seed=0)
    np.testing.assert_array_equal(masked["prior_logits"], inputs["prior_logits"])
    assert masked["ids"] == inputs["ids"]
    pd.testing.assert_frame_equal(masked["identity"], inputs["identity"])


def test_inputs_are_not_mutated():
    inputs = make_inputs()
    snapshot = {k: v.copy() for k, v in inputs.items() if isinstance(v, np.ndarray)}
    for mode in ["modality", "dimension", "history"]:
        apply_masking(inputs, 0.75, mode, seed=0)
    for name, value in snapshot.items():
        np.testing.assert_array_equal(inputs[name], value)


def test_history_mode_touches_context_only_and_keeps_validity_bit():
    inputs = make_inputs()
    masked, report = apply_masking(inputs, 0.5, "history", seed=0)
    for name in ["values", "observed", "availability", "features"]:
        np.testing.assert_array_equal(masked[name], inputs[name])
    np.testing.assert_array_equal(masked["context"][..., 27], inputs["context"][..., 27])
    assert (masked["context"][..., 12:24] <= inputs["context"][..., 12:24]).all()
    ctx_obs = masked["context"][..., 12:24]
    assert not masked["context"][..., :12][ctx_obs == 0].any()
    assert report["masked"] > 0


@pytest.mark.parametrize("mode", ["modality", "dimension", "history"])
def test_zero_fraction_is_identity(mode):
    inputs = make_inputs()
    masked, report = apply_masking(inputs, 0.0, mode, seed=0)
    for name in ["values", "observed", "availability", "context"]:
        np.testing.assert_array_equal(masked[name], inputs[name])
    assert report["masked"] == 0 and report["actual_fraction"] == 0.0


@pytest.mark.parametrize("mode", ["modality", "dimension", "history"])
@pytest.mark.parametrize("fraction", [0.25, 0.5, 0.75])
def test_actual_fraction_close_to_requested(mode, fraction):
    inputs = make_inputs(n=4000)
    _, report = apply_masking(inputs, fraction, mode, seed=0)
    assert report["actual_fraction"] == pytest.approx(fraction, abs=0.02)
    assert report["masked"] / report["eligible"] == report["actual_fraction"]


def test_invalid_arguments_are_rejected():
    inputs = make_inputs(n=5)
    with pytest.raises(ValueError, match="mode"):
        apply_masking(inputs, 0.5, "bogus", seed=0)
    with pytest.raises(ValueError, match="fraction"):
        apply_masking(inputs, 1.5, "modality", seed=0)
    bad = dict(inputs, identity=inputs["identity"].iloc[::-1].reset_index(drop=True))
    with pytest.raises(ValueError, match="identity"):
        apply_masking(bad, 0.5, "modality", seed=0)


def stub_scorer(inputs, ids):
    index = {sid: i for i, sid in enumerate(inputs["ids"])}
    rows = [index[sid] for sid in sorted(ids)]
    # score grows with the number of missing dimensions, so masking shifts the scale
    score = (~inputs["observed"][rows]).sum(1) + inputs["values"][rows, 0] ** 2
    return pd.DataFrame(dict(sample_id=sorted(ids), score=score.astype(float)))


def capture_evaluator(calls):
    def evaluate(calibration, test):
        calls.append((calibration, test))
        return dict(threshold=float(np.quantile(calibration.score, 0.99)))

    return evaluate


def test_recalibration_uses_masked_calibration_and_threshold_comes_from_it():
    inputs = make_inputs(n=600)
    cal_ids = set(inputs["ids"][:300])
    test_ids = set(inputs["ids"][300:])
    # test windows have a shifted distribution: any leak of test scores into the
    # threshold would move it away from the calibration quantile
    inputs["values"][300:, 0] += 25.0
    calls = []
    curve = run_missing_stress(
        stub_scorer, inputs, cal_ids, test_ids, capture_evaluator(calls), [0.0, 0.5], "modality", 0
    )
    assert [row["fraction"] for row in curve["results"]] == [0.0, 0.5]
    for (calibration, test), row in zip(calls, curve["results"]):
        assert set(calibration.sample_id) == cal_ids
        assert set(test.sample_id) == test_ids
        assert row["evaluation"]["threshold"] == np.quantile(calibration.score, 0.99)
    masked, _ = apply_masking(inputs, 0.5, "modality", seed=0)
    expected = stub_scorer(masked, cal_ids)
    np.testing.assert_array_equal(calls[1][0].score.to_numpy(), expected.score.to_numpy())
    assert not np.array_equal(calls[0][0].score.to_numpy(), calls[1][0].score.to_numpy())
    assert curve["results"][1]["masking"]["actual_fraction"] == pytest.approx(0.5, abs=0.1)


def test_stress_rejects_overlapping_calibration_and_test():
    inputs = make_inputs(n=10)
    with pytest.raises(ValueError, match="overlap"):
        run_missing_stress(
            stub_scorer,
            inputs,
            {"s0000"},
            {"s0000", "s0001"},
            capture_evaluator([]),
            [0.0],
            "modality",
            0,
        )


def v3_fixture():
    rows = []
    spec = [
        ("normal_cal", 0, "normal_run_reference", "calibration", 200),
        ("normal_test", 0, "normal_run_reference", "test", 100),
        ("fault_a", 1, "network_participant_association", "test", 30),
        ("fault_b", 1, "network_participant_association", "test", 20),
    ]
    for case, label, source, split, count in spec:
        for i in range(count):
            rows.append(
                dict(
                    dataset_id="tt",
                    run_id=case,
                    case_id=case,
                    canonical_service_id="svc",
                    window_start_ms=15000 * i,
                    window_end_ms=15000 * (i + 1),
                    sample_id=f"{case}-{i}",
                    label=label,
                    label_source=source,
                    split=split,
                )
            )
    frame = pd.DataFrame(rows)
    labels = frame.drop(columns="split")
    splits = frame.drop(columns=["label", "label_source"])
    versions = dict(label_version="l", split_version="s", evaluation_version="e")
    labels.attrs.update(versions)
    splits.attrs.update(versions)
    evaluation = evaluation_table(labels, splits, versions)
    tables = SimpleNamespace(
        labels=labels, splits=splits, evaluation=evaluation, versions=versions, protocol=versions
    )
    prepared = SimpleNamespace(labels=labels, splits=splits, versions=versions)
    test_ids = tuple(frame.loc[frame.split == "test", "sample_id"])
    lists = hashed(
        SampleLists(
            common_fit=(),
            common_calibration=tuple(frame.loc[frame.split == "calibration", "sample_id"]),
            common_main_test=test_ids,
            extended_main_test=test_ids,
            extended_inference=test_ids,
            diagnostic_pre=(),
            diagnostic_positive=(),
            diagnostic_groups={},
            excluded=(),
            reasons={},
            lists_hash="",
            mode="common",
        )
    )
    return tables, prepared, lists


def v3_frames(lists, cal_scale=1.0, shift=10.0):
    rng = np.random.default_rng(0)
    cal = pd.DataFrame(
        dict(sample_id=list(lists.calibration), score=rng.normal(size=len(lists.calibration)))
    )
    cal["score"] *= cal_scale
    test = pd.DataFrame(
        dict(
            sample_id=list(lists.main_test),
            score=[
                rng.normal() + (shift if sid.startswith("fault_a") else 0.0)
                for sid in lists.main_test
            ],
        )
    )
    return cal, test


def test_v3_evaluator_threshold_is_calibration_q99_and_reports_case_recall():
    tables, prepared, lists = v3_fixture()
    cal, test = v3_frames(lists)
    result = v3_evaluator(tables, prepared, lists)(cal, test)
    assert result["threshold"] == pytest.approx(float(np.quantile(cal.score, 0.99)))
    assert result["by_case_recall"]["fault_a"] == 1.0
    assert result["by_case_recall"]["fault_b"] < 0.5
    assert result["recall"] == pytest.approx(
        30 / 50 + result["by_case_recall"]["fault_b"] * 20 / 50
    )
    assert result["positive_count"] == 50 and result["negative_count"] == 100
    assert 0.0 < result["ap"] <= 1.0 and 0.5 < result["auroc"] <= 1.0
    assert result["fp"] <= 8  # ~1% of 100 negatives in expectation, loose for a small sample


def test_v3_evaluator_ignores_test_distribution_when_thresholding():
    tables, prepared, lists = v3_fixture()
    cal, test = v3_frames(lists)
    evaluator = v3_evaluator(tables, prepared, lists)
    baseline = evaluator(cal, test)["threshold"]
    shifted = test.assign(score=test.score + 100.0)
    assert evaluator(cal, shifted)["threshold"] == baseline
    wider = cal.assign(score=cal.score * 3.0)
    assert evaluator(wider, test)["threshold"] == pytest.approx(3 * baseline)


def test_stress_output_is_json_serialisable():
    inputs = make_inputs(n=60)
    curve = run_missing_stress(
        stub_scorer,
        inputs,
        set(inputs["ids"][:30]),
        set(inputs["ids"][30:]),
        capture_evaluator([]),
        [0.0, 0.25],
        "dimension",
        0,
    )
    json.dumps(curve, allow_nan=False)
    assert curve["mode"] == "dimension" and curve["seed"] == 0
