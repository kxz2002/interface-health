import json

import numpy as np
import pytest

from src.service.modeling.prior_exploration_hmm_eval import fit_transformer


def _batch(cases, services, splits, starts):
    count = len(cases)
    ids = np.array([f"window-{index}" for index in range(count)])
    lookup = dict(zip(zip(cases, services, splits, starts), ids))
    history = np.full((count, 4), "", dtype=ids.dtype)
    for row, (case, service, split, start) in enumerate(zip(cases, services, splits, starts)):
        for lag in range(1, 5):
            previous = lookup.get((case, service, split, start - 15_000 * lag))
            if previous is None:
                break
            history[row, -lag] = previous
    return {
        "sample_id": ids,
        "case_ids": np.array(cases),
        "service_ids": np.array(services),
        "split_ids": np.array(splits),
        "window_start_ms": np.array(starts, dtype=np.int64),
        "history_ids": history,
        "history_valid": history != "",
        "hidden_state": np.column_stack((np.full(count, -5.0), np.zeros(count))),
        "numeric_prediction": np.tile(np.arange(12, dtype=np.float32), (count, 1)),
    }


@pytest.fixture
def normal_fit():
    length = 16
    fit = _batch(
        np.repeat(["Normal_1", "Normal_2"], length),
        ["svc"] * (2 * length),
        ["fit"] * (2 * length),
        np.tile(np.arange(length) * 15_000, 2),
    )
    state = np.tile(np.repeat([-5.0, 5.0], length // 2), 2)
    fit["hidden_state"][:, 0] = state
    fit["target_summary"] = np.column_stack((state, 10 + state, np.full(2 * length, np.nan)))
    fit["target_valid"] = np.isfinite(fit["target_summary"])
    fit["a0_prediction"] = np.zeros_like(fit["target_summary"])
    return fit


@pytest.fixture
def calibration():
    return _batch(
        ["Normal_cal"] * 7,
        ["svc"] * 5 + ["unseen"] * 2,
        ["calibration"] * 7,
        [0, 15_000, 30_000, 60_000, 75_000, 0, 15_000],
    )


def test_fit_manifest_records_frozen_arms_and_is_json_safe(normal_fit):
    report = json.loads(json.dumps(fit_transformer(normal_fit).manifest(), allow_nan=False))
    assert report["scope"] == "normal_fit_only"
    assert report["fit_rows"] == 32
    assert report["fit_cases"] == ["Normal_1", "Normal_2"]
    arms = report["arms"]
    learned = arms["C-HMM"]
    assert learned["config"]["reference_weight"] == 0.5
    assert learned["services"]["svc"]["effective_states"] == 2
    assert len(learned["services"]["svc"]["pca_components"]) == 2
    assert arms["C-NoTransition"]["parameters_from"] == "C-HMM"
    assert arms["C-NoTransition"]["config"]["transition_mode"] == "uniform"
    assert arms["C-SingleState"]["config"]["n_states"] == 1


def test_predict_uniform_shift_controls_and_exact_fallback(normal_fit, calibration):
    predictions = fit_transformer(normal_fit).predict(calibration)
    baseline = calibration["numeric_prediction"].copy()
    assert set(predictions) == {"C-HMM", "C-NoTransition", "C-SingleState"}
    for revised in predictions.values():
        assert revised.shape == baseline.shape
        assert revised.dtype == baseline.dtype
        np.testing.assert_array_equal(revised[[0, 3, 5, 6]], baseline[[0, 3, 5, 6]])
        np.testing.assert_array_equal(revised[:, 8:], baseline[:, 8:])
        np.testing.assert_allclose(np.diff(revised[1, :3]), 1)
        np.testing.assert_allclose(np.diff(revised[1, 3:8]), 1)
    np.testing.assert_allclose(predictions["C-SingleState"][1, :3].mean(), 0.5)
    np.testing.assert_allclose(predictions["C-SingleState"][1, 3:8].mean(), 7.5)
    assert predictions["C-HMM"][1, :3].mean() < predictions["C-NoTransition"][1, :3].mean()
    np.testing.assert_array_equal(calibration["numeric_prediction"], baseline)


def test_predict_uses_stable_history_ids_and_ignores_current_observations(normal_fit, calibration):
    model = fit_transformer(normal_fit)
    baseline = model.predict(calibration)
    changed = dict(calibration)
    changed["hidden_state"] = calibration["hidden_state"].copy()
    changed["hidden_state"][1, 0] = 5.0
    changed["target_summary"] = np.full((7, 3), np.inf)
    changed["target_valid"] = np.zeros((7, 3), dtype=bool)
    changed["a0_prediction"] = np.full((7, 3), 100.0)
    changed["observed"] = np.zeros((7, 12), dtype=bool)
    order = np.array([2, 6, 0, 4, 1, 3, 5])
    prediction = model.predict({key: value[order] for key, value in changed.items()})
    for arm in baseline:
        np.testing.assert_array_equal(prediction[arm][order == 1][0], baseline[arm][1])
    assert not np.array_equal(prediction["C-HMM"][0], baseline["C-HMM"][2])
    for arm in ("C-NoTransition", "C-SingleState"):
        np.testing.assert_array_equal(prediction[arm], baseline[arm][order])


@pytest.mark.parametrize("source,row", [(1, 0), (1, 3), (6, 1), (1, 1)])
def test_predict_rejects_future_gap_cross_service_and_self_history(
    normal_fit, calibration, source, row
):
    calibration["history_ids"][row, -1] = calibration["sample_id"][source]
    calibration["history_valid"][row, -1] = True
    with pytest.raises(ValueError, match="same-group causal suffix"):
        fit_transformer(normal_fit).predict(calibration)


@pytest.mark.parametrize("field", ["case_ids", "split_ids"])
def test_predict_rejects_history_across_groups(normal_fit, calibration, field):
    calibration[field][1] = "other"
    with pytest.raises(ValueError, match="same-group causal suffix"):
        fit_transformer(normal_fit).predict(calibration)


def test_predict_rejects_score_subset_without_context(normal_fit, calibration):
    incomplete = {key: value[1:] for key, value in calibration.items()}
    with pytest.raises(ValueError, match="causal suffix within the batch"):
        fit_transformer(normal_fit).predict(incomplete)


@pytest.mark.parametrize(("field", "invalid"), [("split_ids", "test"), ("case_ids", "other")])
def test_fit_refuses_non_normal_fit_rows(normal_fit, field, invalid):
    normal_fit[field][0] = invalid
    with pytest.raises(ValueError, match="only Normal fit"):
        fit_transformer(normal_fit)
