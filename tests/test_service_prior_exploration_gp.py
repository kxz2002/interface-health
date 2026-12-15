import json

import numpy as np
import pytest

from src.service.modeling.prior_exploration_gp import (
    BGPModel,
    BLinearModel,
    GPConfig,
    ServicePCA,
    _m1_gate,
    _missingness_variation,
    _SparseRBF,
    constant_gate_prediction,
    deterministic_sample_indices,
    leave_one_case_out,
    modality_summary,
    run_gp_m1,
)


def _fixture():
    cases = np.repeat(["normal-a", "normal-b", "normal-c", "normal-d"], 8)
    services = np.tile(np.repeat(["svc-a", "svc-b"], 4), 4)
    ids = np.array(
        [
            f"{case}/{service}/{index:02d}"
            for index, (case, service) in enumerate(zip(cases, services))
        ]
    )
    hidden = np.column_stack(
        [
            np.linspace(-1, 1, len(ids)),
            np.sin(np.arange(len(ids)) / 3),
            np.cos(np.arange(len(ids)) / 5),
        ]
    )
    target = np.column_stack([hidden[:, 0] + 0.1 * hidden[:, 1], hidden[:, 1] - 0.1 * hidden[:, 2]])
    valid = np.ones_like(target, dtype=bool)
    a0 = target + 0.25
    return hidden, target, valid, a0, services, ids, cases


def test_deterministic_sampling_is_id_based():
    ids = ["z", "a", "m", "b", "q"]
    first = deterministic_sample_indices(ids, 3)
    second = deterministic_sample_indices(list(reversed(ids)), 3)
    assert [ids[index] for index in first] == [list(reversed(ids))[index] for index in second]
    with pytest.raises(ValueError, match="unique"):
        deterministic_sample_indices(["a", "a"], 1)


def test_service_pca_is_fit_only_and_two_dimensional():
    hidden, _, _, _, services, _, _ = _fixture()
    fit_mask = np.array(
        [
            case != "normal-d"
            for case in np.repeat(["normal-a", "normal-b", "normal-c", "normal-d"], 8)
        ]
    )
    pca = ServicePCA.fit(hidden, services, fit_mask)
    shifted = hidden.copy()
    shifted[~fit_mask] += 1e6
    alternative = ServicePCA.fit(shifted, services, fit_mask)
    for service in pca.services:
        np.testing.assert_array_equal(pca.means[service], alternative.means[service])
        np.testing.assert_array_equal(pca.components[service], alternative.components[service])
    transformed = pca.transform(hidden, services)
    assert transformed.shape == (len(hidden), 2)
    assert np.isfinite(transformed).all()
    with pytest.raises(ValueError, match="not present"):
        pca.transform(hidden[:1], ["unknown"])


def test_modality_summary_respects_masks_without_zero_imputation():
    values = np.array([[1.0, 3.0, np.nan], [5.0, np.nan, 8.0]])
    observed = np.array([[True, False, False], [False, False, True]])
    summary, valid = modality_summary(values, observed, ((0, 2), (2, 3)))
    assert summary[0, 0] == pytest.approx(1.0)
    assert np.isnan(summary[0, 1])
    assert valid.tolist() == [[True, False], [False, True]]


def test_gp_linear_and_constant_paths_are_finite():
    hidden, target, valid, a0, services, ids, cases = _fixture()
    fit_mask = cases != "normal-d"
    config = GPConfig(max_fit_points=20, max_inducing_points=5)
    gp = BGPModel.fit(
        hidden,
        target,
        valid,
        service_ids=services,
        stable_ids=ids,
        fit_mask=fit_mask,
        config=config,
    )
    linear = BLinearModel.fit(
        hidden, target, valid, service_ids=services, fit_mask=fit_mask, config=config
    )
    gp_output = gp.predict(hidden, services, a0)
    linear_output = linear.predict(hidden, services, a0)
    assert gp_output.prediction.shape == a0.shape
    assert gp_output.available.all()
    assert np.isfinite(gp_output.prediction).all()
    assert np.isfinite(linear_output.prediction).all()
    normal = np.zeros_like(a0)
    constant = constant_gate_prediction(a0, normal, gp_output.available)
    assert np.isfinite(constant).all()


def test_leave_one_case_out_never_uses_held_out_case_for_fit():
    hidden, target, valid, a0, services, ids, cases = _fixture()
    results = leave_one_case_out(
        hidden,
        target,
        valid,
        a0,
        service_ids=services,
        stable_ids=ids,
        case_ids=cases,
        normal_fit_cases=["normal-a", "normal-b", "normal-c", "normal-d"],
        config=GPConfig(max_fit_points=20, max_inducing_points=5),
    )
    assert [item["held_out_case"] for item in results] == [
        "normal-a",
        "normal-b",
        "normal-c",
        "normal-d",
    ]
    assert all(item["modalities"][0]["available"] > 0 for item in results)
    assert all(0.0 <= item["modalities"][0]["coverage_90"] <= 1.0 for item in results)


def test_nonfinite_or_empty_fit_is_rejected():
    hidden, target, valid, _, services, ids, cases = _fixture()
    with pytest.raises(ValueError, match="no Normal fit"):
        BGPModel.fit(
            hidden,
            target,
            valid,
            service_ids=services,
            stable_ids=ids,
            fit_mask=np.zeros(len(hidden), dtype=bool),
        )
    target[0, 0] = np.nan
    with pytest.raises(ValueError, match="valid target"):
        BGPModel.fit(
            hidden,
            target,
            valid,
            service_ids=services,
            stable_ids=ids,
            fit_mask=cases != "normal-d",
        )


def _m1_data(per_case=100):
    t = np.linspace(-2, 2, per_case)
    x = np.column_stack([t, np.sin(t)])
    y = np.column_stack([0.4 * t**2, np.cos(t), 0.2 * t])
    cases = np.repeat(list("abcd"), per_case)
    return dict(
        hidden_state=np.tile(x, (4, 1)),
        target_summary=np.tile(y, (4, 1)),
        target_valid=np.ones((len(cases), 3), dtype=bool),
        a0_prediction=np.tile(y, (4, 1)) + 10,
        service_ids=np.repeat("svc", len(cases)),
        stable_ids=np.array([f"{case}/{i:04d}" for i, case in enumerate(cases)]),
        case_ids=cases,
        normal_fit_cases=list("abcd"),
        history_available=np.ones(len(cases), dtype=bool),
    )


def test_m1_fixed_sampling_and_case_isolation_are_order_independent():
    data = _m1_data()
    report = run_gp_m1(**data)
    assert report["gate"]["status"] == "pass"
    for fold in report["folds"]:
        held = set(fold["held_out_ids"])
        assert len(held) == 100
        assert len(fold["pca_fit_ids"]) == 300
        assert not held.intersection(fold["pca_fit_ids"])
        for sample in fold["sampling"].values():
            assert len(sample["fit_candidate_ids"]) == 300
            assert len(sample["fit_ids"]) == 256
            assert len(sample["inducing_ids"]) == 32
            assert set(fold["pca_fit_ids"]) == set(sample["fit_candidate_ids"])
            assert set(sample["inducing_ids"]) <= set(sample["fit_ids"])
    reverse = {k: v[::-1] if isinstance(v, np.ndarray) else v for k, v in data.items()}
    assert run_gp_m1(**reverse) == report
    json.dumps(report, allow_nan=False)


def test_sparse_gp_uses_all_selected_targets_and_matches_dense_fitc():
    x = np.linspace(-1, 1, 7)[:, None]
    y = np.cos(x[:, 0])
    inducing = np.array([0, 3, 6])
    query = np.array([[0.25], [0.75]])
    config = GPConfig()
    gp = _SparseRBF(config).fit(x, y, inducing)
    mean, std = gp.predict(query)

    def covariance(a, b):
        return np.exp(-0.5 * (a - b.T) ** 2)

    z = x[inducing]
    kzz = covariance(z, z) + np.eye(len(z)) * 1e-8
    qxx = covariance(x, z) @ np.linalg.solve(kzz, covariance(z, x))
    cross = covariance(query, z) @ np.linalg.solve(kzz, covariance(z, x))
    train_cov = qxx + np.diag(1 - np.diag(qxx) + config.noise_variance)
    np.testing.assert_allclose(mean, cross @ np.linalg.solve(train_cov, y))
    np.testing.assert_allclose(
        std**2, 1 + config.noise_variance - np.diag(cross @ np.linalg.solve(train_cov, cross.T))
    )
    y[1] += 1  # Non-inducing target; the posterior must still change.
    new_mean, _ = _SparseRBF(config).fit(x, y, inducing).predict(query)
    assert not np.allclose(new_mean, mean)


def test_m1_missing_history_unknown_service_and_modality_are_in_report():
    data = _m1_data(per_case=10)
    data["history_available"][:2] = False
    data["hidden_state"][:2] = np.nan
    data["service_ids"][2] = "new"  # Held-out-only service in the first fold.
    data["target_valid"][3:5, 1] = False
    data["target_summary"][3:5, 1] = np.nan
    data["target_valid"][5] = False
    report = run_gp_m1(**data)
    fold = report["folds"][0]
    assert fold["overall"]["effective_window_coverage"] == 0.6
    assert fold["overall"]["unavailable_gp_reasons"] == {"missing_history": 6, "missing_support": 3}
    assert fold["strata"]["complete"]["windows"] == 7
    assert fold["strata"]["missing"]["windows"] == 3
    assert fold["strata"]["missing"]["available"] == 4
    assert "effective_coverage_below_80pct" in report["gate"]["reasons"]
    assert "a" in report["gate"]["low_coverage_folds"]


def test_m1_empty_history_is_a_stop_report_not_an_exception():
    data = _m1_data(per_case=5)
    data["history_available"][:] = False
    data["hidden_state"][:] = np.nan
    report = run_gp_m1(**data)
    assert report["gate"]["status"] == "stop"
    assert report["gate"]["pooled_coverage_90"] is None
    assert all(f["overall"]["available"] == 0 for f in report["folds"])
    json.dumps(report, allow_nan=False)


def test_m1_missing_bundle_blocks_and_extra_case_is_rejected():
    report = run_gp_m1()
    assert report["folds"] == []
    assert report["gate"] == {"status": "blocked", "reasons": ["blocked_missing_a0_hidden"]}
    assert run_gp_m1(np.zeros((2, 1)))["gate"]["reasons"] == [
        "blocked_incomplete_normal_fit_bundle"
    ]
    data = _m1_data(per_case=5)
    data["case_ids"] = data["case_ids"].astype(object)
    data["case_ids"][0] = "not-normal-fit"
    with pytest.raises(ValueError, match="only and all"):
        run_gp_m1(**data)


def test_m1_gate_detects_majority_regression_undercoverage_and_equivalent_controls():
    def folds(losses, hits=100, const_delta=-1.0):
        return [
            {
                "held_out_case": case,
                "overall": {
                    "available": 100,
                    "gp_mse": loss,
                    "linear_mse": 1.0,
                    "gp_minus_const_gate_mse": const_delta,
                    "gp_interval_hits": hits,
                    "coverage_90": hits / 100,
                    "effective_window_coverage": 1.0,
                    "effective_cell_coverage": 1.0,
                },
                "missingness": {"total_ss": 0.0, "residual_ss": 0.0},
            }
            for case, loss in zip("abcd", losses)
        ]

    gate = _m1_gate(folds([0.9, 1.1, 1.1, 1.1], hits=89))
    assert gate["gp_win_folds"] == ["a"]
    assert set(gate["reasons"]) == {
        "gp_degrades_in_majority_of_folds",
        "gp_90pct_interval_coverage_failed",
    }
    gate = _m1_gate(folds([1.0] * 4, const_delta=0.0))
    assert set(gate["reasons"]) == {"no_fold_gp_beats_linear", "no_fold_gp_gate_beats_constgate"}

    valid = np.array([[1, 1], [1, 1], [1, 0], [1, 0]], dtype=bool)
    std = np.array([[1, 0], [1, 0], [2, 0], [2, 0]])
    missingness = _missingness_variation(std, valid, valid, np.repeat("svc", 4))
    assert missingness["r2"] == 1.0
    records = folds([0.5] * 4)
    for record in records:
        record["missingness"] = missingness
    assert _m1_gate(records)["reasons"] == ["gp_uncertainty_explained_by_missingness"]
