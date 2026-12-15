import numpy as np
import pytest

from src.service.modeling.prior_exploration_hmm import (
    CHMMModel,
    HMMConfig,
    _contiguous_sequences,
    build_causal_history,
    leave_one_case_out,
    normal_fit_gate,
)


def _fixture():
    cases = np.repeat(["normal-a", "normal-b", "normal-c", "normal-d"], 8)
    services = np.tile(np.repeat(["svc-a", "svc-b"], 4), 4)
    order = np.tile(np.arange(4, dtype=np.int64) * 15_000, 8)
    splits = np.repeat("fit", len(cases))
    hidden = np.column_stack(
        [
            np.sin(np.arange(len(cases)) / 2.0),
            np.cos(np.arange(len(cases)) / 3.0),
            np.linspace(-1.0, 1.0, len(cases)),
        ]
    )
    target = np.column_stack(
        [
            hidden[:, 0] + 0.05 * hidden[:, 1],
            hidden[:, 1] - 0.05 * hidden[:, 2],
            hidden[:, 2],
        ]
    )
    valid = np.ones_like(target, dtype=bool)
    a0 = target + 0.25
    return hidden, target, valid, a0, services, cases, splits, order


def test_causal_history_excludes_current_row_and_respects_boundaries():
    hidden, _, _, _, services, cases, splits, order = _fixture()
    history, valid = build_causal_history(
        hidden,
        service_ids=services,
        case_ids=cases,
        split_ids=splits,
        sequence_order=order,
        width=4,
    )
    assert not valid[0].any()
    assert valid[1].sum() == 1
    assert valid[4].sum() == 0
    assert np.allclose(history[1, -1], hidden[0])


def test_history_uses_exact_15_second_contiguous_suffix_without_crossing_split():
    hidden = np.arange(6 * 2, dtype=float).reshape(6, 2)
    services = np.repeat("svc-a", 6)
    cases = np.repeat("case-a", 6)
    order = np.array([0, 15_000, 30_000, 60_000, 75_000, 90_000], dtype=np.int64)
    splits = np.array(["fit", "fit", "fit", "fit", "eval", "eval"])

    history, valid = build_causal_history(
        hidden,
        service_ids=services,
        case_ids=cases,
        sequence_order=order,
        split_ids=splits,
    )

    assert valid[2].tolist() == [False, False, True, True]
    assert not valid[3].any()
    assert not valid[4].any()
    assert valid[5].tolist() == [False, False, False, True]
    assert np.allclose(history[5, -1], hidden[4])


def test_fit_sequences_split_at_gaps_split_boundaries_and_masked_rows():
    cases = np.repeat("case-a", 10)
    services = np.repeat("svc-a", 10)
    splits = np.repeat(["fit-a", "fit-b"], [3, 7])
    order = np.array(
        [0, 15_000, 30_000, 45_000, 60_000, 90_000, 105_000, 112_500, 120_000, 135_000],
        dtype=np.int64,
    )
    fit_mask = np.ones(10, dtype=bool)
    fit_mask[7] = False

    sequences = _contiguous_sequences(cases, services, splits, order, fit_mask)

    assert [sequence.tolist() for sequence in sequences] == [
        [0, 1, 2],
        [3, 4],
        [5, 6],
        [8, 9],
    ]


def test_hmm_fit_only_model_filters_history_and_handles_missing_history():
    hidden, target, target_valid, a0, services, cases, splits, order = _fixture()
    model = CHMMModel.fit(
        hidden,
        target,
        target_valid,
        service_ids=services,
        case_ids=cases,
        split_ids=splits,
        sequence_order=order,
        fit_mask=cases != "normal-d",
    )
    history, history_valid = build_causal_history(
        hidden,
        service_ids=services,
        case_ids=cases,
        split_ids=splits,
        sequence_order=order,
    )
    output = model.predict(history, services, history_valid, a0)
    assert output.prediction.shape == a0.shape
    assert output.posterior.shape == (len(hidden), 2)
    assert np.isfinite(output.prediction).all()
    assert output.reasons[0, 0] == "no_history"
    assert np.allclose(output.prediction[0], a0[0])
    assert output.available[1].all()
    for diagnostics in model.diagnostics.values():
        assert np.allclose(diagnostics["transition"].sum(axis=1), 1.0)


def test_last_history_observation_is_not_reused_as_current_target_and_no_history_falls_back():
    hidden, target, target_valid, a0, services, cases, splits, order = _fixture()
    model = CHMMModel.fit(
        hidden,
        target,
        target_valid,
        service_ids=services,
        case_ids=cases,
        split_ids=splits,
        sequence_order=order,
        fit_mask=cases != "normal-d",
    )
    history, history_valid = build_causal_history(
        hidden,
        service_ids=services,
        case_ids=cases,
        split_ids=splits,
        sequence_order=order,
    )
    output = model.predict(history, services, history_valid, a0)
    history_without_last = history.copy()
    history_without_last[1, -1] = np.nan
    history_valid_without_last = history_valid.copy()
    history_valid_without_last[1, -1] = False
    shorter = model.predict(history_without_last, services, history_valid_without_last, a0)
    assert not np.allclose(output.prediction[1], shorter.prediction[1])
    assert np.allclose(output.prediction[0], a0[0])
    assert output.reasons[0, 0] == "no_history"


def test_no_transition_and_single_state_are_explicit_controls():
    hidden, target, target_valid, a0, services, cases, splits, order = _fixture()
    history, history_valid = build_causal_history(
        hidden,
        service_ids=services,
        case_ids=cases,
        split_ids=splits,
        sequence_order=order,
    )
    learned = CHMMModel.fit(
        hidden,
        target,
        target_valid,
        service_ids=services,
        case_ids=cases,
        split_ids=splits,
        sequence_order=order,
        fit_mask=cases != "normal-d",
    )
    no_transition = CHMMModel.fit(
        hidden,
        target,
        target_valid,
        service_ids=services,
        case_ids=cases,
        split_ids=splits,
        sequence_order=order,
        fit_mask=cases != "normal-d",
        config=HMMConfig(transition_mode="uniform"),
    )
    single_state = CHMMModel.fit(
        hidden,
        target,
        target_valid,
        service_ids=services,
        case_ids=cases,
        split_ids=splits,
        sequence_order=order,
        fit_mask=cases != "normal-d",
        config=HMMConfig(n_states=1),
    )
    learned_output = learned.predict(history, services, history_valid, a0)
    no_transition_output = no_transition.predict(history, services, history_valid, a0)
    single_state_output = single_state.predict(history, services, history_valid, a0)
    assert np.isfinite(no_transition_output.prediction).all()
    assert np.isfinite(single_state_output.prediction).all()
    assert learned.diagnostics["svc-a"]["effective_states"] >= 1
    assert not np.allclose(learned_output.prediction[1], no_transition_output.prediction[1])
    assert single_state.diagnostics["svc-a"]["transition"].shape == (1, 1)


def test_leave_one_case_out_is_normal_only_and_reports_fold_metrics():
    hidden, target, target_valid, a0, services, cases, splits, order = _fixture()
    results = leave_one_case_out(
        hidden,
        target,
        target_valid,
        a0,
        service_ids=services,
        case_ids=cases,
        split_ids=splits,
        sequence_order=order,
        normal_fit_cases=["normal-a", "normal-b", "normal-c", "normal-d"],
        compare_controls=True,
    )
    assert [item["held_out_case"] for item in results] == [
        "normal-a",
        "normal-b",
        "normal-c",
        "normal-d",
    ]
    assert all(item["modalities"][0]["available"] > 0 for item in results)
    assert all(item["compared_controls"] == ("C-NoTransition", "C-SingleState") for item in results)
    gate = normal_fit_gate(results, uniform_atol=0.01, min_mse_gain=0.0)
    assert gate["status"] in {"pass", "fail"}
    assert gate["pooled_reference_mse"]


def test_normal_fit_gate_is_explicitly_not_run_without_results_or_tolerances():
    assert normal_fit_gate()["status"] == "not_run"


def test_invalid_configuration_and_nonfinite_valid_history_are_rejected():
    hidden, target, target_valid, a0, services, cases, splits, order = _fixture()
    with pytest.raises(ValueError, match="transition_mode"):
        CHMMModel.fit(
            hidden,
            target,
            target_valid,
            service_ids=services,
            case_ids=cases,
            split_ids=splits,
            sequence_order=order,
            fit_mask=cases != "normal-d",
            config=HMMConfig(transition_mode="bad"),
        )
    model = CHMMModel.fit(
        hidden,
        target,
        target_valid,
        service_ids=services,
        case_ids=cases,
        split_ids=splits,
        sequence_order=order,
        fit_mask=cases != "normal-d",
    )
    history, history_valid = build_causal_history(
        hidden,
        service_ids=services,
        case_ids=cases,
        split_ids=splits,
        sequence_order=order,
    )
    history[1, -1, 0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        model.predict(history, services, history_valid, a0)


def test_predict_uses_only_the_contiguous_suffix_after_an_internal_hole():
    hidden, target, target_valid, a0, services, cases, splits, order = _fixture()
    model = CHMMModel.fit(
        hidden,
        target,
        target_valid,
        service_ids=services,
        case_ids=cases,
        split_ids=splits,
        sequence_order=order,
        fit_mask=cases != "normal-d",
    )
    history, history_valid = build_causal_history(
        hidden,
        service_ids=services,
        case_ids=cases,
        split_ids=splits,
        sequence_order=order,
    )
    expected = model.predict(history, services, history_valid, a0)
    history[1, 0] = hidden[2]
    history_valid[1, 0] = True

    output = model.predict(history, services, history_valid, a0)

    assert output.available[1].all()
    np.testing.assert_allclose(output.posterior[1], expected.posterior[1])
    np.testing.assert_allclose(output.prediction[1], expected.prediction[1])
