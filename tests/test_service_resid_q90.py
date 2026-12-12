import numpy as np
import pytest

from src.service.modeling.resid_q90 import (
    ABSOLUTE_FLOOR,
    N_FIELDS,
    SHRINKAGE_COUNT,
    Q90Reference,
    excess_loss,
    fit_q90_reference,
    score_b1,
    score_b2,
)


def _frame(spec):
    services = np.array([name for name, n in spec for _ in range(n)])
    errors = np.array([1.0 + i + 0.5 * np.arange(N_FIELDS) for _, n in spec for i in range(n)])
    return errors, np.ones(errors.shape, dtype=bool), services


def _all(services):
    return np.ones(len(services), dtype=bool)


def _manual_reference():
    return Q90Reference(
        services=("a",),
        q90={"a": np.ones(N_FIELDS)},
        counts={"a": np.full(N_FIELDS, 100)},
        global_q90=np.ones(N_FIELDS),
        floor=np.full(N_FIELDS, 0.1),
    )


def test_constants_match_spec():
    assert SHRINKAGE_COUNT == 32
    assert ABSOLUTE_FLOOR == 1e-4


def test_all_zero_field_hits_absolute_floor():
    errors, observed, services = _frame([("a", 40), ("b", 40)])
    errors[:, 3] = 0.0
    ref = fit_q90_reference(errors, observed, services, _all(services))
    assert ref.global_q90[3] == 0.0
    assert ref.q90["a"][3] == ABSOLUTE_FLOOR
    assert ref.q90["b"][3] == ABSOLUTE_FLOOR


def test_constant_service_field_hits_relative_floor():
    errors, observed, services = _frame([("a", 40), ("b", 40)])
    errors[services == "a", 5] = 0.0
    ref = fit_q90_reference(errors, observed, services, _all(services))
    global_q90 = np.quantile(errors[:, 5], 0.9)
    assert ref.q90["a"][5] == pytest.approx(0.1 * global_q90)
    assert ref.q90["b"][5] == pytest.approx(np.quantile(errors[services == "b", 5], 0.9))


def test_small_service_shrinks_toward_global():
    errors, observed, services = _frame([("a", 8), ("b", 40)])
    ref = fit_q90_reference(errors, observed, services, _all(services))
    global_q90 = np.quantile(errors[:, 0], 0.9)
    own = np.quantile(errors[services == "a", 0], 0.9)
    assert ref.counts["a"][0] == 8
    assert ref.q90["a"][0] == pytest.approx((8 * own + 32 * global_q90) / 40)
    assert ref.q90["b"][0] == pytest.approx(np.quantile(errors[services == "b", 0], 0.9))


def test_service_with_exactly_32_observations_is_not_shrunk():
    errors, observed, services = _frame([("a", 32), ("b", 40)])
    ref = fit_q90_reference(errors, observed, services, _all(services))
    assert ref.q90["a"][0] == pytest.approx(np.quantile(errors[services == "a", 0], 0.9))


def test_service_without_observations_uses_global():
    errors, observed, services = _frame([("a", 8), ("b", 40)])
    observed[services == "a", 2] = False
    ref = fit_q90_reference(errors, observed, services, _all(services))
    assert ref.counts["a"][2] == 0
    assert ref.q90["a"][2] == pytest.approx(np.quantile(errors[observed[:, 2], 2], 0.9))


def test_values_outside_observed_do_not_affect_reference():
    errors, observed, services = _frame([("a", 40), ("b", 40)])
    observed[services == "a", 4] = False
    clean = errors.copy()
    clean[~observed] = 0.0
    extreme = errors.copy()
    extreme[~observed] = 1e30
    r_clean = fit_q90_reference(clean, observed, services, _all(services))
    r_extreme = fit_q90_reference(extreme, observed, services, _all(services))
    np.testing.assert_array_equal(r_clean.global_q90, r_extreme.global_q90)
    for name in ("a", "b"):
        np.testing.assert_array_equal(r_clean.q90[name], r_extreme.q90[name])
        np.testing.assert_array_equal(r_clean.counts[name], r_extreme.counts[name])


def test_reference_uses_only_fit_rows():
    errors, observed, services = _frame([("a", 40), ("b", 40), ("c", 40)])
    mask = np.isin(services, ["a", "b"]) & (np.arange(len(services)) % 5 != 0)
    poisoned = errors.copy()
    poisoned[~mask] = 1e9
    ref = fit_q90_reference(poisoned, observed, services, mask)
    base = fit_q90_reference(errors[mask], observed[mask], services[mask], _all(services[mask]))
    assert ref.services == ("a", "b")
    np.testing.assert_array_equal(ref.global_q90, base.global_q90)
    for name in ("a", "b"):
        np.testing.assert_array_equal(ref.q90[name], base.q90[name])
        np.testing.assert_array_equal(ref.counts[name], base.counts[name])


def test_service_only_outside_fit_is_unknown():
    errors, observed, services = _frame([("a", 40), ("c", 5)])
    mask = services == "a"
    ref = fit_q90_reference(errors, observed, services, mask)
    with pytest.raises(ValueError, match="unknown service"):
        excess_loss(errors[~mask], observed[~mask], services[~mask], ref)


def test_excess_unknown_service_raises_instead_of_global_fallback():
    errors = np.ones((1, N_FIELDS))
    observed = np.ones((1, N_FIELDS), dtype=bool)
    with pytest.raises(ValueError, match="unknown service"):
        excess_loss(errors, observed, np.array(["zzz"]), _manual_reference())


def test_excess_matches_hand_computation():
    errors = np.full((2, N_FIELDS), 9.0)
    observed = np.zeros((2, N_FIELDS), dtype=bool)
    errors[0, :3] = [0.5, 2.0, 4.0]
    observed[0, :3] = True
    errors[1, :2] = [1.0, 0.2]
    observed[1, :2] = True
    out = excess_loss(errors, observed, np.array(["a", "a"]), _manual_reference())
    np.testing.assert_allclose(out, [4.0 / 3.0, 0.0])


def test_window_without_observations_scores_zero_without_division():
    errors = np.full((2, N_FIELDS), 5.0)
    observed = np.zeros((2, N_FIELDS), dtype=bool)
    observed[1, :2] = True
    with np.errstate(all="raise"):
        out = excess_loss(errors, observed, np.array(["a", "a"]), _manual_reference())
    assert out[0] == 0.0
    assert out[1] == pytest.approx(4.0)


@pytest.mark.parametrize("is_observed", [True, False])
def test_nan_input_raises(is_observed):
    errors, observed, services = _frame([("a", 40)])
    errors[0, 1] = np.nan
    observed[0, 1] = is_observed
    with pytest.raises(ValueError, match="NaN"):
        fit_q90_reference(errors, observed, services, _all(services))
    with pytest.raises(ValueError, match="NaN"):
        excess_loss(errors, observed, services, _manual_reference())


def test_observed_inf_and_negative_raise():
    errors, observed, services = _frame([("a", 40)])
    inf_errors = errors.copy()
    inf_errors[0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        fit_q90_reference(inf_errors, observed, services, _all(services))
    neg_errors = errors.copy()
    neg_errors[0, 0] = -1.0
    with pytest.raises(ValueError, match="nonnegative"):
        fit_q90_reference(neg_errors, observed, services, _all(services))


def test_invalid_shapes_and_masks_raise():
    errors, observed, services = _frame([("a", 40)])
    ok = _all(services)
    with pytest.raises(ValueError, match="shape"):
        fit_q90_reference(errors[:, :11], observed[:, :11], services, ok)
    with pytest.raises(ValueError, match="shape"):
        fit_q90_reference(errors, observed.astype(int), services, ok)
    with pytest.raises(ValueError, match="shape"):
        fit_q90_reference(errors, observed, services[:-1], ok)
    with pytest.raises(ValueError, match="fit mask"):
        fit_q90_reference(errors, observed, services, ok.astype(int))
    with pytest.raises(ValueError, match="fit mask"):
        fit_q90_reference(errors, observed, services, np.zeros_like(ok))
    with pytest.raises(ValueError, match="service"):
        fit_q90_reference(errors, observed, np.array([""] * 40), ok)


def test_field_never_observed_in_fit_raises():
    errors, observed, services = _frame([("a", 40)])
    observed[:, 7] = False
    with pytest.raises(ValueError, match="coverage"):
        fit_q90_reference(errors, observed, services, _all(services))


def test_scores_combine_per_spec():
    excess = np.array([0.5, 0.0])
    availability = np.array([0.25, 1.0])
    a0 = np.array([2.0, 3.0])
    np.testing.assert_allclose(score_b1(excess, availability), [0.75, 1.0])
    np.testing.assert_allclose(score_b2(a0, excess), [2.5, 3.0])


def test_scores_reject_bad_inputs():
    with pytest.raises(ValueError, match="shape"):
        score_b1(np.zeros(2), np.zeros(3))
    with pytest.raises(ValueError, match="shape"):
        score_b2(np.zeros(2), np.zeros(3))
    with pytest.raises(ValueError, match="finite"):
        score_b1(np.array([np.nan]), np.array([0.0]))
    with pytest.raises(ValueError, match="finite"):
        score_b2(np.array([0.0]), np.array([np.inf]))
