import numpy as np
import pytest

from src.service.modeling.resid_q90 import (
    N_FIELDS,
    excess_from_bounds,
    max_excess_from_bounds,
    score_b1,
    score_m1,
)


def _inputs(rows=3):
    errors = np.zeros((rows, N_FIELDS))
    observed = np.ones((rows, N_FIELDS), dtype=bool)
    bounds = np.ones((rows, N_FIELDS))
    return errors, observed, bounds


def test_takes_the_largest_field_excess():
    errors, observed, bounds = _inputs(1)
    errors[0, 2] = 4.0
    errors[0, 7] = 11.0
    assert max_excess_from_bounds(errors, observed, bounds)[0] == pytest.approx(10.0)


def test_below_reference_is_clipped_to_zero():
    errors, observed, bounds = _inputs(2)
    errors[:] = 0.5
    np.testing.assert_array_equal(max_excess_from_bounds(errors, observed, bounds), [0.0, 0.0])


def test_window_without_observed_fields_scores_zero():
    errors, observed, bounds = _inputs(2)
    errors[:] = 100.0
    observed[0] = False
    result = max_excess_from_bounds(errors, observed, bounds)
    assert result[0] == 0.0
    assert result[1] == pytest.approx(99.0)


def test_values_outside_observed_cannot_win_the_max():
    errors, observed, bounds = _inputs(1)
    errors[0, 3] = 2.0
    errors[0, 5] = 1e30
    observed[0, 5] = False
    assert max_excess_from_bounds(errors, observed, bounds)[0] == pytest.approx(1.0)


def test_single_exceeding_field_is_not_diluted_unlike_the_mean():
    errors, observed, bounds = _inputs(1)
    errors[0, 0] = 13.0
    peak = max_excess_from_bounds(errors, observed, bounds)[0]
    mean = excess_from_bounds(errors, observed, bounds)[0]
    assert peak == pytest.approx(12.0)
    assert mean == pytest.approx(12.0 / N_FIELDS)


def test_max_is_never_below_the_mean_excess():
    rng = np.random.default_rng(0)
    errors = rng.chisquare(1.0, size=(200, N_FIELDS))
    bounds = rng.uniform(0.5, 2.0, size=(200, N_FIELDS))
    observed = rng.random((200, N_FIELDS)) > 0.2
    peak = max_excess_from_bounds(errors, observed, bounds)
    mean = excess_from_bounds(errors, observed, bounds)
    assert (peak >= mean - 1e-12).all()


def test_equals_mean_when_exactly_one_field_is_observed():
    rng = np.random.default_rng(1)
    errors = rng.chisquare(1.0, size=(50, N_FIELDS))
    bounds = rng.uniform(0.5, 2.0, size=(50, N_FIELDS))
    observed = np.zeros((50, N_FIELDS), dtype=bool)
    observed[np.arange(50), rng.integers(0, N_FIELDS, 50)] = True
    np.testing.assert_allclose(
        max_excess_from_bounds(errors, observed, bounds),
        excess_from_bounds(errors, observed, bounds),
    )


def test_uses_the_same_reference_as_the_mean_variant():
    errors, observed, bounds = _inputs(1)
    bounds[0, 4] = 5.0
    errors[0, 4] = 5.5
    errors[0, 6] = 1.25
    assert max_excess_from_bounds(errors, observed, bounds)[0] == pytest.approx(0.5)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_bounds_are_rejected(bad):
    errors, observed, bounds = _inputs(1)
    bounds[0, 0] = bad
    with pytest.raises(ValueError, match="Bounds must be finite"):
        max_excess_from_bounds(errors, observed, bounds)


def test_bounds_shape_mismatch_is_rejected():
    errors, observed, bounds = _inputs(2)
    with pytest.raises(ValueError, match="Bounds shape"):
        max_excess_from_bounds(errors, observed, bounds[:1])


def test_invalid_residuals_are_rejected():
    errors, observed, bounds = _inputs(1)
    errors[0, 0] = -1.0
    with pytest.raises(ValueError, match="nonnegative"):
        max_excess_from_bounds(errors, observed, bounds)


def test_score_m1_adds_availability_to_the_peak():
    peak = np.array([0.0, 2.0, 5.0])
    availability = np.array([0.1, 0.2, 0.3])
    np.testing.assert_allclose(score_m1(peak, availability), [0.1, 2.2, 5.3])


def test_score_m1_matches_b1_composition_rule():
    values = np.array([0.5, 1.5])
    availability = np.array([0.25, 0.75])
    np.testing.assert_array_equal(score_m1(values, availability), score_b1(values, availability))


def test_score_m1_rejects_shape_mismatch_and_non_finite():
    with pytest.raises(ValueError, match="same shape"):
        score_m1(np.zeros(3), np.zeros(2))
    with pytest.raises(ValueError, match="finite"):
        score_m1(np.array([np.nan]), np.array([0.1]))
