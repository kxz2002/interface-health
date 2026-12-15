import json

import numpy as np
import pytest

from src.service.modeling.prior_exploration_gp_eval import fit_transformer


def _fit_arrays():
    return {
        "sample_id": np.array(["c", "a", "b", "gap"]),
        "case_ids": np.array(["normal1", "normal1", "normal2", "normal2"]),
        "split_ids": np.repeat("fit", 4),
        "service_ids": np.repeat("known", 4),
        "history_valid": np.array(
            [[False, False, False, True]] * 3 + [[False, False, False, False]]
        ),
        "hidden_state": np.array([[1.0, 2.0], [2.0, 1.0], [4.0, 3.0], [np.nan, np.nan]]),
        "target_summary": np.array([[1.0, np.nan, -4.0]] * 3 + [[100.0, 100.0, 100.0]]),
        "target_valid": np.array([[True, False, True]] * 3 + [[True, True, True]]),
    }


def _query_arrays():
    return {
        "numeric_prediction": np.tile(np.arange(12, dtype=np.float32), (3, 1)),
        "hidden_state": np.array([[2.0, 1.0], [np.nan, np.nan], [4.0, 3.0]]),
        "service_ids": np.array(["known", "known", "unknown"]),
        "history_valid": np.array([[False, False, False, slot] for slot in [True, False, True]]),
    }


def test_reuses_frozen_gates_and_preserves_fallback_and_field_contrasts():
    transformer = fit_transformer(_fit_arrays())
    query = _query_arrays()
    base = query["numeric_prediction"].copy()
    result = transformer.predict(query)
    assert set(result) == {"B-GP", "B-ConstGate", "B-Linear"}
    for output in result.values():
        assert output.shape == base.shape and output.dtype == base.dtype
        np.testing.assert_array_equal(output[1:], base[1:])
        np.testing.assert_array_equal(output[:, :8], base[:, :8])
        np.testing.assert_allclose(np.diff(output[0, 8:]), np.diff(base[0, 8:]))

    summary = np.array([[1.0, 5.0, 9.5]])
    gp = transformer.gp.predict(query["hidden_state"][:1], ["known"], summary)
    assert result["B-GP"][0, 8:].mean() == pytest.approx(gp.prediction[0, 2])
    assert result["B-ConstGate"][0, 8:].mean() == pytest.approx(2.75)
    assert result["B-Linear"][0, 8:].mean() == pytest.approx(-4.0)
    np.testing.assert_array_equal(query["numeric_prediction"], base)


def test_prediction_ignores_query_labels_and_availability_logits():
    transformer = fit_transformer(_fit_arrays())
    query = _query_arrays()
    expected = transformer.predict(query)
    unused = np.full((3, 3), np.nan)
    with_extra_columns = transformer.predict(
        {**query, "target_summary": unused, "target_valid": unused, "availability_logits": unused}
    )
    for arm in expected:
        np.testing.assert_array_equal(with_extra_columns[arm], expected[arm])


def test_manifest_is_strict_json_and_invariant_to_fit_order():
    fit = _fit_arrays()
    manifest = fit_transformer(fit).manifest()
    assert manifest == json.loads(json.dumps(manifest, allow_nan=False))
    assert manifest == fit_transformer({key: value[::-1] for key, value in fit.items()}).manifest()
    assert manifest["pca_fit_ids"] == ["a", "b", "c"]
    assert manifest["fit_rows"] == 4
    assert set(manifest["supports"]) == {"known::0", "known::2"}
    assert manifest["supports"]["known::2"]["inducing_ids"] == ["a", "b", "c"]


def test_rejects_non_fit_rows():
    fit = _fit_arrays()
    fit["split_ids"] = np.array(["fit", "fit", "fit", "calibration"])
    with pytest.raises(ValueError, match="only Normal fit"):
        fit_transformer(fit)
