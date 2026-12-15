import numpy as np
import pandas as pd
import pytest

from scripts.service_support_exploration import _numeric_scores, prediction_batch


def test_prediction_batch_exposes_history_without_current_targets():
    inputs = {
        "identity": pd.DataFrame(
            {
                "sample_id": ["a", "b"],
                "case_id": ["case", "case"],
                "canonical_service_id": ["service", "service"],
                "window_start_ms": [0, 15000],
            }
        ),
        "context": np.zeros((2, 4, 28)),
        "history_ids": {"a": [], "b": ["a"]},
    }
    splits = pd.Series(["test", "test"], index=["a", "b"])
    hidden = np.zeros((2, 32))
    numeric = np.zeros((2, 12))
    inputs["values"] = np.ones_like(numeric)
    batch = prediction_batch(inputs, splits, [0, 1], hidden, numeric)
    assert batch["history_ids"].tolist() == [["", "", "", ""], ["", "", "", "a"]]
    assert batch["history_valid"].dtype == np.bool_
    assert "values" not in batch and "observed" not in batch
    with pytest.raises(ValueError, match="Partial or cross-split history"):
        prediction_batch(inputs, splits, [1], hidden, numeric)


def test_support_scores_keep_availability_and_exact_fallback():
    batch = {
        "sample_id": np.array(["a", "b"]),
        "numeric_prediction": np.array([[2, 5], [7, 6]], dtype=np.float32),
    }
    inputs = {
        "values": np.ones((2, 2), dtype=np.float32),
        "observed": np.array([[True, False], [False, True]]),
    }
    frozen = pd.DataFrame(
        {
            "sample_id": ["b", "a"],
            "score": [25.125, 1.25],
            "value_loss": [25, 1],
            "availability_loss": [0.125, 0.25],
        }
    )
    changed = batch["numeric_prediction"].copy()
    changed[1] = [100, 3]
    actual = _numeric_scores(changed, batch, inputs, {"a": 0, "b": 1}, frozen, ["b", "a"])
    assert actual.sample_id.tolist() == ["a", "b"]
    assert actual.availability_loss.tolist() == [0.25, 0.125]
    assert actual.score.tolist() == [1.25, 4.125]
