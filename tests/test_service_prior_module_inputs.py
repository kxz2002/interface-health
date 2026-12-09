import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.service.modeling.neighbors import load_neighbors, neighbor_inputs, neighbors_sha256

STEP = 15000
NEIGHBORS = {
    "A": ["B", "C", "D"],
    "B": ["A", "C", "D"],
    "C": ["A", "B", "D"],
    "D": ["A", "B", "C"],
}


def _write(tmp_path, neighbors, name="n.json"):
    path = tmp_path / name
    path.write_text(json.dumps({"neighbors": neighbors}))
    return path


def _build(rows, fit_ids=None):
    """rows: (case, service, partition, window_index, availability triple)."""
    identity, splits, availability = [], [], []
    for number, (case, service, partition, window, avail) in enumerate(rows):
        identity.append(
            dict(
                sample_id=f"s{number}",
                case_id=case,
                canonical_service_id=service,
                window_start_ms=1000 + window * STEP,
            )
        )
        splits.append(dict(sample_id=f"s{number}", split=partition))
        availability.append(avail)
    identity = pd.DataFrame(identity)
    splits = pd.DataFrame(splits)
    if fit_ids is None:
        fit_ids = splits.sample_id[splits.split == "fit"].tolist()
    prepared = SimpleNamespace(
        identity=identity, splits=splits, lists=SimpleNamespace(fit=tuple(fit_ids))
    )
    inputs = dict(
        ids=identity.sample_id.tolist(),
        identity=identity,
        availability=np.asarray(availability, dtype=np.float32),
    )
    return prepared, inputs


def _full_rows(case="c1", partition="fit", windows=(0, 1, 2)):
    rows = []
    for window in windows:
        for index, service in enumerate("ABCD"):
            avail = [float((index + window + bit) % 2) for bit in range(3)]
            rows.append((case, service, partition, window, avail))
    return rows


def _row(prepared, inputs, case, service, window, partition="fit"):
    identity = inputs["identity"]
    mask = (
        (identity.case_id == case)
        & (identity.canonical_service_id == service)
        & (identity.window_start_ms == 1000 + window * STEP)
    )
    assert mask.sum() == 1
    return int(np.flatnonzero(mask)[0])


def test_shape_dtype_and_order():
    prepared, inputs = _build(_full_rows())
    out = neighbor_inputs(prepared, inputs, NEIGHBORS, "same_window")
    assert out.shape == (len(inputs["ids"]), 12)
    assert out.dtype == np.float32


def test_same_window_reads_neighbor_current_window_in_file_order():
    prepared, inputs = _build(_full_rows())
    out = neighbor_inputs(prepared, inputs, NEIGHBORS, "same_window")
    target = _row(prepared, inputs, "c1", "A", 1)
    expected = np.concatenate(
        [inputs["availability"][_row(prepared, inputs, "c1", s, 1)] for s in NEIGHBORS["A"]]
        + [np.ones(3)]
    )
    np.testing.assert_array_equal(out[target], expected)


def test_history_reads_previous_window():
    prepared, inputs = _build(_full_rows())
    out = neighbor_inputs(prepared, inputs, NEIGHBORS, "history")
    target = _row(prepared, inputs, "c1", "A", 2)
    expected = np.concatenate(
        [inputs["availability"][_row(prepared, inputs, "c1", s, 1)] for s in NEIGHBORS["A"]]
        + [np.ones(3)]
    )
    np.testing.assert_array_equal(out[target], expected)


def test_history_first_window_is_missing():
    prepared, inputs = _build(_full_rows())
    out = neighbor_inputs(prepared, inputs, NEIGHBORS, "history")
    target = _row(prepared, inputs, "c1", "A", 0)
    np.testing.assert_array_equal(out[target], np.zeros(12, dtype=np.float32))


def test_missing_neighbor_window_zeroes_only_that_neighbor():
    rows = [r for r in _full_rows() if not (r[1] == "C" and r[3] == 1)]
    prepared, inputs = _build(rows)
    out = neighbor_inputs(prepared, inputs, NEIGHBORS, "same_window")
    target = _row(prepared, inputs, "c1", "A", 1)
    np.testing.assert_array_equal(out[target, 3:6], np.zeros(3))
    np.testing.assert_array_equal(out[target, 9:], [1.0, 0.0, 1.0])
    assert out[target, 0:3].any() or out[target, 6:9].any()


@pytest.mark.parametrize("mode", ["history", "same_window"])
def test_fit_partition_neighbor_outside_fit_ids_is_missing(mode):
    prepared, inputs = _build(_full_rows())
    excluded = _row(prepared, inputs, "c1", "B", 1)
    fit_ids = [i for i in inputs["ids"] if i != inputs["ids"][excluded]]
    prepared, inputs = _build(_full_rows(), fit_ids=fit_ids)
    out = neighbor_inputs(prepared, inputs, NEIGHBORS, mode)
    window = 1 if mode == "same_window" else 2
    target = _row(prepared, inputs, "c1", "A", window)
    np.testing.assert_array_equal(out[target, 0:3], np.zeros(3))
    np.testing.assert_array_equal(out[target, 9:], [0.0, 1.0, 1.0])


def test_non_fit_partition_ignores_fit_id_list():
    rows = _full_rows(partition="calibration")
    prepared, inputs = _build(rows, fit_ids=[])
    out = neighbor_inputs(prepared, inputs, NEIGHBORS, "same_window")
    target = _row(prepared, inputs, "c1", "A", 1)
    np.testing.assert_array_equal(out[target, 9:], np.ones(3))


def test_no_leak_across_cases_or_partitions():
    rows = [
        ("c1", "A", "fit", 1, [1.0, 1.0, 1.0]),
        ("c2", "B", "fit", 1, [1.0, 1.0, 1.0]),
        ("c1", "C", "calibration", 1, [1.0, 1.0, 1.0]),
        ("c1", "D", "fit", 1, [0.0, 1.0, 0.0]),
        ("c1", "B", "fit", 0, [1.0, 0.0, 1.0]),
    ]
    prepared, inputs = _build(rows)
    same = neighbor_inputs(prepared, inputs, NEIGHBORS, "same_window")
    target = _row(prepared, inputs, "c1", "A", 1)
    np.testing.assert_array_equal(same[target, 9:], [0.0, 0.0, 1.0])
    np.testing.assert_array_equal(same[target, 6:9], [0.0, 1.0, 0.0])
    hist = neighbor_inputs(prepared, inputs, NEIGHBORS, "history")
    np.testing.assert_array_equal(hist[target, 9:], [1.0, 0.0, 0.0])
    np.testing.assert_array_equal(hist[target, 0:3], [1.0, 0.0, 1.0])


def test_deterministic():
    prepared, inputs = _build(_full_rows())
    first = neighbor_inputs(prepared, inputs, NEIGHBORS, "history")
    second = neighbor_inputs(prepared, inputs, NEIGHBORS, "history")
    np.testing.assert_array_equal(first, second)


def test_does_not_mutate_inputs():
    prepared, inputs = _build(_full_rows())
    before = inputs["availability"].copy()
    neighbor_inputs(prepared, inputs, NEIGHBORS, "history")
    np.testing.assert_array_equal(inputs["availability"], before)


def test_invalid_mode_raises():
    prepared, inputs = _build(_full_rows())
    with pytest.raises(ValueError, match="mode"):
        neighbor_inputs(prepared, inputs, NEIGHBORS, "future")


def test_neighbor_service_absent_from_data_raises():
    rows = [r for r in _full_rows() if r[1] != "D"]
    prepared, inputs = _build(rows)
    with pytest.raises(ValueError, match="D"):
        neighbor_inputs(prepared, inputs, NEIGHBORS, "history")


def test_target_not_in_neighbor_file_raises():
    prepared, inputs = _build(_full_rows())
    incomplete = {target: listed for target, listed in NEIGHBORS.items() if target != "C"}
    with pytest.raises(ValueError, match="C"):
        neighbor_inputs(prepared, inputs, incomplete, "history")


def test_load_neighbors_roundtrip(tmp_path):
    path = _write(tmp_path, NEIGHBORS)
    assert load_neighbors(path) == NEIGHBORS


@pytest.mark.parametrize(
    "bad",
    [
        {"A": ["B", "C"]},
        {"A": ["B", "C", "D", "E"]},
        {"A": ["A", "C", "D"]},
        {"A": ["B", "B", "D"]},
        {"A": "BCD"},
        {},
    ],
)
def test_load_neighbors_rejects_bad_format(tmp_path, bad):
    with pytest.raises(ValueError):
        load_neighbors(_write(tmp_path, bad))


def test_load_neighbors_rejects_missing_key_and_bad_json(tmp_path):
    path = tmp_path / "x.json"
    path.write_text(json.dumps({"other": 1}))
    with pytest.raises(ValueError):
        load_neighbors(path)
    path.write_text("not json")
    with pytest.raises(ValueError):
        load_neighbors(path)


def test_sha256_matches_hashlib(tmp_path):
    path = _write(tmp_path, NEIGHBORS)
    assert neighbors_sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()


def test_frozen_neighbor_files_load():
    for name in ["gpg_neighbors_top_v1.json", "gpg_neighbors_random_v1.json"]:
        loaded = load_neighbors(f"configs/service/{name}")
        assert loaded and all(len(v) == 3 for v in loaded.values())
