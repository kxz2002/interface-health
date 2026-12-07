import json

import numpy as np
import pandas as pd
import pytest

from scripts.service_prior_module_signal import (
    availability_pattern_codes,
    block_bootstrap_ci,
    common_window_counts,
    conditional_log_losses,
    ensure_frozen_json,
    holm_adjust,
    mutual_information,
    neighbor_context,
    select_neighbors,
    select_random_neighbors,
    sha256_file,
    squared_residuals,
    verify_artifacts,
    within_stratum_permutation_test,
    write_frozen_json,
)

STEP = 15000


def pattern_table(columns: dict[str, np.ndarray], runs: dict[str, int]) -> pd.DataFrame:
    rows = []
    for run, length in runs.items():
        for service, series in columns.items():
            for index in range(length):
                rows.append(
                    dict(
                        sample_id=f"{run}|{service}|{index}",
                        run_id=run,
                        canonical_service_id=service,
                        window_start_ms=1_000_000 + index * STEP,
                        pattern=int(series[run][index]),
                    )
                )
    return pd.DataFrame(rows)


def neighbor_fixture():
    rng = np.random.default_rng(123)
    lengths = {"N1": 150, "N2": 150, "F1": 300}
    base = {run: rng.choice([7, 7, 7, 6, 3, 4], size=n) for run, n in lengths.items()}
    flips = {
        run: np.where(rng.random(n) < 0.2, rng.integers(0, 8, n), base[run])
        for run, n in lengths.items()
    }
    series = {
        "S1": base,
        "S2": {run: base[run].copy() for run in lengths},
        "S3": {run: base[run].copy() for run in lengths},
        "S4": flips,
        "S5": {run: rng.choice([7, 7, 7, 6, 3, 4], size=n) for run, n in lengths.items()},
    }
    # F1 是故障 Case：S2、S3 在其中与 S1 脱钩，S5 恰好复制 S1；选取若读了故障窗，排序会变
    series["S2"]["F1"] = rng.choice([7, 6, 3, 4], size=lengths["F1"])
    series["S3"]["F1"] = rng.choice([7, 6, 3, 4], size=lengths["F1"])
    series["S5"]["F1"] = base["F1"].copy()
    table = pattern_table(series, lengths)
    short = table[(table.canonical_service_id == "S1") & (table.run_id == "N1")].copy()
    short = short[short.window_start_ms < 1_000_000 + 100 * STEP]
    short["canonical_service_id"] = "S6"
    return pd.concat([table, short], ignore_index=True)


def fit_ids_of(table, runs=("N1", "N2")):
    return set(table.sample_id[table.run_id.isin(runs)])


def test_pattern_codes_follow_resource_execution_log_bit_order():
    masks = pd.DataFrame(
        dict(
            resource_valid=[True, True, False, True, False],
            execution_quality_status=["OBSERVED", "NO_OBSERVATIONS", "OBSERVED", "OBSERVED", "X"],
            log_quality_status=[
                "OBSERVED",
                "NO_OBSERVATIONS_COLLECTION_PRESENT",
                "OBSERVED",
                "COLLECTION_PARTIAL_WINDOW",
                "OBSERVED",
            ],
        )
    )
    assert availability_pattern_codes(masks).tolist() == [7, 4, 3, 6, 1]


def test_pattern_codes_reject_missing_columns():
    with pytest.raises(ValueError, match="columns"):
        availability_pattern_codes(pd.DataFrame(dict(resource_valid=[True])))


def test_mutual_information_known_values():
    x = np.array([0, 0, 1, 1] * 25)
    assert mutual_information(x, x) == pytest.approx(np.log(2))
    y = np.array([0, 1, 0, 1] * 25)
    assert mutual_information(x, y) == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError, match="length"):
        mutual_information(x, y[:-1])


def test_neighbors_pick_top_mi_break_ties_by_id_and_apply_common_window_floor():
    table = neighbor_fixture()
    chosen = select_neighbors(table, fit_ids_of(table), targets=["S1"], m=3, min_common=200)
    assert [item["service"] for item in chosen["S1"]] == ["S2", "S3", "S4"]
    assert all(item["common_windows"] >= 200 for item in chosen["S1"])
    counts = common_window_counts(table, fit_ids_of(table))
    assert counts.loc["S1", "S6"] == 100


def test_neighbors_ignore_fault_and_other_windows_and_are_deterministic():
    table = neighbor_fixture()
    fit = fit_ids_of(table)
    with_fault = select_neighbors(table, fit, targets=["S1", "S5"])
    without = select_neighbors(table[table.run_id != "F1"], fit, targets=["S1", "S5"])
    assert with_fault == without
    assert select_neighbors(table, fit, targets=["S1", "S5"]) == with_fault
    leaked = select_neighbors(table, set(table.sample_id), targets=["S1"])
    assert [i["service"] for i in leaked["S1"]] != [i["service"] for i in with_fault["S1"]]
    assert "S5" not in [item["service"] for item in with_fault["S1"]]


def test_neighbors_exclude_self_and_raise_when_fewer_than_m_eligible():
    table = neighbor_fixture()
    chosen = select_neighbors(table, fit_ids_of(table), targets=["S2"])
    assert "S2" not in [item["service"] for item in chosen["S2"]]
    with pytest.raises(ValueError, match="S6"):
        select_neighbors(table, fit_ids_of(table), targets=["S6"])


def test_random_neighbors_are_seeded_exclude_self_and_respect_common_floor():
    table = neighbor_fixture()
    fit = fit_ids_of(table)
    targets = ["S1", "S2", "S3", "S4", "S5"]
    first = select_random_neighbors(table, fit, targets=targets, seed=0)
    again = select_random_neighbors(table, fit, targets=targets, seed=0)
    other = select_random_neighbors(table, fit, targets=targets, seed=1)
    assert first == again
    assert first != other
    for target, items in first.items():
        names = [item["service"] for item in items]
        assert len(names) == len(set(names)) == 3
        assert target not in names and "S6" not in names
        assert all(item["common_windows"] >= 200 for item in items)


def test_random_neighbors_raise_when_pool_too_small():
    table = neighbor_fixture()
    with pytest.raises(ValueError, match="S6"):
        select_random_neighbors(table, fit_ids_of(table), targets=["S6"], seed=0)


def context_fixture():
    rows = []
    for index in range(6):
        for service, pattern in [("T", 7), ("A", 7 if index % 2 == 0 else 6), ("B", 7)]:
            if service == "B" and index == 2:
                continue
            rows.append(
                dict(
                    sample_id=f"{service}{index}",
                    run_id="c",
                    canonical_service_id=service,
                    window_start_ms=index * STEP,
                    pattern=pattern,
                )
            )
    return pd.DataFrame(rows)


def test_neighbor_context_history_uses_previous_window_and_marks_absent():
    part = context_fixture()
    result = neighbor_context(part, {"T": ["A", "B"]}, mode="history", granularity="full")
    result = result.set_index("sample_id")
    assert result.loc["T0", "context"] == 8 * 9 + 8
    assert result.loc["T1", "context"] == 7 * 9 + 7
    assert result.loc["T2", "context"] == 6 * 9 + 7
    assert result.loc["T3", "context"] == 7 * 9 + 8


def test_neighbor_context_same_window_and_coarse_levels():
    part = context_fixture()
    result = neighbor_context(part, {"T": ["A", "B"]}, mode="same_window", granularity="coarse")
    result = result.set_index("sample_id")
    assert result.loc["T0", "context"] == 2 * 3 + 2
    assert result.loc["T1", "context"] == 1 * 3 + 2
    assert result.loc["T2", "context"] == 2 * 3 + 0


def test_neighbor_context_rejects_unknown_options():
    part = context_fixture()
    with pytest.raises(ValueError, match="mode"):
        neighbor_context(part, {"T": ["A"]}, mode="future", granularity="full")
    with pytest.raises(ValueError, match="granularity"):
        neighbor_context(part, {"T": ["A"]}, mode="history", granularity="x")


def loss_frames(informative: bool, size=600, seed=0):
    rng = np.random.default_rng(seed)
    neighbor_state = rng.integers(0, 2, size)
    if informative:
        target = np.where(neighbor_state == 1, 7, 3)
    else:
        target = rng.choice([7, 3], size)
    frame = pd.DataFrame(dict(service="T", pattern=target, context=neighbor_state))
    return frame


def test_conditional_loss_improves_when_context_is_informative():
    fit = loss_frames(True, seed=0)
    evaluation = loss_frames(True, seed=1)
    losses = conditional_log_losses(fit, evaluation, kappa=8.0)
    assert (losses.loss_prior - losses.loss_neighbors).mean() > 0.4


def test_conditional_loss_not_better_when_context_is_independent():
    fit = loss_frames(False, seed=0)
    evaluation = loss_frames(False, seed=1)
    losses = conditional_log_losses(fit, evaluation, kappa=8.0)
    assert (losses.loss_prior - losses.loss_neighbors).mean() < 0.02


def test_conditional_loss_prior_matches_laplace_formula():
    fit = pd.DataFrame(dict(service=["T"] * 4, pattern=[7, 7, 7, 3], context=[0, 0, 0, 0]))
    evaluation = pd.DataFrame(dict(service=["T"], pattern=[3], context=[5]))
    losses = conditional_log_losses(fit, evaluation, kappa=8.0)
    assert losses.loss_prior.iloc[0] == pytest.approx(-np.log((1 + 1) / (4 + 8)))
    assert losses.loss_neighbors.iloc[0] == pytest.approx(losses.loss_prior.iloc[0])


def test_conditional_loss_rejects_unknown_service():
    fit = pd.DataFrame(dict(service=["T"], pattern=[7], context=[0]))
    evaluation = pd.DataFrame(dict(service=["U"], pattern=[7], context=[0]))
    with pytest.raises(ValueError, match="U"):
        conditional_log_losses(fit, evaluation, kappa=8.0)


def test_block_bootstrap_is_seeded_and_covers_mean():
    values = np.concatenate([np.full(10, 1.0), np.full(10, 3.0)])
    blocks = np.repeat([0, 1], 10)
    first = block_bootstrap_ci(values, blocks, n_boot=500, seed=0)
    assert first == block_bootstrap_ci(values, blocks, n_boot=500, seed=0)
    assert first["mean"] == pytest.approx(2.0)
    assert first["ci_low"] <= 2.0 <= first["ci_high"]
    assert first["ci_low"] >= 1.0 and first["ci_high"] <= 3.0
    constant = block_bootstrap_ci(np.full(20, 0.5), blocks, n_boot=200, seed=0)
    assert constant["ci_low"] == constant["ci_high"] == pytest.approx(0.5)


def permutation_fixture(effect: float, seed=0):
    rng = np.random.default_rng(seed)
    services = np.repeat(["a", "b", "c"], 300)
    groups = rng.choice([7, 6, 3], size=900, p=[0.6, 0.3, 0.1])
    scale = np.where(services == "a", 1.0, np.where(services == "b", 3.0, 0.5))
    values = scale * rng.gamma(2.0, 1.0, 900) + effect * (groups == 3)
    return values, groups, services


def test_permutation_detects_group_effect():
    values, groups, services = permutation_fixture(effect=1.5)
    result = within_stratum_permutation_test(values, groups, services, n_perm=500, seed=0)
    assert result["p_value"] < 0.01


def test_permutation_is_stratified_so_service_confounding_is_not_signal():
    rng = np.random.default_rng(5)
    services = np.repeat(["a", "b"], 400)
    groups = np.where(services == "a", rng.choice([7, 3], 800, p=[0.9, 0.1]), 7)
    groups[400:] = rng.choice([7, 3], 400, p=[0.1, 0.9])
    values = np.where(services == "a", 1.0, 5.0) + rng.normal(0, 0.1, 800)
    result = within_stratum_permutation_test(values, groups, services, n_perm=500, seed=0)
    assert result["p_value"] > 0.05


def test_permutation_is_seeded_and_skips_small_groups():
    values, groups, services = permutation_fixture(effect=0.0)
    groups = groups.copy()
    groups[:5] = 0
    first = within_stratum_permutation_test(values, groups, services, n_perm=200, seed=0)
    assert first == within_stratum_permutation_test(values, groups, services, n_perm=200, seed=0)
    assert first["skipped_groups"] == {"0": 5}
    assert {row["group"] for row in first["groups"]} == {3, 6, 7}


def test_holm_adjust_is_monotone_and_capped():
    adjusted = holm_adjust([0.01, 0.04, 0.03, 0.5])
    assert adjusted == pytest.approx([0.04, 0.09, 0.09, 0.5])
    assert all(0 <= value <= 1 for value in adjusted)


def test_squared_residuals_reproduce_value_loss_of_score_temporal():
    from src.service.modeling.temporal import TemporalPredictor, score_temporal, temporal_inputs
    from tests.test_service_model_temporal import fixture

    prepared, _ = fixture()
    inputs = temporal_inputs(prepared)
    model = TemporalPredictor()
    ids = {"test", "calibration", "fit-003"}
    errors, observed, value_loss, services = squared_residuals(model, inputs, ids)
    reference = score_temporal(model, inputs, ids)
    np.testing.assert_allclose(value_loss, reference.value_loss, rtol=1e-6)
    assert errors.shape == observed.shape == (3, 12)
    assert (errors[~observed] == 0).all()
    assert list(services) == reference.canonical_service_id.astype(str).tolist()


def test_write_frozen_json_refuses_overwrite_and_hash_matches(tmp_path):
    path = tmp_path / "neighbors.json"
    write_frozen_json(path, {"a": 1})
    assert json.loads(path.read_text()) == {"a": 1}
    digest = sha256_file(path)
    assert len(digest) == 64
    with pytest.raises(FileExistsError):
        write_frozen_json(path, {"a": 2})
    assert sha256_file(path) == digest


def test_ensure_frozen_json_accepts_identical_rerun_and_rejects_drift(tmp_path):
    path = tmp_path / "neighbors.json"
    ensure_frozen_json(path, {"a": 1})
    digest = sha256_file(path)
    ensure_frozen_json(path, {"a": 1})
    assert sha256_file(path) == digest
    with pytest.raises(ValueError, match="frozen"):
        ensure_frozen_json(path, {"a": 2})


def test_verify_artifacts_checks_hash_and_reports_missing_unchecked(tmp_path):
    (tmp_path / "data").mkdir()
    payload = b"abc"
    (tmp_path / "data" / "a.bin").write_bytes(payload)
    import hashlib

    manifest = {
        "artifacts": {
            "a": dict(path="data/a.bin", bytes=3, sha256=hashlib.sha256(payload).hexdigest()),
            "provenance": dict(path="run/provenance.json", bytes=1, sha256="0" * 64),
        }
    }
    assert verify_artifacts(tmp_path, manifest, prefix="data/") == ["run/provenance.json"]
    manifest["artifacts"]["a"]["sha256"] = "1" * 64
    with pytest.raises(ValueError, match="data/a.bin"):
        verify_artifacts(tmp_path, manifest, prefix="data/")


def test_permutation_p_value_is_scale_invariant():
    values, groups, services = permutation_fixture(effect=1.5)
    base = within_stratum_permutation_test(values, groups, services, n_perm=200, seed=0)
    tiny = within_stratum_permutation_test(values * 1e-9, groups, services, n_perm=200, seed=0)
    assert tiny["p_value"] == base["p_value"]
    assert tiny["p_value"] < 0.05
