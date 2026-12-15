import json

import numpy as np
import pytest

from scripts import service_hmm_m1 as runner


@pytest.fixture
def export(tmp_path, monkeypatch):
    path = tmp_path / "export" / "manifest.json"
    path.parent.mkdir()
    n = 32
    rows = n * len(runner.CASES)
    monkeypatch.setattr(runner, "FROZEN_ROWS", rows)
    ids = np.array([f"sample-{idx:03}" for idx in range(rows)])
    history_ids = np.full((rows, 4), "", dtype=ids.dtype)
    for i in range(rows):
        for lag in range(1, min(4, i % n) + 1):
            history_ids[i, -lag] = ids[i - lag]
    t = np.tile(np.arange(n), len(runner.CASES))
    regimes = ((t // 8) % 2) * 2 - 1
    target = np.repeat(regimes[:, None].astype(float), 3, axis=1)
    target[1, 2] = np.nan
    data = dict(
        sample_id=ids,
        case_ids=np.repeat(runner.CASES, n),
        service_ids=np.repeat("svc", rows),
        split_ids=np.repeat("fit", rows),
        window_start_ms=t * runner.WINDOW_MS,
        history_ids=history_ids,
        history_valid=history_ids != "",
        target_summary=target,
        target_valid=np.isfinite(target),
        hidden_state=np.column_stack((regimes, np.sin(t) * 0.05)),
        numeric_prediction=np.zeros((rows, 12)),
        a0_prediction=np.zeros((rows, 3)),
    )
    context = {
        name: slots[mask].tolist()
        for name, slots, mask in zip(ids, history_ids, data["history_valid"])
    }
    runtime = {"device": "cpu"}
    metadata = dict(
        schema_version="service-a0-m1-export-v1",
        scope="normal_fit_only",
        prepared={"manifest_sha256": runner.PREPARED_SHA},
        seeds=list(runner.SEEDS),
        rows=rows,
        normal_fit_cases=list(runner.CASES),
        window_ms=runner.WINDOW_MS,
        history_lags_ms=list(runner.LAGS),
        modality_order=list(runner.MODALITIES),
        modality_column_bounds=[0, 3, 8, 12],
        feature_order=[f"feature-{i}" for i in range(12)],
        runtime=runtime,
        runtime_sha256=runner._content_sha(runtime),
        fit_ids_sha256=runner._content_sha({"ids": ids.tolist()}),
        fit_context_sha256=runner._content_sha(context),
        runs={},
    )
    for seed in runner.SEEDS:
        artifact = path.parent / f"A0-s{seed}.npz"
        np.savez_compressed(artifact, **data)
        metadata["runs"][str(seed)] = dict(
            checkpoint_sha256="a" * 64,
            artifact=dict(
                path=artifact.name, bytes=artifact.stat().st_size, sha256=runner._sha(artifact)
            ),
        )
    path.write_text(json.dumps(metadata), encoding="utf-8")
    path.with_name("manifest.sha256").write_text(
        f"{runner._sha(path)}  manifest.json\n", encoding="ascii"
    )
    return path, metadata, data


def test_cli_runs_all_folds_and_preserves_matched_id_denominators(export, tmp_path):
    path, _, _ = export
    destination = tmp_path / "result"
    assert runner.main(["--manifest", str(path), "--output", str(destination)]) == 0
    report = json.loads((destination / "manifest.json").read_text())
    assert set(report["seeds"]) == set(map(str, runner.SEEDS))
    assert len(list(destination.glob("*.npz"))) == 20
    fold = report["seeds"]["7"]["folds"][runner.CASES[0]]
    assert fold["fit_rows"] == 96 and fold["held_out_rows"] == 32
    assert fold["modalities"]["log"]["target_valid"] == 31
    assert fold["modalities"]["log"]["matched_cells"] == 30
    assert fold["services"]["svc"]["persistence"]["adjacent_pairs"] == 30
    audit = destination / fold["audit"]["path"]
    assert runner._sha(audit) == fold["audit"]["sha256"]
    with np.load(audit, allow_pickle=False) as stored:
        assert stored["sample_id"][stored["matched"][:, 2]][0] == "sample-002"
        assert stored["C-HMM_reason"][0, 2] == "no_history"
        np.testing.assert_array_equal(stored["C-HMM_prediction"][0], stored["a0_prediction"][0])
    with pytest.raises(ValueError, match="new directory"):
        runner.run(path, destination)


def test_rejects_noncausal_history_and_invalid_target(export):
    _, metadata, data = export
    with pytest.raises(ValueError, match="exact same-group"):
        history_ids = data["history_ids"].copy()
        history_ids[1, -1] = data["sample_id"][2]
        runner._validate_arrays({**data, "history_ids": history_ids}, metadata)
    target = np.nan_to_num(data["target_summary"])
    with pytest.raises(ValueError, match="Invalid target"):
        runner._validate_arrays({**data, "target_summary": target}, metadata)


def test_runner_rejects_corrupt_npz_before_creating_output(export, tmp_path):
    path, _, _ = export
    with (path.parent / "A0-s73.npz").open("ab") as handle:
        handle.write(b"changed")
    output = tmp_path / "result"
    with pytest.raises(ValueError, match="artifact checksum or size"):
        runner.run(path, output)
    assert not output.exists()


def test_transition_alignment_corrects_state_swap_and_rejects_drift():
    original = dict(
        emission_hidden_centroids=[[-1, 0], [1, 0]], transition=[[0.95, 0.05], [0.20, 0.80]]
    )
    swapped = dict(
        emission_hidden_centroids=[[1, 0], [-1, 0]], transition=[[0.80, 0.20], [0.05, 0.95]]
    )
    records = dict.fromkeys(runner.CASES, original)
    records[runner.CASES[1]] = swapped
    result = runner._align_states(records)
    assert result["failure_reasons"] == []
    assert result["max_pairwise_transition_difference"] == 0
    records[runner.CASES[1]] = dict(swapped, transition=[[0.58, 0.42], [0.05, 0.95]])
    assert runner._align_states(records)["failure_reasons"] == ["unstable_aligned_transition"]
    records[runner.CASES[1]] = dict(swapped, emission_hidden_centroids=[[0, 0], [0, 0]])
    assert any("ambiguous" in reason for reason in runner._align_states(records)["failure_reasons"])


def test_posterior_persistence_rejects_single_state_and_excludes_gaps_and_ties():
    sticky_posterior = np.repeat([[0.9, 0.1], [0.2, 0.8]], 16, axis=0)
    times = np.arange(32) * runner.WINDOW_MS
    times[4:] += runner.WINDOW_MS
    sticky_posterior[10] = [0.5, 0.5]
    result = runner._persistence(sticky_posterior, times)
    assert result["adjacent_pairs"] == 28
    assert result["failure_reasons"] == []
    degenerate = runner._persistence(np.repeat([[0.9, 0.1]], 32, axis=0), times)
    assert "held_out_state_occupancy_degenerate" in degenerate["failure_reasons"]
    assert "insufficient_held_out_persistence" in degenerate["failure_reasons"]


def test_fold_gate_cannot_pass_low_coverage_or_equivalent_control():
    overall = {"reference_mse": {"C-HMM": 0.5, "C-NoTransition": 0.5, "C-SingleState": 0.8}}
    modalities = {
        "resource": {"coverage": 0.79},
        "execution": {"coverage": 0.8},
        "log": {"coverage": None},
    }
    failures, gains = runner._fold_error_failures(modalities, overall)
    assert failures == [
        "resource:insufficient_matched_coverage",
        "log:insufficient_matched_coverage",
        "C-NoTransition:insufficient_paired_reference_mse_gain",
    ]
    assert gains["C-NoTransition"] == 0
