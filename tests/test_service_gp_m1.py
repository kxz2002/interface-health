import json

import numpy as np
import pytest

from scripts import service_gp_m1 as runner
from src.service.modeling.config import content_hash


def _write_manifest(root, manifest):
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    (root / "manifest.sha256").write_text(f"{runner._digest(path)}  manifest.json\n")


def _write_seed(root, seed, manifest, arrays):
    name = f"A0-s{seed}.npz"
    path = root / name
    np.savez_compressed(path, **arrays)
    manifest["runs"][str(seed)] = {
        "artifact": {"path": name, "sha256": runner._digest(path), "bytes": path.stat().st_size},
        "checkpoint_sha256": f"{seed:064x}",
        "training": {"manifest_sha256": f"{seed + 1:064x}"},
    }


@pytest.fixture
def export_bundle(tmp_path):
    root = tmp_path / "export"
    root.mkdir()
    cases = list("abcd")
    windows = 6
    ids = [f"{case}-{index}" for case in cases for index in range(windows)]
    size = len(ids)
    history = np.full((size, 4), "", dtype="U3")
    for index, sample in enumerate(ids):
        case, moment = sample.split("-")
        for lag in range(1, min(int(moment), 4) + 1):
            history[index, -lag] = f"{case}-{int(moment) - lag}"
    rng = np.random.default_rng(17)
    values = rng.normal(size=(size, 12)).astype(np.float32)
    a0 = np.stack(
        [values[:, start:stop].mean(axis=1) for start, stop in [(0, 3), (3, 8), (8, 12)]], axis=1
    )
    arrays = {
        "sample_id": np.asarray(ids),
        "case_ids": np.repeat(cases, windows),
        "service_ids": np.repeat("api", size),
        "split_ids": np.repeat("fit", size),
        "window_start_ms": np.tile(np.arange(windows) * 15000, len(cases)),
        "history_ids": history,
        "history_valid": history != "",
        "target_summary": rng.normal(size=(size, 3)).astype(np.float32),
        "target_valid": np.ones((size, 3), dtype=bool),
        "a0_prediction": a0,
        "numeric_prediction": values,
        "hidden_state": rng.normal(size=(size, 4)).astype(np.float32),
    }
    arrays["target_valid"][0, 2] = False
    arrays["target_summary"][0, 2] = np.nan
    arrays["a0_prediction"][0, 2] = 0
    runtime = {"device": "cuda"}
    manifest = {
        "schema_version": "service-a0-m1-export-v1",
        "scope": "normal_fit_only",
        "seeds": list(runner.SEEDS),
        "runs": {},
        "normal_fit_cases": cases,
        "prepared": {"path": str(tmp_path / "prepared"), "manifest_sha256": runner.PREPARED_SHA256},
        "m3_lock": {"path": str(tmp_path / "m3")},
        "runtime": runtime,
        "runtime_sha256": content_hash(runtime),
        "code_sha256": {"export.py": "a" * 64},
        "rows": size,
        "window_ms": 15000,
        "history_lags_ms": list(runner.HISTORY_LAGS),
        "modality_order": list(runner.MODALITIES),
        "modality_column_bounds": [0, 3, 8, 12],
        "feature_order": [f"feature_{index}" for index in range(12)],
        "fit_ids_sha256": content_hash({"ids": ids}),
        "fit_context_sha256": content_hash(
            {key: row[row != ""].tolist() for key, row in zip(ids, history)}
        ),
    }
    for seed in runner.SEEDS:
        _write_seed(root, seed, manifest, arrays)
    _write_manifest(root, manifest)
    return root, manifest, arrays


def test_cli_reports_all_seeds_matched_folds_and_missingness(export_bundle, tmp_path):
    root, manifest, _ = export_bundle
    output = tmp_path / "gp-m1"
    assert runner.main(["--export-dir", str(root), "--output-dir", str(output)]) == 0
    report = json.loads((output / "summary.json").read_text())
    assert set(report["seeds"]) == set(map(str, runner.SEEDS))
    assert set(report["by_held_out_case"]) == set(manifest["normal_fit_cases"])
    assert "not end-to-end" in report["limitation"]
    assert report["across_seeds"]["gp_mse"]["n_seeds"] == 5
    for seed in runner.SEEDS:
        path = output / f"seed-{seed}.json"
        detail = json.loads(path.read_text())
        metadata = report["seeds"][str(seed)]
        assert metadata["report"]["sha256"] == runner._digest(path)
        assert detail["gate"]["pooled_missingness_r2"] is None
        assert detail["gate"]["missingness_status"] == "not_estimable"
        fold = detail["folds"][0]
        assert fold["held_out_case"] == "a"
        assert set(fold["pca_fit_ids"]).isdisjoint(fold["held_out_ids"])
        assert fold["overall"]["paired_windows"] == 5
        assert fold["overall"]["effective_window_coverage"] == pytest.approx(5 / 6)
        assert fold["overall"]["observed_cells"] == 17
        assert fold["overall"]["effective_cell_coverage"] == pytest.approx(15 / 17)
        assert fold["overall"]["unavailable_gp_reasons"] == {"missing_history": 2}
        assert fold["strata"]["missing"]["available"] == 0
        assert fold["strata"]["missing"]["gp_mse"] is None
        assert fold["modalities"]["log"]["observed_cells"] == 5
        assert metadata["pooled_folds"]["effective_cell_coverage"] == pytest.approx(60 / 71)
    with pytest.raises(FileExistsError):
        runner.run(root, output)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ("manifest", "sidecar mismatch"),
        ("artifact", "artifact hash or size mismatch"),
        ("split", "only and all four"),
        ("case", "only and all four"),
        ("history", "Noncausal"),
        ("placeholder", "masked A0 placeholders"),
        ("seed_drift", "targets differ across seeds"),
    ],
)
def test_input_corruption_fails_before_fitting(
    export_bundle, tmp_path, monkeypatch, change, message
):
    root, manifest, arrays = export_bundle
    output = tmp_path / "gp-m1"
    if change == "manifest":
        (root / "manifest.json").write_text("{}", encoding="utf-8")
    elif change == "artifact":
        (root / "A0-s73.npz").write_bytes(b"invalid")
    else:
        if change == "split":
            arrays["split_ids"] = np.repeat("calibration", manifest["rows"])
        elif change == "case":
            arrays["case_ids"][0] = "z"
        elif change == "history":
            arrays["history_ids"][1, -1] = "a-1"
        elif change == "placeholder":
            arrays["a0_prediction"][0, 2] = 1.0
        elif change == "seed_drift":
            arrays["target_summary"][0, 0] += 1
        _write_seed(root, 73, manifest, arrays)
        _write_manifest(root, manifest)
    monkeypatch.setattr(
        runner.gp, "run_gp_m1", lambda *args, **kwargs: pytest.fail("Started fitting")
    )
    with pytest.raises(ValueError, match=message):
        runner.run(root, output)
    assert not output.exists()
