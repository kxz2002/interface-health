import hashlib
import json

import numpy as np
import pandas as pd
import pytest

import scripts.service_prior_off as prior_off


def test_stop_config_only_changes_correction_mode():
    split = prior_off.frozen_config("A-split", 7)
    stop = prior_off.frozen_config("A-Stop", 7)
    assert stop["training"]["correction_mode"] == "stop"
    split["training"].pop("correction_mode", None)
    stop["training"].pop("correction_mode")
    assert stop == split


def test_m3_lock_requires_sidecar_and_rejects_duplicate_or_tampered_rows(tmp_path):
    code_root = tmp_path / "code"
    (code_root / "scripts").mkdir(parents=True)
    (code_root / "src/service/modeling").mkdir(parents=True)
    files = {
        "scripts/service_prior_off.py": b"script",
        "src/service/modeling/temporal.py": b"temporal",
    }
    for relative, content in files.items():
        path = code_root / relative
        path.write_bytes(content)
    lock = tmp_path / "lock"
    lock.mkdir()
    (lock / "code-path.txt").write_text(str(code_root) + "\n", encoding="utf-8")
    code_lines = []
    for relative in files:
        digest = hashlib.sha256((code_root / relative).read_bytes()).hexdigest()
        code_lines.append(f"{digest}  {relative}")
    (lock / "code.sha256").write_text("\n".join(code_lines) + "\n", encoding="utf-8")
    rows = ["arm\tseed\tmanifest_sha256\tcheckpoint_sha256\toutput"]
    for arm in prior_off.TRAINING_ARMS:
        for seed in prior_off.SEEDS:
            rows.append(f"{arm}\t{seed}\t{'a' * 64}\t{'b' * 64}\t{arm}-{seed}")
    checkpoint = lock / "checkpoint-sha256.tsv"
    checkpoint.write_text("\n".join(rows) + "\n", encoding="utf-8")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    (lock / "checkpoint-sha256.sha256").write_text(
        f"{digest}  checkpoint-sha256.tsv\n", encoding="utf-8"
    )

    parsed = prior_off._read_m3_lock(lock)
    assert set(parsed["runs"]) == {
        (arm, seed) for arm in prior_off.TRAINING_ARMS for seed in prior_off.SEEDS
    }

    (lock / "checkpoint-sha256.sha256").write_text("0" * 64 + "  checkpoint-sha256.tsv\n")
    with pytest.raises(ValueError, match="sidecar"):
        prior_off._read_m3_lock(lock)

    checkpoint.write_text("\n".join(rows + [rows[1]]) + "\n", encoding="utf-8")
    changed_digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    (lock / "checkpoint-sha256.sha256").write_text(
        f"{changed_digest}  checkpoint-sha256.tsv\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="duplicate"):
        prior_off._read_m3_lock(lock)


def test_default_evaluation_manifest_keeps_m3_schema_shape(tmp_path):
    for name in prior_off._evaluation_artifact_names(has_local=False):
        path = tmp_path / name
        path.write_text("{}\n" if path.suffix == ".json" else "", encoding="utf-8")
    prior_off._write_evaluation_manifest(tmp_path, "run", False, ("cpu", "torch.float32"))
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert "include_stop" not in manifest
    assert manifest["inference_paths"] == list(prior_off.INFERENCE_PATHS)


def test_include_stop_runs_the_opt_in_matrix_on_cpu(monkeypatch, tmp_path):
    from scripts.service_model import check_run
    from src.service.modeling.availability import fit_availability
    from src.service.modeling.runs import RunRecorder
    from src.service.modeling.temporal import temporal_inputs
    from tests.test_service_prior_off_protocol import _synthetic_prepared

    prepared = _synthetic_prepared()
    prepared_path = tmp_path / "prepared"
    with RunRecorder(
        prepared_path,
        {"tracking_uri": f"sqlite:///{(tmp_path / 'tracking.db').as_posix()}"},
        {"stage": "prepare", "lists_hash": prepared.lists.lists_hash, "parents": {}},
    ) as recorder:
        recorder.publish({"prepared": {"sample_ids": list(prepared.sample_ids)}})
    assert check_run(prepared_path)["stage"] == "prepare"

    monkeypatch.setattr(prior_off, "read_prepared", lambda path: (None, prepared, None))
    original_config = prior_off._run_config

    def cpu_tiny_config(arm, seed, device=None):
        config = original_config(arm, seed, "cpu")
        config["training"].update(epochs=1, batch_size=4)
        return config

    monkeypatch.setattr(prior_off, "_run_config", cpu_tiny_config)
    prior = fit_availability(prepared, prepared.lists.fit)
    inputs = temporal_inputs(prepared, 4, availability_prior=prior)
    protocol = {"prepared": prior_off._reference(prepared_path)}
    main_ids = {
        "normal-test",
        "cpu-pos",
        "disk-pos",
        "transaction-pos",
        "httpabort-pos",
        "unscored",
    }
    local_ids = {"cpu-pos", "cpu-pre", "disk-pos", "disk-pre"}
    labels = prepared.labels.set_index("sample_id")
    main_rows = labels.loc[sorted(main_ids)].assign(scored=lambda frame: frame.index != "unscored")
    local_rows = labels.loc[sorted(local_ids)].assign(scored=True)
    monkeypatch.setattr(
        prior_off,
        "load_protocol",
        lambda *args: (protocol, prepared, inputs, prior, main_rows, local_rows),
    )

    frozen_code = tmp_path / "frozen-code"
    for relative in prior_off.CODE_PATHS.values():
        snapshot = frozen_code / relative
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        snapshot.write_bytes((prior_off.ROOT / relative).read_bytes() + b"\n# M3 snapshot\n")
    old_code = {
        key: prior_off.file_digest(frozen_code / path) for key, path in prior_off.CODE_PATHS.items()
    }
    current_provenance = prior_off._run_provenance

    def m3_provenance(*args):
        provenance = current_provenance(*args)
        if provenance["arm"] in prior_off.TRAINING_ARMS:
            provenance["code_sha256"] = old_code
        return provenance

    run_paths = {arm: {} for arm in (*prior_off.TRAINING_ARMS, prior_off.STOP_ARM)}
    for arm in run_paths:
        for seed in prior_off.SEEDS:
            root = tmp_path / f"{arm}-{seed}"
            with monkeypatch.context() as patch:
                patch.setattr(prior_off, "_run_provenance", m3_provenance)
                prior_off.train_one(prepared_path, root, arm, seed, device="cpu")
            run_paths[arm][str(seed)] = root.name

    runs_path = tmp_path / "runs.json"
    runs_path.write_text(json.dumps(run_paths), encoding="utf-8")
    lock = tmp_path / "m3-lock"
    lock.mkdir()
    (lock / "code-path.txt").write_text(str(frozen_code) + "\n", encoding="utf-8")
    code_lines = [
        f"{prior_off.file_digest(frozen_code / relative)}  {relative}"
        for relative in prior_off.CODE_PATHS.values()
    ]
    (lock / "code.sha256").write_text("\n".join(code_lines) + "\n", encoding="utf-8")
    lock_rows = ["arm\tseed\tmanifest_sha256\tcheckpoint_sha256\toutput"]
    for arm in prior_off.TRAINING_ARMS:
        for seed in prior_off.SEEDS:
            root = tmp_path / run_paths[arm][str(seed)]
            lock_rows.append(
                f"{arm}\t{seed}\t{prior_off.file_digest(root / 'manifest.json')}\t"
                f"{prior_off.file_digest(root / 'run/checkpoint.pt')}\t{root}"
            )
    lock_file = lock / "checkpoint-sha256.tsv"
    lock_file.write_text("\n".join(lock_rows) + "\n", encoding="utf-8")
    (lock / "checkpoint-sha256.sha256").write_text(
        f"{prior_off.file_digest(lock_file)}  checkpoint-sha256.tsv\n", encoding="utf-8"
    )

    output = tmp_path / "evaluation-stop"
    args = (prepared_path, tmp_path / "bundle", tmp_path / "acceptance", runs_path)
    with pytest.raises(ValueError, match="supplied together"):
        prior_off.evaluate_matrix(*args, output, include_stop=True)
    prior_off.evaluate_matrix(*args, output, device="cpu", include_stop=True, m3_lock_dir=lock)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["include_stop"] is True
    assert manifest["inference_paths"] == [*prior_off.INFERENCE_PATHS, prior_off.STOP_ARM]
    stop = prior_off._json(output / "A-Stop.json")
    off = prior_off._json(output / "A-Off.json")
    assert set(stop) == set(map(str, prior_off.SEEDS))
    for seed, record in stop.items():
        assert record["pairing"] == off[seed]["pairing"]
        assert record["correction_mode"] == "off"
        assert set(record["backbone_export_replay"]) == {"calibration", "main", "local"}
        calibration = pd.read_parquet(output / record["score_artifacts"]["calibration"]["path"])
        assert set(calibration.sample_id) == set(prepared.lists.calibration)
        assert record["q99"] == np.quantile(calibration.score, 0.99, method="linear")
        root = tmp_path / run_paths[prior_off.STOP_ARM][seed]
        assert prior_off._json(root / "run/provenance.json")["arm"] == "A-Stop"
        probe = prior_off._json(root / "run/training_history.json")[0]["fit_gradients"]
        assert probe["fit_ids"] == sorted(prepared.lists.fit)
    assert {"A-Stop_vs_A0", "A-Stop_vs_A-Off"} <= set(prior_off._json(output / "comparisons.json"))

    failed = tmp_path / "failed"
    actual_read = prior_off.read_train_run

    def unpaired(*args, **kwargs):
        payload, digest, pairing = actual_read(*args, **kwargs)
        if args[1] == prior_off.STOP_ARM:
            pairing = {**pairing, "ordered_fit_ids_sha256": ["different"]}
        return payload, digest, pairing

    with monkeypatch.context() as patch:
        patch.setattr(prior_off, "read_train_run", unpaired)
        with pytest.raises(ValueError, match="Unpaired A-Stop"):
            prior_off.evaluate_matrix(*args, failed, include_stop=True, m3_lock_dir=lock)
    assert not failed.exists()
    prior_manifest = tmp_path / run_paths["A0"]["7"] / "manifest.json"
    prior_manifest.write_bytes(prior_manifest.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="manifest differs from frozen lock"):
        prior_off.evaluate_matrix(*args, failed, include_stop=True, m3_lock_dir=lock)
    assert not failed.exists()


def test_backbone_replay_matches_by_id_and_rejects_component_drift(monkeypatch):
    scores = pd.DataFrame(
        {
            "sample_id": ["b", "a"],
            "score": [3.0, 4.0],
            "value_loss": [1.0, 2.0],
            "availability_loss": [2.0, 2.0],
        }
    )
    export = scores.iloc[::-1].copy()
    monkeypatch.setattr(prior_off, "_score_frame", lambda *args: export)
    assert prior_off._verify_backbone_scores(None, None, scores, "test")["sample_count"] == 2
    export.loc[0, "availability_loss"] = 3.0
    with pytest.raises(ValueError, match="Exported backbone score mismatch"):
        prior_off._verify_backbone_scores(None, None, scores, "test")
