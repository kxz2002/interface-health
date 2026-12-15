import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from scripts import export_service_a0_m1 as exporter
from scripts import service_prior_off as prior_off
from src.service.modeling.availability import fit_availability
from src.service.modeling.temporal import TemporalPredictor, score_temporal, temporal_inputs
from src.service.modeling.training import EXECUTION, RESOURCE
from src.service.preparation import file_digest


@pytest.fixture
def prepared():
    identity = pd.DataFrame(
        [
            ("b", "N1", "svc", 15000),
            ("a", "N1", "svc", 0),
            ("c", "N1", "svc", 30000),
            ("gap", "N1", "svc", 60000),
            ("other-service", "N1", "other", 45000),
            ("d", "N2", "svc", 45000),
            ("e", "N3", "svc", 45000),
            ("f", "N4", "svc", 45000),
            ("cal", "N5", "svc", 45000),
            ("fault", "F", "svc", 45000),
        ],
        columns=["sample_id", "case_id", "canonical_service_id", "window_start_ms"],
    )
    ids = identity.sample_id.tolist()
    roles = ["fit"] * 8 + ["calibration", "test"]
    labels = identity[["sample_id", "case_id"]].assign(
        label=[0] * 9 + [1], label_source=["normal_run_reference"] * 9 + ["fault"]
    )
    values = pd.DataFrame(
        np.arange(len(ids) * 12).reshape(-1, 12) + 1,
        columns=[*RESOURCE, *EXECUTION, "log0", "log1", "log2", "log3"],
        index=ids,
    )
    masks = pd.DataFrame(True, index=values.index, columns=values.columns)
    masks.loc["b", [RESOURCE[0], *EXECUTION, "log1"]] = False
    log_columns = values.columns[-4:].tolist()

    def frame(table, columns):
        return table[columns].rename_axis("sample_id").reset_index()

    return SimpleNamespace(
        sample_ids=tuple(ids),
        identity=identity,
        splits=identity[["sample_id", "case_id"]].assign(split=roles),
        labels=labels,
        lists=SimpleNamespace(fit=ids[:8], calibration=["cal"], lists_hash="fixture-lists"),
        numeric={
            "values": frame(values, RESOURCE + EXECUTION),
            "masks": frame(masks, RESOURCE + EXECUTION),
        },
        logs={
            "masks": {sample_id: sample_id != "d" for sample_id in ids},
            "statistics": {
                "state_hash": "fixture-stats",
                "feature_order": log_columns,
                "values": frame(values, log_columns),
                "masks": frame(masks, log_columns),
            },
        },
        provenance={"log_statistics_state_hash": "fixture-stats"},
        versions={"evaluation_version": prior_off.validate_matrix()["main"]},
        hashes={"fixture": "input"},
    )


def _inputs(prepared):
    prior = fit_availability(prepared, prepared.lists.fit)
    return temporal_inputs(prepared, sample_ids=prepared.lists.fit, availability_prior=prior), prior


def test_exported_hidden_prediction_and_prediction_loss_match_a0(prepared):
    inputs, prior = _inputs(prepared)
    model = TemporalPredictor()
    hidden, prediction = exporter._predict(model, inputs, batch_size=3)
    full = temporal_inputs(prepared, availability_prior=prior)
    selected = [full["ids"].index(sample_id) for sample_id in inputs["ids"]]
    np.testing.assert_array_equal(inputs["context"], full["context"][selected])
    np.testing.assert_array_equal(inputs["prior_logits"], full["prior_logits"][selected])
    with torch.no_grad():
        context = torch.from_numpy(full["context"][selected])
        _, state = model.recurrent(context)
        expected, _ = model(context, torch.from_numpy(full["prior_logits"][selected]))
    np.testing.assert_allclose(hidden, state[-1].numpy(), atol=1e-6, rtol=1e-6)
    np.testing.assert_allclose(prediction, expected.numpy(), atol=1e-6, rtol=1e-6)
    loss = np.where(inputs["observed"], (prediction - inputs["values"]) ** 2, 0).sum(axis=1)
    loss /= inputs["observed"].sum(axis=1).clip(min=1)
    scores = score_temporal(model, full, inputs["ids"], batch_size=3)
    np.testing.assert_allclose(loss, scores.value_loss, atol=1e-6, rtol=1e-6)
    assert not model.recurrent._forward_hooks


def test_forward_parity_failure_removes_hook(prepared, monkeypatch):
    inputs, _ = _inputs(prepared)
    model = TemporalPredictor()
    forward = model.forward

    def mismatched(*args):
        prediction, logits = forward(*args)
        return prediction + 1, logits

    monkeypatch.setattr(model, "forward", mismatched)
    with pytest.raises(AssertionError):
        exporter._predict(model, inputs, batch_size=3)
    assert not model.recurrent._forward_hooks


def test_same_observed_columns_define_both_modality_means(prepared):
    inputs, _ = _inputs(prepared)
    values = inputs["values"]
    prediction = np.broadcast_to(np.arange(12, dtype=np.float32), values.shape)
    target, a0, valid = exporter._modality_summaries(values, prediction, inputs["observed"])
    row = inputs["ids"].index("b")
    assert valid[row].tolist() == [True, False, True]
    assert a0[row].tolist() == pytest.approx([1.5, 0, (8 + 10 + 11) / 3])
    assert target[row, [0, 2]].tolist() == pytest.approx(
        [values[row, [1, 2]].mean(), values[row, [8, 10, 11]].mean()]
    )
    np.testing.assert_array_equal(np.isnan(target), ~valid)
    assert not valid[inputs["ids"].index("d"), 2]


def test_histories_are_right_aligned_and_do_not_bridge_gaps(prepared):
    inputs, _ = _inputs(prepared)
    windows = exporter._fit_windows(prepared, inputs, 4, 15000)
    assert set(windows["sample_id"]) == set(prepared.lists.fit)
    assert set(windows["split_ids"]) == {"fit"}
    row = inputs["ids"].index("c")
    assert windows["history_ids"][row].tolist() == ["", "", "a", "b"]
    assert windows["history_valid"][row].tolist() == [False, False, True, True]
    assert not windows["history_valid"][inputs["ids"].index("gap")].any()
    inputs["history_ids"]["b"] = ["c"]
    with pytest.raises(ValueError, match="Noncausal or misaligned history"):
        exporter._fit_windows(prepared, inputs, 4, 15000)
    inputs["history_ids"]["b"] = ["a"]
    inputs["context"][inputs["ids"].index("b"), -1, 0] = 100.0
    with pytest.raises(ValueError, match="History tensor differs"):
        exporter._fit_windows(prepared, inputs, 4, 15000)


@pytest.fixture
def frozen_runs(tmp_path, prepared, monkeypatch):
    inputs, prior = _inputs(prepared)
    prepared_dir = tmp_path / "prepared"
    prepared_run = prepared_dir / "run"
    prepared_run.mkdir(parents=True)
    prior_off._write_json(prepared_run / "config.json", {})
    provenance = {"input_hashes": prepared.hashes}
    prior_off._write_json(prepared_run / "provenance.json", provenance)
    prior_off._write_json(prepared_dir / "status.json", {"run_id": "prepared", "status": "success"})
    prior_off._write_json(
        prepared_dir / "manifest.json",
        {
            "run_id": "prepared",
            "stage": "prepare",
            "status": "success",
            "mlflow_run_id": None,
            "config_sha256": file_digest(prepared_run / "config.json"),
            "provenance": provenance,
            "artifacts": {"config": prior_off._artifact_record(prepared_dir, "run/config.json")},
        },
    )
    monkeypatch.setattr(exporter, "PREPARED_SHA256", file_digest(prepared_dir / "manifest.json"))
    monkeypatch.setattr(
        exporter, "read_prepared", lambda _: (None, prepared, {"provenance": provenance})
    )
    m3_root = tmp_path / "m3"
    m3_root.mkdir()
    locked_code = tmp_path / "training-code"
    code_lines = []
    for relative in prior_off.CODE_PATHS.values():
        path = locked_code / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((exporter.ROOT / relative).read_bytes() + b"\n# Training source\n")
        code_lines.append(f"{file_digest(path)}  {relative}\n")
    (m3_root / "code-path.txt").write_text(str(locked_code), encoding="utf-8")
    (m3_root / "code.sha256").write_text("".join(code_lines), encoding="utf-8")
    lines = ["arm\tseed\tmanifest_sha256\tcheckpoint_sha256\toutput\n"]
    for seed in prior_off.SEEDS:
        config = prior_off.frozen_config("A0", seed)
        model = TemporalPredictor()
        run = m3_root / "train" / f"A0-s{seed}"
        provenance = prior_off._run_provenance(config, prepared, prepared_dir, inputs, prior)
        provenance["code_sha256"] = {
            key: file_digest(locked_code / relative)
            for key, relative in prior_off.CODE_PATHS.items()
        }
        history = [
            dict(
                epoch=epoch,
                mean_loss=1,
                clip_rate=0,
                initial_backbone_sha256="backbone",
                ordered_fit_ids_sha256="fit-order",
            )
            for epoch in range(1, config["training"]["epochs"] + 1)
        ]
        record = prior_off._publish_train(
            run, config, provenance, model, history, prepared, inputs, prior
        )
        lines.append(
            f"A0\t{seed}\t{file_digest(run / 'manifest.json')}\t"
            f"{record['artifacts']['checkpoint.pt']['sha256']}\t{run}\n"
        )
        lines.append(f"A-split\t{seed}\t{'0' * 64}\t{'0' * 64}\tunused\n")
    lock = m3_root / "checkpoint-sha256.tsv"
    lock.write_text("".join(lines), encoding="utf-8")
    (m3_root / "checkpoint-sha256.sha256").write_text(file_digest(lock), encoding="utf-8")
    return prepared_dir, m3_root


def test_five_seed_export_with_frozen_run_validation(frozen_runs, tmp_path, monkeypatch):
    def frozen_temporal_inputs(fit_view, context_windows, *, availability_prior):
        assert set(fit_view.sample_ids) == set(fit_view.lists.fit)
        return temporal_inputs(fit_view, context_windows, availability_prior=availability_prior)

    monkeypatch.setattr(exporter, "temporal_inputs", frozen_temporal_inputs)
    output = tmp_path / "export"
    assert exporter.export(*frozen_runs, output, batch_size=3) == output
    manifest_path = output / "manifest.json"
    report = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert report["seeds"] == list(prior_off.SEEDS)
    assert report["normal_fit_cases"] == ["N1", "N2", "N3", "N4"]
    assert report["runtime_sha256"] == exporter.content_hash(report["runtime"])
    assert (output / "manifest.sha256").read_text().split()[0] == file_digest(manifest_path)
    for seed, record in report["runs"].items():
        npz = output / f"A0-s{seed}.npz"
        assert record["artifact"]["sha256"] == file_digest(npz)
        checkpoint = frozen_runs[1] / "train" / f"A0-s{seed}" / "run/checkpoint.pt"
        assert record["checkpoint_sha256"] == file_digest(checkpoint)
        with np.load(npz, allow_pickle=False) as arrays:
            assert set(arrays.files) == {
                "sample_id",
                "case_ids",
                "service_ids",
                "split_ids",
                "window_start_ms",
                "hidden_state",
                "numeric_prediction",
                "target_summary",
                "target_valid",
                "a0_prediction",
                "history_ids",
                "history_valid",
            }
            assert arrays["hidden_state"].shape == (8, 32)
            assert arrays["numeric_prediction"].shape == (8, 12)
            assert not {"cal", "fault"} & set(arrays["sample_id"])
            assert arrays["history_ids"].shape == (8, 4)
            assert arrays["target_valid"].dtype == bool
            np.testing.assert_array_equal(
                np.isnan(arrays["target_summary"]), ~arrays["target_valid"]
            )
            assert np.isfinite(arrays["a0_prediction"]).all()
    with pytest.raises(FileExistsError):
        exporter.export(*frozen_runs, output)


def test_tampered_checkpoint_never_publishes_export(frozen_runs, tmp_path):
    checkpoint = frozen_runs[1] / "train/A0-s73/run/checkpoint.pt"
    with checkpoint.open("ab") as stream:
        stream.write(b"tamper")
    output = tmp_path / "export"
    with pytest.raises(ValueError, match="artifact hash mismatch"):
        exporter.export(*frozen_runs, output)
    assert not output.exists()


def test_changed_locked_a0_class_fails_compatibility_check(tmp_path):
    relative = Path(prior_off.CODE_PATHS["temporal"])
    source = (exporter.ROOT / relative).read_text(encoding="utf-8")
    modified = source.replace(
        "self.output = nn.Linear(hidden_dim, 15)", "self.output = nn.Linear(hidden_dim, 16)", 1
    )
    assert modified != source
    path = tmp_path / relative
    path.parent.mkdir(parents=True)
    path.write_text(modified, encoding="utf-8")
    with pytest.raises(ValueError, match="differs from the locked M3 predictor"):
        exporter._verify_locked_a0(tmp_path)
