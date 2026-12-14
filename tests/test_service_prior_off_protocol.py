import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.service_prior_off import (
    LOCAL_CASES,
    PROTECTED_CASES,
    SEEDS,
    _mechanism_decision,
    _protect_output,
    _score_scope,
    aggregate_deltas,
    calibrate_q99,
    decide_metrics,
    frozen_config,
    inference_mode,
    replacement_protection,
    require_shared_checkpoint,
    validate_matrix,
)


def _effects(main=(0.0, 0.0), local=0.0):
    return {metric: {"mean": value} for metric, value in zip(("auroc", "ap"), main)}, {
        case: {metric: {"mean": local} for metric in ("auroc", "ap")} for case in LOCAL_CASES
    }


def test_matrix_and_configs_are_isolated_and_use_only_new_seeds():
    matrix = validate_matrix()
    assert tuple(matrix["seeds"]) == SEEDS
    assert matrix["training_runs"] == 10
    assert matrix["inference_paths"] == 15
    assert frozen_config("A0", 7)["training"]["seed"] == 7
    assert frozen_config("A-split", 73)["training"]["correction"]["arm"] == "A-split"
    with pytest.raises(ValueError, match="Unknown"):
        frozen_config("A-Off", 7)
    with pytest.raises(ValueError, match="Unknown"):
        frozen_config("A0", 42)
    assert inference_mode("A-Full") == "full"
    assert inference_mode("A-Off") == "off"
    assert inference_mode("A0") is None


def test_outputs_cannot_be_written_under_data_or_raw():
    roots = (
        Path(__file__).resolve().parents[1] / "data",
        Path(__file__).resolve().parents[1] / "raw",
    )
    for root in roots:
        with pytest.raises(ValueError, match="raw/ or data/"):
            _protect_output(root / "prior-off-test", [])


def test_calibration_is_exact_and_scoring_uses_strict_greater():
    scores = pd.DataFrame({"sample_id": ["a", "b", "c"], "score": [1.0, 2.0, 3.0]})
    threshold = calibrate_q99(scores, {"a", "b", "c"})
    assert threshold == pytest.approx(2.98)
    frame = _evaluation_rows(["a", "b", "c"], [0, 1, 1])
    values = scores.assign(score=[threshold, threshold, 4.0], value_loss=0.0, availability_loss=0.0)
    report, _ = _score_scope(frame, values, threshold)
    assert report["pooled"]["q99_recall"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="exactly"):
        calibrate_q99(scores.iloc[:2], {"a", "b", "c"})


def test_single_class_metrics_are_null():
    rows = _evaluation_rows(["a", "b"], [0, 0])
    scores = pd.DataFrame(
        {
            "sample_id": ["a", "b"],
            "score": [0.1, 0.2],
            "value_loss": [0.1, 0.2],
            "availability_loss": 0.0,
        }
    )
    reports, _ = _score_scope(rows, scores, 0.15)
    report = reports["pooled"]
    assert report["auroc"] is None
    assert report["ap"] is None
    assert report["reason"] == "single_class"


def test_decision_uses_paired_seed_means_and_tolerance_boundary():
    deltas = {"auroc": {"mean": -0.001}, "ap": {"mean": 0.001}}
    local = {case: {metric: {"mean": 0.2} for metric in ("auroc", "ap")} for case in LOCAL_CASES}
    assert decide_metrics(deltas, local)["path"] == "local"
    deltas["ap"]["mean"] = -0.001000001
    assert decide_metrics(deltas, local)["path"] == "failed"


def test_local_decision_requires_main_tie_and_records_each_positive_case_metric():
    main = {
        "auroc": {"mean": 0.001},
        "ap": {"mean": -0.001},
    }
    local = {case: {metric: {"mean": 0.0} for metric in ("auroc", "ap")} for case in LOCAL_CASES}
    local[LOCAL_CASES[0]]["auroc"]["mean"] = 0.1
    local[LOCAL_CASES[1]]["ap"]["mean"] = 0.2
    decision = decide_metrics(main, local)
    assert decision["path"] == "local"
    assert decision["local_paths"] == [
        (LOCAL_CASES[0], "auroc"),
        (LOCAL_CASES[1], "ap"),
    ]

    main["auroc"]["mean"] = 0.001001
    assert decide_metrics(main, local)["path"] == "failed"


def test_mechanism_requires_same_winning_path_and_rejects_full_success():
    overall = {"path": "overall", "local_paths": []}
    failed = {"path": "failed", "local_paths": []}
    local_cpu = {"path": "local", "local_paths": [(LOCAL_CASES[0], "auroc")]}
    local_disk = {"path": "local", "local_paths": [(LOCAL_CASES[1], "auroc")]}

    assert _mechanism_decision(overall, failed, overall)["supported"] is True
    assert _mechanism_decision(overall, failed, local_cpu)["supported"] is False
    assert _mechanism_decision(local_cpu, failed, local_cpu)["supported"] is True
    assert _mechanism_decision(local_cpu, failed, local_disk)["supported"] is False


def test_missing_pair_is_not_silently_judged():
    assert aggregate_deltas([1.0, 1.0, 1.0, 1.0, None], [0.0] * 5)["mean"] is None
    local = {case: {metric: {"mean": None} for metric in ("auroc", "ap")} for case in LOCAL_CASES}
    assert decide_metrics({"auroc": {"mean": 0.0}, "ap": {"mean": 0.0}}, local)["path"] == "pending"


def test_shared_checkpoint_bytes_are_required(tmp_path):
    first = tmp_path / "full.pt"
    second = tmp_path / "off.pt"
    first.write_bytes(b"checkpoint")
    second.write_bytes(b"checkpoint")
    assert len(require_shared_checkpoint(first, second)) == 64
    second.write_bytes(b"different")
    with pytest.raises(ValueError, match="same checkpoint"):
        require_shared_checkpoint(first, second)


def test_replacement_protection_records_transitions_and_all_gates():
    baseline = {"n1", "n2"}
    candidate = {"n2", "n3"}
    report = replacement_protection(
        [(baseline, candidate)] * 5,
        normal_count=100,
        protected_recall_deltas={case: [0.0] * 5 for case in PROTECTED_CASES},
        same_direction=[True, True, True, True, False],
    )
    assert report["normal_alarm_delta_mean"] == pytest.approx(0.0)
    assert report["normal_alarm_ok"]
    assert report["protected_recall_ok"]
    assert report["same_direction_ok"]
    assert report["transitions"]["7"]["added"] == ["n3"]


def _synthetic_prepared():
    from types import SimpleNamespace

    fit_ids = [f"fit-{index}" for index in range(4)]
    calibration_ids = [f"cal-{index}" for index in range(2)]
    test_ids = [
        "normal-test",
        "cpu-pos",
        "cpu-pre",
        "disk-pos",
        "disk-pre",
        "transaction-pos",
        "httpabort-pos",
        "unscored",
    ]
    sample_ids = fit_ids + calibration_ids + test_ids
    cases = (
        ["normal-fit"] * 4
        + ["normal-cal"] * 2
        + [
            "normal-test",
            *([LOCAL_CASES[0]] * 2),
            *([LOCAL_CASES[1]] * 2),
            *PROTECTED_CASES,
            LOCAL_CASES[0],
        ]
    )
    splits = ["fit"] * 4 + ["calibration"] * 2 + ["test"] * len(test_ids)
    rng = np.random.default_rng(3)
    feature_columns = [
        "cpu_cores",
        "memory_usage_ratio",
        "process_count",
        "observation_count",
        "duration_mean_ms",
        "duration_p95_ms",
        "duration_max_ms",
        "error_rate",
    ]
    values = pd.DataFrame(rng.normal(size=(len(sample_ids), 8)), columns=feature_columns)
    values.insert(0, "sample_id", sample_ids)
    masks = values.copy()
    masks[feature_columns] = True
    quality = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "resource_valid": True,
            "execution_valid": True,
        }
    )
    statistics = [f"stat-{index}" for index in range(4)]
    stats_values = pd.DataFrame(rng.normal(size=(len(sample_ids), 4)), columns=statistics)
    stats_values.insert(0, "sample_id", sample_ids)
    stats_masks = stats_values.copy()
    stats_masks[statistics] = True
    identity = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "case_id": cases,
            "canonical_service_id": ["service-a"] * len(sample_ids),
            "window_start_ms": np.arange(len(sample_ids), dtype=np.int64) * 15000,
        }
    )
    labels = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "case_id": cases,
            "label": [0] * 6 + [0, 1, 0, 1, 0, 1, 1, 1],
            "label_source": ["normal_run_reference"] * 7
            + [
                "injection_association",
                "pre_intervention_reference",
                "injection_association",
                "pre_intervention_reference",
                *(["injection_association"] * 3),
            ],
        }
    )
    split_frame = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "case_id": cases,
            "split": splits,
        }
    )
    lists = SimpleNamespace(
        fit=tuple(fit_ids),
        calibration=tuple(calibration_ids),
        lists_hash="synthetic-lists",
    )
    logs = {
        "statistics": {
            "values": stats_values,
            "masks": stats_masks,
            "feature_order": statistics,
            "state_hash": "synthetic-stats",
        },
        "masks": {sample_id: True for sample_id in sample_ids},
    }
    return SimpleNamespace(
        sample_ids=tuple(sample_ids),
        numeric={"values": values, "masks": masks, "quality": quality},
        logs=logs,
        identity=identity,
        labels=labels,
        splits=split_frame,
        lists=lists,
        versions={"evaluation_version": validate_matrix()["main"]},
        hashes={"synthetic": "input"},
        provenance={"log_statistics_state_hash": "synthetic-stats"},
    )


def _evaluation_rows(ids, labels):
    return pd.DataFrame(
        {
            "sample_id": ids,
            "case_id": "synthetic",
            "label": labels,
            "label_source": [
                "normal_run_reference" if x == 0 else "injection_association" for x in labels
            ],
            "scored": True,
        }
    ).set_index("sample_id")


def test_cpu_train_publish_restore_and_score(monkeypatch, tmp_path):
    import scripts.service_prior_off as prior_off
    from scripts.service_model import check_run
    from src.service.modeling.availability import fit_availability
    from src.service.modeling.runs import RunRecorder
    from src.service.modeling.temporal import temporal_inputs

    prepared = _synthetic_prepared()
    prepared_path = tmp_path / "prepared"
    parent_config = {
        "tracking_uri": f"sqlite:///{(tmp_path / 'tracking.db').as_posix()}",
        "experiment_name": "service-prior-off-prepared-tests",
    }
    parent_provenance = {
        "stage": "prepare",
        "lists_hash": prepared.lists.lists_hash,
        "parents": {},
    }
    with RunRecorder(prepared_path, parent_config, parent_provenance) as recorder:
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
    protocol = {
        "prepared": prior_off._reference(prepared_path),
        "main": {"unscored": {"unscored": ["all_modalities_invalid"]}},
        "local": {"unscored": {}},
    }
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
        lambda *args: (
            protocol,
            prepared,
            inputs,
            prior,
            main_rows,
            local_rows,
        ),
    )
    run_paths = {arm: {} for arm in prior_off.TRAINING_ARMS}
    for arm in run_paths:
        for seed in SEEDS:
            root = tmp_path / f"{arm}-{seed}"
            prior_off.train_one(prepared_path, root, arm, seed, device="cpu")
            run_paths[arm][str(seed)] = root.name

    runs = tmp_path / "runs.json"
    runs.write_text(json.dumps(run_paths))
    output = tmp_path / "evaluation"
    args = (prepared_path, tmp_path / "bundle", tmp_path / "acceptance", runs)
    prior_off.evaluate_matrix(*args, output)
    assert json.loads((output / "summary.json").read_text())["status"] == "success"
    records = {
        path: json.loads((output / f"{path}.json").read_text())
        for path in prior_off.INFERENCE_PATHS
    }
    for seed in map(str, SEEDS):
        full, off = (records[path][seed] for path in ("A-Full", "A-Off"))
        checkpoint = tmp_path / run_paths["A-split"][seed] / "run/checkpoint.pt"
        assert full["training_run"] == off["training_run"]
        assert (
            full["checkpoint_sha256"]
            == off["checkpoint_sha256"]
            == prior_off.file_digest(checkpoint)
        )
        for path in prior_off.INFERENCE_PATHS:
            record = records[path][seed]
            calibration, main, local = [
                pd.read_parquet(output / record["score_artifacts"][scope]["path"])
                for scope in ("calibration", "main", "local")
            ]
            assert set(calibration.sample_id) == set(prepared.lists.calibration)
            assert record["q99"] == np.quantile(
                calibration.score.to_numpy(float), 0.99, method="linear"
            )
            assert set(main.sample_id) == main_ids
            assert set(local.sample_id) == local_ids
            assert (
                main.loc[main.scored, "prediction"].tolist()
                == main.loc[main.scored, "score"].gt(record["q99"]).tolist()
            )
            assert main.loc[~main.scored, ["prediction", "score"]].isna().all().all()
    assert records["A-Full"]["7"]["q99"] != records["A-Off"]["7"]["q99"]

    with pytest.raises(FileExistsError):
        prior_off.evaluate_matrix(*args, output)
    with pytest.raises(ValueError, match="protected input"):
        prior_off.evaluate_matrix(*args, tmp_path / run_paths["A0"]["7"] / "nested")
    with pytest.raises(FileExistsError):
        prior_off.train_one(prepared_path, tmp_path / run_paths["A0"]["7"], "A0", 7)

    failed = tmp_path / "failed-evaluation"
    actual_score = prior_off.score_temporal
    with monkeypatch.context() as patch:
        patch.setattr(
            prior_off, "score_temporal", lambda *args, **kw: actual_score(*args, **kw).iloc[:-1]
        )
        with pytest.raises(ValueError, match="ID scope mismatch"):
            prior_off.evaluate_matrix(*args, failed)
    assert not failed.exists()

    actual_read = prior_off.read_train_run
    with monkeypatch.context() as patch:

        def mismatched_read(root, arm, seed, *rest):
            payload, digest, pairing = actual_read(root, arm, seed, *rest)
            if (arm, seed) == ("A-split", 7):
                pairing["initial_backbone_sha256"] = "wrong"
            return payload, digest, pairing

        patch.setattr(prior_off, "read_train_run", mismatched_read)
        with pytest.raises(ValueError, match="Unpaired GRU"):
            prior_off.evaluate_matrix(*args, failed)
    assert not failed.exists()

    checkpoint = tmp_path / run_paths["A0"]["7"] / "run/checkpoint.pt"
    checkpoint.rename(checkpoint.with_suffix(".missing"))
    with pytest.raises(FileNotFoundError, match="checkpoint.pt"):
        prior_off.evaluate_matrix(*args, failed)
    assert not failed.exists()
    del run_paths["A0"]["7"]
    runs.write_text(json.dumps(run_paths))
    with pytest.raises(ValueError, match="all five seeds"):
        prior_off.evaluate_matrix(*args, failed)
    assert not failed.exists()
