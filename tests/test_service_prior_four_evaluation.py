import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from scripts.service_model import check_run
from scripts.service_prior_four import (
    LOCAL_CASES,
    SEEDS,
    TOLERANCE,
    _decision,
    _effects,
    _exact_ids,
    _mechanism,
    _metrics,
    _read_runs,
    _replay_scores,
    frozen_config,
)
from src.service.modeling.runs import RunRecorder
from src.service.modeling.temporal import (
    build_temporal_model,
    restore_temporal_model,
    score_temporal,
    temporal_model_metadata,
)


def _inputs(count=4):
    rng = np.random.default_rng(7)
    ids = [f"sample-{index}" for index in range(count)]
    return {
        "ids": ids,
        "identity": pd.DataFrame(
            {
                "sample_id": ids,
                "case_id": ["case-a"] * count,
                "canonical_service_id": ["service-a"] * count,
                "window_start_ms": np.arange(count, dtype=np.int64) * 15000,
            }
        ),
        "context": rng.normal(size=(count, 4, 28)).astype(np.float32),
        "values": rng.normal(size=(count, 12)).astype(np.float32),
        "observed": np.ones((count, 12), dtype=bool),
        "availability": np.ones((count, 3), dtype=np.float32),
        "prior_logits": np.zeros((count, 3), dtype=np.float32),
    }


def _shared_gru_checkpoint(inputs):
    settings = {
        "architecture": "shared_gru",
        "hidden_dim": 32,
        "seed": 1,
        "value_prediction": "absolute",
        "paired_order": True,
    }
    model = build_temporal_model(inputs, settings)
    return model, {
        "config": {"schema_version": "service-temporal-prior-v1", "training": settings},
        "settings": settings,
        "architecture_metadata": temporal_model_metadata(model),
        "model_state": model.state_dict(),
    }


def _evaluation_rows(ids, labels, case="case-a"):
    return pd.DataFrame(
        {
            "sample_id": ids,
            "scored": True,
            "label": labels,
            "case_id": [case] * len(ids),
            "label_source": [
                "normal_run_reference" if label == 0 else "controlled_positive" for label in labels
            ],
        }
    ).set_index("sample_id")


def _score_frame(ids, scores):
    return pd.DataFrame(
        {
            "sample_id": ids,
            "score": scores,
            "value_loss": np.asarray(scores, dtype=float) / 2,
            "availability_loss": np.asarray(scores, dtype=float) / 2,
        }
    )


def _effects_with(main_delta, local_delta=0.0):
    def metric(value):
        return {"mean": value, "std": 0.0, "by_seed": {str(seed): value for seed in SEEDS}}

    return {
        "main": {"auroc": metric(main_delta), "ap": metric(main_delta)},
        "local": {
            case: {"auroc": metric(local_delta), "ap": metric(local_delta)} for case in LOCAL_CASES
        },
    }


def test_run_recorder_publishes_prepared_and_checkpoint_and_check_run(tmp_path):
    inputs = _inputs(2)
    _, checkpoint = _shared_gru_checkpoint(inputs)
    output = tmp_path / "synthetic-temporal-run"
    config = {
        "tracking_uri": f"sqlite:///{(tmp_path / 'tracking.db').as_posix()}",
        "experiment_name": "service-prior-four-tests",
    }
    provenance = {
        "stage": "temporal_experiment",
        "method": "gru",
        "parents": {},
        "prepared": {"sample_ids": inputs["ids"]},
    }

    with RunRecorder(output, config, provenance) as recorder:
        checkpoint_path = output / "run" / "model.pt"
        torch.save(checkpoint, checkpoint_path)
        manifest = recorder.publish(
            {
                "prepared": {"sample_ids": inputs["ids"], "feature_order": ["synthetic"]},
                "model": checkpoint_path,
            }
        )

    assert manifest["status"] == "success"
    checked = check_run(output)
    assert checked["artifacts_checked"] == 2

    checkpoint_path.write_bytes(checkpoint_path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        check_run(output)


def test_weights_only_cpu_checkpoint_replays_scores_and_rejects_bad_ids(tmp_path):
    inputs = _inputs()
    model, checkpoint = _shared_gru_checkpoint(inputs)
    path = tmp_path / "untrained.pt"
    torch.save(checkpoint, path)

    loaded = torch.load(path, map_location="cpu", weights_only=True)
    restored = restore_temporal_model(loaded, inputs, device="cpu")
    published = score_temporal(model, inputs, inputs["ids"])
    replayed = score_temporal(restored, inputs, inputs["ids"])
    for component in ("score", "value_loss", "availability_loss"):
        np.testing.assert_allclose(published[component], replayed[component], rtol=0, atol=0)

    errors = _replay_scores(restored, inputs, published, "synthetic/test")
    assert set(errors) == {"score", "value_loss", "availability_loss"}
    with pytest.raises(ValueError, match="Duplicate synthetic IDs"):
        _exact_ids([inputs["ids"][0], inputs["ids"][0]], {inputs["ids"][0]}, "synthetic")
    with pytest.raises(ValueError, match="missing"):
        _exact_ids(inputs["ids"][:-1], set(inputs["ids"]), "synthetic")


def test_local_scores_are_supplemented_from_cpu_checkpoint_but_main_missing_is_error():
    inputs = _inputs(3)
    model, _ = _shared_gru_checkpoint(inputs)
    published = score_temporal(model, inputs, inputs["ids"][:2])
    local_ids = set(inputs["ids"])
    available = published[published.sample_id.isin(local_ids)]
    missing = local_ids - set(available.sample_id)
    inferred = score_temporal(model, inputs, missing)
    local_scores = pd.concat([available, inferred], ignore_index=True)
    _exact_ids(local_scores.sample_id.tolist(), local_ids, "local")

    rows = _evaluation_rows(inputs["ids"], [0, 1, 0])
    report, scored = _metrics(rows, local_scores, q99=0.0)
    assert report["pooled"]["scored"] == 3
    assert set(scored.sample_id) == local_ids

    with pytest.raises(ValueError, match="ID scope mismatch"):
        _exact_ids(available.sample_id.tolist(), local_ids, "main")


def test_run_matrix_rejects_wrong_arm_seed_and_reused_directories(tmp_path):
    with pytest.raises(ValueError, match="Unknown arm or seed"):
        frozen_config("wrong-arm", 1)
    with pytest.raises(ValueError, match="Unknown arm or seed"):
        frozen_config("A0", 3)

    matrix = {
        arm: {str(seed): f"{arm}-{seed}" for seed in SEEDS}
        for arm in ("A0", "A-CS", "A-split", "B-RKF", "B-KF", "C-CA", "C-all", "D-DLN", "D-free")
    }
    matrix["A-CS"]["1"] = matrix["A0"]["1"]
    path = tmp_path / "runs.json"
    path.write_text(json.dumps(matrix), encoding="utf-8")
    with pytest.raises(ValueError, match="reused"):
        _read_runs(path)

    del matrix["D-free"]["42"]
    path.write_text(json.dumps(matrix), encoding="utf-8")
    with pytest.raises(ValueError, match="exactly all frozen arms"):
        _read_runs(path)


@pytest.mark.parametrize("labels", ([0, 0, 0], [1, 1, 1]))
def test_single_class_metrics_are_null(labels):
    ids = [f"id-{index}" for index in range(len(labels))]
    rows = _evaluation_rows(ids, labels)
    scores = _score_frame(ids, [0.1, 0.2, 0.3])
    report, _ = _metrics(rows, scores, q99=0.25)
    assert report["pooled"]["auroc"] is None
    assert report["pooled"]["ap"] is None
    assert report["pooled"]["reason"] == "single_class"


def test_tie_tolerance_boundary_and_ablation_attribution():
    exact_effects = _effects_with(TOLERANCE, local_delta=0.2)
    beyond_effects = _effects_with(TOLERANCE + 1e-8, local_delta=0.2)
    exact_effects["main"]["ap"]["mean"] = -TOLERANCE
    beyond_effects["main"]["ap"]["mean"] = -(TOLERANCE + 1e-8)
    exact = _decision(exact_effects)
    beyond = _decision(beyond_effects)
    assert exact["path"] == "local"
    assert beyond["path"] == "failed"

    candidate = _effects_with(0.1)
    control = _effects_with(-0.1)
    contrast = _effects_with(0.1)
    assert _mechanism(candidate, control, contrast) == {"supported": True, "local_paths": []}

    control_also_wins = _effects_with(0.1)
    assert _mechanism(candidate, control_also_wins, contrast) == {
        "supported": False,
        "local_paths": [],
    }

    control_local = _effects_with(TOLERANCE, local_delta=0.2)
    assert _mechanism(candidate, control_local, contrast) == {
        "supported": False,
        "local_paths": [],
    }


@pytest.mark.parametrize("gap, expected", [(TOLERANCE, True), (TOLERANCE + 1e-8, False)])
def test_local_mechanism_requires_tied_main_metrics_against_control(gap, expected):
    candidate = _effects_with(0.0, local_delta=0.01)
    control = _effects_with(0.0)
    control["main"]["ap"]["mean"] = gap
    contrast = _effects_with(0.0, local_delta=0.01)
    contrast["main"]["ap"]["mean"] = -gap
    assert _mechanism(candidate, control, contrast)["supported"] is expected


def test_effects_compute_same_seed_ablation_deltas():
    def record(value):
        pooled = {"auroc": value, "ap": value}
        per_case = {case: {"auroc": value, "ap": value} for case in LOCAL_CASES}
        return {"main": {"pooled": pooled, "per_case": per_case}, "local": None}

    records = {
        "A0": {str(seed): record(0.4) for seed in SEEDS},
        "A-CS": {str(seed): record(0.5 + seed / 1000) for seed in SEEDS},
    }
    effects = _effects(records, "A-CS", "A0")
    assert effects["main"]["auroc"]["mean"] == pytest.approx(0.115)
    assert effects["main"]["ap"]["mean"] == pytest.approx(0.115)
