import json

import pandas as pd
import pytest

from scripts.service_prior_off_eval_audit import (
    audit_auc_ap,
    compare_same_device_replay,
    evaluation_artifact_names,
    verify_evaluation_manifest,
    write_evaluation_manifest,
)


def _rows():
    return pd.DataFrame(
        {
            "sample_id": ["n1", "n2", "p1", "p2", "u1"],
            "case_id": ["normal", "normal", "fault", "fault", "fault"],
            "label": [0, 0, 1, 1, 1],
            "scored": [True, True, True, True, False],
            "score": [0.1, 0.2, 0.8, 0.9, float("nan")],
        }
    )


def test_same_device_replay_matches_by_stable_id_after_permutation():
    reference = pd.DataFrame(
        {
            "sample_id": ["a", "b"],
            "score": [0.2, 0.8],
            "value_loss": [1.0, 2.0],
        }
    )
    replay = reference.iloc[::-1].reset_index(drop=True)
    compare_same_device_replay(
        reference,
        replay,
        reference_device="cuda:0",
        replay_device="cuda:0",
        reference_dtype="torch.float32",
        replay_dtype="torch.float32",
        score_columns=("score", "value_loss"),
    )


def test_same_device_replay_rejects_runtime_or_score_drift():
    reference = pd.DataFrame({"sample_id": ["a"], "score": [0.2]})
    replay = reference.assign(score=[0.21])
    with pytest.raises(ValueError, match="matching devices"):
        compare_same_device_replay(
            reference,
            reference,
            reference_device="cpu",
            replay_device="cuda",
            reference_dtype="torch.float32",
            replay_dtype="torch.float32",
            score_columns=("score",),
        )
    with pytest.raises(ValueError, match="score mismatch"):
        compare_same_device_replay(
            reference,
            replay,
            reference_device="cpu",
            replay_device="cpu",
            reference_dtype="torch.float32",
            replay_dtype="torch.float32",
            score_columns=("score",),
        )


def test_independent_metrics_handle_ties_and_single_class_null():
    tied = pd.DataFrame(
        {
            "sample_id": ["a", "b", "c", "d"],
            "case_id": ["case"] * 4,
            "label": [0, 0, 1, 1],
            "score": [0.5] * 4,
            "scored": [True] * 4,
        }
    )
    report = {"pooled": {"auroc": 0.5, "ap": 0.5}, "per_case": {"case": {"auroc": 0.5, "ap": 0.5}}}
    result = audit_auc_ap(tied, report)
    assert result["pooled"]["auroc"] == pytest.approx(0.5)
    assert result["pooled"]["ap"] == pytest.approx(0.5)

    single_class = tied.assign(label=[0, 0, 0, 0])
    null_report = {
        "pooled": {"auroc": None, "ap": None},
        "per_case": {"case": {"auroc": None, "ap": None}},
    }
    assert audit_auc_ap(single_class, null_report)["pooled"]["auroc"] is None


def test_audit_rejects_tampered_report():
    rows = _rows()
    report = {
        "pooled": {"auroc": 1.0, "ap": 1.0},
        "per_case": {"fault": {"auroc": None, "ap": None}, "normal": {"auroc": None, "ap": None}},
    }
    audit_auc_ap(rows, report)
    rows.loc[rows.sample_id.eq("p1"), "score"] = 0.05
    with pytest.raises(ValueError, match="Independent auroc mismatch"):
        audit_auc_ap(rows, report, "main")


def test_partial_ties_use_threshold_step_ap_and_half_credit_auroc():
    rows = _rows().assign(score=[0.8, 0.1, 0.8, 0.9, float("nan")])
    row = {"auroc": 7 / 8, "ap": 5 / 6}
    null = {"auroc": None, "ap": None}
    report = {"pooled": row, "per_case": {"fault": null, "normal": null}}
    audit_auc_ap(rows.iloc[::-1], report)


@pytest.mark.parametrize("scored", [[False] * 5, [True, True, False, False, False]])
def test_unscored_case_retains_null_metrics(scored):
    rows = _rows().assign(scored=scored)
    null = {"auroc": None, "ap": None}
    report = {"pooled": null, "per_case": {"fault": null, "normal": null}}
    assert audit_auc_ap(rows, report)["per_case"]["fault"]["scored"] == 0


def test_manifest_and_status_bind_complete_published_inventory(tmp_path):
    seeds = (7,)
    paths = ("A0",)
    for name in sorted(evaluation_artifact_names(False, seeds=seeds, inference_paths=paths)):
        (tmp_path / name).write_bytes(b"fixture")

    write_evaluation_manifest(
        tmp_path,
        "m3-fixture",
        False,
        ("cpu", "torch.float32"),
        seeds=seeds,
        inference_paths=paths,
    )
    manifest = verify_evaluation_manifest(
        tmp_path, seeds=seeds, inference_paths=paths, run_id="m3-fixture"
    )
    assert manifest["schema"] == "service-prior-off-evaluation-v1"
    status = json.loads((tmp_path / "status.json").read_text(encoding="utf-8"))
    assert status["status"] == "success"

    with pytest.raises(FileExistsError):
        write_evaluation_manifest(
            tmp_path,
            "m3-fixture",
            False,
            ("cpu", "torch.float32"),
            seeds=seeds,
            inference_paths=paths,
        )

    (tmp_path / "A0-7-main.parquet").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="hash or size mismatch"):
        verify_evaluation_manifest(
            tmp_path, seeds=seeds, inference_paths=paths, run_id="m3-fixture"
        )
