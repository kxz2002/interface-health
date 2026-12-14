import json
from collections import Counter
from types import SimpleNamespace

import pandas as pd
import pytest
import torch

import scripts.service_prior_off as prior_off


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(1))


def _rows():
    return pd.DataFrame(
        {
            "sample_id": ["n1", "n2", "p1", "p2", "u1"],
            "case_id": ["normal", "normal", "fault", "fault", "fault"],
            "label": [0, 0, 1, 1, None],
            "label_source": [
                "normal_run_reference",
                "normal_run_reference",
                "injection_association",
                "injection_association",
                "unknown",
            ],
            "scored": [True, True, True, True, False],
        }
    ).set_index("sample_id")


def _scores():
    return pd.DataFrame(
        {
            "sample_id": ["n1", "n2", "p1", "p2"],
            "score": [0.1, 0.2, 0.2, 0.9],
            "value_loss": [0.01] * 4,
            "availability_loss": [0.02] * 4,
        }
    )


@pytest.mark.parametrize("component", prior_off.COMPONENTS)
def test_repeat_score_frame_rejects_same_device_value_drift(monkeypatch, component):
    model = _Model()
    scores = _scores()
    outputs = [scores, scores.assign(**{component: scores[component] + 0.01})]
    monkeypatch.setattr(prior_off, "_score_frame", lambda *args, **kwargs: outputs.pop(0))

    with pytest.raises(ValueError, match="Repeat inference score mismatch"):
        prior_off._repeat_score_frame(model, {}, scores.sample_id, None, "main")


@pytest.mark.parametrize("metric", prior_off.METRICS)
def test_score_scope_independent_metrics_match_report_and_reject_tampering(metric):
    rows = _rows().assign(case_id="mixed")
    report, scored = prior_off._score_scope(rows, _scores(), 0.5)
    assert report["pooled"]["auroc"] == pytest.approx(0.875)
    assert report["pooled"]["ap"] == pytest.approx(5 / 6)
    prior_off._audit_auc_ap(scored, report, "main")

    report["per_case"]["mixed"][metric] = 1.0
    with pytest.raises(ValueError, match=f"Independent {metric} mismatch: main/mixed"):
        prior_off._audit_auc_ap(scored, report, "main")


@pytest.fixture
def evaluation_fixture(tmp_path, monkeypatch):
    run_map = {}
    for arm in prior_off.TRAINING_ARMS:
        run_map[arm] = {}
        for seed in prior_off.SEEDS:
            run_map[arm][str(seed)] = f"{arm}-{seed}"
            root = tmp_path / run_map[arm][str(seed)]
            root.mkdir()
            (root / "manifest.json").write_text("{}", encoding="utf-8")
    runs_path = tmp_path / "runs.json"
    runs_path.write_text(json.dumps(run_map), encoding="utf-8")

    def fail_training(*args, **kwargs):
        pytest.fail("Evaluation fixture must not train")

    monkeypatch.setattr(prior_off, "train_temporal", fail_training)
    monkeypatch.setattr(
        prior_off,
        "read_train_run",
        lambda root, *args: ({}, prior_off.file_digest(root / "manifest.json"), {}),
    )
    monkeypatch.setattr(prior_off, "restore_temporal_model", lambda *a, **kw: _Model())
    rows = _rows()
    local_rows = rows.assign(case_id=prior_off.LOCAL_CASES[0])
    prepared = SimpleNamespace(lists=SimpleNamespace(calibration=("cal",)))
    monkeypatch.setattr(
        prior_off, "load_protocol", lambda *a: ({}, prepared, {}, {}, rows, local_rows)
    )
    calls = Counter()

    def score(model, inputs, ids, *, correction_mode):
        assert model.weight.device.type == "cpu"
        calls[model, tuple(ids), correction_mode] += 1
        if ids == ["cal"]:
            return _scores().iloc[:1].assign(sample_id="cal")
        return _scores()

    monkeypatch.setattr(prior_off, "score_temporal", score)
    return (
        tmp_path / "prepared",
        tmp_path / "bundle",
        tmp_path / "acceptance",
        runs_path,
        tmp_path / "evaluation",
    ), calls


def test_evaluation_manifest_binds_every_artifact_and_status(evaluation_fixture):
    args, calls = evaluation_fixture
    output = prior_off.evaluate_matrix(*args)
    prior_off._verify_evaluation_output(output)
    manifest = prior_off._json(output / "manifest.json")
    status = prior_off._json(output / "status.json")
    assert status["run_id"] == manifest["run_id"] == output.name
    assert manifest["audit"]["inference_passes_per_scope"] == 2
    assert len(manifest["artifacts"]) == 52
    assert Counter(calls.values()) == {2: 15, 4: 15}
    main = pd.read_parquet(output / "A-Off-7-main.parquet")
    assert main.loc[~main.scored, ["prediction", *prior_off.COMPONENTS]].isna().all().all()


@pytest.mark.parametrize(
    "name, match",
    [
        ("summary.json", "hash or size mismatch"),
        ("status.json", "status identity"),
        ("manifest.json", "manifest digest mismatch"),
    ],
)
def test_verify_evaluation_output_rejects_tampering(evaluation_fixture, name, match):
    args, _ = evaluation_fixture
    output = prior_off.evaluate_matrix(*args)
    (output / name).write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        prior_off._verify_evaluation_output(output)


def test_evaluation_rolls_back_failed_post_publish_hash_check(evaluation_fixture, monkeypatch):
    args, _ = evaluation_fixture
    output = args[-1]
    verify = prior_off._verify_evaluation_output

    def corrupt_published_file(root, **kwargs):
        if root == output:
            (root / "summary.json").write_text("{}", encoding="utf-8")
        verify(root, **kwargs)

    monkeypatch.setattr(prior_off, "_verify_evaluation_output", corrupt_published_file)
    with pytest.raises(ValueError, match="hash or size mismatch"):
        prior_off.evaluate_matrix(*args)
    assert not output.exists()
