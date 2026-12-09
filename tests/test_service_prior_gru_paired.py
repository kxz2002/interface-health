import json
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from scripts import service_prior_gru_paired as paired
from src.service.labeling.evaluation import evaluation_table
from src.service.modeling.data import InputTables, build_sample_lists


def _json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


@pytest.fixture
def source(tmp_path, monkeypatch):
    ids = ["fit", "bad-fit", "cal", "bad-cal", "normal", "fault", "bad-fault", "pool", "pre"]
    case = ["F", "F", "C", "C", "N", "CPU", "CPU", "POOL", "CPU"]
    grid = pd.DataFrame(
        dict(
            sample_id=ids,
            case_id=case,
            canonical_service_id="svc",
            window_start_ms=range(0, len(ids) * 15000, 15000),
            window_end_ms=range(15000, (len(ids) + 1) * 15000, 15000),
            dataset_id="synthetic",
            run_id=case,
        )
    )
    labels = grid.assign(
        label=[0, 0, 0, 0, 0, 1, 1, 1, 0],
        label_version="v2",
        label_source=["normal_run_reference"] * 5
        + ["controlled_positive"] * 3
        + ["pre_intervention_reference"],
    )
    splits = grid.assign(
        split=["fit", "fit", "calibration", "calibration"] + ["test"] * 5, split_version="split"
    )
    source_protocol = {"evaluation_version": paired.V2}
    evaluation = evaluation_table(labels, splits, source_protocol)
    masks = grid[["sample_id"]].assign(
        cpu_cores=[True, False, True, False, True, True, False, True, True],
        memory_usage_ratio=False,
        process_count=False,
    )
    versions = dict(label_version="v2", split_version="split", evaluation_version=paired.V2)
    hashes = dict(
        preparation_manifest_sha256="preparation-artifact", label_manifest_sha256="base-labels"
    )
    tables = InputTables(
        grid,
        pd.DataFrame(),
        pd.DataFrame(),
        pd.DataFrame(),
        labels,
        splits,
        evaluation,
        versions,
        hashes,
        {},
        {},
        protocol=source_protocol,
    )
    logs = dict.fromkeys(ids, False)
    lists = build_sample_lists(tables, {"masks": masks}, pd.Series(logs), "common")
    prepared = SimpleNamespace(
        identity=grid,
        labels=labels,
        splits=splits,
        versions=versions,
        hashes=hashes,
        lists=lists,
        numeric={"masks": masks},
        logs={"masks": logs},
    )
    provenance = {"provenance": {"input_hashes": hashes}}
    protocol = dict(
        evaluation_version=paired.V3,
        protocol_id="tt_labels_a_v3_pool_dns_excluded",
        evaluation_excluded_cases=["POOL"],
    )
    manifest = dict(
        evaluation_version=paired.V3,
        label_version="v3",
        split_version="split",
        inputs=hashes.copy(),
        semantic_hashes={"labels": "semantic"},
        derivation={"base_source_manifest_sha256": "base-labels"},
    )
    bundle = dict(
        manifest=manifest,
        protocol=protocol,
        labels=labels.assign(label_version="v3"),
        splits=splits.copy(),
        evidence={"preparation_manifest_sha256": "preparation-artifact"},
        evaluation=evaluation.assign(
            evaluation_eligible=lambda frame: frame.evaluation_eligible & frame.case_id.ne("POOL")
        ),
        evaluation_coverage={"rows": 3},
    )
    args = SimpleNamespace(
        prepared=tmp_path / "prepared",
        bundle=tmp_path / "bundle",
        acceptance=tmp_path / "receipt.json",
    )
    args.prepared.mkdir()
    args.bundle.mkdir()
    bundle_manifest = args.bundle / "manifest.json"
    _json(args.prepared / "manifest.json", provenance)
    _json(bundle_manifest, manifest)
    _json(
        args.acceptance,
        {
            "result": dict(
                label_version="v3",
                split_version="split",
                rows=len(ids),
                evaluation_coverage=bundle["evaluation_coverage"],
            )
        },
    )
    monkeypatch.setattr(paired, "read_prepared", lambda _: (tables, prepared, provenance))
    monkeypatch.setattr(paired, "accepted_bundle", lambda *_: (bundle, bundle_manifest))
    monkeypatch.setattr(paired, "EXPECTED_COUNTS", (2, 1, 1))
    return args, bundle, prepared


def test_derived_scope_uses_common_ids_and_original_test_union(source):
    args, _, _ = source
    scope = paired._scope(args)
    assert scope["fit"] == {"fit"}
    assert scope["calibration"] == {"cal"}
    assert scope["source_test"] == {"normal", "fault", "pool", "pre"}
    assert set(scope["evaluation"].index) == {"normal", "fault"}
    assert set(scope["eligible"].index) == {"normal", "fault", "bad-fault"}


def test_training_artifacts_roundtrip_into_paired_evaluation(source, tmp_path, monkeypatch):
    from scripts import service_model
    from scripts import service_temporal_model as trainer
    from scripts.run_service_prior_gru_paired import read_frozen_configs
    from src.service.modeling.runs import RunRecorder
    from src.service.modeling.temporal import EXECUTION, RESOURCE

    args, _, prepared = source
    _, _, manifest = paired.read_prepared(args.prepared)
    prepared.sample_ids = tuple(prepared.identity.sample_id)
    masks = prepared.numeric["masks"]
    prepared.numeric["masks"] = masks.assign(**dict.fromkeys(EXECUTION, False))
    prepared.numeric["values"] = masks[["sample_id"]].assign(
        **{field: range(len(masks)) for field in RESOURCE + EXECUTION}
    )
    statistics = [f"stat_{index}" for index in range(4)]
    prepared.logs["statistics"] = {
        "values": masks[["sample_id"]].assign(**dict.fromkeys(statistics, 0.0)),
        "masks": masks[["sample_id"]].assign(**dict.fromkeys(statistics, False)),
        "feature_order": statistics,
        "state_hash": "synthetic",
    }
    prepared.provenance = {"log_statistics_state_hash": "synthetic"}
    tracking = "sqlite:///" + (tmp_path / "tracking.db").as_posix()
    args.prepared = tmp_path / "published-prepared"
    with RunRecorder(args.prepared, {"tracking_uri": tracking}, manifest["provenance"]) as run:
        trainer._publish(run, {"synthetic_input": {"rows": len(masks)}})

    monkeypatch.setattr(trainer, "read_prepared", paired.read_prepared)
    monkeypatch.setattr(
        service_model,
        "_environment",
        lambda: {"cuda_available": True, "cuda_version": "synthetic", "git_commit": "synthetic"},
    )
    train = trainer.train_temporal

    def train_on_cpu(prepared, inputs, settings, **kwargs):
        return train(prepared, inputs, {**settings, "device": "cpu"}, **kwargs)

    monkeypatch.setattr(trainer, "train_temporal", train_on_cpu)

    scope = paired._scope(args)
    _, configs = read_frozen_configs()
    parameter_counts = {}
    for role in ("g", "ar", "rbf", "unordered"):
        output = tmp_path / f"run-{role}"
        command = [
            "--config",
            str(configs[role]),
            "--prepared",
            str(args.prepared),
            "--output",
            str(output),
            "--tracking-uri",
            tracking,
            "--method",
            "gru",
            "--seed",
            "1",
        ]
        assert trainer.main(command) == 0
        scores, q99, _, record = paired._read_run(output, role, "1", scope)
        metrics = paired._metrics(scores, q99, scope["evaluation"], scope["eligible"])
        assert metrics["pooled"]["positive_count"] == 1
        assert metrics["pooled"]["negative_count"] == 1
        parameter_counts[role] = record["parameter_count"]
    assert all(
        parameter_counts[role] == parameter_counts["g"] + 48 for role in ("ar", "rbf", "unordered")
    )


@pytest.mark.parametrize(
    "change, error",
    [
        ("preparation", "Prepared data identity"),
        ("derivation", "original prepared labels"),
        ("labels", "DataFrame.iloc"),
        ("split", "DataFrame.iloc"),
        ("receipt", "Acceptance receipt"),
    ],
)
def test_derived_scope_rejects_semantic_mismatch(source, change, error):
    args, bundle, _ = source
    if change == "preparation":
        bundle["evidence"]["preparation_manifest_sha256"] = paired.file_digest(
            args.prepared / "manifest.json"
        )
    elif change == "derivation":
        bundle["manifest"]["derivation"]["base_source_manifest_sha256"] = "wrong"
    elif change == "labels":
        bundle["labels"].loc[5, "label"] = 0
    elif change == "split":
        bundle["splits"].loc[2, "split"] = "fit"
    else:
        bundle["evaluation_coverage"] = {"rows": 2}
    with pytest.raises((ValueError, AssertionError), match=error):
        paired._scope(args)


@pytest.mark.parametrize(
    "change, error",
    [
        ("missing", "ID scope mismatch"),
        ("extra", "ID scope mismatch"),
        ("duplicate", "Duplicate"),
        ("null", "Missing/invalid"),
        ("binding", "Invalid score binding"),
        ("identity", "Invalid score row identity"),
        ("nonfinite", "Invalid score"),
    ],
)
def test_original_scores_fail_closed(tmp_path, source, change, error):
    args, _, prepared = source
    scope = paired._scope(args)
    binding = {"lists_hash": prepared.lists.lists_hash}
    frame = prepared.identity.loc[lambda frame: frame.sample_id.isin(scope["source_test"])].assign(
        score=0.3, **binding
    )
    if change == "missing":
        frame = frame[frame.sample_id != "pool"]
    elif change == "extra":
        frame = pd.concat([frame, prepared.identity.iloc[[0]].assign(score=0.3, **binding)])
    elif change == "duplicate":
        frame = pd.concat([frame, frame.iloc[[0]]])
    elif change == "null":
        frame = frame.assign(sample_id=[None, "fault", "pool", "pre"])
    elif change == "binding":
        frame = frame.assign(lists_hash="wrong")
    elif change == "identity":
        frame = frame.assign(case_id="wrong")
    else:
        frame = frame.assign(score=float("inf"))
    path = tmp_path / "scores.parquet"
    frame.to_parquet(path, index=False)
    with pytest.raises(ValueError, match=error):
        paired._score_frame(path, scope["source_test"], binding, prepared)


def test_threshold_recomputed_from_independent_normal_calibration():
    ids = {"cal-a", "cal-b"}
    calibration = pd.DataFrame(
        dict(sample_id=sorted(ids), score=[0.2, 0.6], label=0, split="calibration")
    )
    stored = paired.calibrate(calibration, ids, list(paired.QUANTILES))
    assert paired._threshold(stored, calibration, ids) == pytest.approx(0.596)
    with pytest.raises(ValueError, match="Threshold artifact"):
        paired._threshold({**stored, "sample_ids": ["test-a", "test-b"]}, calibration, ids)
    with pytest.raises(ValueError, match="Threshold artifact"):
        paired._threshold(
            {**stored, "thresholds": {**stored["thresholds"], "0.99": 0.5}}, calibration, ids
        )
    with pytest.raises(ValueError, match="known-normal calibration"):
        paired._threshold(stored, calibration.assign(split="test"), ids)
    with pytest.raises(ValueError, match="Missing required scores in fixed scope"):
        paired._threshold(stored, calibration.iloc[:1], ids)


def test_metrics_recompute_ties_q99_and_case_coverage():
    eligible = pd.DataFrame(
        dict(
            case_id=["CPU", "DISKIO", "CPU", "Normal", "Normal", "Unscored"],
            label=[1, 1, 1, 0, 0, 1],
        ),
        index=pd.Index(["a", "b", "c", "d", "e", "f"], name="sample_id"),
    )
    evaluation = eligible.loc[["a", "b", "d", "e"]]
    scores = pd.DataFrame(dict(sample_id=["a", "b", "d", "e"], score=[0.7, 0.5, 0.7, 0.2]))
    result = paired._metrics(scores, 0.5, evaluation, eligible)
    pooled = result["pooled"]
    assert pooled["ap"] == pytest.approx(average_precision_score(evaluation.label, scores.score))
    assert pooled["auc"] == pytest.approx(roc_auc_score(evaluation.label, scores.score))
    assert (pooled["tp"], pooled["fp"], pooled["recall"], pooled["fpr"]) == (
        1,
        1,
        Fraction(1, 2),
        Fraction(1, 2),
    )
    cases = result["per_case"]
    assert cases["CPU"]["detected"] is True and cases["CPU"]["coverage"] == Fraction(1, 2)
    assert cases["DISKIO"]["detected"] is False
    assert cases["Unscored"]["detected"] is None and cases["Unscored"]["coverage"] == 0


def _comparison(ap, recall=0, fpr=0):
    return {
        "per_seed": {seed: {"ap": value} for seed, value in zip(paired.SEEDS, ap)},
        "average": {"ap": sum(ap) / 3, "recall": recall, "fpr": fpr},
    }


def test_gate_exact_boundaries():
    ap = Fraction(5, 1000)
    fpr = Fraction(2, 1000)
    delta = Fraction(1, 10**12)
    assert paired._gate(_comparison([ap, 2 * ap, 0], fpr=fpr))["pass"]
    assert not paired._gate(_comparison([ap, 2 * ap - delta, 0], fpr=fpr))["pass"]
    assert not paired._gate(_comparison([3 * ap, 0, 0], fpr=fpr))["pass"]
    assert not paired._gate(_comparison([ap] * 3, fpr=fpr + delta))["pass"]
    assert not paired._gate(_comparison([ap] * 3, recall=-delta))["pass"]
    assert paired._gate(_comparison([delta, delta, 0]), ordering=True)["pass"]
    assert not paired._gate(_comparison([delta, delta, -2 * delta]), ordering=True)["pass"]
    assert not paired._gate(_comparison([delta, 0, 0]), ordering=True)["pass"]


@pytest.mark.parametrize(
    "role, suffix",
    [
        ("g", ""),
        ("ar", "_gru_masked_ar"),
        ("rbf", "_gru_rbf"),
        ("unordered", "_gru_unordered_history"),
    ],
)
def test_frozen_run_identity(role, suffix):
    path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "service"
        / f"tt_temporal_prior{suffix}_gpu_b_v1.json"
    )
    config = {**json.loads(path.read_text(encoding="utf-8")), "method": "gru"}
    summary = dict(
        method="gru",
        seed=42,
        checkpoint="last",
        fit_windows=5,
        architecture_metadata={"architecture": paired.MODELS[role][1]},
    )
    provenance = {"method": "gru"}
    paired._run_identity(config, provenance, summary, role, "42", 5)
    with pytest.raises(ValueError, match="seed"):
        paired._run_identity(config, provenance, summary, role, "1", 5)
    with pytest.raises(ValueError, match="schema/architecture"):
        paired._run_identity(config, provenance, summary, "g" if role != "g" else "ar", "42", 5)
    with pytest.raises(ValueError, match="fit scope"):
        paired._run_identity(config, provenance, summary, role, "42", 6)


@pytest.mark.parametrize(
    "ar_pass, unordered", [(False, False), (False, True), (True, False), (True, True)]
)
def test_cli_optional_ordering_and_independent_rbf(
    source, tmp_path, monkeypatch, ar_pass, unordered
):
    args, _, _ = source
    accessed = []

    def read_run(root, role, seed, scope):
        accessed.append(role)
        improved = role == "rbf" or (role == "ar" and ar_pass)
        scores = pd.DataFrame(
            dict(sample_id=["fault", "normal"], score=[0.8 if improved else 0.6, 0.7])
        )
        return (
            scores,
            0.5,
            {"same": True},
            {"mlflow_run_id": root.name, "parameter_count": 100 if role == "g" else 148},
        )

    monkeypatch.setattr(paired, "_read_run", read_run)
    runs, output = tmp_path / "runs.json", tmp_path / "result.json"
    roles = ["g", "ar", "rbf"] + (["unordered"] if unordered else [])
    _json(runs, {role: {seed: f"{role}-{seed}" for seed in paired.SEEDS} for role in roles})
    code = paired.main(
        [
            "--prepared",
            str(args.prepared),
            "--bundle",
            str(args.bundle),
            "--acceptance",
            str(args.acceptance),
            "--runs",
            str(runs),
            "--output",
            str(output),
        ]
    )
    if unordered and not ar_pass:
        assert code == 2 and not output.exists() and "unordered" not in accessed
        return
    assert code == 0
    decisions = json.loads(output.read_text(encoding="utf-8"))["decisions"]
    assert decisions["ar_main_gate_pass"] is ar_pass
    assert decisions["ar_retained"] is (
        True if ar_pass and unordered else None if ar_pass else False
    )
    assert decisions["rbf_retained"] is True


def test_atomic_publish_never_leaves_partial_output(tmp_path):
    output = tmp_path / "result.json"
    with pytest.raises(ValueError):
        paired._publish(output, {"invalid": float("nan")})
    assert not output.exists()
    paired._publish(output, {"original": True})
    with pytest.raises(FileExistsError):
        paired._publish(output, {"new": True})
    assert json.loads(output.read_text(encoding="utf-8")) == {"original": True}
    assert list(tmp_path.iterdir()) == [output]
