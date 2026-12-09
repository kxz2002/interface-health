from pathlib import Path
from subprocess import CalledProcessError

import pytest

from scripts import run_service_prior_gru_paired as queue


def test_frozen_configs_share_training_and_scoring():
    freeze, paths = queue.read_frozen_configs()
    assert freeze["seeds"] == [1, 2, 42]
    assert freeze["primary_counts"] == {"rows": 3141, "positive": 289, "negative": 2852}
    group_architectures = {
        "g": "shared_gru",
        "ar": "masked_ar_gru",
        "rbf": "rbf_gru",
        "unordered": "unordered_history_gru",
    }
    baseline = queue.load_json(paths["g"])
    for group, architecture in group_architectures.items():
        config = queue.load_json(paths[group])
        assert config["training"].pop("architecture", "shared_gru") == architecture
        assert {key: value for key, value in config.items() if key != "schema_version"} == {
            key: value for key, value in baseline.items() if key != "schema_version"
        }


@pytest.mark.parametrize("ar_pass", [False, True, "true"])
def test_queue_completes_both_primary_pairs_before_deciding_ordering(
    monkeypatch, tmp_path, ar_pass
):
    calls = []

    def evaluate(root, inputs, groups, phase):
        calls.append((groups, phase))
        return {"decisions": {"ar_main_gate_pass": ar_pass}}

    monkeypatch.setattr(queue, "fit_group", lambda group, *_: calls.append(group))
    monkeypatch.setattr(queue, "verify_source", lambda _: None)
    monkeypatch.setattr(queue, "evaluate", evaluate)
    if type(ar_pass) is not bool:
        with pytest.raises(ValueError, match="must be boolean"):
            queue.run_matrix({}, [1, 2, 42], tmp_path, {}, tmp_path / "source.json")
    else:
        report = queue.run_matrix({}, [1, 2, 42], tmp_path, {}, tmp_path / "source.json")
        assert report == ("final.json" if ar_pass else "primary.json")
    expected = ["g", "ar", "rbf", (("g", "ar", "rbf"), "primary")]
    if ar_pass is True:
        expected += ["unordered", (("g", "ar", "rbf", "unordered"), "final")]
    assert calls == expected


def test_failed_attempt_keeps_log_and_gets_new_id_without_repeating_success(monkeypatch, tmp_path):
    calls = []

    def train(args, **kwargs):
        path = Path(args[args.index("--output") + 1])
        calls.append(path.name)
        path.mkdir(exist_ok=False)
        if len(calls) == 1:
            raise CalledProcessError(1, args)

    monkeypatch.setattr(queue.subprocess, "run", train)
    monkeypatch.setattr(queue, "check_run", lambda path: Path(path).is_dir())
    configs = {"g": tmp_path / "config.json"}
    inputs = {"prepared": "/prepared"}
    with pytest.raises(CalledProcessError):
        queue.fit_group("g", configs, [42], tmp_path, inputs)
    queue.fit_group("g", configs, [42], tmp_path, inputs)
    queue.fit_group("g", configs, [42], tmp_path, inputs)
    assert calls == [f"{tmp_path.name}-g-s42-a1", f"{tmp_path.name}-g-s42-a2"]
    assert all((tmp_path / f"{name}.log").is_file() for name in calls)


def test_resume_requires_cached_report_bound_to_frozen_inputs_and_run(tmp_path):
    run = tmp_path / "g-s1"
    run.mkdir()
    queue.store_json(run / "manifest.json", {"run_id": run.name})
    run_paths = {"g": {"1": str(run)}}
    for name in ("runs.json", "primary-runs.json"):
        queue.store_json(tmp_path / name, run_paths)
    inputs = dict(
        prepared_manifest_sha256="prepared",
        bundle_manifest_sha256="bundle",
        acceptance_sha256="receipt",
        semantic_hashes={"labels": "labels"},
        source_lists_hash="source",
        evaluation_lists_hash="evaluation",
        ids_hashes={"main_test": "main"},
        v3_counts={"rows": 3141},
    )
    report_path = tmp_path / "primary.json"
    report = dict(
        status="success",
        protocol={**inputs, "counts": inputs["v3_counts"]},
        runs_spec_sha256=queue.file_digest(tmp_path / "primary-runs.json"),
        runs={
            "g": {
                "1": {"path": str(run), "manifest_sha256": queue.file_digest(run / "manifest.json")}
            }
        },
    )
    queue.store_json(report_path, report)
    assert queue.evaluate(tmp_path, inputs, ("g",), "primary") == report
    with pytest.raises(ValueError, match="does not match frozen inputs"):
        queue.evaluate(tmp_path, {**inputs, "evaluation_lists_hash": "wrong"}, ("g",), "primary")
    queue.store_json(run / "manifest.json", {"run_id": "other"})
    with pytest.raises(ValueError, match="Frozen file hash mismatch"):
        queue.evaluate(tmp_path, inputs, ("g",), "primary")
