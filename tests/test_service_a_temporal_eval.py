from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from scripts import service_a_temporal_eval as runner
from scripts import service_prior_off as prior_off
from src.service.modeling.temporal import TemporalPredictor, train_temporal
from src.utils.seed import set_seed


@pytest.fixture
def tiny_inputs():
    ids = ["fit-a", "fit-b", "cal-a", "cal-b", "test-normal", "test-positive"]
    roles = ["fit", "fit", "calibration", "calibration", "test", "test"]
    labels = [0, 0, 0, 0, 0, 1]
    cases = ["fit", "fit", "cal", "cal", "normal", "positive"]
    rng = np.random.default_rng(11)
    context = np.ones((len(ids), 4, 28), dtype=np.float32)
    context[:, :, :12] = rng.normal(size=(len(ids), 4, 12))
    prepared = SimpleNamespace(
        lists=SimpleNamespace(fit=ids[:2], calibration=ids[2:4], lists_hash="fixture"),
        labels=pd.DataFrame(dict(sample_id=ids, label=labels)),
        splits=pd.DataFrame(dict(sample_id=ids, split=roles, case_id=cases)),
        versions={"evaluation_version": prior_off.validate_matrix()["main"]},
        hashes={"test": "fixture"},
    )
    inputs = {
        "ids": ids,
        "identity": pd.DataFrame(
            dict(sample_id=ids, case_id=cases, canonical_service_id="service")
        ),
        "context": context,
        "prior_logits": np.zeros((len(ids), 3), dtype=np.float32),
        "values": rng.normal(size=(len(ids), 12)).astype(np.float32),
        "observed": np.ones((len(ids), 12), dtype=bool),
        "availability": np.ones((len(ids), 3), dtype=np.float32),
        "history_ids": {sample_id: [None] * 4 for sample_id in ids},
        "feature_order": [f"feature-{i}" for i in range(12)],
    }
    return prepared, inputs


@pytest.fixture(autouse=True)
def single_torch_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_frozen_configuration_and_rng_match_a0():
    seed = 23
    reference = prior_off._run_config("A0", seed, "cpu")
    set_seed(seed)
    backbone = TemporalPredictor()
    expected_next = torch.rand(8)
    first_branch = None
    for arm in runner.ARMS:
        config = runner.frozen_config(arm, seed, "cpu")
        assert {key: config[key] for key in reference} == reference
        model = runner._initialize(config)
        assert torch.equal(torch.rand(8), expected_next)
        assert runner.prior_four_initial_sha256(model) == runner.prior_four_initial_sha256(backbone)
        branch = model.correction.state_dict()
        if first_branch is None:
            first_branch = branch
        assert all(torch.equal(value, first_branch[key]) for key, value in branch.items())
    with pytest.raises(ValueError, match="arm or seed"):
        runner.frozen_config("A-Temporal", 42, "cpu")


def test_train_uses_frozen_order_and_updates_the_correction(tiny_inputs):
    prepared, inputs = tiny_inputs
    config = runner.frozen_config("A-Temporal", 7, "cpu")
    config["training"]["epochs"] = 2
    model, history = runner._fit(prepared, inputs, config)
    _, reference = train_temporal(prepared, inputs, config["training"], record_clip_rate=True)
    for field in ("initial_backbone_sha256", "ordered_fit_ids_sha256"):
        assert [row[field] for row in history] == [row[field] for row in reference]
    assert torch.count_nonzero(model.correction.value_head.weight).item() > 0


def test_scoring_keeps_calibration_independent_and_skips_off_correction(
    tiny_inputs, tmp_path, monkeypatch
):
    prepared, inputs = tiny_inputs
    model = runner._initialize(runner.frozen_config("A-Temporal", 7, "cpu"))
    with torch.no_grad():
        model.correction.value_head.bias.fill_(10)
    rows = _evaluation_rows(inputs)
    calibration = prepared.lists.calibration
    full = runner._score_path(model, "full", inputs, calibration, rows, rows, tmp_path, "full")

    def reject_correction(*args):
        pytest.fail("Off must never call the correction branch")

    monkeypatch.setattr(model.correction, "forward", reject_correction)
    off = runner._score_path(model, "off", inputs, calibration, rows, rows, tmp_path, "off")
    assert full["q99"] != off["q99"]
    for mode, record in (("full", full), ("off", off)):
        frame = pd.read_parquet(tmp_path / f"{mode}-calibration.parquet")
        assert frame.sample_id.tolist() == sorted(calibration)
        assert frame.q99.tolist() == [record["q99"]] * len(calibration)
        assert np.quantile(frame.score, 0.99) == record["q99"]


def _evaluation_rows(inputs):
    rows = inputs["identity"].iloc[-2:].set_index("sample_id").copy()
    rows["label"] = [0, 1]
    rows["scored"] = True
    rows["label_source"] = ["normal_run_reference", "controlled_positive"]
    return rows


def _write_parent(root: Path):
    identity = {"status": "success", "run_id": root.name, "stage": "test-prepared"}
    files = {"config.json": {}, "provenance.json": {}}
    for name, value in files.items():
        prior_off._write_json(root / "run" / name, value)
    artifacts = {name: prior_off._artifact_record(root, f"run/{name}") for name in files}
    prior_off._write_json(root / "status.json", identity)
    prior_off._write_json(
        root / "manifest.json",
        dict(
            identity,
            config_sha256=artifacts["config.json"]["sha256"],
            mlflow_run_id=None,
            artifacts=artifacts,
            provenance={},
        ),
    )


def test_train_and_evaluate_complete_matrix_on_synthetic_data(tiny_inputs, tmp_path, monkeypatch):
    prepared, inputs = tiny_inputs
    parent = tmp_path / "prepared"
    _write_parent(parent)
    monkeypatch.setattr(runner, "read_prepared", lambda _: (None, prepared, None))
    monkeypatch.setattr(prior_off, "_validate_normal_scopes", lambda _: None)
    monkeypatch.setattr(runner, "temporal_inputs", lambda *args, **kwargs: inputs)
    monkeypatch.setattr(runner, "fit_availability", lambda *args: {})
    original_config = runner.frozen_config

    def one_epoch(*args):
        config = original_config(*args)
        config["training"]["epochs"] = 1
        return config

    monkeypatch.setattr(runner, "frozen_config", one_epoch)
    _train_matrix(tmp_path, parent)

    frozen = tmp_path / "frozen-eval"
    protocol, rows = {"mock_frozen_protocol": True}, _evaluation_rows(inputs)
    monkeypatch.setattr(
        prior_off, "load_protocol", lambda *args: (protocol, prepared, inputs, {}, rows, rows)
    )
    frozen.mkdir()
    anchor = _make_frozen_results(tmp_path, frozen, protocol, prepared, inputs, rows)
    args = Namespace(
        prepared=parent,
        bundle=tmp_path / "main",
        acceptance=tmp_path / "acceptance.json",
        local_bundle=tmp_path / "local",
        local_acceptance=tmp_path / "local-acceptance.json",
        prepared_label_bundle=None,
        resource_grid=None,
        runs=tmp_path / "runs.json",
        output=tmp_path / "result",
        device="cpu",
        frozen_evaluation_dir=frozen,
    )
    output = runner.evaluate(args)
    summary = prior_off._json(output / "summary.json")
    assert summary["status"] == "exploratory_only_m1_not_passed"
    assert len(summary["comparisons"]) == 15
    assert prior_off._json(frozen / "A0.json") == anchor
    for arm in runner.ARMS:
        full = prior_off._json(output / f"{arm}-Full.json")
        off = prior_off._json(output / f"{arm}-Off.json")
        for seed in map(str, runner.SEEDS):
            assert full[seed]["checkpoint_sha256"] == off[seed]["checkpoint_sha256"]
            assert full[seed]["training_run"] == off[seed]["training_run"]
            assert full[seed]["q99"] != off[seed]["q99"]
    with pytest.raises(FileExistsError):
        runner.evaluate(args)

    anchor["7"]["pairing"]["ordered_fit_ids_sha256"] = ["not-the-paired-order"]
    prior_off._write_json(frozen / "A0.json", anchor)
    prior_off._write_evaluation_manifest(frozen, frozen.name, True, ("cpu", "torch.float32"))
    args.output = tmp_path / "unpaired-result"
    with pytest.raises(ValueError, match="not paired with the frozen A0"):
        runner.evaluate(args)
    assert not args.output.exists()


def _train_matrix(tmp_path, parent):
    runs = {}
    for arm in runner.ARMS:
        runs[arm] = {}
        for seed in runner.SEEDS:
            root = tmp_path / f"{arm}-{seed}"
            runner.train_one(parent, root, arm, seed, device="cpu")
            runs[arm][str(seed)] = root.name
    prior_off._write_json(tmp_path / "runs.json", runs)


def _make_frozen_results(tmp_path, frozen, protocol, prepared, inputs, rows):
    model = runner._initialize(runner.frozen_config("A-Temporal", 7, "cpu"))
    reference = runner._score_path(
        model, "off", inputs, prepared.lists.calibration, rows, rows, tmp_path, "reference"
    )
    anchor = {}
    for seed in runner.SEEDS:
        root = tmp_path / f"A-Temporal-{seed}"
        history = prior_off._json(root / "run/training_history.json")
        anchor[str(seed)] = dict(
            reference,
            pairing={
                "device": "cpu",
                "dtype": "torch.float32",
                "initial_backbone_sha256": history[0]["initial_backbone_sha256"],
                "ordered_fit_ids_sha256": [row["ordered_fit_ids_sha256"] for row in history],
            },
        )
    for name in prior_off._evaluation_artifact_names(has_local=True):
        (frozen / name).touch()
    for name in ("A0.json", "A-Off.json"):
        prior_off._write_json(frozen / name, anchor)
    prior_off._write_json(frozen / "protocol.json", protocol)
    prior_off._write_evaluation_manifest(frozen, frozen.name, True, ("cpu", "torch.float32"))
    return anchor
