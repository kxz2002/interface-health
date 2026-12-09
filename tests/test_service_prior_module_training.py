"""T6: GAF/GPG training wiring, checkpoint restore, configs (spec 3.4, 9, 10)."""

import copy
import io
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from scripts.service_temporal_model import validate_temporal_config
from src.service.modeling.availability import fit_availability
from src.service.modeling.neighbors import neighbors_sha256
from src.service.modeling.temporal import (
    GAFPredictor,
    GPGPredictor,
    TemporalPredictor,
    attach_neighbor_inputs,
    build_temporal_model,
    mean_gaf_condition,
    modulation_diagnostics,
    restore_temporal_model,
    score_temporal,
    temporal_inputs,
    temporal_model_metadata,
    train_temporal,
)
from src.service.modeling.training import EXECUTION, RESOURCE
from tests.test_service_model_smoke import offline  # noqa: F401  (pytest fixture)
from tests.test_service_model_temporal import fixture as legacy_fixture

REFERENCE = Path(__file__).parent / "fixtures" / "train_temporal_reference_head81e572a.npz"
CONFIGS = Path("configs/service")
BASELINE = CONFIGS / "tt_temporal_prior_gpu_b_v1.json"
SERVICES = ["A", "B", "C", "D"]
STEP = 15000
WINDOWS = 12
ARMS = {
    "gaf": ("gaf_gru", dict(condition_mode="actual")),
    "gaf_const": ("gaf_gru", dict(condition_mode="constant")),
    "gpg_h": ("gpg_gru", dict(neighbor_mode="history", neighbor_file="top")),
    "gpg_c": ("gpg_gru", dict(neighbor_mode="same_window", neighbor_file="top")),
    "gpg_random": ("gpg_gru", dict(neighbor_mode="history", neighbor_file="random")),
}
FROZEN = {
    "top": (CONFIGS / "gpg_neighbors_top_v1.json", "dacb4036"),
    "random": (CONFIGS / "gpg_neighbors_random_v1.json", "dd28dabe"),
}


def multi_service_fixture(tmp_path):
    """4 services x 12 windows, one Normal case; the last two windows are calibration/test."""
    rng = np.random.default_rng(0)
    rows = [(service, window) for service in SERVICES for window in range(WINDOWS)]
    ids = [f"{service}-{window:02}" for service, window in rows]
    columns = RESOURCE + EXECUTION
    values = pd.DataFrame(rng.normal(size=(len(ids), len(columns))) + 5.0, columns=columns)
    values.insert(0, "sample_id", ids)
    masks = pd.DataFrame(rng.random((len(ids), len(columns))) > 0.2, columns=columns)
    masks.insert(0, "sample_id", ids)
    log_valid = {sample_id: bool(rng.random() > 0.3) for sample_id in ids}
    stats = pd.DataFrame(
        dict(sample_id=ids, **{f"s{i}": rng.normal(size=len(ids)) for i in range(4)})
    )
    stat_masks = pd.DataFrame(
        dict(sample_id=ids, **{f"s{i}": rng.random(len(ids)) > 0.2 for i in range(4)})
    )
    split = [
        "fit" if window < WINDOWS - 2 else ("calibration" if window == WINDOWS - 2 else "test")
        for _, window in rows
    ]
    fit_ids = tuple(i for i, s in zip(ids, split) if s == "fit")
    prepared = SimpleNamespace(
        sample_ids=tuple(ids),
        numeric=dict(values=values, masks=masks),
        logs=dict(
            masks=log_valid,
            statistics=dict(
                values=stats, masks=stat_masks, feature_order=list(stats)[1:], state_hash="stats"
            ),
        ),
        lists=SimpleNamespace(fit=fit_ids, lists_hash="frozen"),
        identity=pd.DataFrame(
            dict(
                sample_id=ids,
                case_id="normal",
                canonical_service_id=[service for service, _ in rows],
                window_start_ms=[window * STEP for _, window in rows],
            )
        ),
        labels=pd.DataFrame(dict(sample_id=ids, label=[0] * len(ids))),
        splits=pd.DataFrame(dict(sample_id=ids, split=split)),
        provenance=dict(log_statistics_state_hash="stats"),
    )
    neighbors = {s: [o for o in SERVICES if o != s] for s in SERVICES}
    path = tmp_path / "neighbors.json"
    path.write_text(json.dumps({"neighbors": neighbors}))
    return prepared, path


def baseline_settings(**extra):
    config = json.loads(BASELINE.read_text())
    return {**config["training"], "device": "cpu", "epochs": 3, "batch_size": 16, **extra}


def build_inputs(prepared, settings):
    prior = fit_availability(prepared, prepared.lists.fit)
    inputs = temporal_inputs(prepared, 4, availability_prior=prior)
    return attach_neighbor_inputs(prepared, inputs, settings)


# --- 1. no neighbor config: behavior identical to before ---------------------------------


def test_legacy_training_and_scoring_unchanged_against_reference_from_head():
    # Reference recorded from train_temporal/score_temporal at HEAD 81e572a, before T6.
    torch.set_num_threads(1)
    prepared, config = legacy_fixture()
    prior = fit_availability(prepared, prepared.lists.fit)
    inputs = temporal_inputs(prepared, 4, availability_prior=prior)
    settings = {**config["training"], "seed": 42, "device": "cpu", "epochs": 3}
    model, history = train_temporal(prepared, inputs, settings)
    reference = np.load(REFERENCE)
    # 逐位相等在跨 CI runner 的 CPU 上不可靠：同一份代码在两次 run 之间出现过
    # 7.5e-09 的差异（9/336 个参数），属于浮点归约顺序抖动，不是语义变化。
    # 1e-5 相对容差仍能拦住任何真实的计算路径变化。
    tolerance = dict(rtol=1e-5, atol=1e-6)
    for name, parameter in model.state_dict().items():
        np.testing.assert_allclose(parameter.numpy(), reference[f"param/{name}"], **tolerance)
    np.testing.assert_allclose([r["mean_loss"] for r in history], reference["loss"], **tolerance)
    assert all("diagnostics" not in record for record in history)
    scores = score_temporal(model, inputs, sorted(prepared.sample_ids))
    np.testing.assert_allclose(scores.score.to_numpy(), reference["score"], **tolerance)
    np.testing.assert_allclose(scores.value_loss.to_numpy(), reference["value_loss"], **tolerance)
    np.testing.assert_allclose(
        scores.availability_loss.to_numpy(), reference["availability_loss"], **tolerance
    )


def test_attach_neighbor_inputs_is_identity_without_neighbor_settings():
    prepared, config = legacy_fixture()
    inputs = temporal_inputs(prepared, 4)
    assert attach_neighbor_inputs(prepared, inputs, config["training"]) is inputs
    assert "neighbor_features" not in inputs


def test_legacy_metadata_has_no_new_keys():
    model = TemporalPredictor()
    metadata = temporal_model_metadata(model)
    assert metadata["architecture"] == "shared_gru"
    assert not {"condition_mode", "constant_condition", "neighbors_sha256"} & set(metadata)


def test_neighbor_settings_need_both_fields(tmp_path):
    prepared, path = multi_service_fixture(tmp_path)
    inputs = temporal_inputs(prepared, 4)
    for partial in (dict(neighbor_file=str(path)), dict(neighbor_mode="history")):
        with pytest.raises(ValueError, match="both"):
            attach_neighbor_inputs(prepared, inputs, {**partial, "architecture": "gpg_gru"})


def test_neighbor_settings_rejected_for_non_gpg_architecture(tmp_path):
    prepared, path = multi_service_fixture(tmp_path)
    inputs = temporal_inputs(prepared, 4)
    settings = dict(neighbor_file=str(path), neighbor_mode="history")
    for architecture in ("shared_gru", "gaf_gru"):
        with pytest.raises(ValueError, match="gpg_gru"):
            attach_neighbor_inputs(prepared, inputs, {**settings, "architecture": architecture})


# --- 2. build / metadata / restore ---------------------------------------------------------


def test_gaf_actual_build_and_metadata(tmp_path):
    prepared, _ = multi_service_fixture(tmp_path)
    settings = baseline_settings(architecture="gaf_gru", condition_mode="actual")
    inputs = build_inputs(prepared, settings)
    model = build_temporal_model(inputs, settings)
    assert isinstance(model, GAFPredictor) and model.condition_mode == "actual"
    metadata = temporal_model_metadata(model)
    assert metadata["architecture"] == "gaf_gru"
    assert metadata["condition_mode"] == "actual"
    assert metadata["constant_condition"] is None


def test_gaf_constant_uses_mean_over_fit_rows_only(tmp_path):
    prepared, _ = multi_service_fixture(tmp_path)
    settings = baseline_settings(architecture="gaf_gru", condition_mode="constant")
    inputs = build_inputs(prepared, settings)
    ids = sorted(prepared.lists.fit)
    lookup = {sample_id: index for index, sample_id in enumerate(inputs["ids"])}
    fit_indices = np.asarray([lookup[i] for i in ids])
    model = build_temporal_model(inputs, settings, fit_indices=fit_indices)
    expected = mean_gaf_condition(
        torch.as_tensor(inputs["context"][fit_indices]),
        torch.as_tensor(inputs["prior_logits"][fit_indices]),
    )
    torch.testing.assert_close(model.constant_condition, expected, rtol=0, atol=0)
    everything = mean_gaf_condition(
        torch.as_tensor(inputs["context"]), torch.as_tensor(inputs["prior_logits"])
    )
    assert not torch.equal(expected, everything)
    assert temporal_model_metadata(model)["constant_condition"] == expected.tolist()


def test_gaf_constant_without_fit_indices_or_vector_raises(tmp_path):
    prepared, _ = multi_service_fixture(tmp_path)
    settings = baseline_settings(architecture="gaf_gru", condition_mode="constant")
    inputs = build_inputs(prepared, settings)
    with pytest.raises(ValueError):
        build_temporal_model(inputs, settings)


def test_gpg_build_and_metadata_carry_sha256(tmp_path):
    prepared, path = multi_service_fixture(tmp_path)
    settings = baseline_settings(
        architecture="gpg_gru", neighbor_mode="history", neighbor_file=str(path)
    )
    inputs = build_inputs(prepared, settings)
    model = build_temporal_model(inputs, settings)
    assert isinstance(model, GPGPredictor)
    metadata = temporal_model_metadata(model)
    assert metadata["architecture"] == "gpg_gru"
    assert metadata["neighbors_sha256"] == neighbors_sha256(path)
    assert metadata["neighbor_mode"] == "history"
    assert inputs["neighbor_features"].shape == (len(inputs["ids"]), 12)


def test_gpg_build_requires_neighbor_inputs_and_matching_mode(tmp_path):
    prepared, path = multi_service_fixture(tmp_path)
    settings = baseline_settings(
        architecture="gpg_gru", neighbor_mode="history", neighbor_file=str(path)
    )
    plain = temporal_inputs(
        prepared, 4, availability_prior=fit_availability(prepared, prepared.lists.fit)
    )
    with pytest.raises(ValueError, match="neighbor inputs"):
        build_temporal_model(plain, settings)
    inputs = build_inputs(prepared, settings)
    with pytest.raises(ValueError, match="mode"):
        build_temporal_model(inputs, {**settings, "neighbor_mode": "same_window"})


def roundtrip(model, settings, config=None):
    buffer = io.BytesIO()
    torch.save(
        dict(
            model_state=model.state_dict(),
            architecture_metadata=temporal_model_metadata(model),
            config=config or dict(training=settings),
            settings=settings,
        ),
        buffer,
    )
    buffer.seek(0)
    return torch.load(buffer, weights_only=True)


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_train_restore_rescore_identical_for_new_architectures(tmp_path, arm):
    torch.set_num_threads(1)
    prepared, path = multi_service_fixture(tmp_path)
    architecture, extra = ARMS[arm]
    extra = {**extra}
    if "neighbor_file" in extra:
        extra["neighbor_file"] = str(path)
    settings = baseline_settings(architecture=architecture, **extra)
    inputs = build_inputs(prepared, settings)
    model, history = train_temporal(prepared, inputs, settings)
    assert "diagnostics" in history[-1]
    checkpoint = roundtrip(model, settings)
    restored = restore_temporal_model(checkpoint, inputs)
    assert type(restored) is type(model)
    ids = sorted(prepared.sample_ids)
    np.testing.assert_array_equal(
        score_temporal(restored, inputs, ids).score, score_temporal(model, inputs, ids).score
    )


def test_gaf_constant_restore_reads_metadata_not_recomputation(tmp_path):
    torch.set_num_threads(1)
    prepared, _ = multi_service_fixture(tmp_path)
    settings = baseline_settings(architecture="gaf_gru", condition_mode="constant")
    inputs = build_inputs(prepared, settings)
    model, _ = train_temporal(prepared, inputs, settings)
    checkpoint = roundtrip(model, settings)
    restored = restore_temporal_model(checkpoint, inputs)
    torch.testing.assert_close(
        restored.constant_condition, model.constant_condition, rtol=0, atol=0
    )
    checkpoint["architecture_metadata"]["constant_condition"] = [0.0] * 7
    with pytest.raises(ValueError, match="constant condition"):
        restore_temporal_model(checkpoint, inputs)
    del checkpoint["architecture_metadata"]["constant_condition"]
    checkpoint["architecture_metadata"]["constant_condition"] = None
    with pytest.raises(ValueError, match="constant condition"):
        restore_temporal_model(checkpoint, inputs)


def test_gaf_restore_rejects_condition_mode_disagreement(tmp_path):
    prepared, _ = multi_service_fixture(tmp_path)
    settings = baseline_settings(architecture="gaf_gru", condition_mode="actual")
    inputs = build_inputs(prepared, settings)
    model = build_temporal_model(inputs, settings)
    checkpoint = roundtrip(model, settings)
    checkpoint["architecture_metadata"]["condition_mode"] = "constant"
    with pytest.raises(ValueError, match="condition_mode"):
        restore_temporal_model(checkpoint, inputs)


def test_gpg_restore_rejects_neighbor_file_sha256_mismatch(tmp_path):
    prepared, path = multi_service_fixture(tmp_path)
    settings = baseline_settings(
        architecture="gpg_gru", neighbor_mode="history", neighbor_file=str(path)
    )
    inputs = build_inputs(prepared, settings)
    model = build_temporal_model(inputs, settings)
    checkpoint = roundtrip(model, settings)
    restore_temporal_model(checkpoint, inputs)
    checkpoint["architecture_metadata"]["neighbors_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="neighbors_sha256"):
        restore_temporal_model(checkpoint, inputs)
    # A different neighbor file on disk at restore time changes the rebuilt model's SHA256.
    other = tmp_path / "other.json"
    other.write_text(
        json.dumps({"neighbors": {s: [o for o in reversed(SERVICES) if o != s] for s in SERVICES}})
    )
    changed_inputs = build_inputs(prepared, {**settings, "neighbor_file": str(other)})
    with pytest.raises(ValueError, match="neighbors_sha256"):
        restore_temporal_model(roundtrip(model, settings), changed_inputs)


def test_gpg_restore_requires_metadata(tmp_path):
    prepared, path = multi_service_fixture(tmp_path)
    settings = baseline_settings(
        architecture="gpg_gru", neighbor_mode="history", neighbor_file=str(path)
    )
    inputs = build_inputs(prepared, settings)
    checkpoint = roundtrip(build_temporal_model(inputs, settings), settings)
    del checkpoint["architecture_metadata"]
    with pytest.raises(ValueError):
        restore_temporal_model(checkpoint, inputs)


def test_restore_old_checkpoint_without_metadata(tmp_path):
    prepared, config = legacy_fixture()
    inputs = temporal_inputs(prepared, 4)
    settings = {**config["training"], "seed": 1, "device": "cpu", "epochs": 1}
    model, _ = train_temporal(prepared, inputs, settings)
    checkpoint = roundtrip(model, settings)
    del checkpoint["architecture_metadata"]
    restored = restore_temporal_model(checkpoint, inputs)
    assert type(restored) is TemporalPredictor


# --- training wiring --------------------------------------------------------------------


def test_gpg_receives_neighbor_features_aligned_with_each_row(tmp_path, monkeypatch):
    """Tag every row with a unique number in both context and neighbor features; after the
    shuffle and batch split the two must still agree row by row, and every fit row is seen."""
    torch.set_num_threads(1)
    prepared, path = multi_service_fixture(tmp_path)
    settings = baseline_settings(
        architecture="gpg_gru", neighbor_mode="same_window", neighbor_file=str(path), epochs=1
    )
    inputs = build_inputs(prepared, settings)
    tags = np.arange(len(inputs["ids"]), dtype=np.float32)
    inputs["context"] = inputs["context"].copy()
    inputs["context"][:, 0, 0] = tags
    inputs["neighbor_features"] = inputs["neighbor_features"].copy()
    inputs["neighbor_features"][:, 0] = tags
    seen = []
    original = GPGPredictor.forward

    def spy(self, context, prior_logits=None, text_context=None, neighbor_features=None):
        assert torch.equal(context[:, 0, 0], neighbor_features[:, 0])
        if self.training:  # the end-of-epoch diagnostics pass runs in eval mode
            seen.extend(context[:, 0, 0].tolist())
        return original(self, context, prior_logits, text_context, neighbor_features)

    monkeypatch.setattr(GPGPredictor, "forward", spy)
    train_temporal(prepared, inputs, settings)
    lookup = {sample_id: index for index, sample_id in enumerate(inputs["ids"])}
    expected = sorted(float(lookup[sample_id]) for sample_id in prepared.lists.fit)
    assert sorted(seen) == expected


def test_gpg_training_is_fit_only_and_deterministic(tmp_path):
    torch.set_num_threads(1)
    prepared, path = multi_service_fixture(tmp_path)
    settings = baseline_settings(
        architecture="gpg_gru", neighbor_mode="same_window", neighbor_file=str(path)
    )
    model, _ = train_temporal(prepared, build_inputs(prepared, settings), settings)
    changed = copy.deepcopy(prepared)
    # Perturb non-fit rows (calibration/test windows): the fitted model must not move.
    held_out = [i for i, s in zip(prepared.splits.sample_id, prepared.splits.split) if s != "fit"]
    changed.numeric["values"].loc[
        changed.numeric["values"].sample_id.isin(held_out), "cpu_cores"
    ] = 9999.0
    repeat, _ = train_temporal(changed, build_inputs(changed, settings), settings)
    for name, parameter in model.state_dict().items():
        assert torch.equal(parameter, repeat.state_dict()[name])


def test_diagnostics_gaf_norms_and_gpg_gate_stats(tmp_path):
    torch.set_num_threads(1)
    prepared, path = multi_service_fixture(tmp_path)
    gaf_settings = baseline_settings(architecture="gaf_gru", condition_mode="actual")
    inputs = build_inputs(prepared, gaf_settings)
    model = build_temporal_model(inputs, gaf_settings)
    tensors = {k: torch.as_tensor(inputs[k]) for k in ["context", "prior_logits"]}
    zero = modulation_diagnostics(model, tensors)
    assert zero == dict(gaf_gamma_norm=0.0, gaf_beta_norm=0.0)
    with torch.no_grad():
        model.film_beta.bias.fill_(1.0)
    diagnostics = modulation_diagnostics(model, tensors)
    assert diagnostics["gaf_beta_norm"] == pytest.approx(32**0.5, rel=1e-5)
    assert diagnostics["gaf_gamma_norm"] == 0.0

    gpg_settings = baseline_settings(
        architecture="gpg_gru", neighbor_mode="history", neighbor_file=str(path)
    )
    inputs = build_inputs(prepared, gpg_settings)
    gpg = build_temporal_model(inputs, gpg_settings)
    tensors = {
        k: torch.as_tensor(inputs[k]) for k in ["context", "prior_logits", "neighbor_features"]
    }
    initial = modulation_diagnostics(gpg, tensors)
    assert 0 < initial["gpg_gate_mean"] < 0.2
    assert initial["gpg_gate_open_rate"] == 0.0
    with torch.no_grad():
        gpg.gate.weight.zero_()
        gpg.gate.bias.fill_(3.0)
    opened = modulation_diagnostics(gpg, tensors)
    assert opened["gpg_gate_open_rate"] == 1.0
    assert modulation_diagnostics(TemporalPredictor(), tensors) == {}


def test_diagnostics_do_not_change_training_trajectory(tmp_path):
    torch.set_num_threads(1)
    prepared, _ = multi_service_fixture(tmp_path)
    settings = baseline_settings(architecture="gaf_gru", condition_mode="actual")
    inputs = build_inputs(prepared, settings)
    first, history = train_temporal(prepared, inputs, settings)
    second, _ = train_temporal(prepared, inputs, settings)
    for name, parameter in first.state_dict().items():
        assert torch.equal(parameter, second.state_dict()[name])
    assert set(history[0]["diagnostics"]) == {"gaf_gamma_norm", "gaf_beta_norm"}


# --- 3. configs --------------------------------------------------------------------------


def git_head_text(path):
    return subprocess.run(
        ["git", "show", f"HEAD:{path}"], text=True, capture_output=True, check=True
    ).stdout


def test_baseline_config_unmodified_since_head():
    assert BASELINE.read_text() == git_head_text(str(BASELINE))
    status = subprocess.run(
        ["git", "status", "--porcelain", str(BASELINE)], text=True, capture_output=True, check=True
    ).stdout
    assert status == ""


def test_frozen_neighbor_files_unmodified():
    for path, prefix in FROZEN.values():
        assert neighbors_sha256(path).startswith(prefix)


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_arm_config_differs_from_baseline_only_by_declared_fields(arm):
    architecture, extra = ARMS[arm]
    path = CONFIGS / f"tt_temporal_prior_gru_{arm}_gpu_b_v1.json"
    config = json.loads(path.read_text())
    baseline = json.loads(BASELINE.read_text())
    validate_temporal_config(config)

    expected_training = {**baseline["training"], "architecture": architecture}
    for key, value in extra.items():
        expected_training[key] = (
            f"configs/service/gpg_neighbors_{value}_v1.json" if key == "neighbor_file" else value
        )
    assert config["training"] == expected_training
    for key in baseline:
        if key not in {"training", "schema_version"}:
            assert config[key] == baseline[key], key
    assert set(config) == set(baseline)
    assert config["schema_version"] != baseline["schema_version"]
    # No hyperparameter may change.
    for key in ["seed", "device", "hidden_dim", "epochs", "batch_size", "lr", "weight_decay"]:
        assert config["training"][key] == baseline["training"][key]
    if "neighbor_file" in extra:
        prefix = FROZEN[extra["neighbor_file"]][1]
        assert neighbors_sha256(config["training"]["neighbor_file"]).startswith(prefix)


@pytest.mark.parametrize("arm", sorted(ARMS))
def test_arm_config_rejects_unknown_or_inconsistent_fields(arm):
    path = CONFIGS / f"tt_temporal_prior_gru_{arm}_gpu_b_v1.json"
    config = json.loads(path.read_text())
    broken = copy.deepcopy(config)
    broken["training"]["bogus"] = 1
    with pytest.raises(ValueError):
        validate_temporal_config(broken)
    broken = copy.deepcopy(config)
    broken["training"]["architecture"] = "shared_gru"
    with pytest.raises(ValueError):
        validate_temporal_config(broken)
    broken = copy.deepcopy(config)
    broken["training"]["hidden_dim"] = 64
    with pytest.raises(ValueError):
        validate_temporal_config(broken)


def test_gpg_config_requires_neighbor_fields_and_gaf_requires_mode():
    gpg = json.loads((CONFIGS / "tt_temporal_prior_gru_gpg_h_gpu_b_v1.json").read_text())
    for key in ["neighbor_mode", "neighbor_file"]:
        broken = copy.deepcopy(gpg)
        del broken["training"][key]
        with pytest.raises(ValueError):
            validate_temporal_config(broken)
    broken = copy.deepcopy(gpg)
    broken["training"]["neighbor_mode"] = "future"
    with pytest.raises(ValueError):
        validate_temporal_config(broken)
    gaf = json.loads((CONFIGS / "tt_temporal_prior_gru_gaf_gpu_b_v1.json").read_text())
    broken = copy.deepcopy(gaf)
    broken["training"]["condition_mode"] = "other"
    with pytest.raises(ValueError):
        validate_temporal_config(broken)


# --- 4. CLI end to end (smoke harness has one service: GAF runs, GPG needs 3 neighbors) ------


def run_cli(tmp_path, offline, config_name, seed="1"):
    from scripts import service_model as model_cli
    from scripts.service_temporal_model import main as temporal
    from tests.test_service_model_smoke import TinyRuntime

    _, common = offline
    prepared = tmp_path / "prepared"
    assert (
        model_cli.main(
            [
                "prepare",
                *common,
                "--output",
                str(prepared),
                "--preparation",
                "s",
                "--label-bundle",
                "s",
            ],
            runtime_factory=TinyRuntime(),
        )
        == 0
    )
    config = json.loads((CONFIGS / config_name).read_text())
    config["training"].update(device="cpu", epochs=2)
    config_path = tmp_path / "temporal.json"
    config_path.write_text(json.dumps(config))
    output = tmp_path / "temporal"
    arguments = [
        "--config", str(config_path), "--prepared", str(prepared), "--output", str(output),
        "--method", "gru", "--seed", seed, "--tracking-uri", f"sqlite:///{tmp_path / 'mlflow.db'}",
    ]  # fmt: skip
    assert temporal(arguments) == 0
    return output


@pytest.mark.parametrize("arm", ["gaf", "gaf_const"])
def test_cli_gaf_logs_modulation_norms_and_checkpoint_restores(tmp_path, offline, arm):
    from scripts.service_model import check_run, read_prepared

    output = run_cli(tmp_path, offline, f"tt_temporal_prior_gru_{arm}_gpu_b_v1.json")
    assert check_run(output)["status"] == "success"
    epoch = json.loads((output / "run/epoch-2.json").read_text())["metrics"]
    assert {"gaf_gamma_norm", "gaf_beta_norm", "fit_loss"} <= set(epoch)
    checkpoint = torch.load(output / "run/model.pt", weights_only=False)
    metadata = checkpoint["architecture_metadata"]
    assert metadata["architecture"] == "gaf_gru"
    assert metadata["condition_mode"] == ("constant" if arm == "gaf_const" else "actual")
    _, prepared, _ = read_prepared(tmp_path / "prepared")
    prior = fit_availability(prepared, prepared.lists.fit)
    inputs = temporal_inputs(prepared, 4, availability_prior=prior)
    restored = restore_temporal_model(checkpoint, inputs)
    saved = pd.read_parquet(output / "run/scores.parquet")
    ids = sorted(saved.sample_id)
    np.testing.assert_allclose(
        score_temporal(restored, inputs, ids).score.to_numpy(),
        saved.sort_values("sample_id").score.to_numpy(),
    )


def test_cli_baseline_config_epoch_metrics_have_no_new_keys(tmp_path, offline):
    output = run_cli(tmp_path, offline, BASELINE.name)
    epoch = json.loads((output / "run/epoch-1.json").read_text())["metrics"]
    assert set(epoch) == {"fit_loss", "elapsed_seconds"}
