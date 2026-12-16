import errno
import json
import sys
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from scripts import service_prior_trio_train as trainer
from scripts.service_prior_off import frozen_config
from src.service.modeling.availability import fit_availability
from src.service.modeling.temporal import EXECUTION, RESOURCE, temporal_inputs, train_temporal

SEED = 7
ARM = "A-Single"


@pytest.fixture(scope="module")
def training_fixture():
    fit = [f"fit-{index:03d}" for index in range(130)]
    ids = [*fit, "cal", "test"]
    cases = ["Normal-fit"] * len(fit) + ["Normal-cal", "Fault-test"]
    identity = pd.DataFrame(
        dict(
            sample_id=ids,
            case_id=cases,
            canonical_service_id="example-service",
            window_start_ms=[*(index * 15000 for index in range(len(fit))), 0, 0],
        )
    )
    labels = pd.DataFrame(
        dict(
            sample_id=ids,
            case_id=cases,
            label=[0] * (len(ids) - 1) + [1],
            label_source=["normal_run_reference"] * (len(ids) - 1) + ["controlled"],
        )
    )
    splits = pd.DataFrame(
        dict(sample_id=ids, case_id=cases, split=["fit"] * len(fit) + ["calibration", "test"])
    )

    def values(columns):
        array = np.arange(len(ids) * len(columns)).reshape(len(ids), -1) / 100
        return pd.DataFrame(array, columns=columns).assign(sample_id=ids)

    def masks(columns):
        return pd.DataFrame(True, columns=columns, index=range(len(ids))).assign(sample_id=ids)

    log_columns = ["log_a", "log_b", "log_c", "log_d"]
    prepared = SimpleNamespace(
        lists=SimpleNamespace(fit=fit, calibration=["cal"], lists_hash="test-list"),
        labels=labels,
        splits=splits,
        identity=identity,
        sample_ids=set(ids),
        versions={
            "evaluation_version": "tt_normal_test_and_controlled_positive_v3_pool_dns_excluded"
        },
        hashes={"test": "prepared-hash"},
        provenance={"log_statistics_state_hash": "log-state"},
        numeric={"values": values(RESOURCE + EXECUTION), "masks": masks(RESOURCE + EXECUTION)},
        logs={
            "statistics": dict(
                state_hash="log-state",
                feature_order=log_columns,
                values=values(log_columns),
                masks=masks(log_columns),
            ),
            "masks": dict.fromkeys(ids, True),
        },
    )
    prior = fit_availability(prepared, fit)
    inputs = temporal_inputs(prepared, availability_prior=prior)
    settings = {**frozen_config("A0", SEED)["training"], "device": "cpu"}
    _, historical = train_temporal(prepared, inputs, settings, record_clip_rate=True)
    pairing = dict(
        initial_backbone_sha256=historical[0]["initial_backbone_sha256"],
        device="cpu",
        dtype="torch.float32",
        ordered_fit_ids_sha256=[row["ordered_fit_ids_sha256"] for row in historical],
    )
    binding = {"anchor": {"manifest_sha256": "a" * 64, "checkpoint_sha256": "b" * 64}}
    return prepared, inputs, prior, pairing, binding


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


@pytest.fixture(scope="module")
def published(tmp_path_factory, training_fixture):
    output = tmp_path_factory.mktemp("published") / "single-7"
    prepared, inputs, prior, pairing, binding = training_fixture
    assert (
        trainer.train_one(
            prepared,
            inputs,
            prior,
            output,
            ARM,
            SEED,
            expected_pairing=pairing,
            source_binding=binding,
        )
        == output
    )
    return output


def test_train_and_read_match_paired_anchor(published, training_fixture):
    prepared, inputs, prior, pairing, binding = training_fixture
    fit_inputs = temporal_inputs(prepared, sample_ids=prepared.lists.fit, availability_prior=prior)
    payload, checksum, actual = trainer.read_train_run(
        published,
        ARM,
        SEED,
        prepared,
        fit_inputs,
        prior,
        expected_pairing=pairing,
        source_binding=binding,
    )
    manifest = json.loads((published / "manifest.json").read_text())
    assert checksum == manifest["artifacts"]["checkpoint.pt"]["sha256"]
    assert payload["fit_ids"] == prepared.lists.fit
    assert actual == pairing
    history = json.loads((published / "run/training_history.json").read_text())
    assert [row["epoch"] for row in history] == list(range(1, 51))
    assert [batch["rows"] for batch in history[0]["batches"]] == [128, 2]
    assert sum(batch["no_history_rows"] for batch in history[0]["batches"]) == 1
    assert history[0]["batches"][0]["mean_correction_norm"] == 0.0
    assert history[-1]["batches"][0]["mean_correction_norm"] > 0.0


def test_refuses_wrong_epoch_and_preserves_failed_status(tmp_path, training_fixture):
    prepared, inputs, prior, pairing, binding = training_fixture
    pairing = deepcopy(pairing)
    pairing["ordered_fit_ids_sha256"][1] = "0" * 64
    output = tmp_path / "new"
    with pytest.raises(ValueError, match="epoch 2"):
        trainer.train_one(
            prepared,
            inputs,
            prior,
            output,
            ARM,
            SEED,
            expected_pairing=pairing,
            source_binding=binding,
        )
    assert not output.exists()
    [failed] = list(tmp_path.iterdir())
    assert json.loads((failed / "status.json").read_text())["status"] == "failed"


@pytest.mark.parametrize(
    "change", ["source", "prior", "input", "identity", "duplicate", "device", "epoch"]
)
def test_rejects_cross_binding(published, training_fixture, change):
    prepared, inputs, prior, pairing, binding = training_fixture
    inputs, prior, pairing, binding = map(deepcopy, (inputs, prior, pairing, binding))
    if change == "source":
        binding["anchor"]["checkpoint_sha256"] = "c" * 64
    elif change == "prior":
        prior["counts"]["example-service"] = [len(prepared.lists.fit), 0, 0, 0, 0, 0, 0, 0]
    elif change == "input":
        inputs["context"][inputs["ids"].index("fit-000"), 0, 0] += 1
    elif change == "identity":
        inputs["identity"].loc[inputs["ids"].index("fit-000"), "window_start_ms"] = 15_000
    elif change == "duplicate":
        inputs["ids"][0] = inputs["ids"][1]
    elif change == "device":
        pairing["device"] = "cuda"
    else:
        pairing["ordered_fit_ids_sha256"][-1] = "0" * 64
    with pytest.raises(ValueError):
        trainer.read_train_run(
            published,
            ARM,
            SEED,
            prepared,
            inputs,
            prior,
            expected_pairing=pairing,
            source_binding=binding,
        )


def test_refuses_tampered_artifact_and_existing_output(published, training_fixture, tmp_path):
    from shutil import copytree

    prepared, inputs, prior, pairing, binding = training_fixture
    copy = copytree(published, tmp_path / published.name)
    with (copy / "run/checkpoint.pt").open("ab") as buffer:
        buffer.write(b"tampered")
    with pytest.raises(ValueError, match="checkpoint.pt"):
        trainer.read_train_run(
            copy,
            ARM,
            SEED,
            prepared,
            inputs,
            prior,
            expected_pairing=pairing,
            source_binding=binding,
        )
    with pytest.raises(FileExistsError):
        trainer.train_one(
            prepared,
            inputs,
            prior,
            copy,
            ARM,
            SEED,
            expected_pairing=pairing,
            source_binding=binding,
        )


def test_atomic_publication_does_not_replace_even_empty_destination(tmp_path):
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "manifest.json").touch()
    destination = tmp_path / "destination"
    destination.mkdir()
    with pytest.raises(FileExistsError):
        trainer._publish_directory(staging, destination)
    assert not list(destination.iterdir())
    assert (staging / "manifest.json").exists()


@pytest.mark.skipif(sys.platform != "linux", reason="NFS publication fallback is Linux-only")
def test_nfs_publication_claims_only_unoccupied_destination(tmp_path, monkeypatch):
    def unsupported(*args):
        raise OSError(errno.EINVAL, "unsupported rename flag")

    monkeypatch.setattr(trainer, "_rename_noreplace", unsupported)
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "manifest.json").touch()
    occupied = tmp_path / "occupied"
    occupied.mkdir()
    with pytest.raises(FileExistsError):
        trainer._publish_directory(staging, occupied)
    assert not list(occupied.iterdir())
    output = tmp_path / "published"
    trainer._publish_directory(staging, output)
    assert (output / "manifest.json").is_file()
    assert not staging.exists()


@pytest.mark.parametrize(
    ("arm", "diagnostic"),
    [("L3", "atom_usage"), ("LBP-Shift", "shift_changed_rows"), ("NODE-Fixed", "selector_support")],
)
def test_publish_family_diagnostics(tmp_path, training_fixture, arm, diagnostic):
    prepared, inputs, prior, pairing, binding = training_fixture
    output = trainer.train_one(
        prepared,
        inputs,
        prior,
        tmp_path / arm,
        arm,
        SEED,
        expected_pairing=pairing,
        source_binding=binding,
    )
    history = json.loads((output / "run/training_history.json").read_text())
    assert diagnostic in history[-1]["batches"][0]["family"]
    summary = json.loads((output / "run/fit_diagnostics.json").read_text())
    assert sum(group["rows"] for group in summary["groups"]) == len(prepared.lists.fit)
    assert all(diagnostic in group["family"] for group in summary["groups"])
    if arm == "LBP-Shift":
        assert summary["groups"][0]["family"][diagnostic] == [128, 128, 128]
    if arm == "NODE-Fixed":
        assert {group["history_availability"] for group in summary["groups"]} == {0, 7}


def test_lbp_rejects_completely_untestable_fit(tmp_path, training_fixture):
    prepared, _, _, pairing, binding = training_fixture
    prepared = deepcopy(prepared)
    prepared.numeric["masks"][EXECUTION] = False
    prepared.logs["masks"] = dict.fromkeys(prepared.sample_ids, False)
    prior = fit_availability(prepared, prepared.lists.fit)
    inputs = temporal_inputs(prepared, availability_prior=prior)
    output = tmp_path / "unsupported"
    with pytest.raises(ValueError, match="no valid modality pair"):
        trainer.train_one(
            prepared,
            inputs,
            prior,
            output,
            "LBP",
            SEED,
            expected_pairing=pairing,
            source_binding=binding,
        )
    assert not output.exists()


@pytest.mark.parametrize("change", ["path", "runtime"])
def test_nested_cli_binding_enforces_protection_and_runtime(tmp_path, training_fixture, change):
    prepared, inputs, prior, pairing, binding = training_fixture
    source = {"preflight_sha256": "a" * 64, "data": deepcopy(binding)}
    output = tmp_path / "new"
    if change == "path":
        source["data"]["protected_inputs"] = [str(tmp_path)]
        pattern = "overlaps protected"
    else:
        source["data"]["runtime"] = {"python": "wrong version"}
        pattern = "verified source: python"
    with pytest.raises(ValueError, match=pattern):
        trainer.train_one(
            prepared,
            inputs,
            prior,
            output,
            ARM,
            SEED,
            expected_pairing=pairing,
            source_binding=source,
        )
    assert not output.exists()
