import json
from pathlib import Path

import pytest

from scripts.service_temporal_model import validate_temporal_config
from src.service.modeling.temporal import temporal_inputs, temporal_model_metadata, train_temporal
from tests.test_service_model_temporal import fixture

CONFIG_DIR = Path("configs/service")
BASELINE = CONFIG_DIR / "tt_temporal_prior_gpu_b_v1.json"
PAF_CONFIGS = {
    "paf_g_flow": (
        CONFIG_DIR / "tt_temporal_prior_paf_g_gpu_b_v1.json",
        "service-temporal-prior-paf-g-v1",
    ),
    "paf_flow": (
        CONFIG_DIR / "tt_temporal_prior_paf_gpu_b_v1.json",
        "service-temporal-prior-paf-v1",
    ),
}
SPEC_ESTIMATE = {"paf_g_flow": 150_000, "paf_flow": 210_000}


def load(path):
    return json.loads(Path(path).read_text())


def flatten(value, prefix=""):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from flatten(child, f"{prefix}{key}.")
    else:
        yield prefix.rstrip("."), value


def differing_keys(left, right):
    a, b = dict(flatten(left)), dict(flatten(right))
    return {key for key in a.keys() | b.keys() if a.get(key, KeyError) != b.get(key, KeyError)}


@pytest.mark.parametrize("architecture", PAF_CONFIGS)
def test_paf_config_differs_from_baseline_only_in_whitelist(architecture):
    path, schema = PAF_CONFIGS[architecture]
    config = load(path)
    assert differing_keys(load(BASELINE), config) == {
        "schema_version",
        "score",
        "training.architecture",
    }
    assert config["schema_version"] == schema
    assert config["score"] == "joint_conditional_nll"
    assert config["training"]["architecture"] == architecture


@pytest.mark.parametrize("architecture", PAF_CONFIGS)
def test_paf_config_validates_and_baseline_unchanged(architecture):
    validate_temporal_config(load(PAF_CONFIGS[architecture][0]))
    validate_temporal_config(load(BASELINE))


@pytest.mark.parametrize("architecture", PAF_CONFIGS)
def test_paf_config_hyperparameters_match_spec(architecture):
    config = load(PAF_CONFIGS[architecture][0])
    training = config["training"]
    assert config["context_windows"] == 4
    assert training["hidden_dim"] == 32 and training["epochs"] == 50
    assert training["batch_size"] == 128 and training["lr"] == 1e-3
    assert training["weight_decay"] == 1e-4 and training["gradient_clip"] == 1.0
    assert training["checkpoint"] == "last"
    assert not {"dropout", "early_stopping", "scheduler", "lr_scheduler"} & set(training)
    assert not {"dropout", "early_stopping"} & set(config)


@pytest.mark.parametrize("architecture", PAF_CONFIGS)
def test_runtime_metadata_has_spec_fields_and_plausible_parameter_count(architecture):
    path = PAF_CONFIGS[architecture][0]
    prepared, _ = fixture()
    settings = {**load(path)["training"], "device": "cpu", "epochs": 1}
    model, _ = train_temporal(prepared, temporal_inputs(prepared), settings)
    metadata = temporal_model_metadata(model)
    required = {
        "architecture",
        "parameter_count",
        "cond_dim",
        "flow_layers",
        "flow_hidden",
        "binary_hidden",
        "target_order",
        "prior_in_condition",
        "log_sigma_clamp",
    }
    assert required <= set(metadata)
    assert metadata["architecture"] == architecture
    assert isinstance(metadata["parameter_count"], int) and metadata["parameter_count"] > 0
    assert metadata["parameter_count"] == sum(p.numel() for p in model.parameters())
    estimate = SPEC_ESTIMATE[architecture]
    assert 0.7 * estimate <= metadata["parameter_count"] <= 1.3 * estimate
