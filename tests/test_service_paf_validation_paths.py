import json
from pathlib import Path

import pytest

from scripts.service_gru_normal_validation import architecture_config_paths
from scripts.service_temporal_model import validate_temporal_config

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("architecture", ["paf_flow", "paf_g_flow"])
def test_paf_arms_resolve_to_existing_configs_paired_with_baseline(architecture):
    paths = architecture_config_paths(architecture)
    assert list(paths) == ["baseline", architecture]
    for path in paths.values():
        validate_temporal_config(json.loads((ROOT / path).read_text()))


def test_opl_arm_resolves_to_existing_config_paired_with_baseline():
    paths = architecture_config_paths("opl_gru")
    assert list(paths) == ["baseline", "opl_gru"]
    for path in paths.values():
        validate_temporal_config(json.loads((ROOT / path).read_text()))


def test_existing_paired_and_independent_architectures_unchanged():
    assert architecture_config_paths("gaf") == {
        "gaf": "configs/service/tt_temporal_prior_gru_gaf_gpu_b_v1.json"
    }
    assert list(architecture_config_paths("rbf")) == ["baseline", "rbf"]
