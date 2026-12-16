from types import SimpleNamespace

import pytest

from scripts.service_prior_trio import _batch_paths
from scripts.service_prior_trio_protocol import validate_preflight


def test_preflight_rejects_evidence_from_another_deployment():
    binding = SimpleNamespace(identity={}, pairing={}, protocol={})
    report = {"status": "ready", "identity": {}, "protocol": {}, "pairing": {}, "source_lock": {}}
    with pytest.raises(ValueError, match="Preflight lock differs"):
        validate_preflight(binding, report, {"commit": "different"})


@pytest.mark.parametrize("conflict", ["data/checkpoints.json", "report/audit.json"])
def test_batch_rejects_existing_outputs_before_training(tmp_path, conflict):
    binding = SimpleNamespace(identity={"protected_inputs": []})
    for directory in ("run", "data", "report"):
        (tmp_path / directory).mkdir()
    _batch_paths(tmp_path, binding)
    (tmp_path / conflict).touch()
    with pytest.raises(FileExistsError):
        _batch_paths(tmp_path, binding)
