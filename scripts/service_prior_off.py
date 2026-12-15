"""Validate the isolated A-Off matrix and its fixed decision rules."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import re
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.service_model import _reference, check_run, read_prepared
from scripts.service_prior_four import _metrics as prior_four_metrics
from scripts.service_prior_four import frozen_config as prior_four_config
from scripts.service_prior_four import preflight as prior_four_preflight
from scripts.service_prior_gru_paired import _exact_ids, _only_normal
from src.service.labeling.bundle import _protect
from src.service.modeling.availability import fit_availability
from src.service.modeling.config import content_hash
from src.service.modeling.temporal import (
    restore_temporal_model,
    score_temporal,
    temporal_inputs,
    temporal_model_metadata,
    train_temporal,
)
from src.service.preparation import file_digest

LOGGER = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs/service/prior_off"
SEEDS = (7, 13, 23, 37, 73)
TRAINING_ARMS = ("A0", "A-split")
INFERENCE_PATHS = ("A0", "A-Full", "A-Off")
STOP_ARM = "A-Stop"
CODE_PATHS = {
    "script": "scripts/service_prior_off.py",
    "temporal": "src/service/modeling/temporal.py",
}
METRICS = ("auroc", "ap")
LOCAL_CASES = (
    "Lv_P_CPU_preserve_20261017T154808Z_021eaa51bbcb4b60_em",
    "Lv_P_DISKIO_preserve_20261018T013644Z_707c577ddacf4703_em",
)
PROTECTED_CASES = (
    "Lv_D_TRANSACTION_timeout_20261017T042021Z_3fe5039544954db2_em",
    "Lv_S_HTTPABORT_preserve_20261017T072058Z_daa34643ee434ee4_em",
)
TOLERANCE = 0.001


def _protect_output(path: Path, protected: list[Path]) -> Path:
    output = _protect(path, protected)
    forbidden_roots = (ROOT / "data", ROOT / "raw")
    if any(output == root or output.is_relative_to(root) for root in forbidden_roots):
        raise ValueError("A-Off outputs must not be written under raw/ or data/")
    return output


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def frozen_config(arm: str, seed: int) -> dict:
    if arm not in (*TRAINING_ARMS, STOP_ARM) or seed not in SEEDS:
        raise ValueError(f"Unknown A-Off training arm or seed: {arm}/{seed}")
    config = _json(CONFIG_DIR / f"{arm}.json")
    reference = prior_four_config("A-split" if arm == STOP_ARM else arm, 42)
    if arm == STOP_ARM:
        reference["training"]["correction_mode"] = "stop"
    if config != reference:
        raise ValueError(f"{arm} configuration differs from the frozen #52 reference")
    config["training"]["seed"] = seed
    config["isolation_forest"]["random_state"] = seed
    return config


def inference_mode(path: str) -> str | None:
    if path == "A0":
        return None
    if path == "A-Full":
        return "full"
    if path in {"A-Off", STOP_ARM}:
        return "off"
    raise ValueError(f"Unknown A-Off inference path: {path}")


def validate_matrix() -> dict:
    matrix = _json(CONFIG_DIR / "matrix.json")
    expected = {
        "schema": "service-prior-off-matrix-v1",
        "seeds": list(SEEDS),
        "training_arms": list(TRAINING_ARMS),
        "inference_paths": list(INFERENCE_PATHS),
        "main": "tt_normal_test_and_controlled_positive_v3_pool_dns_excluded",
        "local": "tt_per_case_balanced_v2_pool_dns_excluded",
        "tie_tolerance": TOLERANCE,
        "normal_alarm_delta_limit": 0.002,
        "positive_recall_delta_limit": -0.01,
        "required_same_direction_pairs": 4,
        "local_cases": list(LOCAL_CASES),
        "protected_cases": list(PROTECTED_CASES),
    }
    if matrix != expected:
        raise ValueError("A-Off matrix or decision rules differ from the frozen protocol")
    configs = {
        arm: {str(seed): content_hash(frozen_config(arm, seed)) for seed in SEEDS}
        for arm in TRAINING_ARMS
    }
    return dict(matrix, config_hashes=configs, training_runs=10, inference_paths=15)


def checkpoint_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_shared_checkpoint(full_path: Path, off_path: Path) -> str:
    full_hash, off_hash = checkpoint_sha256(full_path), checkpoint_sha256(off_path)
    if full_hash != off_hash:
        raise ValueError("A-Full and A-Off must reference the same checkpoint bytes")
    return full_hash


def calibrate_q99(scores: pd.DataFrame, calibration_ids: set[str]) -> float:
    required = {"sample_id", "score"}
    if not required.issubset(scores.columns):
        raise ValueError("Calibration scores must contain sample_id and score")
    if set(scores.sample_id) != calibration_ids or len(scores) != len(calibration_ids):
        raise ValueError("Calibration IDs do not exactly match the frozen Normal IDs")
    values = scores.score.to_numpy(float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Calibration scores must be nonempty and finite")
    return float(np.quantile(values, 0.99, method="linear"))


def aggregate_deltas(candidate: list[float | None], baseline: list[float | None]) -> dict:
    if len(candidate) != len(SEEDS) or len(baseline) != len(SEEDS):
        raise ValueError("A-Off decisions require exactly five paired seeds")
    deltas = [
        left - right if left is not None and right is not None else None
        for left, right in zip(candidate, baseline)
    ]
    if any(value is None for value in deltas):
        return dict(mean=None, std=None, by_seed=dict(zip(map(str, SEEDS), deltas)))
    return dict(
        mean=statistics.mean(deltas),
        std=statistics.stdev(deltas),
        by_seed=dict(zip(map(str, SEEDS), deltas)),
    )


def decide_metrics(deltas: dict, local_deltas: dict[str, dict]) -> dict:
    main = [deltas.get(metric, {}).get("mean") for metric in METRICS]
    if any(value is None for value in main):
        return {"path": "pending", "local_paths": []}
    if all(value > 0 for value in main):
        return {"path": "overall", "local_paths": []}
    if any(abs(value) > TOLERANCE for value in main):
        return {"path": "failed", "local_paths": []}
    local_paths = [
        (case, metric)
        for case in LOCAL_CASES
        for metric in METRICS
        if local_deltas.get(case, {}).get(metric, {}).get("mean") is not None
        and local_deltas[case][metric]["mean"] > 0
    ]
    missing = [
        case
        for case in LOCAL_CASES
        if any(local_deltas.get(case, {}).get(metric, {}).get("mean") is None for metric in METRICS)
    ]
    return {
        "path": "local" if local_paths else "pending" if missing else "failed",
        "local_paths": local_paths,
        "unjudgeable_cases": missing,
    }


def replacement_protection(
    normal_alarm_ids: list[tuple[set[str], set[str]]],
    normal_count: int,
    protected_recall_deltas: dict[str, list[float | None]],
    same_direction: list[bool],
) -> dict:
    if len(normal_alarm_ids) != len(SEEDS) or len(same_direction) != len(SEEDS):
        raise ValueError("Replacement protection requires exactly five paired seeds")
    if normal_count <= 0:
        raise ValueError("Normal population must be positive")
    transitions = []
    rates = []
    for baseline, candidate in normal_alarm_ids:
        added, canceled, common = candidate - baseline, baseline - candidate, baseline & candidate
        transitions.append(
            dict(
                added=sorted(added),
                canceled=sorted(canceled),
                common=sorted(common),
                delta_rate=(len(candidate) - len(baseline)) / normal_count,
            )
        )
        rates.append((len(candidate) - len(baseline)) / normal_count)
    recalls = {
        case: dict(
            mean=None if any(value is None for value in values) else statistics.mean(values),
            by_seed=dict(zip(map(str, SEEDS), values)),
        )
        for case, values in protected_recall_deltas.items()
    }
    recall_ok = set(protected_recall_deltas) == set(PROTECTED_CASES) and all(
        len(values) == len(SEEDS)
        and all(value is not None for value in values)
        and statistics.mean(values) >= -0.01
        for values in protected_recall_deltas.values()
    )
    return {
        "normal_alarm_delta_mean": statistics.mean(rates),
        "normal_alarm_ok": statistics.mean(rates) <= 0.002,
        "protected_recall": recalls,
        "protected_recall_ok": recall_ok,
        "same_direction_count": sum(same_direction),
        "same_direction_ok": sum(same_direction) >= 4,
        "all_protection_passed": statistics.mean(rates) <= 0.002
        and recall_ok
        and sum(same_direction) >= 4,
        "transitions": dict(zip(map(str, SEEDS), transitions)),
    }


def _preflight_args(
    prepared,
    bundle,
    acceptance,
    local_bundle=None,
    local_acceptance=None,
    prepared_label_bundle=None,
    resource_grid=None,
):
    return argparse.Namespace(
        prepared=Path(prepared),
        bundle=Path(bundle),
        acceptance=Path(acceptance),
        local_bundle=Path(local_bundle) if local_bundle is not None else None,
        local_acceptance=Path(local_acceptance) if local_acceptance is not None else None,
        prepared_label_bundle=(
            Path(prepared_label_bundle) if prepared_label_bundle is not None else None
        ),
        resource_grid=Path(resource_grid) if resource_grid is not None else None,
    )


def load_protocol(
    prepared,
    bundle,
    acceptance,
    local_bundle=None,
    local_acceptance=None,
    prepared_label_bundle=None,
    resource_grid=None,
):
    """Load the already accepted prepared/bundle pair without fitting or scoring faults."""
    return prior_four_preflight(
        _preflight_args(
            prepared,
            bundle,
            acceptance,
            local_bundle,
            local_acceptance,
            prepared_label_bundle,
            resource_grid,
        )
    )


def _write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False), encoding="utf-8")


def _runtime_identity():
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device_count": torch.cuda.device_count(),
        "default_dtype": str(torch.get_default_dtype()),
    }


def _git_revision():
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _path_reference(path: Path | None):
    if path is None:
        return None
    path = Path(path).resolve()
    if path.is_dir() and (path / "manifest.json").is_file():
        return _reference(path)
    if path.is_file():
        return {"path": str(path), "sha256": file_digest(path)}
    return {"path": str(path), "exists": False}


def _run_config(arm, seed, device=None):
    config = frozen_config(arm, seed)
    if device is not None:
        if device not in {"cpu", "cuda"}:
            raise ValueError("Device must be cpu or cuda")
        config["training"]["device"] = device
    return config


def _run_provenance(config, prepared, prepared_path, inputs, prior):
    training = config["training"]
    return {
        "stage": "service_prior_off_train",
        "method": "gru",
        "arm": (
            STOP_ARM
            if training.get("correction_mode") == "stop"
            else training.get("correction", {}).get("arm", "A0")
        ),
        "seed": config["training"]["seed"],
        "git_revision": _git_revision(),
        "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)),
        "runtime": _runtime_identity(),
        "parents": {"prepared": _reference(prepared_path)},
        "versions": prepared.versions,
        "input_hashes": prepared.hashes,
        "lists_hash": prepared.lists.lists_hash,
        "fit_ids_sha256": content_hash({"ids": sorted(prepared.lists.fit)}),
        "calibration_ids_sha256": content_hash({"ids": sorted(prepared.lists.calibration)}),
        "fit_context_sha256": content_hash(_fit_context(prepared, inputs)),
        "feature_order": inputs["feature_order"],
        "availability_prior_sha256": content_hash(prior),
        "code_sha256": {key: file_digest(ROOT / path) for key, path in CODE_PATHS.items()},
    }


def _artifact_record(root: Path, relative: str):
    path = root / relative
    return {
        "path": relative,
        "sha256": file_digest(path),
        "bytes": path.stat().st_size,
    }


def _publish_train(root: Path, config, provenance, model, history, prepared, inputs, prior):
    run = root / "run"
    run.mkdir(parents=True, exist_ok=True)
    _write_json(run / "config.json", config)
    _write_json(run / "provenance.json", provenance)
    _write_json(run / "fit_ids.json", sorted(prepared.lists.fit))
    _write_json(run / "calibration_ids.json", sorted(prepared.lists.calibration))
    _write_json(run / "context_sample_ids.json", _fit_context(prepared, inputs))
    _write_json(run / "feature_order.json", inputs["feature_order"])
    _write_json(run / "availability_prior.json", prior)
    _write_json(run / "training_history.json", history)
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": config,
            "fit_ids": sorted(prepared.lists.fit),
            "availability_prior": prior,
            "architecture_metadata": temporal_model_metadata(model),
        },
        run / "checkpoint.pt",
    )
    artifacts = {
        name: _artifact_record(root, f"run/{name}")
        for name in (
            "config.json",
            "provenance.json",
            "fit_ids.json",
            "calibration_ids.json",
            "context_sample_ids.json",
            "feature_order.json",
            "availability_prior.json",
            "training_history.json",
            "checkpoint.pt",
        )
    }
    manifest = {
        "status": "success",
        "stage": "service_prior_off_train",
        "run_id": root.name,
        "config_sha256": hashlib.sha256((run / "config.json").read_bytes()).hexdigest(),
        "mlflow_run_id": None,
        "provenance": provenance,
        "artifacts": artifacts,
    }
    _write_json(root / "manifest.json", manifest)
    _write_json(root / "status.json", {"status": "success", "run_id": root.name})
    return manifest


def _fit_context(prepared, inputs):
    return {sid: inputs["history_ids"][sid] for sid in sorted(prepared.lists.fit)}


def _validate_normal_scopes(prepared):
    fit, cal = prepared.lists.fit, prepared.lists.calibration
    for ids, role in ((fit, "fit"), (cal, "calibration")):
        _exact_ids(ids, set(ids), role)
    fit_cases = _only_normal(prepared, set(fit), "fit")
    cal_cases = _only_normal(prepared, set(cal), "calibration")
    test_cases = set(prepared.splits.loc[prepared.splits.split.eq("test"), "case_id"])
    if fit_cases & cal_cases or (fit_cases | cal_cases) & test_cases:
        raise ValueError("Case overlap across fit/calibration/test")


def train_one(prepared_path, output, arm, seed, *, device=None):
    validate_matrix()
    config = _run_config(arm, seed, device)
    output = _protect_output(Path(output), [Path(prepared_path)])
    _, prepared, _ = read_prepared(prepared_path)
    if prepared.versions.get("evaluation_version") != validate_matrix()["main"]:
        raise ValueError("Expected v3 prepared data")
    _validate_normal_scopes(prepared)
    prior = fit_availability(prepared, prepared.lists.fit)
    inputs = temporal_inputs(
        prepared,
        config["context_windows"],
        sample_ids=prepared.lists.fit,
        availability_prior=prior,
    )
    provenance = _run_provenance(config, prepared, prepared_path, inputs, prior)
    output.mkdir(parents=True, exist_ok=False)
    try:
        model, history = train_temporal(
            prepared,
            inputs,
            config["training"],
            record_clip_rate=True,
            record_fit_gradients=arm != "A0",
        )
        if arm == STOP_ARM:
            _validate_fit_gradients(history, prepared, arm)
        _publish_train(output, config, provenance, model, history, prepared, inputs, prior)
    except Exception as exc:
        LOGGER.exception("A-Off training failed: %s/%s", arm, seed)
        _write_json(output / "status.json", {"status": "failed", "reason": str(exc)})
        raise
    return output


def _validate_fit_gradients(history, prepared, arm):
    expected_ids = sorted(prepared.lists.fit)[:128]
    for row in history:
        probe = row.get("fit_gradients")
        if not isinstance(probe, dict) or probe.get("fit_ids") != expected_ids:
            raise ValueError(f"{arm} training history is missing the fixed gradient probe")
        norms = probe.get("shared_gru_gradient_norms")
        cosine = probe.get("shared_gru_gradient_cosine")
        if (
            not isinstance(norms, list)
            or len(norms) != 2
            or any(
                type(value) not in (float, int) or not np.isfinite(value) or value < 0
                for value in norms
            )
            or "shared_gru_gradient_cosine" not in probe
            or (cosine is None) != (0 in norms)
            or (cosine is not None and (type(cosine) not in (float, int) or not -1 <= cosine <= 1))
        ):
            raise ValueError(f"Invalid {arm} gradient diagnostics")


def read_train_run(root, arm, seed, prepared, protocol, inputs, prior, *, m3_lock=None):
    root = Path(root).resolve()
    if m3_lock is not None:
        if arm not in TRAINING_ARMS:
            raise ValueError("M3 lock only applies to A0/A-split")
        manifest_hash, checkpoint_hash = m3_lock["runs"][arm, seed]
        if file_digest(root / "manifest.json") != manifest_hash:
            raise ValueError(f"M3 manifest differs from frozen lock: {arm}/{seed}")
    if check_run(root)["stage"] != "service_prior_off_train":
        raise ValueError(f"Invalid A-Off training run: {root}")
    manifest = _json(root / "manifest.json")
    if not all(
        key == record["path"].removeprefix("run/") and record["path"] == f"run/{key}"
        for key, record in manifest["artifacts"].items()
    ):
        raise ValueError("Unexpected training artifact paths")
    config = _json(root / "run/config.json")
    if config != _run_config(arm, seed, config["training"]["device"]):
        raise ValueError(f"Run config differs from frozen protocol: {arm}/{seed}")
    expected = {
        "config.json": config,
        "fit_ids.json": sorted(prepared.lists.fit),
        "calibration_ids.json": sorted(prepared.lists.calibration),
        "feature_order.json": inputs["feature_order"],
        "context_sample_ids.json": _fit_context(prepared, inputs),
        "availability_prior.json": prior,
    }
    for name, value in expected.items():
        if name not in manifest["artifacts"] or _json(root / "run" / name) != value:
            raise ValueError(f"Training artifact differs from the frozen protocol: {name}")
    source = _run_provenance(config, prepared, protocol["prepared"]["path"], inputs, prior)
    if m3_lock is not None:
        source["code_sha256"] = m3_lock["code"]
        if manifest["artifacts"]["checkpoint.pt"]["sha256"] != checkpoint_hash:
            raise ValueError(f"M3 checkpoint differs from frozen lock: {arm}/{seed}")
    for key, value in source.items():
        if (
            key not in {"git_revision", "git_dirty", "runtime"}
            and manifest["provenance"].get(key) != value
        ):
            raise ValueError(f"Training provenance differs from the frozen protocol: {key}")
    if set(manifest["artifacts"]) != set(expected) | {
        "provenance.json",
        "training_history.json",
        "checkpoint.pt",
    }:
        raise ValueError("Unexpected or missing training artifacts")
    if _json(root / "run/provenance.json") != manifest["provenance"]:
        raise ValueError("Training provenance artifact differs from manifest")
    history = _json(root / "run/training_history.json")
    if [row["epoch"] for row in history] != list(range(1, config["training"]["epochs"] + 1)):
        raise ValueError("Training history does not contain all frozen epochs")
    if any(not np.isfinite(row["mean_loss"]) or not 0 <= row["clip_rate"] <= 1 for row in history):
        raise ValueError("Invalid training history")
    if any(
        not row.get("initial_backbone_sha256") or not row.get("ordered_fit_ids_sha256")
        for row in history
    ):
        raise ValueError("Training history is missing paired backbone or fit-order hashes")
    if arm in {"A-split", STOP_ARM}:
        _validate_fit_gradients(history, prepared, arm)
    pairing = {
        "initial_backbone_sha256": history[0]["initial_backbone_sha256"],
        "device": config["training"]["device"],
        "dtype": manifest["provenance"]["runtime"]["default_dtype"],
        "ordered_fit_ids_sha256": [row["ordered_fit_ids_sha256"] for row in history],
    }
    if any(row["initial_backbone_sha256"] != pairing["initial_backbone_sha256"] for row in history):
        raise ValueError("Training history changed the backbone initialization across epochs")
    checkpoint = root / "run/checkpoint.pt"
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (
        payload["config"] != config
        or payload["fit_ids"] != expected["fit_ids.json"]
        or payload["availability_prior"] != prior
    ):
        raise ValueError("Checkpoint does not match the published training run")
    if pairing["dtype"] != "torch.float32" or any(
        tensor.is_floating_point()
        and (tensor.dtype != torch.float32 or not torch.isfinite(tensor).all())
        for tensor in payload["model_state"].values()
    ):
        raise ValueError("Checkpoint must use finite float32 parameters")
    return payload, manifest["artifacts"]["checkpoint.pt"]["sha256"], pairing


COMPONENTS = ["score", "value_loss", "availability_loss"]


def _score_frame(model, inputs, ids, mode=None):
    ids = list(ids)
    frame = score_temporal(model, inputs, ids, correction_mode=mode)
    _exact_ids(frame.sample_id, ids, "scoring")
    return frame[["sample_id", *COMPONENTS]]


def _repeat_score_frame(model, inputs, ids, mode, scope):
    ids = list(ids)
    parameter = next(model.parameters())
    runtime = (parameter.device, parameter.dtype)
    first = _score_frame(model, inputs, ids, mode).copy(deep=True)
    replay = _score_frame(model, inputs, ids, mode)
    parameter = next(model.parameters())
    if (parameter.device, parameter.dtype) != runtime:
        raise ValueError(f"Repeat inference changed device or dtype: {scope}")
    # Compare by stable ID so a row permutation is not mistaken for score drift.
    first_by_id = first.set_index("sample_id").sort_index()
    replay_by_id = replay.set_index("sample_id").sort_index()
    if not np.isfinite(first_by_id.to_numpy(float)).all() or not first_by_id.equals(replay_by_id):
        raise ValueError(f"Repeat inference score mismatch or nonfinite values: {scope}")
    return first


def _verify_backbone_scores(backbone, inputs, scores, scope):
    exported = _score_frame(backbone, inputs, scores.sample_id)
    indexed = scores.set_index("sample_id").sort_index()
    if not indexed.equals(exported.set_index("sample_id").sort_index()):
        raise ValueError(f"Exported backbone score mismatch: {scope}")
    return {
        "sample_count": len(indexed),
        "ids_sha256": content_hash({"ids": indexed.index.tolist()}),
    }


def _resolve_run_path(raw_path, runs_path: Path) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (runs_path.parent / path)


def _read_m3_lock(lock_dir: Path) -> dict:
    lock_dir = Path(lock_dir).resolve()
    code_path_file = lock_dir / "code-path.txt"
    code_lock = lock_dir / "code.sha256"
    checkpoint_lock = lock_dir / "checkpoint-sha256.tsv"
    checkpoint_sidecar = lock_dir / "checkpoint-sha256.sha256"
    required = (code_path_file, code_lock, checkpoint_lock, checkpoint_sidecar)
    if any(not path.is_file() for path in required):
        raise ValueError(
            "M3 lock is missing its code path, code digests, checkpoint TSV or sidecar"
        )
    code_root = Path(code_path_file.read_text(encoding="utf-8").strip())
    if not code_root.is_dir():
        raise ValueError("M3 code lock root does not exist")
    code = {}
    for line in code_lock.read_text(encoding="utf-8").splitlines():
        fields = line.split(maxsplit=1)
        if len(fields) != 2 or not re.fullmatch(r"[0-9a-f]{64}", fields[0]):
            raise ValueError("Invalid M3 code lock entry")
        path = Path(fields[1])
        path = path if path.is_absolute() else code_root / path
        if not path.is_file() or file_digest(path) != fields[0]:
            raise ValueError(f"M3 code lock mismatch: {path}")
        try:
            relative = path.resolve().relative_to(code_root.resolve()).as_posix()
        except ValueError as exc:
            raise ValueError("M3 code lock path escapes the locked code root") from exc
        if relative in CODE_PATHS.values():
            key = next(key for key, value in CODE_PATHS.items() if value == relative)
            if key in code:
                raise ValueError(f"M3 code lock contains a duplicate entry: {relative}")
            code[key] = fields[0]
    if set(code) != set(CODE_PATHS):
        raise ValueError("M3 code lock does not cover service script and temporal model")
    sidecar = checkpoint_sidecar.read_text(encoding="utf-8").split()
    checkpoint_bytes = checkpoint_lock.read_bytes()
    if not sidecar or sidecar[0] != hashlib.sha256(checkpoint_bytes).hexdigest():
        raise ValueError("M3 checkpoint lock sidecar mismatch")
    runs = {}
    lines = checkpoint_bytes.decode("utf-8").splitlines()
    if not lines or lines[0] != "arm\tseed\tmanifest_sha256\tcheckpoint_sha256\toutput":
        raise ValueError("Invalid M3 checkpoint lock")
    for line in lines[1:]:
        fields = line.split("\t")
        if len(fields) != 5 or not fields[-1]:
            raise ValueError("Invalid M3 checkpoint lock row")
        arm, seed_text, manifest_hash, checkpoint_hash = fields[:4]
        try:
            seed = int(seed_text)
        except ValueError as exc:
            raise ValueError("M3 checkpoint lock contains a non-integer seed") from exc
        if arm not in TRAINING_ARMS or seed not in SEEDS:
            raise ValueError("M3 checkpoint lock contains an unexpected run")
        if not all(
            re.fullmatch(r"[0-9a-f]{64}", value) for value in (manifest_hash, checkpoint_hash)
        ):
            raise ValueError("M3 checkpoint lock contains an invalid SHA256")
        key = arm, seed
        if key in runs:
            raise ValueError("M3 checkpoint lock contains a duplicate run")
        runs[key] = (manifest_hash, checkpoint_hash)
    expected = {(arm, seed) for arm in TRAINING_ARMS for seed in SEEDS}
    if set(runs) != expected:
        raise ValueError("M3 checkpoint lock must contain both arms and all five seeds")
    return {
        "code": code,
        "runs": runs,
        "path": str(lock_dir),
        "code_root": str(code_root),
        "lock_sha256": {path.name: file_digest(path) for path in required},
    }


def _write_calibration(path: Path, scores: pd.DataFrame, q99: float) -> dict:
    output = scores.copy()
    output["q99"] = q99
    output["prediction"] = output["score"].gt(q99).astype("int8")
    if not np.isfinite(output[COMPONENTS].to_numpy(float)).all():
        raise ValueError("Calibration score artifact contains nonfinite values")
    output.to_parquet(path, index=False)
    return {**_artifact_record(path.parent, path.name), "rows": len(output)}


def _write_evaluation(path: Path, scored: pd.DataFrame, report: dict) -> dict:
    output = scored.copy()
    finite = output[output.scored][COMPONENTS].to_numpy(float)
    if not np.isfinite(finite).all():
        raise ValueError("Evaluation score artifact contains nonfinite scored values")
    output.to_parquet(path, index=False)
    _audit_auc_ap(pd.read_parquet(path), report, path.name)
    return {**_artifact_record(path.parent, path.name), "rows": len(output)}


def _audit_auc_ap(scored: pd.DataFrame, report: dict, scope: str) -> None:
    from sklearn.metrics import auc, precision_recall_curve, roc_curve

    def verify(rows, cell, name):
        rows = rows.loc[rows.scored]
        labels, scores = rows.label, rows.score
        if not labels.isin([0, 1]).all() or not np.isfinite(scores.to_numpy(float)).all():
            raise ValueError(f"Invalid scored labels or scores: {scope}/{name}")
        expected = dict.fromkeys(METRICS)
        if labels.nunique() == 2:
            fpr, tpr, _ = roc_curve(labels, scores, drop_intermediate=False)
            precision, recall, _ = precision_recall_curve(labels, scores)
            # AP uses a step integral, not trapezoidal integration of precision and recall.
            expected = {
                "auroc": auc(fpr, tpr),
                "ap": -np.dot(np.diff(recall), precision[:-1]),
            }
        for metric, value in expected.items():
            actual = cell[metric]
            matches = (
                actual is None
                if value is None
                else (actual is not None and np.isclose(actual, value, atol=1e-12, rtol=0))
            )
            if not matches:
                raise ValueError(f"Independent {metric} mismatch: {scope}/{name}")

    cases = scored.groupby("case_id")
    if set(cases.groups) != set(report["per_case"]):
        raise ValueError(f"Independent metric Case scope mismatch: {scope}")
    verify(scored, report["pooled"], "pooled")
    for case, rows in cases:
        verify(rows, report["per_case"][case], case)


def _evaluation_artifact_names(has_local: bool, include_stop: bool = False) -> set[str]:
    scopes = ("calibration", "main", "local") if has_local else ("calibration", "main")
    paths = (*INFERENCE_PATHS, STOP_ARM) if include_stop else INFERENCE_PATHS
    return {
        "comparisons.json",
        "protocol.json",
        "provenance.json",
        "summary.json",
        *(f"{path}.json" for path in paths),
        *(f"{path}-{seed}-{scope}.parquet" for path in paths for seed in SEEDS for scope in scopes),
    }


def _write_evaluation_manifest(staging, run_id, has_local, scoring_runtime, include_stop=False):
    score_device, score_dtype = scoring_runtime
    identity = {
        "stage": "service_prior_off_evaluation",
        "run_id": run_id,
        "status": "success",
    }
    _write_json(
        staging / "manifest.json",
        {
            **identity,
            "schema": "service-prior-off-evaluation-v1",
            "seeds": list(SEEDS),
            "inference_paths": (
                [*INFERENCE_PATHS, STOP_ARM] if include_stop else list(INFERENCE_PATHS)
            ),
            **({"include_stop": True} if include_stop else {}),
            "has_local": has_local,
            "audit": {
                "score_device": score_device,
                "score_dtype": score_dtype,
                "inference_passes_per_scope": 2,
                "score_comparison": "exact_by_sample_id",
                "metric_recomputation": "parquet_roc_curve_auc_pr_step_integral_pooled_and_per_case",
                "metric_absolute_tolerance": 1e-12,
            },
            "artifacts": {
                name: _artifact_record(staging, name)
                for name in sorted(_evaluation_artifact_names(has_local, include_stop))
            },
        },
    )
    _write_json(
        staging / "status.json",
        {
            **identity,
            "manifest": _artifact_record(staging, "manifest.json"),
        },
    )


def _verify_evaluation_output(
    root: Path, *, run_id: str | None = None, include_stop: bool | None = None
) -> None:
    run_id = root.name if run_id is None else run_id
    entries = list(root.iterdir())
    files = {path.name for path in entries if path.is_file() and not path.is_symlink()}
    if not {"manifest.json", "status.json"} <= files:
        raise ValueError("Missing evaluation manifest or status")
    identity = {"stage": "service_prior_off_evaluation", "run_id": run_id, "status": "success"}
    status = _json(root / "status.json")
    if status != {**identity, "manifest": _artifact_record(root, "manifest.json")}:
        raise ValueError("Evaluation status identity or manifest digest mismatch")
    manifest = _json(root / "manifest.json")
    if include_stop is None:
        include_stop = bool(manifest.get("include_stop", False))
    expected_paths = [*INFERENCE_PATHS, STOP_ARM] if include_stop else list(INFERENCE_PATHS)
    if (
        any(manifest.get(key) != value for key, value in identity.items())
        or manifest.get("schema") != "service-prior-off-evaluation-v1"
        or manifest.get("seeds") != list(SEEDS)
        or manifest.get("inference_paths") != expected_paths
        or bool(manifest.get("include_stop", False)) is not include_stop
        or not isinstance(manifest.get("has_local"), bool)
    ):
        raise ValueError("Evaluation manifest identity or protocol mismatch")
    expected = _evaluation_artifact_names(manifest["has_local"], include_stop)
    artifacts = manifest.get("artifacts")
    if (
        not isinstance(artifacts, dict)
        or set(artifacts) != expected
        or files != expected | {"manifest.json", "status.json"}
        or len(entries) != len(files)
    ):
        raise ValueError("Evaluation manifest artifact inventory mismatch")
    for name, artifact in artifacts.items():
        if artifact != _artifact_record(root, name):
            raise ValueError(f"Evaluation artifact hash or size mismatch: {name}")


def _score_scope(rows: pd.DataFrame, scores: pd.DataFrame, q99: float):
    if not rows.index.is_unique:
        raise ValueError("Evaluation rows must have unique sample IDs")
    expected = set(rows.index[rows.scored])
    _exact_ids(scores.sample_id.tolist(), expected, "evaluation scoring")
    return prior_four_metrics(rows, scores, q99)


def _normal_alarm_ids(scored: pd.DataFrame) -> tuple[set[str], int]:
    normal = scored[
        scored.scored & scored.label.eq(0) & scored.label_source.eq("normal_run_reference")
    ]
    if normal.empty:
        raise ValueError("Evaluation has no scored Normal reference population")
    return set(normal.loc[normal.prediction.eq(1), "sample_id"]), len(normal)


def _metric_values(records, path, scope, metric, case=None):
    values = []
    for seed in SEEDS:
        report = records[path][str(seed)][scope]
        cell = (
            (report["pooled"] if case is None else report["per_case"].get(case, {}))
            if report
            else {}
        )
        values.append(cell.get(metric))
    return values


def _compare(records, candidate, baseline):
    def delta(scope, metric, case=None):
        return aggregate_deltas(
            *(_metric_values(records, path, scope, metric, case) for path in (candidate, baseline))
        )

    main = {metric: delta("main", metric) for metric in METRICS}
    local = {
        case: {metric: delta("local", metric, case) for metric in METRICS} for case in LOCAL_CASES
    }
    decision = decide_metrics(main, local)
    return dict(main=main, local=local, decision=decision)


def _direction_votes(comparison):
    decision = comparison["decision"]
    overall, tied = [], []
    for seed in map(str, SEEDS):
        vals = [comparison["main"][metric]["by_seed"][seed] for metric in METRICS]
        overall.append(all(v is not None and v > 0 for v in vals))
        tied.append(all(v is not None and abs(v) <= TOLERANCE for v in vals))
    if decision["path"] == "overall":
        return {"overall": overall}
    if decision["path"] == "local":
        # Count within the same Case×metric, never pool votes from distinct local wins.
        return {
            f"{case}/{metric}": [
                ok and (v is not None and v > 0)
                for ok, v in zip(tied, comparison["local"][case][metric]["by_seed"].values())
            ]
            for case, metric in decision["local_paths"]
        }
    return {}


def _mechanism_decision(off_vs_a0: dict, full_vs_a0: dict, off_vs_full: dict) -> dict:
    off, full, contrast = (item["path"] for item in (off_vs_a0, full_vs_a0, off_vs_full))
    if full in {"overall", "local"}:
        return {"supported": False, "reason": "A-Full_also_improves_over_A0"}
    if "pending" in {off, full, contrast}:
        return {"supported": None, "reason": "incomplete_primary_decision"}
    shared = (
        sorted(set(off_vs_a0["local_paths"]) & set(off_vs_full["local_paths"]))
        if off == contrast == "local"
        else []
    )
    if off == contrast == "overall" or shared:
        return {"supported": True, "path": off, "local_paths": shared}
    return {"supported": False, "reason": "no_common_winning_path"}


def _summarize(records, include_stop=False):
    pairs = [("A-Full", "A0"), ("A-Off", "A0"), ("A-Off", "A-Full")]
    if include_stop:
        pairs.extend([("A-Stop", "A0"), ("A-Stop", "A-Off")])
    comparisons = {
        f"{candidate}_vs_{baseline}": _compare(records, candidate, baseline)
        for candidate, baseline in pairs
    }
    protection = {}
    for candidate in ("A-Off", "A-Full") + (("A-Stop",) if include_stop else ()):
        paired_records = [
            (records["A0"][str(seed)], records[candidate][str(seed)]) for seed in SEEDS
        ]
        normal_counts = {r["normal_population_count"] for pair in paired_records for r in pair}
        if len(normal_counts) != 1:
            raise ValueError("Normal evaluation denominator differs across paths")
        normal_alarms = [
            (set(a["normal_alarm_ids"]), set(b["normal_alarm_ids"])) for a, b in paired_records
        ]
        recalls = {
            case: aggregate_deltas(
                *(
                    _metric_values(records, path, "main", "q99_recall", case)
                    for path in (candidate, "A0")
                )
            )["by_seed"].values()
            for case in PROTECTED_CASES
        }
        votes = _direction_votes(comparisons[f"{candidate}_vs_A0"])
        gate = replacement_protection(
            normal_alarms,
            next(iter(normal_counts)),
            {case: list(values) for case, values in recalls.items()},
            max(votes.values(), key=sum, default=[False] * len(SEEDS)),
        )
        gate["same_direction_by_path"] = {
            key: dict(zip(map(str, SEEDS), flags)) for key, flags in votes.items()
        }
        for seed, (a, b) in zip(map(str, SEEDS), paired_records):
            prior_misses, new_misses = map(
                set, (a["missed_positive_ids"], b["missed_positive_ids"])
            )
            gate["transitions"][seed].update(
                recovered=sorted(prior_misses - new_misses),
                newly_missed=sorted(new_misses - prior_misses),
            )
        protection[candidate] = gate
    decisions = {name: item["decision"] for name, item in comparisons.items()}
    decisions["A-Off_mechanism"] = _mechanism_decision(
        *(decisions[key] for key in ("A-Off_vs_A0", "A-Full_vs_A0", "A-Off_vs_A-Full"))
    )
    return comparisons, decisions, protection


def evaluate_matrix(
    prepared_path,
    bundle,
    acceptance,
    runs_path,
    output,
    *,
    local_bundle=None,
    local_acceptance=None,
    prepared_label_bundle=None,
    resource_grid=None,
    device="cpu",
    include_stop=False,
    m3_lock_dir=None,
):
    if include_stop != (m3_lock_dir is not None):
        raise ValueError("--include-stop and --m3-lock-dir must be supplied together")
    matrix = validate_matrix()
    runs_path = Path(runs_path).resolve()
    run_map = _json(runs_path)
    required_arms = (*TRAINING_ARMS, STOP_ARM) if include_stop else TRAINING_ARMS
    if (
        not isinstance(run_map, dict)
        or set(run_map) != set(required_arms)
        or any(
            not isinstance(run_map[arm], dict) or set(run_map[arm]) != set(map(str, SEEDS))
            for arm in required_arms
        )
    ):
        raise ValueError("Run matrix must contain exactly the requested arms and all five seeds")
    runs = {
        (arm, seed): _resolve_run_path(run_map[arm][str(seed)], runs_path).resolve()
        for arm in required_arms
        for seed in SEEDS
    }
    if len(set(runs.values())) != len(runs):
        raise ValueError("Run directory was reused by multiple arms or seeds")
    m3_lock = _read_m3_lock(m3_lock_dir) if include_stop else None
    protected = [
        prepared_path,
        bundle,
        acceptance,
        runs_path,
        local_bundle,
        local_acceptance,
        prepared_label_bundle,
        resource_grid,
        *runs.values(),
    ]
    if m3_lock is not None:
        protected.append(Path(m3_lock["path"]))
        protected.extend(Path(m3_lock["code_root"]) / path for path in CODE_PATHS.values())
    output = _protect_output(
        Path(output), [Path(value) for value in protected if value is not None]
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prior-off-", dir=output.parent) as temp:
        staging = Path(temp) / "results"
        staging.mkdir()
        protocol, prepared, inputs, prior, main_rows, local_rows = load_protocol(
            prepared_path,
            bundle,
            acceptance,
            local_bundle,
            local_acceptance,
            prepared_label_bundle,
            resource_grid,
        )
        if include_stop and local_rows is None:
            raise ValueError("--include-stop requires both frozen main and local evaluation scopes")
        loaded = {arm: {} for arm in required_arms}
        paths = (*INFERENCE_PATHS, STOP_ARM) if include_stop else INFERENCE_PATHS
        models = {path: {} for path in paths}
        pairing = {}
        for seed in SEEDS:
            for arm in required_arms:
                read_kwargs = {}
                if m3_lock is not None and arm in TRAINING_ARMS:
                    read_kwargs["m3_lock"] = m3_lock
                loaded[arm][str(seed)] = read_train_run(
                    runs[arm, seed], arm, seed, prepared, protocol, inputs, prior, **read_kwargs
                )
            a0_pairing = loaded["A0"][str(seed)][2]
            split_pairing = loaded["A-split"][str(seed)][2]
            if a0_pairing != split_pairing:
                raise ValueError(
                    f"Unpaired GRU initialization, epoch shuffle, device or dtype: {seed}"
                )
            pairing[str(seed)] = a0_pairing
            if include_stop:
                stop_pairing = loaded[STOP_ARM][str(seed)][2]
                if stop_pairing != a0_pairing:
                    raise ValueError(f"Unpaired A-Stop training initialization or runtime: {seed}")
            models["A0"][str(seed)] = restore_temporal_model(
                loaded["A0"][str(seed)][0], inputs, device=device
            )
            models["A-Full"][str(seed)] = restore_temporal_model(
                loaded["A-split"][str(seed)][0], inputs, device=device
            )
            models["A-Off"][str(seed)] = models["A-Full"][str(seed)]
            if include_stop:
                models[STOP_ARM][str(seed)] = restore_temporal_model(
                    loaded[STOP_ARM][str(seed)][0], inputs, device=device
                )

        records = {path: {} for path in paths}
        for path in paths:
            mode = inference_mode(path)
            for seed in SEEDS:
                model = models[path][str(seed)]
                calibration = _repeat_score_frame(
                    model, inputs, prepared.lists.calibration, mode, f"{path}/{seed}/calibration"
                )
                q99 = calibrate_q99(calibration, set(prepared.lists.calibration))
                main_scores = _repeat_score_frame(
                    model, inputs, main_rows.index[main_rows.scored], mode, f"{path}/{seed}/main"
                )
                main_report, main_scored = _score_scope(main_rows, main_scores, q99)
                main_scored["score_source"] = np.where(main_scored.scored, "checkpoint", "unscored")
                local_report, local_scored = None, None
                local_scores = None
                if local_rows is not None:
                    local_scores = _repeat_score_frame(
                        model,
                        inputs,
                        local_rows.index[local_rows.scored],
                        mode,
                        f"{path}/{seed}/local",
                    )
                    local_report, local_scored = _score_scope(local_rows, local_scores, q99)
                    local_scored["score_source"] = np.where(
                        local_scored.scored, "checkpoint", "unscored"
                    )
                export_evidence = None
                if include_stop and mode == "off":
                    backbone = model.export_backbone()
                    model_parameter = next(model.parameters())
                    export_parameter = next(backbone.parameters())
                    if (model_parameter.device, model_parameter.dtype) != (
                        export_parameter.device,
                        export_parameter.dtype,
                    ):
                        raise ValueError(f"Export changed score device or dtype: {path}/{seed}")
                    export_evidence = {
                        scope: _verify_backbone_scores(
                            backbone, inputs, scores, f"{path}/{seed}/{scope}"
                        )
                        for scope, scores in (
                            ("calibration", calibration),
                            ("main", main_scores),
                            ("local", local_scores),
                        )
                        if scores is not None
                    }
                normal_alarm_ids, normal_count = _normal_alarm_ids(main_scored)
                arm = "A0" if path == "A0" else (STOP_ARM if path == STOP_ARM else "A-split")
                checkpoint_hash = loaded[arm][str(seed)][1]
                artifacts = {
                    "calibration": _write_calibration(
                        staging / f"{path}-{seed}-calibration.parquet", calibration, q99
                    ),
                    "main": _write_evaluation(
                        staging / f"{path}-{seed}-main.parquet", main_scored, main_report
                    ),
                }
                if local_scored is not None:
                    artifacts["local"] = _write_evaluation(
                        staging / f"{path}-{seed}-local.parquet", local_scored, local_report
                    )
                records[path][str(seed)] = {
                    "q99": q99,
                    "main": main_report,
                    "local": local_report,
                    "calibration_ids": sorted(prepared.lists.calibration),
                    "checkpoint_sha256": checkpoint_hash,
                    "training_run": _reference(runs[arm, seed]),
                    "correction_mode": mode,
                    "missed_positive_ids": sorted(
                        main_scored.loc[
                            main_scored.scored
                            & main_scored.label.eq(1)
                            & main_scored.prediction.eq(0),
                            "sample_id",
                        ]
                    ),
                    "pairing": pairing[str(seed)],
                    "normal_alarm_ids": sorted(normal_alarm_ids),
                    "normal_population_count": normal_count,
                    "score_device": str(next(model.parameters()).device),
                    "score_dtype": str(next(model.parameters()).dtype),
                    "score_artifacts": artifacts,
                }
                if export_evidence is not None:
                    records[path][str(seed)]["backbone_export_replay"] = export_evidence
        scoring_runtime = {
            (record["score_device"], record["score_dtype"])
            for path_records in records.values()
            for record in path_records.values()
        }
        if len(scoring_runtime) != 1 or next(iter(scoring_runtime))[1] != "torch.float32":
            raise ValueError("All score paths must use the same device and float32")
        comparisons, decisions, protection = _summarize(records, include_stop)
        for path in paths:
            _write_json(staging / f"{path}.json", records[path])
        _write_json(staging / "comparisons.json", comparisons)
        _write_json(staging / "protocol.json", protocol)
        evaluation_provenance = {
            "stage": "service_prior_off_evaluation",
            "git_revision": _git_revision(),
            "runtime": _runtime_identity(),
            "code_sha256": file_digest(Path(__file__)),
            "matrix": matrix,
            "input_assets": [
                _path_reference(value) for value in protected[:8] if value is not None
            ],
        }
        if include_stop:
            evaluation_provenance["m4"] = {
                "temporal_sha256": file_digest(ROOT / CODE_PATHS["temporal"]),
                "stop_config_hashes": {
                    str(seed): content_hash(frozen_config(STOP_ARM, seed)) for seed in SEEDS
                },
                "interpretation_limit": "Detach blocks direct correction gradients into h, not residual or global clipping effects.",
            }
            evaluation_provenance["m3_lock"] = {
                "path": m3_lock["path"],
                "lock_sha256": m3_lock["lock_sha256"],
                "code_sha256": m3_lock["code"],
                "checkpoint_runs": {
                    f"{arm}/{seed}": {
                        "manifest_sha256": hashes[0],
                        "checkpoint_sha256": hashes[1],
                    }
                    for (arm, seed), hashes in sorted(m3_lock["runs"].items())
                },
            }
        _write_json(staging / "provenance.json", evaluation_provenance)
        _write_json(
            staging / "summary.json",
            {
                "status": "success",
                "decisions": decisions,
                "replacement_protection": protection,
                "replacement_requires_review": True,
            },
        )
        _write_evaluation_manifest(
            staging, output.name, local_rows is not None, next(iter(scoring_runtime)), include_stop
        )
        _verify_evaluation_output(staging, run_id=output.name, include_stop=include_stop)
        # Exclusively reserve the destination before publishing the validated directory.
        output.mkdir(exist_ok=False)
        try:
            staging.rename(output)
        except OSError:
            output.rmdir()
            raise
        try:
            _verify_evaluation_output(output, include_stop=include_stop)
        except Exception:
            output.rename(staging)
            raise
    return output


def _write_new_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def preflight_m3(args):
    sources = (
        args.prepared,
        args.bundle,
        args.acceptance,
        args.local_bundle,
        args.local_acceptance,
        args.prepared_label_bundle,
        args.resource_grid,
    )
    output = _protect_output(args.output, [path for path in sources if path is not None])
    protocol, prepared, _, _, main_rows, local_rows = load_protocol(*sources)
    if len(prepared.lists.fit) != 10148 or len(prepared.lists.calibration) != 2853:
        raise ValueError("Unexpected frozen fit/calibration counts")
    if len(main_rows) != 3298 or local_rows is None or len(local_rows) != 1488:
        raise ValueError(f"Both frozen evaluation scopes are required: {protocol['local']}")
    _write_new_json(output, {"matrix": validate_matrix(), "protocol": protocol})
    return output


def verify_pair_m3(args):
    output = _protect_output(args.output, [args.prepared, args.a0, args.split])
    _, prepared, _ = read_prepared(args.prepared)
    _validate_normal_scopes(prepared)
    prior = fit_availability(prepared, prepared.lists.fit)
    ids = sorted(prepared.lists.calibration)
    fit_inputs = temporal_inputs(
        prepared,
        4,
        sample_ids=prepared.lists.fit,
        availability_prior=prior,
    )
    score_inputs = temporal_inputs(
        prepared,
        4,
        sample_ids=[*prepared.lists.fit, *ids],
        availability_prior=prior,
    )
    protocol = {"prepared": _reference(args.prepared)}
    a0, a0_sha, paired = read_train_run(
        args.a0,
        "A0",
        args.seed,
        prepared,
        protocol,
        fit_inputs,
        prior,
    )
    split, split_sha, split_paired = read_train_run(
        args.split,
        "A-split",
        args.seed,
        prepared,
        protocol,
        fit_inputs,
        prior,
    )
    if paired != split_paired or paired["device"] != args.device:
        raise ValueError("First training pair failed initialization, fit order or runtime checks")
    a0_model = restore_temporal_model(a0, score_inputs, device=args.device)
    split_model = restore_temporal_model(split, score_inputs, device=args.device)
    _repeat_score_frame(a0_model, score_inputs, ids, None, "first-pair/A0/Normal")
    _repeat_score_frame(split_model, score_inputs, ids, "full", "first-pair/Full/Normal")
    off = _repeat_score_frame(split_model, score_inputs, ids, "off", "first-pair/Off/Normal")
    exported = _score_frame(split_model.export_backbone(), score_inputs, ids)
    pd.testing.assert_frame_equal(off, exported, check_exact=True)
    _write_new_json(
        output,
        {
            "status": "success",
            "seed": args.seed,
            "pairing": paired,
            "calibration_id_count": len(ids),
            "calibration_ids_sha256": content_hash({"ids": ids}),
            "checkpoints": {"A0": a0_sha, "A-Full": split_sha, "A-Off": split_sha},
            "exported_backbone_matches_off": True,
            "same_device_replay": True,
        },
    )
    return output


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("validate-matrix")
    checkpoint = subparsers.add_parser("shared-checkpoint")
    checkpoint.add_argument("--full", type=Path, required=True)
    checkpoint.add_argument("--off", type=Path, required=True)
    train = subparsers.add_parser("train")
    train.add_argument("--prepared", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--arm", choices=(*TRAINING_ARMS, STOP_ARM), required=True)
    train.add_argument("--seed", type=int, choices=SEEDS, required=True)
    train.add_argument("--device", choices=("cpu", "cuda"))
    verify = subparsers.add_parser("verify-pair")
    for name in ("prepared", "a0", "split", "output"):
        verify.add_argument(f"--{name}", type=Path, required=True)
    verify.add_argument("--seed", type=int, choices=SEEDS, required=True)
    verify.add_argument("--device", choices=("cpu", "cuda"), required=True)
    for command in ("preflight", "evaluate"):
        entry = subparsers.add_parser(command)
        for name in ("prepared", "bundle", "acceptance", "output"):
            entry.add_argument(f"--{name}", type=Path, required=True)
        for name in ("local-bundle", "local-acceptance", "prepared-label-bundle", "resource-grid"):
            entry.add_argument(f"--{name}", type=Path)
        if command == "evaluate":
            entry.add_argument("--runs", type=Path, required=True)
            entry.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
            entry.add_argument(
                "--include-stop", action="store_true", help="evaluate the five paired A-Stop runs"
            )
            entry.add_argument(
                "--m3-lock-dir",
                type=Path,
                help="trusted frozen M3 batch directory, required with --include-stop",
            )
    args = parser.parse_args(argv)
    if args.command == "validate-matrix":
        print(json.dumps(validate_matrix(), indent=2, sort_keys=True))
    elif args.command == "shared-checkpoint":
        print(require_shared_checkpoint(args.full, args.off))
    elif args.command == "train":
        print(train_one(args.prepared, args.output, args.arm, args.seed, device=args.device))
    elif args.command == "preflight":
        print(preflight_m3(args))
    elif args.command == "verify-pair":
        print(verify_pair_m3(args))
    else:
        if args.include_stop != (args.m3_lock_dir is not None):
            parser.error("--include-stop and --m3-lock-dir must be supplied together")
        print(
            evaluate_matrix(
                args.prepared,
                args.bundle,
                args.acceptance,
                args.runs,
                args.output,
                local_bundle=args.local_bundle,
                local_acceptance=args.local_acceptance,
                prepared_label_bundle=args.prepared_label_bundle,
                resource_grid=args.resource_grid,
                device=args.device,
                include_stop=args.include_stop,
                m3_lock_dir=args.m3_lock_dir,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
