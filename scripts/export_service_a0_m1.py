"""Replay the five frozen A0 checkpoints on Normal fit only, without training."""

from __future__ import annotations

import argparse
import ast
import logging
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.service_model import _reference, read_prepared
from scripts.service_prior_off import (
    CODE_PATHS,
    SEEDS,
    _artifact_record,
    _git_revision,
    _protect_output,
    _read_m3_lock,
    _runtime_identity,
    _validate_normal_scopes,
    _write_json,
    frozen_config,
    read_train_run,
    validate_matrix,
)
from src.service.modeling.availability import fit_availability
from src.service.modeling.config import content_hash
from src.service.modeling.temporal import TemporalPredictor, restore_temporal_model, temporal_inputs
from src.service.modeling.training import EXECUTION, RESOURCE
from src.service.preparation import file_digest

LOGGER = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]
PREPARED_SHA256 = "cbcfd4b7556d0972b791c19193fe4e11fef32888051d6e7b1c5f96f48232bc74"
CODE_FILES = (
    "scripts/export_service_a0_m1.py",
    "scripts/service_prior_off.py",
    "scripts/service_model.py",
    "src/service/modeling/temporal.py",
    "src/service/modeling/availability.py",
)
MODALITIES = ("resource", "execution", "log")
MODALITY_BOUNDS = (0, len(RESOURCE), len(RESOURCE) + len(EXECUTION), 12)


def _verify_locked_a0(code_root: Path) -> None:
    def predictor_ast(path):
        source = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        (predictor,) = [
            node
            for node in source.body
            if isinstance(node, ast.ClassDef) and node.name == "TemporalPredictor"
        ]
        return ast.dump(predictor)

    temporal_path = CODE_PATHS["temporal"]
    if predictor_ast(code_root / temporal_path) != predictor_ast(ROOT / temporal_path):
        raise ValueError("Runner A0 predictor differs from the locked M3 predictor")


def _fit_windows(prepared, inputs, context_windows: int, window_ms: int) -> dict:
    ids = inputs["ids"]
    if not ids or ids != sorted(set(prepared.lists.fit)) or len(ids) != len(prepared.lists.fit):
        raise ValueError("Export must contain exactly the frozen Normal-fit IDs")
    identity = inputs["identity"]
    split = prepared.splits.set_index("sample_id").loc[ids, "split"]
    if identity.sample_id.tolist() != ids or not split.eq("fit").all():
        raise ValueError("Export identity or fit split mismatch")
    string_columns = (identity.sample_id, identity.case_id, identity.canonical_service_id, split)
    if any(
        not isinstance(value, str) or not value for column in string_columns for value in column
    ):
        raise ValueError("Window identity requires nonempty string IDs")
    timestamps = identity.window_start_ms.to_numpy()
    if not np.issubdtype(timestamps.dtype, np.integer):
        raise ValueError("Window start must use integer milliseconds")
    keys = list(zip(identity.case_id, identity.canonical_service_id, split, map(int, timestamps)))
    lookup = {key: index for index, key in enumerate(keys)}
    if len(lookup) != len(ids) or set(inputs["history_ids"]) != set(ids):
        raise ValueError("Duplicate window key or mismatched history scope")
    history_indices = np.full((len(ids), context_windows), -1, dtype=int)
    for index, (case, service, partition, timestamp) in enumerate(keys):
        for lag in range(1, context_windows + 1):
            previous = lookup.get((case, service, partition, timestamp - lag * window_ms))
            if previous is None:
                break
            history_indices[index, -lag] = previous
        expected = [ids[previous] for previous in history_indices[index] if previous >= 0]
        if inputs["history_ids"][ids[index]] != expected:
            raise ValueError(f"Noncausal or misaligned history for {ids[index]}")
    history_valid = history_indices >= 0
    sample_id = np.asarray(ids, dtype=str)
    history_ids = np.full(history_indices.shape, "", dtype=sample_id.dtype)
    history_ids[history_valid] = sample_id[history_indices[history_valid]]
    context = inputs["context"]
    if (
        not np.array_equal(context[..., -1], history_valid)
        or not np.array_equal(
            context[history_valid, :-1], inputs["features"][history_indices[history_valid]]
        )
        or np.any(context[~history_valid])
    ):
        raise ValueError("History tensor differs from the aligned frozen history")
    return {
        "sample_id": sample_id,
        "case_ids": np.asarray(identity.case_id, dtype=str),
        "service_ids": np.asarray(identity.canonical_service_id, dtype=str),
        "split_ids": np.asarray(split, dtype=str),
        "window_start_ms": timestamps.astype(np.int64, copy=False),
        "history_ids": history_ids,
        "history_valid": history_valid,
    }


def _predict(
    model: TemporalPredictor, inputs: dict, batch_size: int
) -> tuple[np.ndarray, np.ndarray]:
    if (
        type(model) is not TemporalPredictor
        or model.text_dim
        or model.value_prediction != "absolute"
    ):
        raise ValueError("Exporter requires the frozen, uncorrected numeric A0 GRU")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    device = next(model.parameters()).device
    captured = []
    hidden_batches, prediction_batches = [], []

    def capture_hidden(_module, _args, output):
        captured.append(output[1][-1])

    model.eval()
    hook = model.recurrent.register_forward_hook(capture_hidden)
    try:
        with torch.inference_mode():
            for start in range(0, len(inputs["ids"]), batch_size):
                batch = slice(start, start + batch_size)
                context = torch.as_tensor(inputs["context"][batch], device=device)
                prior = torch.as_tensor(inputs["prior_logits"][batch], device=device)
                prediction, logits = model(context, prior)
                if len(captured) != 1:
                    raise ValueError("Expected exactly one GRU state from the A0 forward")
                hidden = captured.pop()
                head = model.output(hidden)
                torch.testing.assert_close(prediction, head[:, :12], rtol=1e-6, atol=1e-7)
                torch.testing.assert_close(logits, head[:, 12:] + prior, rtol=1e-6, atol=1e-7)
                hidden_batches.append(hidden.cpu().numpy())
                prediction_batches.append(prediction.cpu().numpy())
    finally:
        hook.remove()
    hidden = np.concatenate(hidden_batches)
    prediction = np.concatenate(prediction_batches)
    if not np.isfinite(hidden).all() or not np.isfinite(prediction).all():
        raise ValueError("Nonfinite A0 hidden state or numeric prediction")
    return hidden, prediction


def _modality_summaries(values, prediction, observed) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if (
        values.ndim != 2
        or values.shape[1] != MODALITY_BOUNDS[-1]
        or prediction.shape != values.shape
        or observed.shape != values.shape
        or observed.dtype != bool
    ):
        raise ValueError("A0 targets, predictions and column mask must match the 12-column order")
    target = np.full((len(values), len(MODALITIES)), np.nan, dtype=np.float32)
    a0 = np.zeros_like(target)
    valid = np.zeros(target.shape, dtype=bool)
    for index, (start, stop) in enumerate(zip(MODALITY_BOUNDS, MODALITY_BOUNDS[1:])):
        mask = observed[:, start:stop]
        count = mask.sum(axis=1)
        valid[:, index] = count > 0
        for array, result in ((values, target), (prediction, a0)):
            total = np.where(mask, array[:, start:stop], 0).sum(axis=1, dtype=np.float64)
            np.divide(total, count, out=result[:, index], where=valid[:, index])
    return target, a0, valid


def export(
    prepared_path: Path, m3_root: Path, output: Path, *, device="cpu", batch_size=256
) -> Path:
    prepared_path, m3_root = prepared_path.resolve(), m3_root.resolve()
    output = _protect_output(output, [prepared_path, m3_root])
    if batch_size <= 0 or device not in {"cpu", "cuda"}:
        raise ValueError("Expected a positive batch size and device cpu or cuda")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    m3_lock = _read_m3_lock(m3_root)
    code_root = Path(m3_lock["code_root"])
    output = _protect_output(output, [prepared_path, m3_root, code_root])
    _verify_locked_a0(code_root)
    prepared_ref = _reference(prepared_path)
    if prepared_ref["manifest_sha256"] != PREPARED_SHA256:
        raise ValueError("Prepared manifest differs from the frozen A0 prepared manifest")
    _, prepared, manifest = read_prepared(prepared_path)
    if (
        prepared.versions.get("evaluation_version") != validate_matrix()["main"]
        or manifest["provenance"]["input_hashes"] != prepared.hashes
    ):
        raise ValueError("Expected frozen v3 prepared data with matching input hashes")
    _validate_normal_scopes(prepared)
    config = frozen_config("A0", SEEDS[0])
    prior = fit_availability(prepared, prepared.lists.fit)
    fit_view = SimpleNamespace(**(vars(prepared) | {"sample_ids": tuple(prepared.lists.fit)}))
    inputs = temporal_inputs(fit_view, config["context_windows"], availability_prior=prior)
    windows = _fit_windows(prepared, inputs, config["context_windows"], config["window_ms"])
    cases = sorted(set(windows["case_ids"].tolist()))
    if len(cases) != 4:
        raise ValueError("M1 requires exactly four frozen Normal-fit Cases")

    runtime = {**_runtime_identity(), "device": device, "batch_size": batch_size}
    if device == "cuda":
        runtime["cuda_device_name"] = torch.cuda.get_device_name()
        runtime["cudnn_version"] = torch.backends.cudnn.version()
    code = {path: file_digest(ROOT / path) for path in CODE_FILES}
    run_records = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".a0-m1-", dir=output.parent) as temp:
        staging = Path(temp)
        for seed in SEEDS:
            run = m3_root / "train" / f"A0-s{seed}"
            payload, checkpoint_hash, _ = read_train_run(
                run,
                "A0",
                seed,
                prepared,
                {"prepared": prepared_ref},
                inputs,
                prior,
                m3_lock=m3_lock,
            )
            model = restore_temporal_model(payload, inputs, device=device)
            hidden, prediction = _predict(model, inputs, batch_size)
            target, a0, valid = _modality_summaries(
                inputs["values"], prediction, inputs["observed"]
            )
            filename = f"A0-s{seed}.npz"
            np.savez_compressed(
                staging / filename,
                **windows,
                hidden_state=hidden,
                numeric_prediction=prediction,
                target_summary=target,
                target_valid=valid,
                a0_prediction=a0,
            )
            run_records[str(seed)] = {
                "training": _reference(run),
                "checkpoint_sha256": checkpoint_hash,
                "artifact": _artifact_record(staging, filename),
            }
            LOGGER.info("Verified and staged frozen A0 seed %d (%d windows)", seed, len(prediction))
        report = {
            "schema_version": "service-a0-m1-export-v1",
            "run_id": output.name,
            "scope": "normal_fit_only",
            "prepared": prepared_ref,
            "versions": prepared.versions,
            "input_hashes": prepared.hashes,
            "lists_hash": prepared.lists.lists_hash,
            "fit_ids_sha256": content_hash({"ids": inputs["ids"]}),
            "fit_context_sha256": content_hash(inputs["history_ids"]),
            "availability_prior_sha256": content_hash(prior),
            "m3_lock": {
                "path": str(m3_root),
                "files_sha256": m3_lock["lock_sha256"],
                "training_code_sha256": m3_lock["code"],
            },
            "git_revision": _git_revision(),
            "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT)),
            "code_sha256": code,
            "runtime": runtime,
            "runtime_sha256": content_hash(runtime),
            "seeds": list(SEEDS),
            "runs": run_records,
            "rows": len(windows["sample_id"]),
            "normal_fit_cases": cases,
            "window_ms": config["window_ms"],
            "history_lags_ms": list(
                range(config["context_windows"] * config["window_ms"], 0, -config["window_ms"])
            ),
            "feature_order": inputs["feature_order"],
            "modality_order": list(MODALITIES),
            "modality_column_bounds": list(MODALITY_BOUNDS),
            "summary": (
                "Means in A0 target space over the same observed columns. For invalid modalities, "
                "target_summary is NaN and a0_prediction is a finite zero placeholder."
            ),
        }
        _write_json(staging / "manifest.json", report)
        checksum = file_digest(staging / "manifest.json")
        (staging / "manifest.sha256").write_text(f"{checksum}  manifest.json\n", encoding="ascii")
        output.mkdir(exist_ok=False)
        for name in [*(f"A0-s{seed}.npz" for seed in SEEDS), "manifest.sha256", "manifest.json"]:
            (staging / name).rename(output / name)
    return output


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--m3-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    LOGGER.info(
        "Published %s",
        export(
            args.prepared, args.m3_root, args.output, device=args.device, batch_size=args.batch_size
        ),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
