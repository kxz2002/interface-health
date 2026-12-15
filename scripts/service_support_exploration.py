"""Evaluate fixed GP and HMM support models after the failed M1 gates (exploratory only)."""

from __future__ import annotations

import argparse
import importlib
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.export_service_a0_m1 import _predict, _verify_locked_a0
from scripts.service_exploration_results import score_record, summarize_against_locked
from scripts.service_gp_m1 import _read_manifest, _read_seed, _validate_arrays
from scripts.service_prior_off import (
    SEEDS,
    _artifact_record,
    _json,
    _protect_output,
    _read_m3_lock,
    _runtime_identity,
    _score_scope,
    _validate_normal_scopes,
    _verify_evaluation_output,
    _write_calibration,
    _write_evaluation,
    _write_json,
    calibrate_q99,
    load_protocol,
    read_train_run,
)
from src.service.modeling.config import content_hash
from src.service.modeling.temporal import restore_temporal_model
from src.service.preparation import file_digest

LOGGER = logging.getLogger(__name__)
ROUTES = {
    "gp": ("B-GP", "B-ConstGate", "B-Linear"),
    "hmm": ("C-HMM", "C-NoTransition", "C-SingleState"),
}


def prediction_batch(inputs, splits, indices, hidden, numeric):
    identity = inputs["identity"].iloc[indices]
    ids = identity.sample_id.to_numpy(dtype=str)
    split_ids = splits.loc[ids].to_numpy(dtype=str)
    if len(set(split_ids)) != 1:
        raise ValueError("A prediction batch cannot mix splits")
    width = inputs["context"].shape[1]
    history_ids = np.full((len(ids), width), "", dtype=ids.dtype)
    scope = set(ids)
    for index, sample_id in enumerate(ids):
        history = inputs["history_ids"][sample_id]
        if not set(history) <= scope:
            raise ValueError(f"Partial or cross-split history at {sample_id}")
        if history:
            history_ids[index, -len(history) :] = history
    return {
        "sample_id": ids,
        "case_ids": identity.case_id.to_numpy(dtype=str),
        "service_ids": identity.canonical_service_id.to_numpy(dtype=str),
        "split_ids": split_ids,
        "window_start_ms": identity.window_start_ms.to_numpy(dtype=np.int64),
        "history_ids": history_ids,
        "history_valid": history_ids != "",
        "hidden_state": hidden[indices],
        "numeric_prediction": numeric[indices],
    }


def _value_loss(predictions, values, observed):
    if predictions.shape != values.shape or not np.isfinite(predictions).all():
        raise ValueError("Expected finite per-feature numeric predictions")
    residual = np.where(observed, np.square(predictions.astype(np.float32) - values), 0)
    return residual.sum(-1) / observed.sum(-1).clip(1).astype(np.float32)


def _numeric_scores(candidate, batch, inputs, columns, frozen, ids):
    ids = sorted(ids)
    rows = frozen.set_index("sample_id").loc[ids]
    indices = np.asarray([columns[sample_id] for sample_id in ids])
    values, observed = (inputs[key][indices] for key in ("values", "observed"))
    numeric_lookup = {sample_id: index for index, sample_id in enumerate(batch["sample_id"])}
    local = [numeric_lookup[sample_id] for sample_id in ids]
    np.testing.assert_allclose(
        _value_loss(batch["numeric_prediction"][local], values, observed),
        rows.value_loss.to_numpy(),
        rtol=5e-5,
        atol=2e-6,
        err_msg="A0 numeric score replay differs from the immutable evaluation",
    )
    loss = _value_loss(candidate[local], values, observed)
    unchanged = np.all(candidate[local] == batch["numeric_prediction"][local], axis=1)
    original_value = rows.value_loss.to_numpy(dtype=np.float32)
    availability = rows.availability_loss.to_numpy(dtype=np.float32)
    return pd.DataFrame(
        {
            "sample_id": ids,
            "value_loss": np.where(unchanged, original_value, loss),
            "availability_loss": availability,
            "score": np.where(
                unchanged, rows.score.to_numpy(dtype=np.float32), loss + availability
            ),
        }
    )


def _validate_frozen_ids(frame, ids, expected_scored=None):
    if frame.sample_id.duplicated().any() or set(frame.sample_id) != ids:
        raise ValueError("Frozen artifact IDs differ from the protocol")
    if expected_scored is not None and set(frame.loc[frame.scored, "sample_id"]) != expected_scored:
        raise ValueError("Frozen scored IDs differ from the protocol")


def run(args):
    route, arms = args.route, ROUTES[args.route]
    frozen = args.m3_root / "evaluation"
    input_paths = [
        args.prepared,
        args.bundle,
        args.acceptance,
        args.local_bundle,
        args.local_acceptance,
        args.prepared_label_bundle,
        args.resource_grid,
    ]
    output = _protect_output(args.output, [*input_paths, args.m3_root, args.fit_export])
    export_manifest, export_manifest_hash = _read_manifest(args.fit_export)
    m3_lock = _read_m3_lock(args.m3_root)
    _verify_locked_a0(Path(m3_lock["code_root"]))
    _verify_evaluation_output(frozen, include_stop=False)
    protocol, prepared, inputs, prior, main_rows, local_rows = load_protocol(*input_paths)
    if (
        protocol != _json(frozen / "protocol.json")
        or export_manifest["prepared"] != protocol["prepared"]
    ):
        raise ValueError("Expected exact M3 protocol and matching Normal-fit export")
    _validate_normal_scopes(prepared)
    baseline = _json(frozen / "A0.json")
    splits = prepared.splits.set_index("sample_id").split
    indices = {
        split: np.flatnonzero(splits.loc[inputs["ids"]].eq(split).to_numpy())
        for split in ("calibration", "test")
    }
    columns = {sample_id: index for index, sample_id in enumerate(inputs["ids"])}
    evaluation = {"main": main_rows, "local": local_rows}
    scopes = {
        "calibration": set(prepared.lists.calibration),
        **{name: set(rows.index[rows.scored]) for name, rows in evaluation.items()},
    }
    module = importlib.import_module(f"src.service.modeling.prior_exploration_{route}_eval")
    output.mkdir(parents=True, exist_ok=False)
    records = {arm: {} for arm in arms}
    checkpoint_sha256s = {}
    for seed in SEEDS:
        fit = _read_seed(args.fit_export, export_manifest, seed)
        _validate_arrays(fit, export_manifest)
        if set(fit["sample_id"]) != set(prepared.lists.fit):
            raise ValueError("Support fitting requires exact locked Normal-fit IDs")
        fit_indices = [columns[sample_id] for sample_id in fit["sample_id"]]
        fit["values"], fit["observed"] = (
            inputs[key][fit_indices] for key in ("values", "observed")
        )
        payload, checkpoint_sha, _ = read_train_run(
            args.m3_root / "train" / f"A0-s{seed}",
            "A0",
            seed,
            prepared,
            protocol,
            inputs,
            prior,
            m3_lock=m3_lock,
        )
        if checkpoint_sha != export_manifest["runs"][str(seed)]["checkpoint_sha256"]:
            raise ValueError("Support fitting and score replay reference different A0 bytes")
        checkpoint_sha256s[str(seed)] = checkpoint_sha
        support = module.fit_transformer(fit)
        _write_json(output / f"seed-{seed}-fit.json", support.manifest())
        model = restore_temporal_model(payload, inputs, device=args.device)
        hidden, numeric = _predict(model, inputs, 256)
        batches = {
            name: prediction_batch(inputs, splits, index, hidden, numeric)
            for name, index in indices.items()
        }
        predictions = {name: support.predict(batch) for name, batch in batches.items()}
        if any(set(prediction) != set(arms) for prediction in predictions.values()):
            raise ValueError("Unexpected support prediction arms")
        frozen_frames = {
            name: pd.read_parquet(frozen / f"A0-{seed}-{name}.parquet") for name in scopes
        }
        for name, rows in evaluation.items():
            _validate_frozen_ids(frozen_frames[name], set(rows.index), scopes[name])
        _validate_frozen_ids(frozen_frames["calibration"], scopes["calibration"])
        for arm in arms:
            scores = {}
            for name, ids in scopes.items():
                split = "calibration" if name == "calibration" else "test"
                scores[name] = _numeric_scores(
                    predictions[split][arm],
                    batches[split],
                    inputs,
                    columns,
                    frozen_frames[name],
                    ids,
                )
            q99 = calibrate_q99(scores["calibration"], scopes["calibration"])
            artifacts = {
                "calibration": _write_calibration(
                    output / f"{arm}-{seed}-calibration.parquet", scores["calibration"], q99
                )
            }
            reports, scored = {}, {}
            for name, rows in evaluation.items():
                reports[name], scored[name] = _score_scope(rows, scores[name], q99)
                artifacts[name] = _write_evaluation(
                    output / f"{arm}-{seed}-{name}.parquet", scored[name], reports[name]
                )
            records[arm][str(seed)] = score_record(
                reports["main"],
                reports["local"],
                scored["main"],
                q99=q99,
                a0_q99=baseline[str(seed)]["q99"],
                checkpoint_sha256=checkpoint_sha,
                score_artifacts=artifacts,
            )
        LOGGER.info("Completed locked %s support evaluation for seed %d", route, seed)
    for arm, record in records.items():
        _write_json(output / f"{arm}.json", record)
    summary = summarize_against_locked(records, frozen, [(arms[0], arm) for arm in arms[1:]])
    _write_json(output / "summary.json", summary)
    _write_json(output / "protocol.json", protocol)
    code_paths = [Path(__file__), Path(module.__file__)]
    _write_json(
        output / "manifest.json",
        {
            "schema": "service-support-exploration-v1",
            "status": "success",
            "disposition": summary["status"],
            "route": route,
            "seeds": list(SEEDS),
            "prepared": protocol["prepared"],
            "device": args.device,
            "runtime": _runtime_identity(),
            "m3_locks": m3_lock["lock_sha256"],
            "normal_fit_export_manifest_sha256": export_manifest_hash,
            "frozen_evaluation_manifest_sha256": file_digest(frozen / "manifest.json"),
            "fit_ids_sha256": content_hash({"ids": sorted(prepared.lists.fit)}),
            "scope_ids_sha256": {
                name: content_hash({"ids": sorted(ids)}) for name, ids in scopes.items()
            },
            "context_sha256": content_hash(inputs["history_ids"]),
            "checkpoint_sha256": checkpoint_sha256s,
            "code_sha256": {path.name: file_digest(path) for path in code_paths},
            "artifacts": {
                path.name: _artifact_record(output, path.name) for path in output.iterdir()
            },
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", choices=ROUTES, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    for name in (
        "prepared",
        "bundle",
        "acceptance",
        "local-bundle",
        "local-acceptance",
        "prepared-label-bundle",
        "resource-grid",
        "m3-root",
        "fit-export",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args)


if __name__ == "__main__":
    main()
