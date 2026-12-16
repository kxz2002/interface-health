"""Bind the trio experiment to the exact #53 data and checkpoint lineage."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch

from scripts.service_prior_off import (
    COMPONENTS,
    _artifact_record,
    _json,
    _protect_output,
    _read_m3_lock,
    _runtime_identity,
    _score_scope,
    _verify_evaluation_output,
    calibrate_q99,
    load_protocol,
    read_train_run,
)
from src.service.modeling.prior_trio import ANCHORS, MATRIX_SHA256, SEEDS, inference_paths
from src.service.modeling.temporal import restore_temporal_model
from src.service.preparation import file_digest

ROOT = Path(__file__).resolve().parents[1]
BASE_COMMIT = "15a70c40a9e41bb69c85f990088594503db204c2"
SPEC_SHA256 = "b39c3751e082a2eee95a9ef3a54caea139536ee087cab8cf35d7d8c67fac1fbd"
PLAN_SHA256 = "c01078f8ddb9f7b5ff914e352ee3158091f2d2e6f9a25535bf4464003cbacdd4"
M3_LOCK_SHA256 = "61e5d890604da2233fa97ce1a89886d9d5bc70a53c1a63237d284bdcbb868f54"
EXPECTED_GPU = "NVIDIA GeForce RTX 4090 D"
SCORE_DEVICE = "cuda:0"
RUNTIME_FIELDS = ("python", "numpy", "pandas", "torch", "cuda", "default_dtype")
FIT_COUNT = 10148
CALIBRATION_COUNT = 2853


@dataclass(frozen=True)
class BoundProtocol:
    protocol: dict
    prepared: object
    inputs: dict
    prior: dict
    main_rows: pd.DataFrame
    local_rows: pd.DataFrame
    anchors: dict
    pairing: dict
    identity: dict


def _m3_source():
    return _json(ROOT / "docs/research/service-prior-off-20261214/result-summary.json")[
        "evaluation"
    ]["m3"]["manifest"]


def _history_assets(evaluation: Path) -> list[Path]:
    sources = _json(evaluation / "provenance.json")["input_assets"]
    if len(sources) != 8:
        raise ValueError("Unexpected #53 input asset inventory")
    for record in sources:
        path = Path(record["path"])
        if "manifest_sha256" in record:
            if file_digest(path / "manifest.json") != record["manifest_sha256"]:
                raise ValueError(f"Historical input manifest mismatch: {path}")
        elif "sha256" in record and file_digest(path) != record["sha256"]:
            raise ValueError(f"Historical input checksum mismatch: {path}")
    return [Path(record["path"]) for record in sources]


def _same_cuda_runtime(expected: dict) -> dict:
    if not torch.cuda.is_available() or torch.cuda.get_device_name(0) != EXPECTED_GPU:
        raise ValueError(f"Historical replay requires {EXPECTED_GPU} on cuda:0")
    runtime = _runtime_identity()
    if any(runtime[key] != expected[key] for key in RUNTIME_FIELDS):
        raise ValueError(f"Historical runtime incompatible: {runtime}")
    return {**runtime, "gpu_name": torch.cuda.get_device_name(0)}


def bind_protocol(m3: Path) -> BoundProtocol:
    m3 = m3.resolve()
    source = _m3_source()
    evaluation = m3 / "evaluation"
    if file_digest(evaluation / "manifest.json") != source["sha256"]:
        raise ValueError("Historical evaluation manifest differs from #53")
    _verify_evaluation_output(evaluation, include_stop=False)
    lock = _read_m3_lock(m3)
    if lock["lock_sha256"]["checkpoint-sha256.tsv"] != M3_LOCK_SHA256:
        raise ValueError("Historical checkpoint lock differs from preregistration")
    audit = _json(evaluation / "manifest.json")["audit"]
    if (audit["score_device"], audit["score_dtype"]) != (SCORE_DEVICE, "torch.float32"):
        raise ValueError("Historical scoring device or dtype is incompatible")
    runtime = _same_cuda_runtime(_json(evaluation / "provenance.json")["runtime"])
    prepared_path, main, acceptance, runs_json, local, local_acceptance, parent, grid = (
        _history_assets(evaluation)
    )
    protocol, prepared, inputs, prior, main_rows, local_rows = load_protocol(
        prepared_path, main, acceptance, local, local_acceptance, parent, grid
    )
    if (
        local_rows is None
        or protocol != _json(evaluation / "protocol.json")
        or len(prepared.lists.fit) != FIT_COUNT
        or len(prepared.lists.calibration) != CALIBRATION_COUNT
    ):
        raise ValueError(
            f"Both frozen scopes and exact #53 identities are required: {protocol['local'].get('reason')}"
        )
    run_paths = _json(runs_json)
    anchors, pairing = {}, {}
    for seed in SEEDS:
        for arm in ANCHORS:
            run = (runs_json.parent / run_paths[arm][str(seed)]).resolve()
            if not run.is_relative_to(m3 / "train"):
                raise ValueError("Historical run lies outside its locked training root")
            if any(
                runtime[key] != _json(run / "manifest.json")["provenance"]["runtime"][key]
                for key in RUNTIME_FIELDS
            ):
                raise ValueError(f"Historical training runtime incompatible: {arm}/{seed}")
            payload, digest, pair = read_train_run(
                run, arm, seed, prepared, protocol, inputs, prior, m3_lock=lock
            )
            if pair["device"] != "cuda" or (seed in pairing and pairing[seed] != pair):
                raise ValueError(f"Historical cuda initialization/order mismatch: {arm}/{seed}")
            anchors[arm, seed] = (payload, digest, run)
            pairing[seed] = pair
    identity = {
        "base_commit": BASE_COMMIT,
        "spec_sha256": SPEC_SHA256,
        "plan_sha256": PLAN_SHA256,
        "matrix_sha256": MATRIX_SHA256,
        "historical_evaluation_sha256": source["sha256"],
        "historical_locks": lock["lock_sha256"],
        "historical_protocol_sha256": file_digest(evaluation / "protocol.json"),
        "runtime": runtime,
        "m3": str(m3),
        "protected_inputs": [
            str(path)
            for path in (m3, Path(lock["code_root"]), *[prepared_path, main, local, parent, grid])
        ],
    }
    return BoundProtocol(
        protocol, prepared, inputs, prior, main_rows, local_rows, anchors, pairing, identity
    )


def _compare_replay(actual: pd.DataFrame, saved: pd.DataFrame, columns: list[str]) -> None:
    current = actual.set_index("sample_id").sort_index()
    expected = saved.set_index("sample_id").sort_index()
    if not current.index.is_unique or not expected.index.is_unique:
        raise ValueError("Duplicate sample IDs in historical replay")
    pd.testing.assert_frame_equal(current[columns], expected[columns], check_exact=True)


def replay_anchors(binding: BoundProtocol) -> dict:
    """Use the historical batch size and require exact same-device reproduction."""
    from scripts.service_prior_trio_evaluate import score_trio

    evaluation = Path(binding.identity["m3"]) / "evaluation"
    evidence = {}
    for (arm, seed), (payload, digest, _) in binding.anchors.items():
        model = restore_temporal_model(payload, binding.inputs, device=SCORE_DEVICE)
        for path in inference_paths(arm):
            mode = None if arm == "A0" else ("off" if path == "A-Off" else "full")
            cal_ids = binding.prepared.lists.calibration
            cal = score_trio(model, binding.inputs, cal_ids, correction_mode=mode)
            q99 = calibrate_q99(cal, set(cal_ids))
            cal["q99"] = q99
            cal["prediction"] = cal.score.gt(q99).astype("int8")
            stem = f"{path}-{seed}"
            previous_cal = pd.read_parquet(evaluation / f"{stem}-calibration.parquet")
            _compare_replay(cal, previous_cal, [*COMPONENTS, "q99", "prediction"])
            for scope, rows in (("main", binding.main_rows), ("local", binding.local_rows)):
                scores = score_trio(
                    model, binding.inputs, rows.index[rows.scored], correction_mode=mode
                )[["sample_id", *COMPONENTS]]
                _, scored = _score_scope(rows, scores, q99)
                saved = pd.read_parquet(evaluation / f"{stem}-{scope}.parquet")
                _compare_replay(
                    scored,
                    saved,
                    [*COMPONENTS, "scored", "label", "label_source", "prediction"],
                )
            evidence[stem] = {"checkpoint_sha256": digest, "q99": q99}
    return {"mode": "same_cuda_exact_by_id", "paths": evidence}


def write_preflight(binding: BoundProtocol, output: Path, source_lock: dict) -> dict:
    protected = [ROOT, *map(Path, binding.identity["protected_inputs"])]
    output = _protect_output(output, protected)
    preflight = {
        "status": "ready",
        "identity": binding.identity,
        "source_lock": source_lock,
        "pairing": {str(seed): value for seed, value in binding.pairing.items()},
        "anchor_replay": replay_anchors(binding),
        "protocol": binding.protocol,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(preflight, handle, ensure_ascii=False, indent=2, allow_nan=False)
    return preflight


def validate_preflight(binding: BoundProtocol, preflight: dict, source_lock: dict) -> None:
    if (
        preflight.get("status") != "ready"
        or preflight.get("source_lock") != source_lock
        or preflight.get("identity") != binding.identity
        or preflight.get("protocol") != binding.protocol
        or preflight.get("pairing") != {str(seed): value for seed, value in binding.pairing.items()}
    ):
        raise ValueError("Preflight lock differs from current inputs/runtime/anchor pairing")
    history = Path(binding.identity["m3"]) / "evaluation"
    replay = preflight.get("anchor_replay", {})
    expected = {
        f"{path}-{seed}": digest
        for (arm, seed), (_, digest, _) in binding.anchors.items()
        for path in inference_paths(arm)
    }
    if replay.get("mode") != "same_cuda_exact_by_id" or set(replay.get("paths", {})) != set(
        expected
    ):
        raise ValueError("Missing exact historical replay evidence")
    for stem, digest in expected.items():
        cal = pd.read_parquet(history / f"{stem}-calibration.parquet", columns=["q99"])
        if replay["paths"][stem] != {"checkpoint_sha256": digest, "q99": float(cal.q99.iloc[0])}:
            raise ValueError(f"Replay evidence mismatch: {stem}")
