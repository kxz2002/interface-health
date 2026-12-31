"""Replay frozen TT checkpoints over two diagnostic timelines, without training."""

import argparse
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_tt import ROOT, digest, read, write
from scripts.service_model import read_prepared
from scripts.service_prior_trio_evaluate import _array_hash, score_trio
from src.service.modeling.availability import fit_availability
from src.service.modeling.config import content_hash
from src.service.modeling.prior_trio import SEEDS, TrioPredictor
from src.service.modeling.temporal import restore_temporal_model, temporal_inputs


CASES = {
    "CPU": "Lv_P_CPU_preserve_20261017T154808Z_021eaa51bbcb4b60_em",
    "DISKIO": "Lv_P_DISKIO_preserve_20261018T013644Z_707c577ddacf4703_em",
}
SERVICE = "ts-preserve-service"
WINDOW_MS = 15000
DEVICE = "cuda:0"
BOUNDS = ("window_start_ms", "inject_start_ms", "inject_end_ms", "window_end_ms")


def timeline(inputs, prepared, protocol, raw, case):
    path = raw / case / "trace_data/case_metadata.json"
    meta = read(path)
    start, inject, recover, end = (int(meta[key]) for key in BOUNDS)
    if not start < inject < recover < end or meta["target_service"] != SERVICE:
        raise ValueError(f"Invalid frozen case bounds: {path}")
    identity = inputs["identity"]
    selected = identity.loc[identity.case_id.eq(case) & identity.canonical_service_id.eq(SERVICE)]
    rows = selected.set_index("window_start_ms", verify_integrity=True).sort_index()
    if rows.empty or protocol["case_splits"].get(case) != ["test"]:
        raise ValueError(f"Missing test case timeline: {case}")
    origins = set(rows.index % WINDOW_MS)
    if len(origins) != 1:
        raise ValueError(f"Nonuniform grid alignment: {case}")
    origin = origins.pop()
    first = start + (origin - start) % WINDOW_MS
    rows = rows.reindex(range(first, end - WINDOW_MS + 1, WINDOW_MS))
    if rows.empty:
        raise ValueError(f"No full windows within recorded case: {case}")
    allowed = set(prepared.lists.extended_inference)
    main = set(protocol["main"]["ids"])
    windows = []
    for timestamp, row in rows.iterrows():
        sample = row.sample_id if isinstance(row.sample_id, str) else None
        stop = timestamp + WINDOW_MS
        phase = ("pre" if stop <= inject else "recovery" if timestamp >= recover
                 else "injection" if timestamp >= inject and stop <= recover else "boundary")
        windows.append(dict(window_start_ms=int(timestamp), window_end_ms=int(stop),
                            phase=phase, sample_id=sample, main_scored=sample in main,
                            history_windows=len(inputs["history_ids"][sample]) if sample else None,
                            diagnostic_valid=sample in allowed,
                            reasons=prepared.lists.reasons[sample] if sample else ["missing_grid_row"]))
    return dict(case_id=case, target_service=SERVICE, metadata_path=str(path),
                metadata_sha256=digest(path), bounds={key: int(meta[key]) for key in BOUNDS},
                windows=windows)


def replay(path, inputs, prior, seed, model_arm, target_ids, cal_ids):
    record = read(path / "record.json")
    binding = record["checkpoint"]
    for kind in ("checkpoint", "manifest"):
        if digest(Path(binding[kind])) != binding[f"{kind}_sha256"]:
            raise ValueError(f"Frozen {kind} changed: {path}")
    payload = torch.load(binding["checkpoint"], map_location="cpu", weights_only=True)
    if (record["seed"] != seed or record["arm"] != model_arm
            or payload["availability_prior"] != prior):
        raise ValueError(f"Wrong historical arm, seed or Normal prior: {path}")
    if model_arm == "A0":
        model = restore_temporal_model(payload, inputs, device=DEVICE)
    else:
        model = TrioPredictor(model_arm, seed).to(DEVICE)
        model.load_state_dict(payload["model_state"], strict=True)
        model = model.export_backbone()
    original = pd.read_parquet(path / "calibration.parquet").set_index("sample_id", verify_integrity=True)
    repeated = score_trio(model, inputs, cal_ids).set_index("sample_id", verify_integrity=True)
    if set(original.index) != set(cal_ids) or not np.array_equal(
        original.loc[cal_ids, "score"], repeated.loc[cal_ids, "score"]
    ):
        raise ValueError(f"Locked calibration scores disagree with replay: {path}")
    threshold = float(np.quantile(repeated.score, 0.99, method="linear"))
    if threshold != record["q99"]:
        raise ValueError(f"Frozen threshold changed: {path}")
    diagnostic = score_trio(model, inputs, target_ids).set_index("sample_id", verify_integrity=True)
    return dict(q99=threshold, checkpoint=binding, calibration_sha256=digest(path / "calibration.parquet"),
                scores={sample: float(score) for sample, score in diagnostic.score.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    protocol_path = args.evaluation / "protocol.json"
    protocol = read(protocol_path)
    if digest(args.prepared / "manifest.json") != protocol["prepared"]["manifest_sha256"]:
        raise ValueError("Prepared manifest differs from the locked protocol")
    _, prepared, _ = read_prepared(args.prepared)
    cal_ids = protocol["calibration_ids"]
    prior = fit_availability(prepared, prepared.lists.fit)
    inputs = temporal_inputs(prepared, 4, availability_prior=prior)
    if (content_hash({"ids": sorted(prepared.lists.fit)}) != protocol["fit_ids_sha256"]
            or content_hash(inputs["history_ids"]) != protocol["context_sha256"]
            or inputs["feature_order"] != protocol["feature_order"]
            or set(cal_ids) != set(prepared.lists.calibration)
            or any(_array_hash(inputs[key]) != expected for key, expected in protocol["temporal_array_sha256"].items())):
        raise ValueError("Rebuilt inference inputs differ from the frozen evaluation")
    cases = {tag: timeline(inputs, prepared, protocol, args.raw.resolve(), case) for tag, case in CASES.items()}
    target = sorted(window["sample_id"] for case in cases.values() for window in case["windows"]
                    if window["diagnostic_valid"])
    if not target or set(target) & set(cal_ids):
        raise ValueError("Invalid diagnostic membership")
    runs = {str(seed): {path: replay(args.evaluation / str(seed) / path, inputs, prior,
                                   seed, arm, target, cal_ids)
                        for path, arm in (("A0", "A0"), ("L3-Off", "L3"))} for seed in SEEDS}
    write(args.output, dict(
        diagnostic_only=True, target_selection="full grid windows inside case bounds; frozen extended_inference eligibility",
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        source_sha256=digest(Path(__file__)), protocol_sha256=digest(protocol_path), cases=cases, runs=runs,
        runtime=dict(device=DEVICE, torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name()),
    ))


if __name__ == "__main__":
    main()
