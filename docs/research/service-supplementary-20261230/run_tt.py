"""Freeze TT configuration and run the seed matrix in an isolated batch."""

import argparse
import copy
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from q99 import evaluate


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUTPUTS = ROOT / "outputs/service"
PROTOCOL = HERE / "tt_protocol.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def freeze(assets, trio, audit):
    protocol = read(PROTOCOL)
    history = read(audit)
    if history["status"] != "passed" or len(history["runs"]) != 18:
        raise ValueError("Historical TT audit incomplete")
    reference_fits = []
    for seed in protocol["seeds"]:
        source = read(trio / str(seed) / "A0/record.json")["checkpoint"]
        manifest = Path(source["manifest"])
        if digest(manifest) != source["manifest_sha256"]:
            raise ValueError(f"A0 manifest changed: {seed}")
        fit = read(manifest.parent / "run/fit_ids.json")
        if len(set(fit)) != len(fit):
            raise ValueError(f"Duplicate A0 fit IDs: {seed}")
        reference_fits.append(set(fit))
    fit = reference_fits[0]
    if any(other != fit for other in reference_fits):
        raise ValueError("A0 fit memberships differ by seed")
    configs = {}
    alignment = {}
    for name, entry in protocol["arms"].items():
        base = read(ROOT / "configs/service" / entry["config"])
        short = copy.deepcopy(base)
        short["sequence_length"] = protocol["short_sequence_length"]
        if name == "patchad":
            short["patch_sizes"] = protocol["short_patchad_sizes"]
        for mode, config in (("long", base), ("short", short)):
            key = f"{mode}-{name}"
            configs[key] = config
            for seed in (1, 2, 42):
                prefix = "short-" if mode == "short" else ""
                run = assets / f"neural-{prefix}{name}-v3-seed{seed}-20261027-a"
                fit_ids = set(read(run / "run/fit_ids.json"))
                excluded = set(read(run / "run/excluded_incomplete_fit_ids.json"))
                if fit_ids | excluded != fit or fit_ids & excluded:
                    raise ValueError(f"Candidate pool differs from A0: {run}")
                alignment[run.name] = dict(fit_rows=len(fit_ids), a0_fit_rows=len(fit),
                                           shared_fit_rows=len(fit_ids & fit))
                if mode == "long":
                    historical = read(run / "run/config.json")
                    historical.pop("tracking_uri")
                    historical.pop("experiment_name")
                    historical["training"]["seed"] = base["training"]["seed"]
                    if historical != base:
                        raise ValueError(f"Historical resolved configuration differs: {run}")
    for record in [*history["runs"], *history["baselines"].values()]:
        for key in ("calibration_alignment", "evaluation_alignment"):
            if record[key]["run_only"] or record[key]["reference_only"]:
                raise ValueError(f"Unexpected historical score membership drift: {key}")
    return protocol, configs, alignment, fit


def run_one(batch, model, mode, seed, config, protocol, assets, trio, fit, smoke):
    key = f"{mode}-{model}-s{seed}"
    run_id = f"{batch.name}-{key}"
    output = OUTPUTS / run_id
    if output.exists():
        raise FileExistsError(output)
    config = copy.deepcopy(config)
    if smoke:
        config["training"]["epochs"] = 1
    config_path = batch / f"{key}.config.json"
    write(config_path, config)
    entry = protocol["arms"][model]
    upstream = assets / "neural-baseline-assets-f2c6899"
    bundle = assets / protocol["bundle"]
    gpu_receipt = batch / f"{key}.cuda.json"
    command = [sys.executable, "-B", str(HERE / "profile_cuda.py"), str(gpu_receipt),
               str(ROOT / "scripts" / entry["script"]),
               "--config", str(config_path), "--prepared", str(assets / protocol["prepared"]),
               "--upstream", str(upstream / entry["upstream"]), "--output", str(output),
               "--tracking-uri", f"sqlite:///{batch / (key + '.db')}", "--seed", str(seed),
               "--bundle", str(bundle), "--acceptance", str(bundle.with_name(bundle.name + "-acceptance.json"))]
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(map(str, (ROOT, upstream / "einops-0.8.0-py3-none-any.whl")))
    write(batch / f"{key}.command.json", {"command": command, "PYTHONPATH": env["PYTHONPATH"]})
    started = time.monotonic()
    with (batch / f"{key}.log").open("x", encoding="utf-8") as log:
        process = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
    write(batch / f"{key}.exit.json", dict(exit_code=process.returncode, seconds=time.monotonic() - started))
    if process.returncode:
        raise RuntimeError(f"Check exit status and log for {run_id}")
    gpu = read(gpu_receipt)
    if not 0 < gpu["allocated_bytes"] <= gpu["reserved_bytes"]:
        raise ValueError(f"Invalid process CUDA peak for {run_id}")
    resolved = read(output / "run/config.json")
    resolved.pop("tracking_uri")
    resolved.pop("experiment_name")
    config["training"]["seed"] = seed
    if resolved != config:
        raise ValueError(f"Resolved configuration mismatch: {run_id}")
    fit_ids = read(output / "run/fit_ids.json")
    excluded = set(read(output / "run/excluded_incomplete_fit_ids.json"))
    if len(fit_ids) != len(set(fit_ids)) or set(fit_ids) | excluded != fit or set(fit_ids) & excluded:
        raise ValueError(f"Invalid training gate: {run_id}")
    main = pd.read_parquet(trio / str(seed) / "A0/main.parquet")
    normal = pd.read_parquet(trio / str(seed) / "A0/calibration.parquet")
    main = main.loc[main.scored].set_index("sample_id")
    normal = normal.set_index("sample_id", verify_integrity=True)
    if set(normal.index) != set(read(trio / "protocol.json")["calibration_ids"]):
        raise ValueError(f"A0 calibration identity mismatch: {seed}")
    labels = pd.concat([main.label, pd.Series(0, index=normal.index)])
    scores = pd.read_parquet(output / "run/scores.parquet")
    calibration = pd.read_parquet(output / "run/calibration_scores.parquet")
    if set(calibration.sample_id) != set(normal.index):
        raise ValueError(f"Calibration membership mismatch: {run_id}")
    metrics = evaluate(scores, calibration, labels, set(main.index), set(normal.index))
    report = read(output / "evaluation/report.json")
    if (set(report["main"]["sample_ids"]) != set(main.index)
            or set(report["thresholds"]["sample_ids"]) != set(normal.index)):
        raise ValueError(f"Reported evaluation membership mismatch: {run_id}")
    recorded = {**report["main"], **report["main"]["classification"]["0.99"],
                "q99": report["thresholds"]["thresholds"]["0.99"]}
    for metric in ("auroc", "ap", "precision", "recall", "f1", "tp", "fp", "tn", "fn", "q99"):
        left, right = metrics[metric], recorded[metric]
        if left != right and (left is None or right is None or not math.isclose(left, right, abs_tol=1e-12)):
            raise ValueError(f"Metric {metric} differs for {run_id}: {left}, {right}")
    write(batch / f"{key}.accepted.json", dict(
        run_id=run_id, metrics=metrics, fit_rows=len(fit_ids), fit_candidate_rows=len(fit),
        epochs=config["training"]["epochs"],
        optimizer_steps=config["training"]["epochs"] * math.ceil(len(fit_ids) / config["training"]["batch_size"]),
        hashes={item: digest(output / item) for item in (
            "manifest.json", "run/model.pt", "run/scores.parquet", "run/calibration_scores.parquet",
            "run/config.json", "run/fit_ids.json", "evaluation/report.json")},
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assets", type=Path)
    parser.add_argument("trio", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-receipt", type=Path)
    args = parser.parse_args()
    protocol, configs, alignment, fit = freeze(args.assets.resolve(), args.trio.resolve(), args.audit)
    code = [Path(__file__), HERE / "q99.py", HERE / "profile_cuda.py", *(
        ROOT / "scripts" / entry["script"] for entry in protocol["arms"].values()
    )]
    write(args.batch / "frozen.json", dict(
        configs=configs, alignment=alignment, protocol_sha256=digest(PROTOCOL),
        historical_audit_sha256=digest(args.audit),
        code_sha256={str(path.relative_to(ROOT)): digest(path) for path in code},
        git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
    ))
    if not args.smoke:
        receipt = read(args.smoke_receipt)
        if receipt["status"] != "passed" or receipt["accepted"] != 6:
            raise ValueError("Six-arm smoke gate not satisfied")
    count = 0
    for mode in ("long", "short"):
        for model in protocol["arms"]:
            for seed in protocol["seeds"][:1] if args.smoke else protocol["seeds"]:
                run_one(args.batch.resolve(), model, mode, seed, configs[f"{mode}-{model}"],
                        protocol, args.assets.resolve(), args.trio.resolve(), fit, args.smoke)
                count += 1
    write(args.batch / "receipt.json", dict(status="passed", accepted=count))


if __name__ == "__main__":
    main()
