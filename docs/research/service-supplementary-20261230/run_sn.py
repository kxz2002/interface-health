"""Train paired SN A0 and L3-Off without using fault windows for fitting or calibration."""

import argparse
import logging
import math
import subprocess
from pathlib import Path

import numpy as np
import torch

from q99 import evaluate
from run_tt import HERE, OUTPUTS, ROOT, digest, read, write
from src.service.modeling.availability import fit_availability
from src.service.modeling.prior_trio import SEEDS, TrioPredictor
from src.service.modeling.sn_adapter import build_sn_prepared
from src.service.modeling.temporal import score_temporal, temporal_inputs, train_temporal


CONFIG = ROOT / "configs/service/sn_temporal_prior_gpu_v1.json"
INPUT_FILES = tuple(f"sn/{stem}.parquet" for stem in (
    "resource_windows", "execution_windows", "log_windows", "labels", "splits"
))


def open_input(root):
    files = dict(line.split(maxsplit=1)[::-1] for line in (root / "inputs.sha256").read_text().splitlines())
    if not set(INPUT_FILES) <= files.keys():
        raise ValueError("Missing locked SN input")
    if any(digest(root / key) != value for key, value in files.items()):
        raise ValueError("SN prepared files changed")
    prepared = build_sn_prepared(root)
    ids = {"fit": sorted(prepared.lists.fit), "calibration": sorted(prepared.lists.calibration),
           "test": sorted(prepared.lists.main_test)}
    if tuple(map(len, ids.values())) != (1140, 1140, 5628):
        raise ValueError("Unexpected SN frozen population size")
    identity = prepared.identity.set_index("sample_id", verify_integrity=True)
    cases = {key: set(identity.loc[values, "case_id"]) for key, values in ids.items()}
    if cases["fit"] & cases["calibration"] or cases["test"] & (cases["fit"] | cases["calibration"]):
        raise ValueError("SN whole-case split overlap")
    prior = fit_availability(prepared, ids["fit"])
    inputs = temporal_inputs(prepared, 4, availability_prior=prior)
    if inputs["context"].shape[1:] != (4, 28) or inputs["observed"].shape[1:] != (12,):
        raise ValueError("SN input feature layout drift")
    for sample, history in inputs["history_ids"].items():
        flags = inputs["context"][inputs["identity"].index[inputs["identity"].sample_id.eq(sample)][0], :, -1]
        if int(flags.sum()) != len(history):
            raise ValueError("SN history-presence mismatch")
        if history:
            target = identity.loc[sample]
            context = identity.loc[history]
            if (not context.case_id.eq(target.case_id).all()
                    or not context.canonical_service_id.eq(target.canonical_service_id).all()
                    or set(target.window_start_ms - context.window_start_ms) != set(range(15000, 15000 * (len(history) + 1), 15000))):
                raise ValueError("SN history crosses case, service, or timeline boundary")
    return files, prepared, inputs, ids, prior


def train_arm(batch, prepared, inputs, ids, seed, arm, settings):
    output = OUTPUTS / f"{batch.name}-{arm}-s{seed}"
    output.mkdir()
    settings = dict(settings, seed=seed)
    write(output / "config.json", {"arm": arm, "context_windows": 4, "training": settings})
    torch.cuda.reset_peak_memory_stats()
    factory = (lambda: TrioPredictor("L3", seed)) if arm == "L3-Off" else None
    model, history = train_temporal(prepared, inputs, settings, model_factory=factory)
    torch.cuda.synchronize()
    train_peak = torch.cuda.max_memory_allocated()
    parameters = sum(parameter.numel() for parameter in model.parameters())
    if parameters != (7758 if arm == "L3-Off" else 6447):
        raise ValueError("SN training parameter mismatch")
    if arm == "L3-Off":
        if model.correction.steps != 3 or not any(
            parameter.grad is not None and torch.count_nonzero(parameter.grad).item()
            for parameter in model.correction.parameters()
        ):
            raise ValueError("L3 correction must receive gradients during joint training")
        deployment = model.export_backbone()
        check_ids = [inputs["ids"].index(value) for value in ids["calibration"][:128]]
        with torch.no_grad():
            tensors = [torch.as_tensor(inputs[key][check_ids], device=settings["device"])
                       for key in ("context", "prior_logits")]
            expected = model(*tensors, correction_mode="off")
            for actual, reference in zip(deployment(*tensors), expected):
                torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    else:
        deployment = model
    if sum(parameter.numel() for parameter in deployment.parameters()) != 6447:
        raise ValueError("SN deployment parameter mismatch")
    calibration = score_temporal(deployment, inputs, ids["calibration"])
    test = score_temporal(deployment, inputs, ids["test"])
    if set(calibration.sample_id) != set(ids["calibration"]) or set(test.sample_id) != set(ids["test"]):
        raise ValueError("SN scoring coverage drift")
    labels = prepared.labels.set_index("sample_id").label
    metrics = evaluate(test, calibration, labels, set(ids["test"]), set(ids["calibration"]))
    write(output / "ids.json", ids)
    write(output / "history.json", history)
    write(output / "history_ids.json", inputs["history_ids"])
    test.to_parquet(output / "scores.parquet", index=False)
    calibration.to_parquet(output / "calibration.parquet", index=False)
    torch.save(dict(model_state=model.state_dict(), deploy_state=deployment.state_dict(), settings=settings),
               output / "checkpoint.pt")
    hashes = {file.name: digest(file) for file in output.iterdir() if file.is_file()}
    write(output / "manifest.json", dict(status="passed", arm=arm, seed=seed, metrics=metrics,
          training_parameters=parameters, deployment_parameters=6447, training_peak_cuda_bytes=train_peak,
          optimizer_steps=math.ceil(len(ids["fit"]) / settings["batch_size"]) * settings["epochs"],
          batch_lock_sha256=digest(batch / "frozen.json"), hashes=hashes))
    return history, test


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-receipt", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if not args.smoke and read(args.smoke_receipt) != {"status": "passed", "accepted": 2}:
        raise ValueError("SN smoke gate not satisfied")
    files, prepared, inputs, ids, prior = open_input(args.prepared)
    config = read(CONFIG)
    if config["context_windows"] != 4 or config["training"]["hidden_dim"] != 32:
        raise ValueError("Expected frozen 4-window, 32-hidden A0 configuration")
    settings = dict(config["training"], device="cuda", paired_order=True)
    if args.smoke:
        settings["epochs"] = 1
    write(args.batch / "frozen.json", dict(settings=settings, inputs=files, provenance=prepared.provenance,
          lists_hash=prepared.lists.lists_hash, feature_order=inputs["feature_order"], prior=prior,
          proxy_positive_prevalence=float(prepared.labels.set_index("sample_id").loc[ids["test"], "label"].mean()),
          git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
          runtime=dict(torch=torch.__version__, cuda=torch.version.cuda, gpu=torch.cuda.get_device_name()),
          code_sha256={str(path.relative_to(ROOT)): digest(path) for path in (
              HERE / "run_sn.py", HERE / "q99.py", CONFIG,
              ROOT / "src/service/modeling/temporal.py", ROOT / "src/service/modeling/prior_trio.py",
              ROOT / "src/service/modeling/prior_lista.py", ROOT / "src/service/modeling/sn_adapter.py")}))
    count = 0
    for seed in SEEDS[:1] if args.smoke else SEEDS:
        base, scores = train_arm(args.batch.resolve(), prepared, inputs, ids, seed, "A0", settings)
        spar, _ = train_arm(args.batch.resolve(), prepared, inputs, ids, seed, "L3-Off", settings)
        for left, right in zip(base, spar, strict=True):
            for key in ("initial_backbone_sha256", "ordered_fit_ids_sha256"):
                if left[key] != right[key]:
                    raise ValueError(f"Unpaired SN trial: {seed}/{key}")
        if args.smoke:
            legacy, _ = train_temporal(prepared, inputs, dict(settings, seed=seed))
            replay = score_temporal(legacy, inputs, ids["test"])
            if not replay.sample_id.equals(scores.sample_id) or not np.array_equal(replay.score, scores.score):
                raise ValueError("SN A0 replay differs from existing trainer")
        count += 2
    write(args.batch / "receipt.json", dict(status="passed", accepted=count))


if __name__ == "__main__":
    main()
