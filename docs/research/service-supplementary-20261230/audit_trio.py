"""Recompute supplementary trio metrics from immutable score and training artifacts."""

import argparse
from pathlib import Path
from statistics import mean, stdev

import pandas as pd

from q99 import evaluate
from run_tt import digest, read, write


SEEDS = (7, 13, 23, 37, 73)
ARMS = ("A0", "L1-Off", "L3-Off", "A-Off", "A-Single-Off")
METRICS = ("auroc", "ap", "precision", "recall", "f1")
CONTRASTS = (("A0", "L1-Off"), ("L1-Off", "L3-Off"), ("A0", "L3-Off"),
             ("A-Off", "L3-Off"), ("A-Single-Off", "L3-Off"))


def summarize(values):
    defined = [value for value in values if value is not None]
    return dict(mean=mean(defined) if defined else None, sd=stdev(defined) if len(defined) > 1 else None,
                n=len(defined), values=values)


def collect(trio):
    protocol = read(trio / "protocol.json")
    calibration_ids = set(protocol["calibration_ids"])
    result = {}
    reference = None
    for seed in SEEDS:
        result[str(seed)] = {}
        for arm in ARMS:
            folder = trio / str(seed) / arm
            record = read(folder / "record.json")
            source = record["checkpoint"]
            checkpoint, manifest = map(Path, (source["checkpoint"], source["manifest"]))
            for path, kind in ((checkpoint, "checkpoint"), (manifest, "manifest")):
                if digest(path) != source[f"{kind}_sha256"]:
                    raise ValueError(f"Trio {kind} bytes changed: {path}")
            main = pd.read_parquet(folder / "main.parquet")
            if main.sample_id.duplicated().any():
                raise ValueError(f"Duplicate evaluation ID: {folder}")
            columns = ["case_id", "canonical_service_id", "window_start_ms", "label", "label_source", "scored"]
            identity = main.set_index("sample_id")[columns].sort_index()
            if reference is None:
                reference = identity
            else:
                pd.testing.assert_frame_equal(identity, reference)
            cal = pd.read_parquet(folder / "calibration.parquet")
            if set(cal.sample_id) != calibration_ids:
                raise ValueError(f"Calibration membership drift: {folder}")
            scored = main.loc[main.scored]
            labels = pd.concat([scored.set_index("sample_id").label, pd.Series(0, index=cal.sample_id)])
            metrics = evaluate(scored, cal, labels, set(scored.sample_id), calibration_ids)
            pooled = record["main"]["pooled"]
            for key, expected in (("q99", record["q99"]), ("recall", pooled["q99_recall"]),
                                  *((key, pooled[key]) for key in ("auroc", "ap", "tp", "fp"))):
                if metrics[key] != expected:
                    raise ValueError(f"Metric drift {key}: {folder}")
            coverage = {}
            for case, group in main.loc[main.label.eq(1)].groupby("case_id"):
                hits = group.loc[group.scored].score.gt(metrics["q99"]).sum()
                denominator = int(group.scored.sum())
                coverage[case] = dict(eligible=len(group), scored=denominator, detected=int(hits),
                                      recall=float(hits / denominator) if denominator else None)
            cost = record["inference_cost"]
            efficiency = None
            if arm in {"L3-Off", "A-Off", "A-Single-Off"}:
                if (record["training_parameters"], record["inference_parameters"], record["export_checked"]) != (7758, 6447, True):
                    raise ValueError(f"Parameter/exports mismatch: {folder}")
                if cost["status"] != "measured" or (cost["batch_size"], cost["warmup"], cost["repetitions"]) != (256, 20, 100):
                    raise ValueError(f"Inference timing policy differs: {folder}")
                history = read(manifest.parent / "run/training_history.json")
                config = read(manifest.parent / "run/config.json")
                if history[-1]["epoch"] != config["training"]["epochs"]:
                    raise ValueError(f"Training timing lacks final epoch: {folder}")
                efficiency = dict(inference=cost, training_elapsed_seconds=history[-1]["elapsed_seconds"],
                                  training_time_scope="historical training loop with diagnostics; not an isolated kernel benchmark",
                                  training_peak_cuda_bytes=None, training_history_sha256=digest(manifest.parent / "run/training_history.json"),
                                  training_parameters=7758, inference_parameters=6447)
            result[str(seed)][arm] = dict(metrics=metrics, positive_coverage=coverage, checkpoint=source,
                                          efficiency=efficiency, main_sha256=digest(folder / "main.parquet"),
                                          calibration_sha256=digest(folder / "calibration.parquet"))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trio", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    records = collect(args.trio)
    summary = {arm: {key: summarize([records[str(seed)][arm]["metrics"][key] for seed in SEEDS])
                     for key in METRICS} for arm in ARMS}
    contrasts = {}
    for left, right in CONTRASTS:
        contrasts[f"{right} minus {left}"] = {}
        for key in METRICS:
            pairs = [(records[str(seed)][left]["metrics"][key], records[str(seed)][right]["metrics"][key])
                     for seed in SEEDS]
            contrasts[f"{right} minus {left}"][key] = summarize([
                b - a if a is not None and b is not None else None for a, b in pairs
            ])
    cases = sorted({case for arms in records.values() for arm in ("A0", "L3-Off")
                    for case in arms[arm]["positive_coverage"]})
    recall = {case: {arm: summarize([records[str(seed)][arm]["positive_coverage"][case]["recall"]
                                    for seed in SEEDS]) for arm in ("A0", "L3-Off")} for case in cases}
    write(args.output, dict(seeds=SEEDS, records=records, summary=summary, contrasts=contrasts,
                            case_recall=recall, protocol_sha256=digest(args.trio / "protocol.json")))


if __name__ == "__main__":
    main()
