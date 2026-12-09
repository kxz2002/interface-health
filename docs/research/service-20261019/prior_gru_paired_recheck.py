"""Independently check the published paired results from the saved window scores."""

import argparse
import json
import math
from fractions import Fraction
from pathlib import Path
from statistics import mean

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

SEEDS = ("1", "2", "42")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def parquet(path, columns):
    return pd.read_parquet(path, columns=["sample_id", *columns]).set_index(
        "sample_id", verify_integrity=True
    )


def check(actual, expected, scope):
    if isinstance(expected, float):
        matches = math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12)
    else:
        matches = actual == expected
    if not matches:
        raise ValueError(f"{scope}: {actual!r} != {expected!r}")


def verify(prepared, bundle, published):
    prepared_manifest = read_json(prepared / "manifest.json")
    lists = read_json(prepared / prepared_manifest["artifacts"]["sample_lists"]["path"])
    label_dir = bundle if (bundle / "labels.parquet").is_file() else bundle / "labels"
    labels = parquet(label_dir / "labels.parquet", ["case_id", "label", "label_source"])
    splits = parquet(label_dir / "splits.parquet", ["split"])
    eligibility = parquet(label_dir / "evaluation.parquet", ["evaluation_eligible"])
    eligible = labels.loc[eligibility.index[eligibility.evaluation_eligible]]
    main_ids = sorted(set(lists["common_main_test"]) & set(eligible.index))
    main = eligible.loc[main_ids]
    check(
        (len(main), int(main.label.eq(1).sum()), int(main.label.eq(0).sum())),
        (3141, 289, 2852),
        "v3 counts",
    )
    check(splits.loc[main.index, "split"].eq("test").all(), True, "test split")
    check(
        main.loc[main.label.eq(0), "label_source"].eq("normal_run_reference").all(),
        True,
        "test negatives",
    )
    cal_ids = sorted(lists["common_calibration"])
    check(labels.loc[cal_ids, "label"].eq(0).all(), True, "Normal calibration")
    check(splits.loc[cal_ids, "split"].eq("calibration").all(), True, "calibration split")
    metrics, cases = {}, {}
    for group, runs in published["runs"].items():
        metrics[group], cases[group] = {}, {}
        for seed in SEEDS:
            run = Path(runs[seed]["path"])
            scope = f"{group}/{seed}"
            calibration = parquet(run / "run/calibration_scores.parquet", ["score"])
            check(sorted(calibration.index), cal_ids, f"{scope} calibration IDs")
            q99 = float(np.percentile(calibration.score, 99, method="linear"))
            check(q99, read_json(run / "run/thresholds.json")["thresholds"]["0.99"], scope)
            scores = parquet(run / "run/scores.parquet", ["score"]).loc[main_ids, "score"]
            alert = scores.gt(q99)
            positives = main.label.eq(1)
            tp, fp = int((alert & positives).sum()), int((alert & ~positives).sum())
            pooled = dict(
                ap=float(average_precision_score(positives, scores)),
                auc=float(roc_auc_score(positives, scores)),
                q99=q99,
                tp=tp,
                fp=fp,
                recall=float(Fraction(tp, 289)),
                fpr=float(Fraction(fp, 2852)),
            )
            metrics[group][seed] = pooled
            reference = published["metrics"][group][seed]
            for key, value in pooled.items():
                check(value, reference["pooled"][key], f"{scope} {key}")
            rows = {}
            for case_id, candidates in eligible.groupby("case_id"):
                selected = main[main.case_id.eq(case_id)]
                raised = alert.loc[selected.index]
                row = dict(
                    eligible_rows=len(candidates),
                    scored_rows=len(selected),
                    positive_eligible=int(candidates.label.eq(1).sum()),
                    positive_count=int(selected.label.eq(1).sum()),
                    negative_count=int(selected.label.eq(0).sum()),
                    tp=int((raised & selected.label.eq(1)).sum()),
                    fp=int((raised & selected.label.eq(0)).sum()),
                )
                row["detected"] = row["tp"] > 0 if row["positive_count"] else None
                rows[case_id] = row
                for key, value in row.items():
                    check(value, reference["per_case"][case_id][key], f"{scope} {case_id} {key}")
            check(set(rows), set(reference["per_case"]), f"{scope} case scope")
            cases[group][seed] = rows

    decisions, comparisons = {}, {}
    for name, report in published["comparisons"].items():
        left, right = name.split("_vs_")
        deltas = {}
        for seed in SEEDS:
            deltas[seed] = {
                field: metrics[left][seed][field] - metrics[right][seed][field]
                for field in ("ap", "auc", "tp", "fp", "recall", "fpr")
            }
            for field, value in deltas[seed].items():
                check(value, report["per_seed"][seed][field], f"{name} {seed} {field}")
        avg = {field: mean(deltas[seed][field] for seed in SEEDS) for field in deltas[SEEDS[0]]}
        for field, value in avg.items():
            check(value, report["average"][field], f"{name} mean {field}")
        improves = sum(deltas[seed]["ap"] > 0 for seed in SEEDS)
        if right == "g":
            passed = (
                improves >= 2
                and avg["ap"] >= 0.005
                and avg["tp"] >= 0
                and Fraction(sum(delta["fp"] for delta in deltas.values()), 3 * 2852)
                <= Fraction(2, 1000)
            )
            gate = report["main_gate"]
        else:
            passed = improves >= 2 and avg["ap"] > 0
            gate = report["ordering_gate"]
        check(passed, gate["pass"], f"{name} decision")
        check(improves, gate["ap_positive_seed_count"], f"{name} positive seeds")
        decisions[name] = passed
        comparisons[name] = dict(
            per_seed=deltas,
            per_case={
                seed: {
                    case_id: cases[left][seed][case_id]["tp"] - cases[right][seed][case_id]["tp"]
                    for case_id in cases[left][seed]
                }
                for seed in SEEDS
            },
        )
    return dict(
        status="success",
        counts=[3141, 289, 2852],
        decisions=decisions,
        metrics=metrics,
        comparisons=comparisons,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("prepared", "bundle", "report", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.prepared, args.bundle, read_json(args.report))
    payload = json.dumps(result, allow_nan=False, indent=2, sort_keys=True)
    with args.output.open("x", encoding="utf-8") as handle:
        handle.write(payload + "\n")
