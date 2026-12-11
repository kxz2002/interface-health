"""Aggregate the three-seed resid-quantile C1/D1 runs into resid_quantile_summary.json.

Gate thresholds mirror spec 5.4 and are frozen; do not tune them after seeing results.
Path P / Q logic is reused from service_resid_q90_summary so that criterion 1 is
evaluated by exactly the same code as the B gate.
"""

import argparse
import json
import logging
from pathlib import Path

from service_resid_q90_summary import SEEDS, _load, gate_p, gate_q, load_seed, paired_deltas

logger = logging.getLogger(__name__)

FALSE_ALARM_RATIO_MAX = 1.25
D_VS_B_AP_MEAN_MIN = 0.005
ARMS = ("A0", "B1", "C1", "D1")


def _same_metrics(left: dict, right: dict, label: str) -> None:
    for arm in ARMS:
        if left[arm] != right[arm]:
            raise ValueError(f"{label}: arm {arm} differs between the compared runs")


def load_paired(root: Path, b_root: Path, tag: str) -> dict:
    seeds = {}
    for seed in SEEDS:
        d_run = root / f"resid-quantile-d-seed{seed}-{tag}" / "run"
        c_run = root / f"resid-quantile-c-seed{seed}-{tag}" / "run"
        b_run = b_root / f"resid-q90-seed{seed}-{tag}" / "run"
        data = load_seed(d_run)
        c_headline = _load(c_run / "headline_metrics.json")
        _same_metrics(data["headline"], c_headline, f"seed{seed} C-dir vs D-dir")
        b_headline = _load(b_run / "headline_metrics.json")
        for arm in ("A0", "B1"):
            if data["headline"][arm] != b_headline[arm]:
                raise ValueError(f"seed{seed}: {arm} differs from the B run {b_run}")
        data["c_diagnostics"] = _load(c_run / "diagnostics.json")
        seeds[seed] = data
    return seeds


def pair_table(seeds: dict, new: str, ref: str) -> dict:
    rows = {}
    for seed, data in seeds.items():
        n, r = data["headline"][new], data["headline"][ref]
        rows[seed] = {
            "d_ap": n["ap"] - r["ap"],
            "d_auroc": n["auroc"] - r["auroc"],
            "q99_recall": n["q99_recall"],
            "ref_q99_recall": r["q99_recall"],
            "q99_false_alarms": n["q99_false_alarms"],
            "ref_q99_false_alarms": r["q99_false_alarms"],
        }
    return rows


def criterion_2(seeds: dict) -> dict:
    rows = pair_table(seeds, "D1", "B1")
    d_ap = [r["d_ap"] for r in rows.values()]
    checks = {
        "ap_all_positive": all(x > 0 for x in d_ap),
        "ap_mean_ge_0.005": sum(d_ap) / len(d_ap) >= D_VS_B_AP_MEAN_MIN,
        "false_alarm_le_1.25x_a0": all(
            s["headline"]["D1"]["q99_false_alarms"]
            <= FALSE_ALARM_RATIO_MAX * s["headline"]["A0"]["q99_false_alarms"]
            for s in seeds.values()
        ),
    }
    return {
        "per_seed": rows,
        "checks": checks,
        "passed": all(checks.values()),
        "ap_mean": sum(d_ap) / len(d_ap),
    }


def criterion_3(seeds: dict) -> dict:
    rows = pair_table(seeds, "D1", "C1")
    d_ap = [r["d_ap"] for r in rows.values()]
    return {"per_seed": rows, "passed": all(x > 0 for x in d_ap), "ap_mean": sum(d_ap) / len(d_ap)}


def outcome(c1: bool, c2: bool, c3: bool) -> str:
    if c1 and c2 and c3:
        return "all_pass"
    if c1 and not c2:
        return "B_approx_D_static_reference_sufficient"
    if c1 and c2 and not c3:
        return "gain_may_be_capacity_not_current_window"
    if not c1:
        return "D_no_gain_over_A0"
    raise ValueError("unreachable outcome combination")


def summarize(root: Path, b_root: Path, tag: str) -> dict:
    seeds = load_paired(root, b_root, tag)
    summary = {"variant": "D1/C1 (only B1 passed G_B)"}
    for arm in ("C1", "D1"):
        rows = paired_deltas(seeds, arm)
        p, q = gate_p(rows), gate_q(rows)
        summary[f"{arm}_vs_A0"] = {
            "per_seed": rows,
            "path_P": p,
            "path_Q": q,
            "passed": p["passed"] or q["passed"],
        }
    c1 = summary["D1_vs_A0"]["passed"]
    c2 = criterion_2(seeds)
    c3 = criterion_3(seeds)
    summary["criterion_1_vs_A0"] = c1
    summary["criterion_2_vs_B"] = c2
    summary["criterion_3_vs_C"] = c3
    summary["outcome"] = outcome(c1, c2["passed"], c3["passed"])
    summary["diagnostics"] = {
        str(s): {"D": d["diagnostics"], "C": d["c_diagnostics"]} for s, d in seeds.items()
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--b-run-root", type=Path, required=True)
    parser.add_argument("--tag", default="20261210-a")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    if args.out.exists():
        raise FileExistsError(f"refusing to overwrite {args.out}")
    summary = summarize(args.run_root, args.b_run_root, args.tag)
    args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    logger.info("wrote %s; outcome=%s", args.out, summary["outcome"])


if __name__ == "__main__":
    main()
