"""Aggregate the three-seed resid-q90 B runs into resid_q90_summary.json.

Gate thresholds mirror spec §4 and are frozen; do not tune them after seeing results.
"""

import argparse
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

SEEDS = (1, 2, 42)
VARIANTS = ("B1", "B2")
PRESERVE_CASES = ("CPU_preserve", "DISKIO_preserve")
FALSE_ALARM_RATIO_MAX = 1.25
P_AP_MEAN_MIN = 0.01
P_AUROC_EACH_MIN = -0.003
P_AUROC_MEAN_MIN = 0.0
Q_AP_MEAN_DROP_MAX = 0.01
Q_AUROC_MEAN_DROP_MAX = 0.003
Q_AP_SEED_DROP_MAX = 0.02


def _load(path: Path) -> dict:
    try:
        with path.open() as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        logger.error("cannot read %s: %s", path, exc)
        raise


def preserve_recalls(per_case: dict, method: str) -> dict:
    # Case ids carry a timestamp suffix, so match on the stable case-type token.
    recalls = {}
    for name in PRESERVE_CASES:
        matched = [v for k, v in per_case[method].items() if name in k]
        if len(matched) != 1:
            raise ValueError(f"{method}: expected exactly one {name} case, got {len(matched)}")
        recalls[name] = matched[0]["recall"]
    return recalls


def load_seed(run_dir: Path) -> dict:
    return {
        "headline": _load(run_dir / "headline_metrics.json"),
        "per_case": _load(run_dir / "per_case_q99.json"),
        "diagnostics": _load(run_dir / "diagnostics.json"),
    }


def paired_deltas(seeds: dict, variant: str) -> dict:
    rows = {}
    for seed, data in seeds.items():
        a0, b = data["headline"]["A0"], data["headline"][variant]
        a0_pre = preserve_recalls(data["per_case"], "A0")
        b_pre = preserve_recalls(data["per_case"], variant)
        rows[seed] = {
            "d_ap": b["ap"] - a0["ap"],
            "d_auroc": b["auroc"] - a0["auroc"],
            "q99_recall": b["q99_recall"],
            "a0_q99_recall": a0["q99_recall"],
            "q99_false_alarms": b["q99_false_alarms"],
            "a0_q99_false_alarms": a0["q99_false_alarms"],
            "false_alarm_ok": b["q99_false_alarms"]
            <= FALSE_ALARM_RATIO_MAX * a0["q99_false_alarms"],
            "preserve_recall": b_pre,
            "a0_preserve_recall": a0_pre,
        }
    return rows


def gate_p(rows: dict) -> dict:
    d_ap = [r["d_ap"] for r in rows.values()]
    d_au = [r["d_auroc"] for r in rows.values()]
    checks = {
        "ap_all_positive": all(x > 0 for x in d_ap),
        "ap_mean_ge_0.01": sum(d_ap) / len(d_ap) >= P_AP_MEAN_MIN,
        "auroc_each_ge_-0.003": all(x >= P_AUROC_EACH_MIN for x in d_au),
        "auroc_mean_ge_0": sum(d_au) / len(d_au) >= P_AUROC_MEAN_MIN,
        "false_alarm_le_1.25x": all(r["false_alarm_ok"] for r in rows.values()),
    }
    return {
        "checks": checks,
        "passed": all(checks.values()),
        "ap_mean": sum(d_ap) / len(d_ap),
        "auroc_mean": sum(d_au) / len(d_au),
    }


def gate_q(rows: dict) -> dict:
    d_ap = [r["d_ap"] for r in rows.values()]
    d_au = [r["d_auroc"] for r in rows.values()]
    recall_higher = all(
        r["preserve_recall"][c] > r["a0_preserve_recall"][c]
        for r in rows.values()
        for c in PRESERVE_CASES
    )
    checks = {
        "preserve_recall_higher_all_seeds": recall_higher,
        "false_alarm_le_1.25x": all(r["false_alarm_ok"] for r in rows.values()),
        "ap_mean_drop_le_0.01": -sum(d_ap) / len(d_ap) <= Q_AP_MEAN_DROP_MAX,
        "auroc_mean_drop_le_0.003": -sum(d_au) / len(d_au) <= Q_AUROC_MEAN_DROP_MAX,
        "no_seed_ap_drop_gt_0.02": all(-x <= Q_AP_SEED_DROP_MAX for x in d_ap),
    }
    return {"checks": checks, "passed": all(checks.values())}


def summarize(run_root: Path, tag: str) -> dict:
    seeds = {s: load_seed(run_root / f"resid-q90-seed{s}-{tag}" / "run") for s in SEEDS}
    variants = {}
    for v in VARIANTS:
        rows = paired_deltas(seeds, v)
        p, q = gate_p(rows), gate_q(rows)
        variants[v] = {
            "per_seed": rows,
            "path_P": p,
            "path_Q": q,
            "passed": p["passed"] or q["passed"],
        }
    passed = [v for v, x in variants.items() if x["passed"]]
    return {
        "variants": variants,
        "G_B_passed": bool(passed),
        "variants_for_C_D": passed,
        "diagnostics": {str(s): d["diagnostics"] for s, d in seeds.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--tag", default="20261210-a")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    summary = summarize(args.run_root, args.tag)
    args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    logger.info(
        "wrote %s; G_B_passed=%s variants=%s",
        args.out,
        summary["G_B_passed"],
        summary["variants_for_C_D"],
    )


if __name__ == "__main__":
    main()
