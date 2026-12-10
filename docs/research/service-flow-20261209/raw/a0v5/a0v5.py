"""Post-hoc re-scoring check: A0-V0 vs A0-V5, and PAF/PAF-G V5 under the same rule.

Read-only: only reads published per-sample score parquets + prepared labels.
No model inference, no training, no config/spec change, no GPU.
Variant list fixed before any result was seen: A0-V0 (published score) and A0-V5.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

REPO = Path("/home/u2024110110/Code/Repos/interface-health-runs/paf-7419d1e")
sys.path.insert(0, str(REPO))
from scripts.service_model import read_prepared  # noqa: E402

PREPARED = Path(
    "/home/u2024110110/Code/Repos/interface-health/outputs/service/"
    "model-task9-prepared-20261208-v3-refilter"
)
RUNS = REPO / "outputs/service"
OUT = Path(sys.argv[1])
ARMS = {"a0": "paf-a0", "paf_g": "paf-paf_g", "paf": "paf-paf"}
SEEDS = [1, 2, 42]
Q99 = 0.99
# term pairs per arm: (binary/availability term, numeric/value term)
TERMS = {
    "a0": ("availability_loss", "value_loss"),
    "paf_g": ("nll_binary", "nll_numeric"),
    "paf": ("nll_binary", "nll_numeric"),
}


def metrics(y, s, thr):
    """Same shape as raw/probe/probe_variants.py:metrics (strict-greater alerts)."""
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    alert = s > thr
    pos = y == 1
    neg = y == 0
    tp = int((pos & alert).sum())
    fp = int((neg & alert).sum())
    fn = int((pos & ~alert).sum())
    return dict(
        threshold=float(thr),
        ap=float(average_precision_score(y, s)),
        auroc=float(roc_auc_score(y, s)),
        q99_recall=float(tp / max(1, tp + fn)),
        q99_fp=fp,
        q99_tp=tp,
        q99_fn=fn,
        positive=int(pos.sum()),
        negative=int(neg.sum()),
    )


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    tables, prepared, _ = read_prepared(PREPARED)
    main_ids = set(prepared.lists.main_test)
    cal_ids = set(prepared.lists.calibration)
    labels = tables.labels.loc[
        tables.labels.sample_id.isin(main_ids), ["sample_id", "label", "label_source"]
    ]

    result = dict(
        meta=dict(
            repo=str(REPO),
            prepared=str(PREPARED),
            lists_hash=prepared.lists.lists_hash,
            evaluation_version=tables.versions.get("evaluation_version"),
            quantile=Q99,
            comparison="strict_greater",
            quantile_method="linear",
            std_ddof=0,
            note=(
                "post-hoc descriptive re-scoring of published per-sample score parquets; "
                "no inference, no retraining; calibration mean/std estimated on calibration "
                "Normal only (no fault or test labels used)"
            ),
            variants_fixed_before_results=["A0-V0", "A0-V5"],
        ),
        scope=dict(main_test=len(main_ids), calibration=len(cal_ids)),
        runs={},
    )

    for arm, prefix in ARMS.items():
        for seed in SEEDS:
            run = RUNS / f"{prefix}-seed{seed}-20261209-a"
            test = pd.read_parquet(run / "run/scores.parquet")
            cal = pd.read_parquet(run / "run/calibration_scores.parquet")
            report = json.loads((run / "evaluation/report.json").read_text())
            thr_pub = json.loads((run / "run/thresholds.json").read_text())["thresholds"]["0.99"]

            if set(cal.sample_id) != cal_ids:
                raise ValueError(f"calibration IDs mismatch for {run.name}")
            if not cal.label.eq(0).all() or not cal.split.eq("calibration").all():
                raise ValueError(f"calibration rows are not known-normal for {run.name}")
            if cal.sample_id.duplicated().any() or test.sample_id.duplicated().any():
                raise ValueError(f"duplicate sample IDs in {run.name}")

            test = test[test.sample_id.isin(main_ids)].merge(labels, on="sample_id", how="left")
            if test.label.isna().any():
                raise ValueError(f"unlabelled main windows in {run.name}")
            test = test.sort_values("sample_id").reset_index(drop=True)
            cal = cal.sort_values("sample_id").reset_index(drop=True)

            t_bin, t_num = TERMS[arm]
            score_test = test.score.to_numpy(float)
            score_cal = cal.score.to_numpy(float)
            sum_diff = np.abs(score_test - (test[t_bin] + test[t_num]).to_numpy(float))
            rel_diff = sum_diff / np.maximum(1e-9, np.abs(score_test))
            cal_sum_diff = np.abs(score_cal - (cal[t_bin] + cal[t_num]).to_numpy(float))

            y = test.label.to_numpy(int)
            c_bin = cal[t_bin].to_numpy(float)
            c_num = cal[t_num].to_numpy(float)
            t_bin_v = test[t_bin].to_numpy(float)
            t_num_v = test[t_num].to_numpy(float)

            bin_mu, bin_sd = float(c_bin.mean()), float(c_bin.std())
            num_mu, num_sd = float(c_num.mean()), float(c_num.std())

            variants = {}
            # V0: published score, threshold = q99 of published calibration score
            thr_v0 = float(np.quantile(score_cal, Q99, method="linear"))
            variants["V0"] = metrics(y, score_test, thr_v0)
            # V5: z_cal(binary) + z_cal(numeric); stats from calibration Normal only
            cal_v5 = (c_bin - bin_mu) / bin_sd + (c_num - num_mu) / num_sd
            test_v5 = (t_bin_v - bin_mu) / bin_sd + (t_num_v - num_mu) / num_sd
            thr_v5 = float(np.quantile(cal_v5, Q99, method="linear"))
            variants["V5"] = metrics(y, test_v5, thr_v5)

            # single-term diagnostics on the published parquet (labels used only for metrics)
            single = {}
            for name, col, mu, sd in [
                (t_bin, t_bin_v, bin_mu, bin_sd),
                (t_num, t_num_v, num_mu, num_sd),
            ]:
                single[name] = dict(
                    cal_mean=mu,
                    cal_std=sd,
                    cal_q99=float(np.quantile(cal[name].to_numpy(float), Q99, method="linear")),
                    test_mean_normal=float(col[y == 0].mean()),
                    test_mean_anomaly=float(col[y == 1].mean()),
                    auroc=float(roc_auc_score(y, col)),
                    ap=float(average_precision_score(y, col)),
                )

            v0_check = dict(
                ap_report=float(report["main"]["ap"]),
                auroc_report=float(report["main"]["auroc"]),
                recall_report=float(report["main"]["classification"]["0.99"]["recall"]),
                fp_report=int(report["main"]["classification"]["0.99"]["fp"]),
                tp_report=int(report["main"]["classification"]["0.99"]["tp"]),
                threshold_report=float(thr_pub),
                ap_diff=float(abs(variants["V0"]["ap"] - report["main"]["ap"])),
                auroc_diff=float(abs(variants["V0"]["auroc"] - report["main"]["auroc"])),
                recall_diff=float(
                    abs(
                        variants["V0"]["q99_recall"]
                        - report["main"]["classification"]["0.99"]["recall"]
                    )
                ),
                fp_diff=int(
                    abs(variants["V0"]["q99_fp"] - report["main"]["classification"]["0.99"]["fp"])
                ),
                threshold_diff=float(abs(variants["V0"]["threshold"] - thr_pub)),
            )

            result["runs"][f"{arm}-{seed}"] = dict(
                run_id=run.name,
                n_test=int(len(test)),
                n_calibration=int(len(cal)),
                positive=int((y == 1).sum()),
                negative=int((y == 0).sum()),
                terms=[t_bin, t_num],
                score_equals_term_sum=dict(
                    test_max_abs_diff=float(sum_diff.max()),
                    test_max_rel_diff=float(rel_diff.max()),
                    calibration_max_abs_diff=float(cal_sum_diff.max()),
                ),
                calibration_stats=dict(
                    binary_term=dict(name=t_bin, mean=bin_mu, std=bin_sd),
                    numeric_term=dict(name=t_num, mean=num_mu, std=num_sd),
                    numeric_over_binary_std_ratio=float(num_sd / bin_sd),
                ),
                single_term=single,
                variants=variants,
                v0_check=v0_check,
            )
            print(
                arm,
                seed,
                "V0 ap",
                round(variants["V0"]["ap"], 6),
                "V5 ap",
                round(variants["V5"]["ap"], 6),
                "V0 auroc",
                round(variants["V0"]["auroc"], 6),
                "V5 auroc",
                round(variants["V5"]["auroc"], 6),
                flush=True,
            )

    result["scope"]["positive"] = next(iter(result["runs"].values()))["positive"]
    result["scope"]["negative"] = next(iter(result["runs"].values()))["negative"]

    agg = {}
    for arm in ARMS:
        rows = [result["runs"][f"{arm}-{s}"] for s in SEEDS]
        agg[arm] = {}
        for variant in ("V0", "V5"):
            entry = {}
            for key in ("ap", "auroc", "q99_recall", "q99_fp"):
                values = [r["variants"][variant][key] for r in rows]
                entry[key] = dict(
                    per_seed=values,
                    mean=float(np.mean(values)),
                    stdev=float(np.std(values, ddof=1)),
                )
            agg[arm][variant] = entry
    result["aggregate"] = agg

    v5_vs_v0 = {}
    for arm in ARMS:
        rows = []
        for s in SEEDS:
            r = result["runs"][f"{arm}-{s}"]
            v0, v5 = r["variants"]["V0"], r["variants"]["V5"]
            rows.append(
                dict(
                    seed=s,
                    d_ap=float(v5["ap"] - v0["ap"]),
                    d_auroc=float(v5["auroc"] - v0["auroc"]),
                    d_recall=float(v5["q99_recall"] - v0["q99_recall"]),
                    d_fp=int(v5["q99_fp"] - v0["q99_fp"]),
                )
            )
        v5_vs_v0[arm] = dict(
            per_seed=rows,
            mean=dict(
                d_ap=float(np.mean([r["d_ap"] for r in rows])),
                d_auroc=float(np.mean([r["d_auroc"] for r in rows])),
                d_recall=float(np.mean([r["d_recall"] for r in rows])),
                d_fp=float(np.mean([r["d_fp"] for r in rows])),
            ),
        )
    result["v5_minus_v0"] = v5_vs_v0

    paired = {}
    for variant in ("V0", "V5"):
        for arm in ("paf_g", "paf"):
            rows = []
            for s in SEEDS:
                a = result["runs"][f"{arm}-{s}"]["variants"][variant]
                b = result["runs"][f"a0-{s}"]["variants"][variant]
                rows.append(
                    dict(
                        seed=s,
                        d_ap=float(a["ap"] - b["ap"]),
                        d_auroc=float(a["auroc"] - b["auroc"]),
                        d_recall=float(a["q99_recall"] - b["q99_recall"]),
                        d_fp=int(a["q99_fp"] - b["q99_fp"]),
                    )
                )
            paired[f"{arm}|{variant}"] = dict(
                per_seed=rows,
                mean_d_ap=float(np.mean([r["d_ap"] for r in rows])),
                min_d_ap=float(np.min([r["d_ap"] for r in rows])),
                mean_d_auroc=float(np.mean([r["d_auroc"] for r in rows])),
                min_d_auroc=float(np.min([r["d_auroc"] for r in rows])),
                mean_d_recall=float(np.mean([r["d_recall"] for r in rows])),
                mean_d_fp=float(np.mean([r["d_fp"] for r in rows])),
            )
    result["paired_vs_a0"] = paired

    (OUT / "a0v5.json").write_text(json.dumps(result, indent=1, ensure_ascii=False))
    print("wrote", OUT / "a0v5.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
