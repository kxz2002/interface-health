"""P0 误差分析：per-case 检出、分数分量分解、留一 case 敏感性与 bootstrap 功效。

只读 gpu-b 上的 run 产物，不训练。输出 JSON 与 markdown 摘要。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scripts.service_model import read_prepared  # noqa: E402

ARMS = ["a0", "b1", "b2", "c1", "c2", "c3"]
SEEDS = [1, 2, 42]
COMPONENTS = ["score", "value_loss", "availability_loss"]


def safe_ap(y: np.ndarray, s: np.ndarray) -> float:
    return float("nan") if y.min() == y.max() else float(average_precision_score(y, s))


def safe_auc(y: np.ndarray, s: np.ndarray) -> float:
    return float("nan") if y.min() == y.max() else float(roc_auc_score(y, s))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--runs-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()

    tables, prepared, _ = read_prepared(args.prepared)
    ids = set(prepared.lists.main_test)
    labels = tables.labels.loc[
        tables.labels.sample_id.isin(ids),
        ["sample_id", "label", "label_source"],
    ]

    result = {"cases": {}, "runs": {}, "bootstrap": {}}
    frames: dict[tuple[str, int], pd.DataFrame] = {}

    for arm in ARMS:
        for seed in SEEDS:
            run = args.runs_root / f"t9-{arm}-seed{seed}-20261208-a"
            scores = pd.read_parquet(
                run / "run/scores.parquet",
                columns=[
                    "sample_id",
                    "canonical_service_id",
                    "case_id",
                    "score",
                    "value_loss",
                    "availability_loss",
                ],
            )
            scores = scores[scores.sample_id.isin(ids)].merge(labels, on="sample_id", how="left")
            if scores.label.isna().any():
                raise ValueError(f"Unlabelled test windows in {run}")
            q99 = json.loads((run / "run/thresholds.json").read_text())["thresholds"]["0.99"]
            scores["alert"] = scores.score > q99
            frames[(arm, seed)] = scores

            per_case = {}
            for case, group in scores.groupby("case_id"):
                positive = int(group.label.sum())
                per_case[case] = dict(
                    windows=len(group),
                    positive=positive,
                    tp=int((group.label.eq(1) & group.alert).sum()),
                    fn=int((group.label.eq(1) & ~group.alert).sum()),
                    fp=int((group.label.eq(0) & group.alert).sum()),
                    recall=(
                        float(group.loc[group.label.eq(1), "alert"].mean()) if positive else None
                    ),
                    alert_rate=float(group.alert.mean()),
                )
            result["runs"][f"{arm}-{seed}"] = dict(
                ap=safe_ap(scores.label.to_numpy(), scores.score.to_numpy()),
                auroc=safe_auc(scores.label.to_numpy(), scores.score.to_numpy()),
                q99=q99,
                components={
                    name: dict(
                        ap=safe_ap(scores.label.to_numpy(), scores[name].to_numpy()),
                        auroc=safe_auc(scores.label.to_numpy(), scores[name].to_numpy()),
                    )
                    for name in COMPONENTS
                },
                per_case=per_case,
            )
            if arm == "a0" and seed == 1:
                result["cases"] = per_case

    # 留一异常 case：对每个 seed 重算 AP，看单个 case 对总分的支配程度
    for arm in ARMS:
        for seed in SEEDS:
            frame = frames[(arm, seed)]
            anomaly_cases = sorted(c for c, g in frame.groupby("case_id") if g.label.sum() > 0)
            full = safe_ap(frame.label.to_numpy(), frame.score.to_numpy())
            result["runs"][f"{arm}-{seed}"]["leave_one_case_out"] = {
                case: safe_ap(
                    frame.loc[frame.case_id.ne(case), "label"].to_numpy(),
                    frame.loc[frame.case_id.ne(case), "score"].to_numpy(),
                )
                - full
                for case in anomaly_cases
            }

    # 配对 bootstrap：按 case 分层、窗内重采样，同一索引同时用于 A0 与对照臂
    rng = np.random.default_rng(20261209)
    for arm in ARMS[1:]:
        deltas = []
        for seed in SEEDS:
            base = frames[("a0", seed)]
            other = frames[(arm, seed)]
            groups = [g.index.to_numpy() for _, g in base.groupby("case_id")]
            observed = safe_ap(other.label.to_numpy(), other.score.to_numpy()) - safe_ap(
                base.label.to_numpy(), base.score.to_numpy()
            )
            draws = []
            for _ in range(args.bootstrap):
                picked = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
                b = base.loc[picked]
                o = other.loc[picked]
                draws.append(
                    safe_ap(o.label.to_numpy(), o.score.to_numpy())
                    - safe_ap(b.label.to_numpy(), b.score.to_numpy())
                )
            draws = np.asarray(draws, dtype=float)
            deltas.append(
                dict(
                    seed=seed,
                    observed=observed,
                    sd=float(np.nanstd(draws)),
                    lo=float(np.nanpercentile(draws, 2.5)),
                    hi=float(np.nanpercentile(draws, 97.5)),
                    excludes_zero=bool(
                        np.nanpercentile(draws, 2.5) > 0 or np.nanpercentile(draws, 97.5) < 0
                    ),
                )
            )
        result["bootstrap"][arm] = deltas

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=1, default=float, ensure_ascii=False))

    print("== per-case（A0 seed1，q99）")
    for case, row in result["cases"].items():
        print(
            f"{case[:52]:52} win {row['windows']:4} pos {row['positive']:3} "
            f"recall {row['recall'] if row['recall'] is None else round(row['recall'], 3)} "
            f"fp {row['fp']:4}"
        )
    print("\n== 分数分量（三 seed 均值 AP / AUROC）")
    for arm in ARMS:
        cells = []
        for name in COMPONENTS:
            aps = [result["runs"][f"{arm}-{s}"]["components"][name]["ap"] for s in SEEDS]
            aucs = [result["runs"][f"{arm}-{s}"]["components"][name]["auroc"] for s in SEEDS]
            cells.append(f"{name} {np.nanmean(aps):.4f}/{np.nanmean(aucs):.4f}")
        print(f"{arm}: " + "  ".join(cells))
    print("\n== 留一异常 case 的 dAP（三 seed 均值）")
    anomaly = [c for c in result["cases"] if result["cases"][c]["positive"]]
    for case in anomaly:
        values = [
            result["runs"][f"{arm}-{s}"]["leave_one_case_out"][case] for arm in ARMS for s in SEEDS
        ]
        print(f"{case[:52]:52} {np.mean(values):+.4f}")
    print("\n== 配对 bootstrap（case 分层窗内重采样）")
    for arm, rows in result["bootstrap"].items():
        desc = "  ".join(
            f"s{r['seed']} d{r['observed']:+.4f} CI[{r['lo']:+.4f},{r['hi']:+.4f}]"
            f"{'*' if r['excludes_zero'] else ''}"
            for r in rows
        )
        print(f"{arm}: {desc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
