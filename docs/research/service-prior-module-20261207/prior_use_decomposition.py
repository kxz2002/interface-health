import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

BASE = "outputs/service/temporal-multiseed-a7e7794-gru-seed{s}-20261023-a"
Q = "0.99"
TERMS = ["score", "value_loss", "availability_loss"]


def load(seed):
    root = BASE.format(s=seed)
    report = json.load(open(root + "/evaluation/report.json"))
    scores = pd.read_parquet(root + "/run/scores.parquet")
    if not np.allclose(scores.score, scores.value_loss + scores.availability_loss):
        raise ValueError("score != value_loss + availability_loss")
    label, case_of = {}, {}
    for case, entry in report["main"]["by_case"].items():
        counts = entry["classification"][Q]
        if counts["positive_count"] and counts["negative_count"]:
            raise ValueError("mixed case " + case)
        for sid in entry["sample_ids"]:
            label[sid] = int(counts["positive_count"] > 0)
            case_of[sid] = case
    frame = scores[scores.sample_id.isin(label)].copy()
    frame["y"] = frame.sample_id.map(label)
    frame["case"] = frame.sample_id.map(case_of)
    return frame


def metrics(frame):
    return {
        t: (roc_auc_score(frame.y, frame[t]), average_precision_score(frame.y, frame[t]))
        for t in TERMS
    }


frames = {s: load(s) for s in (1, 2, 42)}
f1 = frames[1]
print("=== case 构成（seed1）===")
summary = f1.groupby("case").y.agg(["size", "max"]).rename(columns={"max": "is_pos"})
print(summary.to_string())
print("positives", int(f1.y.sum()), "negatives", int((1 - f1.y).sum()))

for name, drop in [
    ("v2 全部 case", lambda c: False),
    ("v3 去掉 POOL/DNSFAIL 正窗", lambda c: ("POOL" in c.upper() or "DNS" in c.upper())),
]:
    print("\n===", name, "===")
    acc = {t: [] for t in TERMS}
    for seed, frame in frames.items():
        keep = frame[~(frame.case.map(drop) & (frame.y == 1))]
        m = metrics(keep)
        print(
            f"seed{seed} n={len(keep)} pos={int(keep.y.sum())}",
            {t: f"{m[t][0]:.4f}/{m[t][1]:.4f}" for t in TERMS},
        )
        for t in TERMS:
            acc[t].append(m[t])
    print(
        "三 seed 均值 AUROC/AP",
        {
            t: f"{np.mean([a for a, _ in acc[t]]):.4f}/{np.mean([b for _, b in acc[t]]):.4f}"
            for t in TERMS
        },
    )

print("\n=== 各项均值：负窗 vs 正窗（seed1，v2）===")
print(f1.groupby("y")[TERMS].mean().to_string())
neg = f1[f1.y == 0]
print(
    "负窗 availability_loss 分位数",
    neg.availability_loss.quantile([0.5, 0.9, 0.99, 0.999]).round(4).to_dict(),
)
print("负窗 value_loss 分位数", neg.value_loss.quantile([0.5, 0.9, 0.99, 0.999]).round(4).to_dict())
print(
    "正窗 availability_loss > 负窗 q99 的比例",
    float((f1[f1.y == 1].availability_loss > neg.availability_loss.quantile(0.99)).mean()),
)
print(
    "正窗 value_loss > 负窗 q99 的比例",
    float((f1[f1.y == 1].value_loss > neg.value_loss.quantile(0.99)).mean()),
)
