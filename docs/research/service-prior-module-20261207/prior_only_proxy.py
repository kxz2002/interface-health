import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

MASKS = "outputs/service/preparation-exploratory-20261020-task4/tt/eligibility_masks.parquet"
BASE = "outputs/service/temporal-multiseed-a7e7794-gru-seed{s}-20261023-a"
Q = "0.99"
PAT = np.arange(8)

m = pd.read_parquet(MASKS).set_index("sample_id")
m["pattern"] = (
    m.resource_valid.astype(int) * 4
    + (m.execution_quality_status == "OBSERVED").astype(int) * 2
    + (m.log_quality_status == "OBSERVED").astype(int)
)


def prior_logit(counts):
    counts = np.asarray(counts)
    present = np.array([counts[(PAT & b) != 0].sum() for b in (4, 2, 1)])
    return np.log((present + 1.0) / (counts.sum() - present + 1.0))


def bce(z, t):
    return (np.maximum(z, 0) - z * t + np.log1p(np.exp(-np.abs(z)))).mean(axis=1)


def load(seed):
    root = BASE.format(s=seed)
    report = json.load(open(root + "/evaluation/report.json"))
    prior = json.load(open(root + "/run/availability_prior.json"))
    scores = pd.read_parquet(root + "/run/scores.parquet")
    label, case_of = {}, {}
    for case, entry in report["main"]["by_case"].items():
        c = entry["classification"][Q]
        for sid in entry["sample_ids"]:
            label[sid] = int(c["positive_count"] > 0)
            case_of[sid] = case
    f = scores[scores.sample_id.isin(label)].copy()
    f["y"] = f.sample_id.map(label)
    f["case"] = f.sample_id.map(case_of)
    f["pattern"] = m.loc[f.sample_id, "pattern"].to_numpy()
    if (
        f.canonical_service_id.astype(str)
        != m.loc[f.sample_id, "canonical_service_id"].astype(str).to_numpy()
    ).any():
        raise ValueError("service mismatch")
    logits = np.stack([prior_logit(prior["counts"][str(s)]) for s in f.canonical_service_id])
    pat = f.pattern.to_numpy(int)
    target = np.stack([(pat >> 2) & 1, (pat >> 1) & 1, pat & 1], axis=1).astype(float)
    f["prior_bce"] = bce(logits, target)
    modal = {s: int(np.argmax(c)) for s, c in prior["counts"].items()}
    f["nonmodal"] = (f.pattern != f.canonical_service_id.astype(str).map(modal)).astype(int)
    prob = [
        (prior["counts"][str(s)][p] + 1.0) / (sum(prior["counts"][str(s)]) + 8.0)
        for s, p in zip(f.canonical_service_id, f.pattern)
    ]
    f["rare"] = (np.array(prob) < 0.01).astype(int)
    f["combo"] = f.value_loss + f.prior_bce
    return f


def auc_ap(f, col):
    return f"{roc_auc_score(f.y, f[col]):.4f}/{average_precision_score(f.y, f[col]):.4f}"


frames = {s: load(s) for s in (1, 2, 42)}
cols = ["score", "availability_loss", "prior_bce", "value_loss", "combo"]
is_v3_drop = lambda f: f.case.str.upper().str.contains("POOL|DNS") & (f.y == 1)
for name, flt in [("v2", lambda f: f), ("v3", lambda f: f[~is_v3_drop(f)])]:
    print(f"\n===== {name}: AUROC/AP（combo = value_loss + 先验单独的 BCE）=====")
    for s, f in frames.items():
        g = flt(f)
        print(f"seed{s} n={len(g)} pos={int(g.y.sum())}", {c: auc_ap(g, c) for c in cols})
    g = flt(frames[1])
    print("--- 先验诊断（seed1）---")
    print(
        "availability_loss 与 prior_bce 相关系数",
        round(float(np.corrcoef(g.availability_loss, g.prior_bce)[0, 1]), 4),
    )
    print(
        "正窗 非常见模式占比",
        round(float(g[g.y == 1].nonmodal.mean()), 4),
        "| 负窗",
        round(float(g[g.y == 0].nonmodal.mean()), 4),
    )
    print(
        "正窗 先验概率<1% 占比",
        round(float(g[g.y == 1].rare.mean()), 4),
        "| 负窗",
        round(float(g[g.y == 0].rare.mean()), 4),
    )
    for y in (0, 1):
        h = g[g.y == y]
        print(
            f"y={y} 均值: availability_loss={h.availability_loss.mean():.3f} prior_bce={h.prior_bce.mean():.3f} 差(GRU 贡献)={(h.availability_loss - h.prior_bce).mean():.3f}"
        )

print("\n===== 逐 case（seed1，v2）=====")
f = frames[1]
t = (
    f.groupby("case")
    .agg(
        n=("y", "size"),
        pos=("y", "max"),
        nonmodal=("nonmodal", "mean"),
        rare=("rare", "mean"),
        prior_bce=("prior_bce", "mean"),
        avail=("availability_loss", "mean"),
        value=("value_loss", "mean"),
    )
    .round(3)
)
t.index = [i[:34] for i in t.index]
print(t.to_string())

print("\n===== 正窗的可用性模式分布（seed1，v2）=====")
print(pd.crosstab(f.y, f.pattern).to_string())
