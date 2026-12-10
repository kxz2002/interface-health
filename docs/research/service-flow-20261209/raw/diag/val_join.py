"""Join T7 validation scores with raw log statistics (CPU only, no model forward).

Answers: share of held-out windows with unmatched_count != 0, their NLL, whether a few
samples dominate, and whether outer common_fit has unmatched_count identically zero.
"""

import json
import sys

import numpy as np
import pandas as pd

PREP = sys.argv[1]
RUNS = sys.argv[2]
OUT = sys.argv[3]


def frame(index):
    return pd.read_parquet(f"{PREP}/data/prepared_frame_{index:03d}.parquet")


stats = frame(3)[["sample_id", "unmatched_count"]]
smask = frame(4)[["sample_id", "unmatched_count"]].rename(columns={"unmatched_count": "obs"})
grid = frame(5)[["sample_id", "case_id", "canonical_service_id", "window_start_ms"]]
base = grid.merge(stats, on="sample_id").merge(smask, on="sample_id")
base["obs"] = base["obs"].astype(bool)

lists = json.load(open(f"{PREP}/data/sample_lists.json"))
out = {}

# --- outer membership: is unmatched_count identically zero on the log-fit windows? ---
for name in ["common_fit", "common_calibration", "common_main_test"]:
    ids = set(lists[name])
    sub = base.loc[base.sample_id.isin(ids) & base.obs]
    out[f"outer_{name}"] = dict(
        n_list=len(ids),
        n_obs=int(len(sub)),
        n_unique=int(sub.unmatched_count.nunique()),
        nonzero=int((sub.unmatched_count != 0).sum()),
        max=float(sub.unmatched_count.max()),
        cases=sorted(sub.case_id.unique().tolist()),
    )

# --- held-out T7 validation case: NLL vs unmatched_count ---
val_case = "Normal_20261018T030819Z_9adec05d73684fb6"
sub = base.loc[base.case_id.eq(val_case)].copy()
out["val_case_unmatched"] = dict(
    n_windows=int(len(sub)),
    n_obs=int(sub.obs.sum()),
    n_unique=int(sub.loc[sub.obs, "unmatched_count"].nunique()),
    nonzero=int((sub.loc[sub.obs, "unmatched_count"] != 0).sum()),
    nonzero_frac_of_obs=float((sub.loc[sub.obs, "unmatched_count"] != 0).mean()),
    max=float(sub.unmatched_count.max()),
    by_service_nonzero={
        str(k): int(v)
        for k, v in sub.loc[sub.obs & sub.unmatched_count.ne(0)]
        .groupby("canonical_service_id")
        .size()
        .items()
    },
)

scores = {}
for arm, cand in [("paf", "paf_flow"), ("paf_g", "paf_g_flow")]:
    for seed in [1, 2, 42]:
        path = f"{RUNS}/paf-{arm}-normal-7419d1e-20261209-a/run/{cand}-seed{seed}-scores.parquet"
        s = pd.read_parquet(path)[["sample_id", "score", "nll_numeric", "nll_binary"]]
        m = sub.merge(s, on="sample_id", how="inner")
        obs = m.loc[m.obs]
        nz = obs.loc[obs.unmatched_count.ne(0)]
        z = obs.loc[obs.unmatched_count.eq(0)]
        tot = m.score.to_numpy()
        order = np.argsort(-tot)
        scores[f"{arm}/seed{seed}"] = dict(
            n=int(len(m)),
            score_mean=float(tot.mean()),
            score_q={str(q): float(np.quantile(tot, q)) for q in [0.5, 0.9, 0.99, 1.0]},
            nll_binary_mean=float(m.nll_binary.mean()),
            nll_numeric_mean=float(m.nll_numeric.mean()),
            nonzero_n=int(len(nz)),
            nonzero_frac=float(len(nz) / len(obs)),
            nonzero_score_mean=float(nz.score.mean()) if len(nz) else None,
            nonzero_score_median=float(nz.score.median()) if len(nz) else None,
            zero_score_mean=float(z.score.mean()),
            zero_score_median=float(z.score.median()),
            nonzero_share_of_total=float(nz.score.sum() / tot.sum()),
            top1pct_share_of_total=float(tot[order[: max(1, len(tot) // 100)]].sum() / tot.sum()),
            top10_share_of_total=float(tot[order[:10]].sum() / tot.sum()),
            nonzero_services=sorted(nz.canonical_service_id.unique().tolist()),
        )
out["val_scores"] = scores
json.dump(out, open(OUT, "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
