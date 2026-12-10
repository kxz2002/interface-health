"""Case-level distribution of raw log statistics (read-only, outer prepared frames only).

Reads only the small prepared_frame_*.parquet files (no prepared.json, no GPU).
Frames: 000 numeric values, 002 numeric quality, 003 log-stat values, 004 log-stat masks,
005 identity(grid), 006 labels, 007 splits.
"""

import json
import sys

import numpy as np
import pandas as pd

ROOT = sys.argv[1]
OUT = sys.argv[2]


def frame(index):
    return pd.read_parquet(f"{ROOT}/data/prepared_frame_{index:03d}.parquet")


stats = frame(3)
smask = frame(4)
grid = frame(5)
labels = frame(6)
splits = frame(7)

base = (
    grid[["sample_id", "case_id", "canonical_service_id", "window_start_ms"]]
    .merge(splits[["sample_id", "split"]], on="sample_id")
    .merge(labels[["sample_id", "label", "label_source"]], on="sample_id")
)

for name in ["event_count", "matched_template_count", "max_matched_fraction", "unmatched_count"]:
    base[name] = stats[name].to_numpy()
    base[name + "_obs"] = smask[name].to_numpy().astype(bool)

normal_cases = sorted(base.loc[base.label.eq(0), "case_id"].unique())
out = {"normal_cases": normal_cases, "per_case": {}, "per_case_service": {}}
for case in normal_cases:
    sub = base.loc[base.case_id.eq(case)]
    row = dict(
        n_windows=int(len(sub)),
        split=sorted(sub.split.unique().tolist()),
        label_source=sorted(sub.label_source.dropna().unique().tolist()),
    )
    for name in [
        "event_count",
        "matched_template_count",
        "max_matched_fraction",
        "unmatched_count",
    ]:
        obs = sub.loc[sub[name + "_obs"], name]
        row[name] = dict(
            n_obs=int(len(obs)),
            n_unique=int(obs.nunique()),
            min=float(obs.min()) if len(obs) else None,
            max=float(obs.max()) if len(obs) else None,
            mean=float(obs.mean()) if len(obs) else None,
            nonzero_frac=float((obs != 0).mean()) if len(obs) else None,
        )
    out["per_case"][case] = row
    svc = {}
    for service, group in sub.groupby("canonical_service_id"):
        obs = group.loc[group["unmatched_count_obs"], "unmatched_count"]
        svc[str(service)] = dict(
            n_obs=int(len(obs)),
            n_unique=int(obs.nunique()),
            max=float(obs.max()) if len(obs) else None,
            nonzero=int((obs != 0).sum()),
        )
    out["per_case_service"][case] = svc

# outer fit membership (label 0 and split fit) -> is unmatched_count constant there?
outer_fit = base.loc[base.split.eq("fit") & base.label.eq(0)]
obs = outer_fit.loc[outer_fit["unmatched_count_obs"], "unmatched_count"]
out["outer_fit"] = dict(
    n_windows=int(len(outer_fit)),
    cases=sorted(outer_fit.case_id.unique().tolist()),
    n_obs=int(len(obs)),
    n_unique=int(obs.nunique()),
    min=float(obs.min()),
    max=float(obs.max()),
    nonzero=int((obs != 0).sum()),
    value_counts_head={str(k): int(v) for k, v in obs.value_counts().head(10).items()},
)
cal = base.loc[base.split.eq("calibration")]
obs = cal.loc[cal["unmatched_count_obs"], "unmatched_count"]
out["calibration"] = dict(
    n_windows=int(len(cal)),
    cases=sorted(cal.case_id.unique().tolist()),
    n_obs=int(len(obs)),
    n_unique=int(obs.nunique()),
    min=float(obs.min()),
    max=float(obs.max()),
    nonzero=int((obs != 0).sum()),
)
test = base.loc[base.split.eq("test") & base.label.eq(0)]
obs = test.loc[test["unmatched_count_obs"], "unmatched_count"]
out["main_test_normal"] = dict(
    n_windows=int(len(test)),
    cases=sorted(test.case_id.unique().tolist()),
    n_obs=int(len(obs)),
    n_unique=int(obs.nunique()),
    min=float(obs.min()),
    max=float(obs.max()),
    nonzero=int((obs != 0).sum()),
)
json.dump(out, open(OUT, "w"), indent=1, default=float)
print(
    json.dumps({k: v for k, v in out.items() if k != "per_case_service"}, indent=1, default=float)
)
