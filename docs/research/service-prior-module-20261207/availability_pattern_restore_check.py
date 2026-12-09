import json

import numpy as np
import pandas as pd

P = "outputs/service/preparation-exploratory-20261020-task4/tt/eligibility_masks.parquet"
R = "outputs/service/temporal-multiseed-a7e7794-gru-seed{s}-20261023-a/run/"
m = pd.read_parquet(P)
print("status 取值")
for c in ["resource_quality_status", "execution_quality_status", "log_quality_status"]:
    print(c, m[c].value_counts().to_dict())

m["pattern"] = (
    m.resource_valid.astype(int) * 4
    + (m.execution_quality_status == "OBSERVED").astype(int) * 2
    + (m.log_quality_status == "OBSERVED").astype(int)
)
by_id = m.set_index("sample_id")
assert by_id.index.is_unique

for seed in (1, 2, 42):
    prior = json.load(open(R.format(s=seed) + "availability_prior.json"))
    fit = prior["fit_ids"]
    missing = [i for i in fit if i not in by_id.index]
    print(f"\nseed{seed}: fit_ids={len(fit)} 不在本机 masks 中的={len(missing)}")
    if missing:
        continue
    sub = by_id.loc[fit]
    mismatches = 0
    for service, counts in prior["counts"].items():
        got = np.bincount(
            sub.pattern[sub.canonical_service_id == service].to_numpy(), minlength=8
        ).tolist()
        if got != counts:
            mismatches += 1
            if mismatches <= 4:
                print("  不一致", service, "先验", counts, "还原", got)
    print(f'  服务数={len(prior["counts"])} 不一致服务数={mismatches}')

scores = pd.read_parquet(R.format(s=1) + "scores.parquet", columns=["sample_id"])
print(
    "\nA0 seed1 测试窗中能在本机 masks 找到的比例", float(scores.sample_id.isin(by_id.index).mean())
)
