"""D4 探索性分解：只读 d4_summary.json，不重跑、不写回、不改冻结规则。

这是看过 D4 结果之后做的检查，只用来解释差值来源，不替代 spec 6.1 的判定。
用法：python d4_decomposition.py [d4_summary.json]
"""

import json
import sys
from pathlib import Path

import numpy as np

summary_path = (
    Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("d4_summary.json")
)
d = json.loads(summary_path.read_text(encoding="utf-8"))
cases = list(d["by_case"])
seeds = list(d["seeds"])

# 每个 case 一个 (seed, [n_high, miss_high, n_low, miss_low]) 矩阵
T = np.stack(
    [
        np.array(
            [
                [v["n_high"], v["miss_high"], v["n_low"], v["miss_low"]]
                for v in (d["by_case"][c]["per_seed"][s] for s in seeds)
            ],
            float,
        )
        for c in cases
    ]
)


def pooled(mask):
    # 与冻结规则同口径：先按 seed 汇总各自的漏报率，再对 seed 取均值后相减
    s = T[mask].sum(0)
    return (s[:, 1] / s[:, 0]).mean() - (s[:, 3] / s[:, 2]).mean()


all_mask = np.ones(len(cases), bool)
print(f"all cases: {pooled(all_mask):+.3f}")
print(f"excl KILLPOD: {pooled(np.array(['KILLPOD' not in c for c in cases])):+.3f}")
print("leave-one-case-out:")
for i, c in enumerate(cases):
    m = all_mask.copy()
    m[i] = False
    print(f"  -{c[:32]:32s} {pooled(m):+.3f}")

print("within-case (summed over seeds):")
num = den = 0.0
for i, c in enumerate(cases):
    nh, mh, nl, ml = T[i].sum(0)
    if nh == 0 or nl == 0:
        print(f"  {c[:32]:32s} skipped (high n={int(nh)}, low n={int(nl)})")
        continue
    diff = mh / nh - ml / nl
    w = nh * nl / (nh + nl)
    num += w * diff
    den += w
    print(f"  {c[:32]:32s} high {mh/nh:.3f} low {ml/nl:.3f} diff {diff:+.3f} w {w:.1f}")
print(f"weighted within-case diff: {num/den:+.3f}")
