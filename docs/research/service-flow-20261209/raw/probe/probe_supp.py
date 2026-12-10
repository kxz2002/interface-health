"""Supplementary read-only probe: per-dimension test-side split (Normal vs anomaly) and
component-only AP/AUROC. Uses the same checkpoints / prepared / protocol as probe_variants.py.
Descriptive only; no training, no config change, no threshold or selection rule here.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

REPO = Path("/home/u2024110110/Code/Repos/interface-health-runs/paf-7419d1e")
sys.path.insert(0, str(REPO))
from scripts.service_paf_missing_stress import load_model_and_inputs  # noqa: E402

PREPARED = Path(
    "/home/u2024110110/Code/Repos/interface-health/outputs/service/"
    "model-task9-prepared-20261208-v3-refilter"
)
RUNS = REPO / "outputs/service"
OUT = Path(sys.argv[1])
DEVICE = sys.argv[2] if len(sys.argv) > 2 else "cuda"
ARMS = {"paf_g": "paf-paf_g", "paf": "paf-paf"}
SEEDS = [1, 2, 42]
KEYS = ("context", "values", "observed", "availability", "prior_logits")
BATCH = 512


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    result = {}
    for arm, prefix in ARMS.items():
        for seed in SEEDS:
            run_dir = RUNS / f"{prefix}-seed{seed}-20261209-a"
            model, inputs, tables, prepared = load_model_and_inputs(
                run_dir / "run/model.pt", PREPARED
            )
            model = model.to(DEVICE)
            names = list(inputs["feature_order"])
            lookup = {sid: i for i, sid in enumerate(inputs["ids"])}
            test_ids = sorted(set(prepared.lists.main_test))
            labels = tables.labels.set_index("sample_id").label
            y = labels.loc[test_ids].to_numpy()
            rows = np.asarray([lookup[s] for s in test_ids])
            d = model.density
            terms, vals, obs, nbin = [], [], [], []
            model.eval()
            with torch.no_grad():
                for start in range(0, len(rows), BATCH):
                    sel = rows[start : start + BATCH]
                    t = {k: torch.as_tensor(inputs[k][sel], device=DEVICE) for k in KEYS}
                    m = t["observed"].to(torch.float32)
                    a = t["availability"].to(torch.float32)
                    x = torch.where(t["observed"].bool(), t["values"], torch.zeros(()))
                    c = model.condition(t["context"], t["prior_logits"])
                    b = torch.cat([a, m], dim=1)
                    terms.append(d.numeric_terms(x, m, c, b).cpu().numpy())
                    vals.append(x.cpu().numpy())
                    obs.append(m.cpu().numpy())
                    logits = d.binary_logits(c, b)
                    nbin.append(
                        torch.nn.functional.binary_cross_entropy_with_logits(
                            logits, b, reduction="none"
                        )
                        .sum(dim=1)
                        .cpu()
                        .numpy()
                    )
            terms, vals, obs, nbin = [np.concatenate(v) for v in (terms, vals, obs, nbin)]
            per_dim = {}
            for j, name in enumerate(names):
                mj = obs[:, j].astype(bool)
                entry = dict(
                    observed_windows=int(mj.sum()),
                    mean_term_normal=(
                        float(terms[mj & (y == 0), j].mean()) if (mj & (y == 0)).any() else None
                    ),
                    mean_term_anomaly=(
                        float(terms[mj & (y == 1), j].mean()) if (mj & (y == 1)).any() else None
                    ),
                )
                for tag, sel in [("normal", y == 0), ("anomaly", y == 1)]:
                    mk = mj & sel
                    if mk.any():
                        xj = vals[mk, j]
                        entry[f"value_{tag}"] = dict(
                            n_obs=int(mk.sum()),
                            n_unique=int(len(np.unique(xj))),
                            x_min=float(xj.min()),
                            x_max=float(xj.max()),
                            x_std=float(xj.std()),
                            x_zero_frac=float((xj == 0).mean()),
                        )
                    else:
                        entry[f"value_{tag}"] = dict(n_obs=0)
                per_dim[name] = entry
            nnum = terms.sum(axis=1)
            result[f"{arm}-{seed}"] = dict(
                run_id=run_dir.name,
                feature_order=names,
                per_dim=per_dim,
                components=dict(
                    nll_binary=dict(
                        ap=float(average_precision_score(y, nbin)),
                        auroc=float(roc_auc_score(y, nbin)),
                    ),
                    nll_numeric=dict(
                        ap=float(average_precision_score(y, nnum)),
                        auroc=float(roc_auc_score(y, nnum)),
                    ),
                ),
            )
            print(arm, seed, "done", flush=True)
            del model
            torch.cuda.empty_cache()
    (OUT / "probe_dims_test.json").write_text(
        json.dumps(result, indent=1, default=float, ensure_ascii=False)
    )
    print("wrote", OUT / "probe_dims_test.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
