"""Per-sample sigma/z detail for the unmatched_count dimension (read-only diagnostic).

Phase "t7": rebuild the T7 inner inputs exactly as scripts/service_gru_normal_validation.py
does, then for each of the 6 T7 checkpoints report, for the held-out Normal Case,
per-sample NLL against the raw value of unmatched_count, plus the per-layer log-sigma
decomposition of that dimension.

Phase "e1": rebuild the E1 (outer) inputs and report only the log-sigma and the value
distribution of unmatched_count on fit / calibration / test-Normal windows.
No detection metric (AUROC / AP / recall / threshold) is read anywhere.
"""

import json
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/u2024110110/Code/Repos/interface-health-runs/paf-7419d1e")

from scripts.service_model import LocalRuntime, read_prepared  # noqa: E402
from src.service.modeling.availability import fit_availability  # noqa: E402
from src.service.modeling.data import load_inputs  # noqa: E402
from src.service.modeling.temporal import (  # noqa: E402
    attach_neighbor_inputs,
    restore_temporal_model,
    temporal_inputs,
)
from src.service.modeling.temporal_tuning import prepare_inner  # noqa: E402

PREP = "/home/u2024110110/Code/Repos/interface-health/outputs/service/model-task9-prepared-20261208-v3-refilter"
PREPARATION = "/home/u2024110110/Code/Repos/interface-health/outputs/service/preparation-exploratory-20261020-task4"
BUNDLE = "/home/u2024110110/Code/Repos/interface-health/outputs/service/tt-labels-a-v3-pool-dns-excluded-20261027-worktree"
RUNS = "/home/u2024110110/Code/Repos/interface-health-runs/paf-7419d1e/outputs/service"
PHASE = sys.argv[1]
OUT = sys.argv[2]
DEVICE = "cuda"


def forward(model, inputs, sel):
    d = model.density
    terms, sig, zs, xs, ms, layers = [], [], [], [], [], []
    with torch.no_grad():
        for start in range(0, len(sel), 256):
            b = sel[start : start + 256]
            t = {
                k: torch.as_tensor(inputs[k][b], device=DEVICE)
                for k in ["context", "values", "observed", "availability", "prior_logits"]
            }
            m = t["observed"].float()
            x = torch.where(t["observed"], t["values"], torch.zeros_like(t["values"]))
            c = model.condition(t["context"], t["prior_logits"])
            bb = d._split_binary(t["availability"].float(), m)
            z, ss = d._forward_with_sigma(x, m, c, bb)
            terms.append(((0.5 * z**2 + 0.9189385 + ss) * m).cpu().numpy())
            sig.append(ss.cpu().numpy())
            zs.append(z.cpu().numpy())
            xs.append(x.cpu().numpy())
            ms.append(m.cpu().numpy())
            # per-layer log sigma of the last dimension only
            zl = x
            per_layer = []
            for layer in range(len(d.flow_heads)):
                mu, sigma = d._layer_params(layer, zl, m, c, bb)
                per_layer.append(sigma[:, -1].cpu().numpy())
                zl = (zl - mu) * torch.exp(-sigma) * m
            layers.append(np.stack(per_layer, axis=1))
    return [np.concatenate(a) for a in (terms, sig, zs, xs, ms, layers)]


def dim_summary(x, m, sig, z, terms, layers, j):
    mj = m[:, j].astype(bool)
    if mj.sum() == 0:
        return dict(n_obs=0)
    xj, sj, zj, tj = x[mj, j], sig[mj, j], z[mj, j], terms[mj, j]
    return dict(
        n_obs=int(mj.sum()),
        n_unique=int(len(np.unique(xj))),
        x_min=float(xj.min()),
        x_max=float(xj.max()),
        x_mean=float(xj.mean()),
        x_std=float(xj.std()),
        x_zero_frac=float((xj == 0).mean()),
        sig_mean=float(sj.mean()),
        sig_min=float(sj.min()),
        sig_max=float(sj.max()),
        sig_floor_frac=float((sj <= -27.9).mean()),
        layer_sig_mean=(
            [float(v) for v in layers[mj, :, j].mean(axis=0)] if layers.ndim == 3 else None
        ),
        absz_q50=float(np.quantile(np.abs(zj), 0.5)),
        absz_q99=float(np.quantile(np.abs(zj), 0.99)),
        absz_max=float(np.abs(zj).max()),
        mean_nll_per_obs=float(tj.mean()),
    )


outer_tables, outer, _ = read_prepared(PREP)
result = {}

if PHASE == "t7":
    tables = load_inputs(PREPARATION, BUNDLE, outer_tables.config)
    inner, audit = prepare_inner(tables, outer, LocalRuntime().tokenizer(tables.config))
    prior = fit_availability(inner, inner.lists.fit)
    result["inner_split"] = dict(
        fit_cases=audit["fit_cases"],
        validation_case=audit["validation_case"],
        n_fit=len(inner.lists.fit),
        n_val=len(audit["validation_ids"]),
    )
    for arm, cand in [("paf", "paf_flow"), ("paf_g", "paf_g_flow")]:
        run = f"{RUNS}/paf-{arm}-normal-7419d1e-20261209-a/run"
        cfg = json.load(open(f"{run}/config.json"))["candidates"][cand]
        inputs = attach_neighbor_inputs(
            inner,
            temporal_inputs(inner, cfg["context_windows"], availability_prior=prior),
            cfg["training"],
        )
        names = inputs["feature_order"]
        j = names.index("unmatched_count")
        idx = {s: i for i, s in enumerate(inputs["ids"])}
        fit = np.array([idx[s] for s in sorted(inner.lists.fit)])
        val = np.array([idx[s] for s in sorted(audit["validation_ids"])])
        ident = inputs["identity"].iloc[val].reset_index(drop=True)
        for seed in [1, 2, 42]:
            ck = torch.load(f"{run}/{cand}-seed{seed}.pt", map_location="cpu", weights_only=False)
            model = restore_temporal_model(ck, inputs, DEVICE).eval()
            entry = {}
            for tag, sel in [("fit", fit), ("val", val)]:
                terms, sig, zs, xs, ms, layers = forward(model, inputs, sel)
                total = terms.sum(1)
                mj = ms[:, j].astype(bool)
                nz = mj & (xs[:, j] > 0)
                zero = mj & (xs[:, j] == 0)
                entry[tag] = dict(
                    dim=dim_summary(xs, ms, sig, zs, terms, layers, j),
                    total_mean=float(total.mean()),
                    total_q={str(q): float(np.quantile(total, q)) for q in [0.5, 0.9, 0.99, 1.0]},
                    n_windows=int(len(sel)),
                    n_obs_dim=int(mj.sum()),
                    n_nonzero=int(nz.sum()),
                    nonzero_frac_of_obs=float(nz.sum() / max(1, mj.sum())),
                    nonzero_total_mean=float(total[nz].mean()) if nz.any() else None,
                    nonzero_total_median=float(np.median(total[nz])) if nz.any() else None,
                    nonzero_dimterm_mean=float(terms[nz, j].mean()) if nz.any() else None,
                    zero_total_mean=float(total[zero].mean()) if zero.any() else None,
                    zero_total_median=float(np.median(total[zero])) if zero.any() else None,
                    zero_dimterm_mean=float(terms[zero, j].mean()) if zero.any() else None,
                    nonzero_share_of_total=(
                        float(total[nz].sum() / total.sum()) if nz.any() else 0.0
                    ),
                    nonzero_dimterm_share=(
                        float(terms[nz, j].sum() / total.sum()) if nz.any() else 0.0
                    ),
                )
            if nz.any():
                by_service = {}
                for service in sorted(set(ident.canonical_service_id.astype(str))):
                    sel = (ident.canonical_service_id.astype(str) == service).to_numpy()
                    by_service[service] = dict(
                        n=int(sel.sum()),
                        n_nonzero=int((sel & nz).sum()),
                        nonzero_total_mean=(
                            float(total[sel & nz].mean()) if (sel & nz).any() else None
                        ),
                    )
                entry["val_by_service"] = by_service
                entry["val_nonzero_x_values"] = {
                    str(round(float(v), 6)): int(c)
                    for v, c in zip(*np.unique(xs[nz, j], return_counts=True))
                }
            result[f"{arm}/seed{seed}"] = entry
            print(arm, seed, "done", flush=True)
            del model
            torch.cuda.empty_cache()

if PHASE == "e1":
    prior = fit_availability(outer, outer.lists.fit)
    lists = outer.lists
    labels = outer.labels.set_index("sample_id").label
    test_normal = [s for s in lists.common_main_test if labels.get(s) == 0]
    groups = dict(
        fit=sorted(lists.common_fit),
        calibration=sorted(lists.common_calibration),
        test_normal=sorted(test_normal),
    )
    for arm, cand in [("paf", "paf_flow"), ("paf_g", "paf_g_flow")]:
        run = f"{RUNS}/paf-{arm}-seed1-20261209-a/run"
        cfg = json.load(open(f"{run}/config.json"))
        inputs = attach_neighbor_inputs(
            outer,
            temporal_inputs(outer, cfg["context_windows"], availability_prior=prior),
            cfg["training"],
        )
        names = inputs["feature_order"]
        j = names.index("unmatched_count")
        idx = {s: i for i, s in enumerate(inputs["ids"])}
        ck = torch.load(f"{run}/model.pt", map_location="cpu", weights_only=False)
        model = restore_temporal_model(ck, inputs, DEVICE).eval()
        entry = dict(n_fit_ids=len(ck["fit_ids"]), feature_order=names)
        for tag, ids in groups.items():
            sel = np.array([idx[s] for s in ids])
            # cap the forward to keep this diagnostic small
            sel = sel[:4000]
            terms, sig, zs, xs, ms, layers = forward(model, inputs, sel)
            entry[tag] = dict(
                n_windows=int(len(sel)),
                dim=dim_summary(xs, ms, sig, zs, terms, layers, j),
                nonzero_frac_of_obs=float(
                    ((xs[:, j] > 0) & ms[:, j].astype(bool)).sum() / max(1, ms[:, j].sum())
                ),
                dim_term_mean=float(terms[:, j].mean()),
            )
        result[f"{arm}/seed1"] = entry
        print(arm, "e1 done", flush=True)
        del model
        torch.cuda.empty_cache()

json.dump(result, open(OUT, "w"), indent=1, default=float)
print("written", OUT, flush=True)
