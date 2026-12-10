import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "/home/u2024110110/Code/Repos/interface-health-runs/paf-7419d1e")
from scripts.service_model import LocalRuntime, read_prepared
from src.service.modeling.availability import fit_availability
from src.service.modeling.data import load_inputs
from src.service.modeling.temporal import (
    attach_neighbor_inputs,
    restore_temporal_model,
    temporal_inputs,
)
from src.service.modeling.temporal_tuning import prepare_inner

R = Path("/home/u2024110110/Code/Repos/interface-health")
W = Path("/home/u2024110110/Code/Repos/interface-health-runs/paf-7419d1e")
prep = R / "outputs/service/model-task9-prepared-20261208-v3-refilter"
preparation = Path(sys.argv[1])
bundle = Path(sys.argv[2])
outer_tables, outer, _ = read_prepared(prep)
tables = load_inputs(preparation, bundle, outer_tables.config)
inner, audit = prepare_inner(tables, outer, LocalRuntime().tokenizer(tables.config))
prior = fit_availability(inner, inner.lists.fit)
out = {}
for arm, cand in [("paf", "paf_flow"), ("paf_g", "paf_g_flow")]:
    run = W / f"outputs/service/paf-{arm}-normal-7419d1e-20261209-a/run"
    cfg = json.load(open(run / "config.json"))["candidates"][cand]
    inputs = attach_neighbor_inputs(
        inner,
        temporal_inputs(inner, cfg["context_windows"], availability_prior=prior),
        cfg["training"],
    )
    names = inputs["feature_order"]
    ids = inputs["ids"]
    idx = {s: i for i, s in enumerate(ids)}
    fit = np.array([idx[s] for s in sorted(inner.lists.fit)])
    val = np.array([idx[s] for s in sorted(audit["validation_ids"])])
    for seed in [1, 2, 42]:
        ck = torch.load(run / f"{cand}-seed{seed}.pt", map_location="cpu", weights_only=False)
        model = restore_temporal_model(ck, inputs, "cuda").eval()
        d = model.density
        res = {}
        for tag, sel in [("fit", fit), ("val", val)]:
            terms = []
            sig = []
            zs = []
            xs = []
            ms = []
            with torch.no_grad():
                for s in range(0, len(sel), 256):
                    b = sel[s : s + 256]
                    t = {
                        k: torch.as_tensor(inputs[k][b], device="cuda")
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
            terms, sig, zs, xs, ms = [np.concatenate(a) for a in (terms, sig, zs, xs, ms)]
            res[tag] = dict(terms=terms, sig=sig, z=zs, x=xs, m=ms, sel=sel)
        # summary
        summ = {}
        for tag, r in res.items():
            m = r["m"].astype(bool)
            tot = r["terms"].sum(1)
            dim = {}
            for j, n in enumerate(names):
                mj = m[:, j]
                if mj.sum() == 0:
                    dim[n] = dict(n_obs=0)
                    continue
                xj = r["x"][mj, j]
                sj = r["sig"][mj, j]
                zj = r["z"][mj, j]
                tj = r["terms"][mj, j]
                dim[n] = dict(
                    n_obs=int(mj.sum()),
                    obs_rate=float(mj.mean()),
                    mean_nll_per_obs=float(tj.mean()),
                    contrib_per_sample=float(r["terms"][:, j].mean()),
                    x_mean=float(xj.mean()),
                    x_std=float(xj.std()),
                    x_unique=int(len(np.unique(xj))),
                    x_zero_frac=float((xj == 0).mean()),
                    x_min=float(xj.min()),
                    x_max=float(xj.max()),
                    sig_mean=float(sj.mean()),
                    sig_min=float(sj.min()),
                    sig_max=float(sj.max()),
                    sig_at_floor_frac=float((sj <= -27.9).mean()),
                    absz_q50=float(np.quantile(np.abs(zj), 0.5)),
                    absz_q99=float(np.quantile(np.abs(zj), 0.99)),
                    absz_max=float(np.abs(zj).max()),
                )
            q = np.quantile(tot, [0.5, 0.9, 0.99, 1.0])
            summ[tag] = dict(
                dims=dim,
                total_mean=float(tot.mean()),
                total_q=[float(v) for v in q],
                top_share=(
                    float(np.sort(tot)[-max(1, len(tot) // 100) :].sum() / tot.sum())
                    if tot.sum() > 0
                    else None
                ),
            )
        v = res["val"]
        ident = inputs["identity"].iloc[v["sel"]].reset_index(drop=True)
        tot = v["terms"].sum(1)
        ident = ident.assign(nll=tot)
        summ["val_by_service"] = (
            ident.groupby("canonical_service_id")
            .nll.agg(["mean", "median", "max", "count"])
            .round(2)
            .to_dict("index")
        )
        ident["pos"] = ident.window_start_ms.rank(pct=True)
        summ["val_by_position_decile"] = (
            ident.groupby(pd.cut(ident.pos, 10))
            .nll.agg(["mean", "median"])
            .round(2)
            .reset_index(drop=True)
            .to_dict("index")
        )
        out[f"{arm}/seed{seed}"] = summ
        print(
            arm,
            seed,
            "fit",
            summ["fit"]["total_mean"],
            "val",
            summ["val"]["total_mean"],
            summ["val"]["total_q"],
            flush=True,
        )
        # save top-20 worst val samples
        top = np.argsort(-tot)[:20]
        summ["val_worst20"] = [
            dict(
                service=str(ident.canonical_service_id[i]),
                ws=int(ident.window_start_ms[i]),
                nll=float(tot[i]),
                worst_dim=names[int(np.argmax(v["terms"][i]))],
                z_worst=float(v["z"][i, int(np.argmax(v["terms"][i]))]),
            )
            for i in top
        ]
        summ["feature_names"] = names
json.dump(out, open("/tmp/diag/out.json", "w"), default=float)
