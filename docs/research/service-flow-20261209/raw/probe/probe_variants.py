"""Post-hoc, descriptive probe: score variants of the 6 trained E1 PAF / PAF-G checkpoints.

Read-only on run artifacts + prepared. No training, no config change, no spec change.
Selection rules for which dimensions to drop use ONLY fit / calibration Normal statistics
(no fault labels, no test labels). Labels are used only to compute the reported metrics.

Device: CPU (does not touch the GPU used by the running T10 stress job). Batch <= 512.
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
ARMS = {"paf_g": "paf-paf_g", "paf": "paf-paf"}
SEEDS = [1, 2, 42]
KEYS = ("context", "values", "observed", "availability", "prior_logits")
BATCH = 512
# Must match the device the published scores were produced on (run config training.device=cuda),
# otherwise the PAF-G GRU replay is not value-reproducible (entry 044).
DEVICE = sys.argv[2] if len(sys.argv) > 2 else "cuda"
Q99 = 0.99
CONST_STD = 1e-6
CONST_UNIQUE = 2


def forward_terms(model, inputs, rows):
    """Return (terms, nll_binary, log_sigma_sum, values, observed) for the given row indices."""
    d = model.density
    terms, sig, vals, obs, nbin = [], [], [], [], []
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
            z, ss = d._forward_with_sigma(x, m, c, b)
            term = (0.5 * z.pow(2) + 0.9189385332046727 + ss) * m
            logits = d.binary_logits(c, b)
            nb = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, b, reduction="none"
            ).sum(dim=1)
            terms.append(term.cpu().numpy())
            sig.append(ss.cpu().numpy())
            vals.append(x.cpu().numpy())
            obs.append(m.cpu().numpy())
            nbin.append(nb.cpu().numpy())
    return [np.concatenate(v) for v in (terms, sig, vals, obs, nbin)]


def dim_value_stats(values, observed, names):
    out = {}
    for j, name in enumerate(names):
        mj = observed[:, j].astype(bool)
        if not mj.any():
            out[name] = dict(n_obs=0)
            continue
        xj = values[mj, j]
        out[name] = dict(
            n_obs=int(mj.sum()),
            n_unique=int(len(np.unique(xj))),
            x_min=float(xj.min()),
            x_max=float(xj.max()),
            x_mean=float(xj.mean()),
            x_std=float(xj.std()),
            x_zero_frac=float((xj == 0).mean()),
            nonzero_frac=float((xj != 0).mean()),
        )
    return out


def dim_sigma_stats(sigma, observed, names):
    out = {}
    for j, name in enumerate(names):
        mj = observed[:, j].astype(bool)
        if not mj.any():
            out[name] = dict(n_obs=0)
            continue
        sj = sigma[mj, j]
        out[name] = dict(
            n_obs=int(mj.sum()),
            log_sigma_mean=float(sj.mean()),
            log_sigma_min=float(sj.min()),
            log_sigma_max=float(sj.max()),
            log_sigma_floor_frac=float((sj <= -27.9).mean()),
            log_sigma_clamped_frac=float((np.abs(sj) >= 6.999).mean()),
        )
    return out


def metrics(y, s, thr):
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    alert = s > thr
    pos = y == 1
    neg = y == 0
    tp = int((pos & alert).sum())
    fp = int((neg & alert).sum())
    fn = int((pos & ~alert).sum())
    return dict(
        threshold=float(thr),
        ap=float(average_precision_score(y, s)),
        auroc=float(roc_auc_score(y, s)),
        q99_recall=float(tp / max(1, tp + fn)),
        q99_fp=fp,
        q99_tp=tp,
        q99_fn=fn,
        positive=int(pos.sum()),
        negative=int(neg.sum()),
    )


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    result = dict(
        meta=dict(
            repo=str(REPO),
            prepared=str(PREPARED),
            device=DEVICE,
            batch=BATCH,
            quantile=Q99,
            const_std_threshold=CONST_STD,
            const_unique_threshold=CONST_UNIQUE,
            note="post-hoc descriptive probe on existing checkpoints; no retraining",
        ),
        runs={},
    )

    # one model+inputs load per (arm, seed); inputs are identical across seeds of an arm
    for arm, prefix in ARMS.items():
        for seed in SEEDS:
            run_dir = RUNS / f"{prefix}-seed{seed}-20261209-a"
            ck = run_dir / "run/model.pt"
            model, inputs, tables, prepared = load_model_and_inputs(ck, PREPARED)
            model = model.to(DEVICE)
            lists = prepared.lists
            names = list(inputs["feature_order"])
            lookup = {sid: i for i, sid in enumerate(inputs["ids"])}

            fit_ids = sorted(set(lists.fit))
            cal_ids = sorted(set(lists.calibration))
            test_ids = sorted(set(lists.main_test))

            labels = tables.labels.set_index("sample_id").label
            y_test = labels.loc[test_ids].to_numpy()

            rows_fit = np.asarray([lookup[s] for s in fit_ids])
            rows_cal = np.asarray([lookup[s] for s in cal_ids])
            rows_test = np.asarray([lookup[s] for s in test_ids])

            f_terms, f_sig, f_val, f_obs, f_nb = forward_terms(model, inputs, rows_fit)
            c_terms, c_sig, c_val, c_obs, c_nb = forward_terms(model, inputs, rows_cal)
            t_terms, t_sig, t_val, t_obs, t_nb = forward_terms(model, inputs, rows_test)

            if not np.isfinite(f_terms).all() or not np.isfinite(t_terms).all():
                raise ValueError(f"Nonfinite terms for {arm}-{seed}")

            # ---- V3 selection: near-constant on fit Normal observed samples (no labels) ----
            fit_stats = dim_value_stats(f_val, f_obs, names)
            v3_dims = [
                name
                for name in names
                if fit_stats[name].get("n_obs", 0) > 0
                and (
                    fit_stats[name]["x_std"] < CONST_STD
                    or fit_stats[name]["n_unique"] <= CONST_UNIQUE
                )
            ]

            # ---- V2 selection: dominant dimension on calibration Normal (no labels) ----
            cal_mean_per_window = c_terms.mean(axis=0)
            cal_mean_observed = np.array(
                [
                    c_terms[c_obs[:, j].astype(bool), j].mean() if c_obs[:, j].any() else -np.inf
                    for j in range(len(names))
                ]
            )
            j_win = int(np.argmax(cal_mean_per_window))
            j_obs = int(np.argmax(cal_mean_observed))
            cal_total_abs = np.abs(c_terms).sum()
            shares = {
                name: float(np.abs(c_terms[:, j]).sum() / cal_total_abs)
                for j, name in enumerate(names)
            }

            def variant_scores(drop):
                keep = [j for j, n in enumerate(names) if n not in drop]
                cal_num = c_terms[:, keep].sum(axis=1)
                test_num = t_terms[:, keep].sum(axis=1)
                return cal_num, test_num

            variants = {}

            def add(name, cal_score, test_score):
                thr = float(np.quantile(cal_score, Q99, method="linear"))
                variants[name] = metrics(y_test, test_score, thr)

            # V0 full score
            cal_full, test_full = variant_scores([])
            add("V0", c_nb + cal_full, t_nb + test_full)

            # V1 drop unmatched_count
            cal_v1, test_v1 = variant_scores(["unmatched_count"])
            add("V1", c_nb + cal_v1, t_nb + test_v1)

            # V2 drop calibration-dominant dimension (per-window mean rule)
            dom = names[j_win]
            cal_v2, test_v2 = variant_scores([dom])
            add("V2", c_nb + cal_v2, t_nb + test_v2)

            # V3 drop all near-constant-on-fit dims
            cal_v3, test_v3 = variant_scores(v3_dims)
            add("V3", c_nb + cal_v3, t_nb + test_v3)

            # V4 nll_binary only
            thr = float(np.quantile(c_nb, Q99, method="linear"))
            variants["V4"] = metrics(y_test, t_nb, thr)

            # V5 calibration-standardised sum (post-hoc, not a deployable rule)
            nb_mu, nb_sd = float(c_nb.mean()), float(c_nb.std())
            num_mu, num_sd = float(cal_full.mean()), float(cal_full.std())
            add(
                "V5",
                (c_nb - nb_mu) / nb_sd + (cal_full - num_mu) / num_sd,
                (t_nb - nb_mu) / nb_sd + (test_full - num_mu) / num_sd,
            )

            # V6 = V5 on top of V3 (re-estimated calibration mean/std after dropping dims)
            nb_mu6, nb_sd6 = float(c_nb.mean()), float(c_nb.std())
            num_mu6, num_sd6 = float(cal_v3.mean()), float(cal_v3.std())
            add(
                "V6",
                (c_nb - nb_mu6) / nb_sd6 + (cal_v3 - num_mu6) / num_sd6,
                (t_nb - nb_mu6) / nb_sd6 + (test_v3 - num_mu6) / num_sd6,
            )

            # ---- cross-check against the published run artifacts ----
            published = pd.read_parquet(run_dir / "run/scores.parquet")
            published = published.set_index("sample_id").loc[test_ids]
            pub_score = published.score.to_numpy(float)
            pub_thr = json.loads((run_dir / "run/thresholds.json").read_text())["thresholds"][
                "0.99"
            ]
            my_v0_score = t_nb + test_full
            report = json.loads((run_dir / "evaluation/report.json").read_text())
            v0_check = dict(
                ap_report=float(report["main"]["ap"]),
                auroc_report=float(report["main"]["auroc"]),
                recall_report=float(report["main"]["classification"]["0.99"]["recall"]),
                fp_report=int(report["main"]["classification"]["0.99"]["fp"]),
                threshold_report=float(pub_thr),
                max_abs_score_diff=float(np.max(np.abs(my_v0_score - pub_score))),
                max_rel_score_diff=float(
                    np.max(np.abs(my_v0_score - pub_score) / np.maximum(1e-9, np.abs(pub_score)))
                ),
                threshold_diff=float(abs(variants["V0"]["threshold"] - pub_thr)),
                ap_diff=float(abs(variants["V0"]["ap"] - report["main"]["ap"])),
                auroc_diff=float(abs(variants["V0"]["auroc"] - report["main"]["auroc"])),
                recall_diff=float(
                    abs(
                        variants["V0"]["q99_recall"]
                        - report["main"]["classification"]["0.99"]["recall"]
                    )
                ),
                fp_diff=int(
                    abs(variants["V0"]["q99_fp"] - report["main"]["classification"]["0.99"]["fp"])
                ),
            )

            result["runs"][f"{arm}-{seed}"] = dict(
                run_id=run_dir.name,
                checkpoint=str(ck),
                feature_order=names,
                n_fit=len(fit_ids),
                n_calibration=len(cal_ids),
                n_test=len(test_ids),
                v3_dims_dropped=v3_dims,
                v2_dominant_dim_per_window_mean=dom,
                v2_dominant_dim_observed_mean=names[j_obs],
                v2_same_as_v1=bool(dom == "unmatched_count"),
                calibration_normal_mean_term_per_window={
                    name: float(cal_mean_per_window[j]) for j, name in enumerate(names)
                },
                calibration_normal_mean_term_observed_only={
                    name: float(cal_mean_observed[j]) for j, name in enumerate(names)
                },
                calibration_normal_share_of_total_abs=shares,
                v5_stats=dict(
                    nll_binary_cal_mean=nb_mu,
                    nll_binary_cal_std=nb_sd,
                    nll_numeric_cal_mean=num_mu,
                    nll_numeric_cal_std=num_sd,
                ),
                v6_stats=dict(
                    nll_binary_cal_mean=nb_mu6,
                    nll_binary_cal_std=nb_sd6,
                    nll_numeric_cal_mean=num_mu6,
                    nll_numeric_cal_std=num_sd6,
                ),
                value_stats=dict(
                    fit=fit_stats,
                    calibration=dim_value_stats(c_val, c_obs, names),
                    test_normal=dim_value_stats(t_val[y_test == 0], t_obs[y_test == 0], names),
                ),
                sigma_stats=dict(
                    fit=dim_sigma_stats(f_sig, f_obs, names),
                    calibration=dim_sigma_stats(c_sig, c_obs, names),
                    test_normal=dim_sigma_stats(t_sig[y_test == 0], t_obs[y_test == 0], names),
                ),
                variants=variants,
                v0_check=v0_check,
            )
            print(
                arm,
                seed,
                "V0 ap",
                round(variants["V0"]["ap"], 6),
                "report",
                round(v0_check["ap_report"], 6),
                "v3_dims",
                v3_dims,
                "dom",
                dom,
                flush=True,
            )
            del model
    (OUT / "probe_variants.json").write_text(
        json.dumps(result, indent=1, default=float, ensure_ascii=False)
    )
    print("wrote", OUT / "probe_variants.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
