"""Independent read-only audit of the frozen prior-four batch. Run with Python, not -O."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def load(file):
    return json.loads(file.read_text())


def table(file):
    return pd.read_parquet(file).set_index("sample_id", verify_integrity=True).sort_index()


def contributions(y, scores):
    # AP averages precision at the end of each tied group over positives. AUROC
    # gives half credit to tied pairs. Both decompose on the same positive IDs.
    pos, neg = scores[y], np.sort(scores[~y])
    left = np.searchsorted(neg, pos)
    right = np.searchsorted(neg, pos, side="right")
    above = len(pos) - np.searchsorted(np.sort(pos), pos)
    return np.column_stack(((left + right) / (2 * len(neg)), above / (above + len(neg) - left)))


def verify(frame, record):
    scored = frame[frame.scored]
    y = scored.label.to_numpy(int) == 1
    assert len(frame) == record["eligible"] and len(scored) == record["scored"]
    assert y.sum() == record["positive"] and (~y).sum() == record["negative"]
    if not y.any() or y.all():
        assert record["auroc"] is None and record["ap"] is None
        return
    pair = contributions(y, scored.score.to_numpy()).mean(0)
    np.testing.assert_allclose(pair, [record["auroc"], record["ap"]], atol=1e-12, rtol=0)


def audit(batch, assets):
    evaluation = batch / "evaluated-v2"
    summary = load(evaluation / "summary.json")
    protocol = load(evaluation / "protocol.json")
    references = {}
    bundles = dict(
        main="tt-labels-a-v3-pool-dns-excluded-20261027-reviewed",
        local="tt-labels-a-v5-per-case-expanded-normal-20261028-c",
    )
    for scope, folder in bundles.items():
        path = assets / folder / "labels"
        labels = table(path / "labels.parquet")
        roles = table(path / "splits.parquet")
        membership = table(path / "evaluation.parquet")
        ids = membership.index[membership.evaluation_eligible.eq(True)]
        assert roles.loc[ids, "split"].eq("test").all()
        ref = labels.loc[ids, ["label", "case_id", "label_source"]].copy()
        assert ref.label.isin([0, 1]).all()
        ref["scored"] = ref.index.isin(protocol[scope]["ids"])
        assert set(ref.index[ref.scored]) == set(protocol[scope]["ids"])
        references[scope] = ref
    labels = table(assets / bundles["main"] / "labels/labels.parquet")
    roles = table(assets / bundles["main"] / "labels/splits.parquet")
    frames = {}
    pairs = {}
    for arm in ["A0", "A-CS", "A-split", "B-RKF", "B-KF", "C-CA", "C-all", "D-DLN", "D-free"]:
        for seed in [1, 2, 42]:
            folder = batch / f"{arm}-s{seed}" / "run"
            run = summary["runs"][arm][str(seed)]
            history = load(folder / "training_history.json")
            assert [item["epoch"] for item in history] == list(range(1, 51))
            evidence = [
                (r["initial_backbone_sha256"], r["ordered_fit_ids_sha256"]) for r in history
            ]
            assert evidence == pairs.setdefault(seed, evidence)
            cal = table(folder / "calibration_scores.parquet")
            fit = load(folder / "fit_ids.json")
            original = table(folder / "scores.parquet")
            for ids, split, count in [(fit, "fit", 4), (cal.index, "calibration", 1)]:
                assert roles.loc[ids, "split"].eq(split).all()
                assert labels.loc[ids, "label"].eq(0).all()
                assert labels.loc[ids, "case_id"].nunique() == count
            assert roles.loc[original.index, "split"].eq("test").all()
            q99 = np.quantile(cal.score, 0.99)
            assert abs(q99 - run["q99"]) < 1e-12
            for scope, ref in references.items():
                rows = table(evaluation / f"{arm}-{seed}-{scope}.parquet")
                pd.testing.assert_frame_equal(rows[ref.columns], ref, check_dtype=False)
                part = rows[rows.scored]
                assert rows.loc[~rows.scored, ["score", "prediction"]].isna().all().all()
                assert (
                    part.prediction.notna().all() and part.prediction.eq(part.score.gt(q99)).all()
                )
                for col in ["case_id", "score", "value_loss", "availability_loss"]:
                    np.testing.assert_array_equal(part[col], original.loc[part.index, col])
                np.testing.assert_allclose(
                    part.score, part.value_loss + part.availability_loss, rtol=1e-6
                )
                verify(rows, run[scope]["pooled"])
                for case, group in rows.groupby("case_id"):
                    verify(group, run[scope]["per_case"][case])
                if scope == "main":
                    frames[arm, seed] = part.join(
                        original[["canonical_service_id", "window_start_ms"]]
                    )
    print("AUDIT PASS: 27 runs, 54 tables. Independent AP/AUROC within 1e-12.")
    return frames


def explain(frames, batch):
    records = []
    for (arm, seed), frame in frames.items():
        base = frames["A0", seed]
        y = frame.label.to_numpy(int) == 1
        names = frame.case_id.to_numpy()[y]
        cases = np.array([name.split("_")[2] for name in names])
        a = base.score.to_numpy()
        x = frame.score.to_numpy()
        before = contributions(y, a)
        after = contributions(y, x)

        # Change only one side of the ranking at a time, average both replacement
        # orders. These are accounting identities, never new entries in the table.
        def effect(first, second):
            return (after - before + contributions(y, first) - contributions(y, second)).mean(0) / 2

        positive = effect(np.where(y, x, a), np.where(y, a, x))
        numeric = effect(
            frame.value_loss.to_numpy() + base.availability_loss.to_numpy(),
            base.value_loss.to_numpy() + frame.availability_loss.to_numpy(),
        )
        delta = (after - before).mean(0)
        run = batch / f"{arm}-s{seed}" / "run"
        cal = table(run / "calibration_scores.parquet")
        row = dict(
            arm=arm,
            seed=seed,
            auc=after[:, 0].mean(),
            ap=after[:, 1].mean(),
            train=load(run / "training_history.json")[-1]["mean_loss"],
            cal=cal.score.mean(),
            normal=x[~y].mean(),
            tail=np.sort(x[~y])[-10:].mean(),
            missed=int((frame.prediction.to_numpy()[y] == 0).sum()),
            top100neg=int((~y[np.argsort(-x)[:100]]).sum()),
        )
        for j, metric in enumerate(["auc", "ap"]):
            row.update(
                {
                    metric + "_pos": positive[j],
                    metric + "_neg": delta[j] - positive[j],
                    metric + "_val": numeric[j],
                    metric + "_av": delta[j] - numeric[j],
                }
            )
        for case in sorted(set(cases)):
            mask = cases == case
            row[case + "_n"] = int(mask.sum())
            row[case + "_miss"] = int((frame.prediction.to_numpy()[y][mask] == 0).sum())
            for j, metric in enumerate(["auc", "ap"]):
                row[case + "_" + metric] = (after - before)[mask, j].sum() / len(cases)
                row[case + "_gap_" + metric] = (1 - after[mask, j]).sum() / len(cases)
        records.append(row)
    data = pd.DataFrame(records)
    print(data.to_json(orient="records", double_precision=14))


def probe(batch, assets):
    import torch

    from scripts.service_model import read_prepared
    from src.service.modeling.availability import fit_availability
    from src.service.modeling.temporal import (
        TemporalPredictor,
        restore_temporal_model,
        temporal_inputs,
        temporal_loss,
    )

    torch.set_num_threads(2)
    _, prepared, _ = read_prepared(assets / "model-task9-prepared-20261208-v3-refilter")
    prior = fit_availability(prepared, prepared.lists.fit)
    inputs = temporal_inputs(prepared, 4, availability_prior=prior)
    positions = pd.Index(inputs["ids"])
    fit_batch = inputs["identity"].iloc[positions.get_indexer(sorted(prepared.lists.fit)[:128])]
    print(
        "Fit batch:",
        fit_batch.case_id.value_counts().to_dict(),
        fit_batch.canonical_service_id.nunique(),
    )
    cal_ids = positions.get_indexer(sorted(prepared.lists.calibration))
    assert (cal_ids >= 0).all()
    keys = ("context", "prior_logits", "values", "observed", "availability")
    cc, cp, *cal_targets = [torch.as_tensor(inputs[key][cal_ids]) for key in keys]
    summary = load(batch / "evaluated-v2/summary.json")
    records = []
    with torch.inference_mode():
        for arm in ["A0", "A-CS", "A-split", "B-RKF", "B-KF", "C-CA", "C-all", "D-DLN", "D-free"]:
            for seed in (1, 2, 42):
                checkpoint = torch.load(
                    batch / f"{arm}-s{seed}/run/model.pt", weights_only=True, map_location="cpu"
                )
                model = restore_temporal_model(checkpoint, inputs, device="cpu").eval()
                published = table(batch / f"evaluated-v2/{arm}-{seed}-main.parquet")
                scored = published[published.scored]
                indices = positions.get_indexer(scored.index)
                assert (indices >= 0).all()
                context, logits, values, observed, availability = [
                    torch.as_tensor(inputs[key][indices])
                    for key in ("context", "prior_logits", "values", "observed", "availability")
                ]
                target = scored.label.to_numpy(int) == 1

                def metrics(outputs):
                    score = temporal_loss(*outputs, values, observed, availability)[0].numpy()
                    return contributions(target, score).mean(0)

                full = model(context, logits)
                trunk = TemporalPredictor.forward(model, context, logits)
                full_metrics = metrics(full)
                trunk_metrics = metrics(trunk)
                official = contributions(target, scored.score.to_numpy()).mean(0)
                drift = abs(full_metrics - official)
                assert drift.max() < 1e-4, (arm, seed, drift)
                change = (full[0] - trunk[0]).abs().mean().item()
                assert (change > 0) == (arm != "A0")
                normal = ~target
                fit_bound = summary["runs"]["B-RKF"]["1"]["diagnostics"]["normal_step_fit_q90"]
                current = (
                    normal
                    & observed[:, 3].numpy()
                    & (context[:, -1, 15].numpy() > 0)
                    & ((values[:, 3] - context[:, -1, 3]).abs().numpy() > fit_bound)
                )
                following = (
                    normal
                    & (context[:, -2:, 15].numpy() > 0).all(axis=1)
                    & ((context[:, -1, 3] - context[:, -2, 3]).abs().numpy() > fit_bound)
                )
                cal_full = temporal_loss(*model(cc, cp), *cal_targets)[0].mean().item()
                cal_trunk = (
                    temporal_loss(*TemporalPredictor.forward(model, cc, cp), *cal_targets)[0]
                    .mean()
                    .item()
                )
                records.append(
                    dict(
                        arm=arm,
                        seed=seed,
                        cal_full=cal_full,
                        cal_trunk=cal_trunk,
                        current=int(current.sum()),
                        current_fp=int(scored.prediction[current].sum()),
                        following=int(following.sum()),
                        following_fp=int(scored.prediction[following].sum()),
                        value_only_ap=metrics((full[0], trunk[1]))[1],
                        avail_only_ap=metrics((trunk[0], full[1]))[1],
                        auc=full_metrics[0],
                        ap=full_metrics[1],
                        trunk_auc=trunk_metrics[0],
                        trunk_ap=trunk_metrics[1],
                        drift=drift.max(),
                        mean_abs_delta=change,
                    )
                )
    print(pd.DataFrame(records).to_json(orient="records", double_precision=14))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions are required")
    batch = Path(sys.argv[1])
    assets = Path(sys.argv[2])
    if sys.argv[3:] == ["--probe"]:
        probe(batch, assets)
    else:
        explain(audit(batch, assets), batch)
