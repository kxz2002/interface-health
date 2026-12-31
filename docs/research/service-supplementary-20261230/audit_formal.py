"""Independently recompute formal TT/SN results from frozen score artifacts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from audit_trio import METRICS, SEEDS, summarize
from run_tt import digest, read, write
from scripts.service_model import read_prepared
from scripts.service_revaluate_temporal import accepted_bundle, rebind
from src.service.modeling.sn_adapter import build_sn_prepared


KEYS = ["case_id", "canonical_service_id", "window_start_ms"]
LABEL_KEYS = [*KEYS, "label", "label_source"]
MODELS = ("patchad", "kanad", "timesnet")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verified(path, expected):
    require(digest(path) == expected, f"SHA-256 mismatch: {path}")
    return path


def id_hash(ids):
    return hashlib.sha256(json.dumps(sorted(ids), separators=(",", ":")).encode()).hexdigest()


def compare(actual, expected, source):
    for name in expected.keys() & actual.keys():
        left, right = actual[name], expected[name]
        require(left == right or (left is not None and right is not None
                                  and np.isclose(left, right, atol=1e-12, rtol=0)),
                f"{source}: {name} recomputed={left}, recorded={right}")


def metrics(test, normal, truth):
    positives = truth == 1
    threshold = float(np.quantile(normal, .99, method="linear"))
    alarms = test > threshold
    tp, fp = (int((alarms & mask).sum()) for mask in (positives, ~positives))
    pos, neg = int(positives.sum()), int((~positives).sum())
    roc, ap = None, None
    if pos and neg:
        order = np.argsort(-test)
        distinct = np.flatnonzero(np.r_[test[order][1:] != test[order][:-1], True])
        cum_tp = positives[order].cumsum()[distinct]
        tpr = cum_tp / pos
        fpr = (distinct + 1 - cum_tp) / neg
        roc = float(np.trapezoid(np.r_[0, tpr], np.r_[0, fpr]))
        ap = float(np.dot(np.diff(np.r_[0, tpr]), cum_tp / (distinct + 1)))
    return dict(auroc=roc, ap=ap, precision=tp / (tp + fp) if tp + fp else None,
                recall=tp / pos if pos else None, f1=2 * tp / (pos + tp + fp) if pos + tp + fp else None,
                tp=tp, fp=fp, tn=neg - fp, fn=pos - tp, q99=threshold,
                normal_test_fpr=fp / neg if neg else None,
                calibration_alarm_rate=float((normal > threshold).mean()),
                test_rows=len(test), calibration_rows=len(normal))


def scores(path, labels):
    frame = pd.read_parquet(path).set_index("sample_id", verify_integrity=True)
    require(set(frame.index) <= set(labels.index), f"Unknown score ID: {path}")
    require(np.isfinite(frame.score).all(), f"Nonfinite score: {path}")
    fields = [name for name in LABEL_KEYS if name in frame]
    pd.testing.assert_frame_equal(frame[fields], labels.loc[frame.index, fields], check_dtype=False)
    return frame


def recompute(test, normal, labels, test_ids, cal_ids, expected):
    score_all = scores(test, labels)
    normal_all = scores(normal, labels)
    require(set(test_ids) <= set(score_all.index), f"Unscored eligible test IDs: {test}")
    require(set(normal_all.index) == set(cal_ids), f"Calibration membership mismatch: {normal}")
    require(not set(score_all.index) & set(cal_ids), f"Test overlaps calibration: {test}")
    truth = labels.loc[test_ids, "label"].to_numpy()
    require(np.isin(truth, [0, 1]).all() and labels.loc[cal_ids, "label"].eq(0).all(),
            f"Ineligible truth or non-Normal calibration: {test}")
    selected = score_all.loc[test_ids]
    result = metrics(selected.score.to_numpy(float), normal_all.score.to_numpy(float), truth)
    compare(result, expected, test)
    scope = dict(scored_main=len(selected), test_score_file_rows=len(score_all),
                 outside_main=len(score_all) - len(selected), calibration=len(normal_all),
                 undefined_metrics={name: "Metric denominator absent" for name in METRICS if result[name] is None})
    for field in ("history_valid_steps", "history_length", "context_valid_steps"):
        if field in selected:
            scope[field] = {str(key): int(value) for key, value in selected[field].value_counts().items()}
    return result, scope


def fit_coverage(fit, reference):
    require(len(fit) == len(set(fit)), "Duplicate fit IDs")
    return dict(rows=len(fit), reference_rows=len(reference), shared_rows=len(set(fit) & set(reference)),
                reference_only=len(set(reference) - set(fit)), run_only=len(set(fit) - set(reference)),
                ids_sha256=id_hash(fit))


def alignment(labels, fit_ids, cal_ids, test_ids):
    require(not labels.duplicated(KEYS).any(), "Duplicate service-window key")
    scopes = {key: labels.loc[ids] for key, ids in
              (("fit", fit_ids), ("calibration", cal_ids), ("test", test_ids))}
    cases = [set(frame.case_id) for frame in scopes.values()]
    require(sum(map(len, cases)) == len(set.union(*cases)), "Cases cross split boundaries")
    return {key: dict(rows=len(frame), ids_sha256=id_hash(frame.index),
                      stable_key_and_label_sha256=id_hash(
                          frame.reset_index().to_json(orient="records", lines=True).splitlines()),
                      per_case={str(case): dict(rows=len(group), positive=int(group.label.eq(1).sum()),
                                                 negative=int(group.label.eq(0).sum()))
                                for case, group in frame.groupby("case_id")})
            for key, frame in scopes.items()}


def collect_tt(outputs, assets, trio, history, trio_detail):
    batch = outputs / "ch03-tt-formal-r01"
    lock = read(batch / "frozen.json")
    require(read(batch / "receipt.json") == {"status": "passed", "accepted": 30}, "TT batch incomplete")
    prepared_path = assets / "model-task9-prepared-20261022-a"
    verified(prepared_path / "manifest.json", history["prepared_sha256"])
    verified(trio / "protocol.json", history["a0_protocol_sha256"])
    v3 = assets / "tt-labels-a-v3-pool-dns-excluded-20261027-reviewed"
    acceptance = verified(v3.with_name(v3.name + "-acceptance.json"), history["acceptance_sha256"])
    bundle, manifest = accepted_bundle(v3, acceptance)
    verified(manifest, history["bundle_sha256"])
    tables, prepared, _ = read_prepared(prepared_path)
    tables, lists = rebind(tables, prepared, bundle)
    labels = tables.labels.set_index("sample_id", verify_integrity=True)[LABEL_KEYS]
    fit_ids, cal_ids, test_ids = (sorted(getattr(lists, scope)) for scope in ("fit", "calibration", "main_test"))
    require((len(fit_ids), len(cal_ids), len(test_ids), int(labels.loc[test_ids].label.sum()))
            == (10148, 2853, 3141, 289), "TT frozen population drift")
    records = {mode: {} for mode in ("long", "short", "references", "classical")}
    context_coverage = {}
    for seed in SEEDS:
        for arm in ("A0", "L3-Off"):
            path = trio / str(seed) / arm
            source = trio_detail["records"][str(seed)][arm]
            checkpoint = source["checkpoint"]
            manifest = verified(Path(checkpoint["manifest"]), checkpoint["manifest_sha256"])
            checkpoint_file = verified(Path(checkpoint["checkpoint"]), checkpoint["checkpoint_sha256"])
            fit = read(manifest.parent / "run/fit_ids.json")
            require(set(fit) == set(fit_ids), f"TT {arm} fit drift: {seed}")
            main = verified(path / "main.parquet", source["main_sha256"])
            cal = verified(path / "calibration.parquet", source["calibration_sha256"])
            main_frame = pd.read_parquet(main).set_index("sample_id", verify_integrity=True)
            require(set(main_frame.index[main_frame.scored]) == set(test_ids), f"Trio scored membership: {path}")
            pd.testing.assert_frame_equal(main_frame[LABEL_KEYS], labels.loc[main_frame.index], check_dtype=False)
            cal_frame = scores(cal, labels)
            require(set(cal_frame.index) == set(cal_ids), f"Trio calibration membership: {path}")
            result = metrics(main_frame.loc[test_ids].score.to_numpy(float), cal_frame.score.to_numpy(float),
                             labels.loc[test_ids].label.to_numpy())
            compare(result, source["metrics"], path)
            records["references"].setdefault(arm, {})[str(seed)] = dict(
                metrics=result, fit=fit_coverage(fit, fit_ids), source=str(path),
                coverage=dict(scored_main=len(test_ids), eligible_before_scoring=len(main_frame)),
                hashes=dict(main=source["main_sha256"], calibration=source["calibration_sha256"],
                            checkpoint=digest(checkpoint_file)))
        for mode in ("long", "short"):
            for model in MODELS:
                key = f"{mode}-{model}-s{seed}"
                receipt = read(batch / f"{key}.accepted.json")
                run = outputs / f"{batch.name}-{key}"
                require(receipt["run_id"] == run.name and read(batch / f"{key}.exit.json")["exit_code"] == 0,
                        f"Unaccepted run: {run}")
                files = {name: verified(run / name, sha) for name, sha in receipt["hashes"].items()}
                manifest = read(files["manifest.json"])
                fit = read(files["run/fit_ids.json"])
                excluded_artifact = manifest["artifacts"]["excluded_incomplete_fit_ids"]
                excluded = set(read(verified(run / excluded_artifact["path"], excluded_artifact["sha256"])))
                require(not set(fit) & excluded and set(fit) | excluded == set(fit_ids)
                        and len(fit) == receipt["fit_rows"], f"TT fit gate drift: {run}")
                config = read(files["run/config.json"])
                expected_config = dict(lock["configs"][f"{mode}-{model}"])
                expected_config["training"] = dict(expected_config["training"], seed=seed)
                require({k: v for k, v in config.items() if k not in ("tracking_uri", "experiment_name")}
                        == expected_config, f"TT resolved configuration drift: {run}")
                result, coverage = recompute(files["run/scores.parquet"], files["run/calibration_scores.parquet"],
                                             labels, test_ids, cal_ids, receipt["metrics"])
                context = manifest["artifacts"]["context_sample_ids"]
                cache_key = (context["sha256"], config["sequence_length"])
                if cache_key not in context_coverage:
                    history_ids = read(verified(run / context["path"], context["sha256"]))
                    context_coverage[cache_key] = {
                        scope: dict(rows=len(ids), full=int(sum(
                            len(history_ids[item]) == config["sequence_length"] - 1 for item in ids)))
                        for scope, ids in (("calibration", cal_ids), ("main_test", test_ids))
                    }
                    del history_ids
                coverage["complete_context"] = context_coverage[cache_key]
                records[mode].setdefault(model, {})[str(seed)] = dict(
                    source=str(run), config=config, fit=fit_coverage(fit, fit_ids),
                    metrics=result, coverage=coverage, hashes=receipt["hashes"],
                    optimizer_steps=receipt["optimizer_steps"], provenance=manifest["provenance"])
    for name, source in history["baselines"].items():
        run = Path(source["source"])
        manifest = read(verified(run / "manifest.json", source["manifest_sha256"]))
        parents = manifest["provenance"]["parents"]
        score_files, score_hashes = [], {}
        for scope in ("scores", "calibration"):
            root = Path(parents[scope]["path"])
            parent = read(verified(root / "manifest.json", parents[scope]["manifest_sha256"]))
            entry = parent["artifacts"]["scores"]
            score_files.append(verified(root / entry["path"], entry["sha256"]))
            score_hashes[str(score_files[-1])] = entry["sha256"]
        result, coverage = recompute(*score_files, labels, test_ids, cal_ids,
                                     dict(source["main"], q99=source["q99"]))
        records["classical"][name] = dict(source=str(run), metrics=result, coverage=coverage,
                                          hashes=score_hashes, provenance=manifest["provenance"])
    return records, alignment(labels, fit_ids, cal_ids, test_ids)


def collect_sn(outputs):
    batch = outputs / "ch03-sn-formal-r01"
    lock = read(batch / "frozen.json")
    require(read(batch / "receipt.json") == {"status": "passed", "accepted": 10}, "SN batch incomplete")
    input_root = outputs / "ch03-sn-input-r02"
    for name, sha in lock["inputs"].items():
        verified(input_root / name, sha)
    prepared = build_sn_prepared(input_root)
    require(prepared.lists.lists_hash == lock["lists_hash"], "SN split binding drift")
    identity = prepared.identity.set_index("sample_id", verify_integrity=True)
    labels = identity[KEYS].join(prepared.labels.set_index("sample_id", verify_integrity=True),
                                 how="inner", validate="one_to_one")[LABEL_KEYS]
    require(len(labels) == len(identity) == len(prepared.labels), "SN identity/label coverage drift")
    ids = {key: sorted(getattr(prepared.lists, scope)) for key, scope in
           (("fit", "fit"), ("calibration", "calibration"), ("test", "main_test"))}
    require(tuple(map(len, ids.values())) == (1140, 1140, 5628)
            and labels.loc[ids["test"]].label.sum() == 4488, "SN frozen population drift")
    records = {arm: {} for arm in ("A0", "L3-Off")}
    lock_digest = digest(batch / "frozen.json")
    for seed in SEEDS:
        paired = []
        for arm in records:
            run = outputs / f"{batch.name}-{arm}-s{seed}"
            manifest = read(run / "manifest.json")
            require((manifest["status"], manifest["seed"], manifest["arm"], manifest["batch_lock_sha256"])
                    == ("passed", seed, arm, lock_digest), f"Invalid SN manifest: {run}")
            files = {name: verified(run / name, sha) for name, sha in manifest["hashes"].items()}
            require(read(files["ids.json"]) == ids, f"SN membership drift: {run}")
            config = read(files["config.json"])
            require(config == dict(arm=arm, context_windows=4, training=dict(lock["settings"], seed=seed)),
                    f"SN config drift: {run}")
            result, coverage = recompute(files["scores.parquet"], files["calibration.parquet"], labels,
                                         ids["test"], ids["calibration"], manifest["metrics"])
            require(coverage["outside_main"] == 0, f"Unexpected SN scope: {run}")
            trajectory = [(row["epoch"], row["initial_backbone_sha256"], row["ordered_fit_ids_sha256"])
                          for row in read(files["history.json"])]
            require([row[0] for row in trajectory] == list(range(1, 51)), f"Incomplete SN epochs: {run}")
            paired.append((trajectory, manifest["optimizer_steps"]))
            records[arm][str(seed)] = dict(source=str(run), metrics=result, coverage=coverage,
                                           manifest_sha256=digest(run / "manifest.json"),
                                           manifest=manifest, config=config)
        require(paired[0] == paired[1], f"Unpaired SN training: {seed}")
    return records, alignment(labels, *ids.values())


def summary(records):
    return {arm: {metric: summarize([trials[str(seed)]["metrics"][metric] for seed in SEEDS])
                  for metric in METRICS} for arm, trials in records.items()}


def contrast(left, right):
    def delta(base, trial, metric):
        base, trial = base["metrics"][metric], trial["metrics"][metric]
        return trial - base if trial is not None and base is not None else None

    return {metric: summarize([delta(left[str(seed)], right[str(seed)], metric) for seed in SEEDS])
            for metric in METRICS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("outputs", "assets", "trio", "history", "trio_detail", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    sn, sn_alignment = collect_sn(args.outputs.resolve())
    tt, tt_alignment = collect_tt(args.outputs.resolve(), args.assets.resolve(), args.trio.resolve(),
                                  read(args.history), read(args.trio_detail))
    summaries = {key: summary(tt[key]) for key in ("long", "short", "references")}
    summaries["sn"] = summary(sn)
    contrasts = dict(
        tt_spar_minus_a0=contrast(tt["references"]["A0"], tt["references"]["L3-Off"]),
        short_minus_long={model: contrast(tt["long"][model], tt["short"][model]) for model in MODELS},
        sn_spar_minus_a0=contrast(sn["A0"], sn["L3-Off"]),
    )
    write(args.out, dict(status="passed", seeds=SEEDS, official_runs=40, historical_references=14,
                         audit_script_sha256=digest(Path(__file__)),
                         alignment=dict(tt=tt_alignment, sn=sn_alignment),
                         tt=tt, sn=sn, summary=summaries, contrasts=contrasts))


if __name__ == "__main__":
    main()
