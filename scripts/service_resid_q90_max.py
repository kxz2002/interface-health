"""M1 arm: B1's field aggregation switched from mean to max, re-scored on the B arm's cache.

No model is trained and A0 is never re-run. For every seed the script first re-derives A0 and B1
from the B cache and refuses to emit any M1 result unless they reproduce the published B arm
artifacts. Pre-registration: docs/research/service-resid-q90-20261210/max-agg-prereg.md.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import service_resid_q90 as b_script
from scripts import service_resid_quantile as q_script
from scripts.audit_gru_candidates import artifact
from scripts.service_model import _reference, check_run, read_prepared
from scripts.service_resid_q90 import (
    CONSTANT_FIELDS,
    FIELDS,
    PRESERVE_CASES,
    PRIMARY_QUANTILE,
    THRESHOLD_KEY,
    check_evaluation_counts,
    load_cache,
    verify_cache,
)
from src.service.modeling import resid_q90
from src.service.modeling.data import load_inputs
from src.service.modeling.resid_q90 import max_excess_from_bounds, score_m1

logger = logging.getLogger(__name__)

SCHEMA_VERSION = "service-gru-resid-q90-max-v1"
FROZEN_SEEDS = (1, 2, 42)
ARMS = ("A0", "B1", "M1")
OUTPUT_NAME = "resid_q90_max.json"
COUNT_FIELDS = ("observation_count", "event_count")
REPORTED_CASES = ("TRANSACTION", "HTTPABORT")

# 判据常数，冻结于运行前（max-agg-prereg.md §3），看到结果后不得修改。
FALSE_ALARM_RATIO = 1.25
AP_MEAN_DROP = 0.01
AUROC_MEAN_DROP = 0.003
AP_SEED_DROP = 0.02
CASE_GUARD = 0.10
# 浮点容差只用来避免恰好落在线上的比较被舍入误判，远小于任何判据的粒度。
EPS = 1e-12


def _finite(value):
    return b_script._finite(value)


def _close(left, right, tol=1e-12):
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_close(left[k], right[k], tol) for k in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(_close(a, b, tol) for a, b in zip(left, right))
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(left - right) <= tol
    return left == right


def _json_roundtrip(value):
    return json.loads(json.dumps(value, allow_nan=False))


def score_arms(cache, label, case, evaluation):
    # A0 与 B1 完全沿用 B 脚本的计算路径，M1 只在聚合处不同，所以三者共用同一份参照与 bounds。
    b_core = b_script.run_core(cache, label, case, evaluation)
    calibration = b_core["calibration_mask"]
    reference = b_core["reference"]
    services = np.asarray(cache["service"])
    bounds = b_script._bounds(reference, services)
    max_excess = max_excess_from_bounds(cache["r"], cache["observed"], bounds)
    scores = {
        "A0": np.asarray(cache["a0_score"], dtype=float),
        "B1": b_core["scores"]["B1"],
        "M1": score_m1(max_excess, cache["availability_loss"]),
    }
    thresholds = {name: q_script._threshold(values, calibration) for name, values in scores.items()}
    return dict(
        reference=reference,
        excess=b_core["excess"],
        max_excess=max_excess,
        bounds=bounds,
        scores=scores,
        thresholds=thresholds,
        calibration_mask=calibration,
    )


def check_b_reproduction(run, manifest, cache, core, headline, per_case):
    def load(name):
        return json.loads(artifact(run, manifest, name).read_text())

    published_threshold = load("thresholds")
    expected = {
        "reference_state": (b_script._reference_state(core["reference"]), load("reference_state")),
        "headline_metrics": (
            {arm: headline[arm] for arm in ("A0", "B1")},
            {arm: v for arm, v in load("headline_metrics").items() if arm in ("A0", "B1")},
        ),
        "per_case_q99": (
            {arm: per_case[arm] for arm in ("A0", "B1")},
            {arm: v for arm, v in load("per_case_q99").items() if arm in ("A0", "B1")},
        ),
        "threshold_q99": (
            {arm: core["thresholds"][arm] for arm in ("A0", "B1")},
            {arm: published_threshold[arm]["thresholds"][THRESHOLD_KEY] for arm in ("A0", "B1")},
        ),
    }
    mismatched = [
        name
        for name, (mine, theirs) in expected.items()
        if not _close(_json_roundtrip(mine), theirs)
    ]
    table = pd.read_parquet(artifact(run, manifest, "window_scores"))
    if not np.array_equal(table["sample_id"].astype(str).to_numpy(), cache["sample_id"]):
        mismatched.append("window_scores.sample_id")
    else:
        for column, mine in (
            ("excess", core["excess"]),
            ("a0_score", core["scores"]["A0"]),
            ("score_b1", core["scores"]["B1"]),
        ):
            if not np.allclose(table[column].to_numpy(float), mine, rtol=0, atol=1e-9):
                mismatched.append(f"window_scores.{column}")
    if mismatched:
        logger.error("B arm reproduction failed: %s", mismatched)
        raise ValueError(f"B arm reproduction failed, no M1 result is valid: {mismatched}")
    return [*expected, "window_scores"]


def _matches(case, key):
    return np.array([key in name for name in np.asarray(case).astype(str).tolist()], dtype=bool)


def preserve_recalls(scores, threshold, label, case, evaluation):
    alert = np.asarray(scores) > threshold
    positive = np.asarray(evaluation) & (np.asarray(label, dtype=float) == 1.0)
    result = {}
    for key in PRESERVE_CASES:
        rows = positive & _matches(case, key)
        if not rows.any():
            raise ValueError(f"preserve case {key} has no positive evaluation window")
        hits = int((rows & alert).sum())
        result[key] = dict(hits=hits, positives=int(rows.sum()), recall=hits / int(rows.sum()))
    return result


def _rate(alert, rows):
    count = int(rows.sum())
    return dict(
        windows=count,
        alerts=int((alert & rows).sum()),
        rate=_finite(alert[rows].mean()) if count else None,
    )


def alarm_rate_by_observed(scores, thresholds, observed, groups):
    n_obs = np.asarray(observed).sum(1)
    full = len(FIELDS)
    result = {}
    for group, rows in groups.items():
        result[group] = {}
        for arm in scores:
            alert = np.asarray(scores[arm]) > thresholds[arm]
            result[group][arm] = dict(
                n_obs_full=_rate(alert, rows & (n_obs == full)),
                n_obs_partial=_rate(alert, rows & (n_obs < full)),
                by_n_obs={
                    str(n): _rate(alert, rows & (n_obs == n))
                    for n in sorted(set(n_obs[rows].tolist()))
                },
            )
    return result


def argmax_field_counts(excess_matrix, rows):
    sub = np.asarray(excess_matrix)[rows]
    # 全 0 的行 argmax 会默认返回第 0 个字段，必须单列为 none，否则 cpu_cores 的占比被虚增。
    positive = sub.max(1) > 0 if len(sub) else np.zeros(0, dtype=bool)
    counts = {field: 0 for field in FIELDS}
    for index in sub.argmax(1)[positive].tolist():
        counts[FIELDS[index]] += 1
    counts["none"] = int((~positive).sum())
    driven = int(positive.sum())
    return dict(
        windows=int(rows.sum()),
        counts=counts,
        constant_fields_share=(
            _finite(sum(counts[f] for f in CONSTANT_FIELDS) / driven) if driven else None
        ),
        count_fields_share=(
            _finite(sum(counts[f] for f in COUNT_FIELDS) / driven) if driven else None
        ),
    )


def case_window_changes(new_alert, old_alert, label, case, evaluation, sample_id):
    label = np.asarray(label, dtype=float)
    case = np.asarray(case).astype(str)
    sample_id = np.asarray(sample_id)
    evaluation = np.asarray(evaluation, dtype=bool)
    result = {}
    for name in sorted(set(case[evaluation].tolist())):
        rows = evaluation & (case == name)
        positive, negative = rows & (label == 1.0), rows & (label == 0.0)
        groups = dict(
            new_detections=positive & new_alert & ~old_alert,
            lost_detections=positive & old_alert & ~new_alert,
            new_false_alarms=negative & new_alert & ~old_alert,
            dropped_false_alarms=negative & old_alert & ~new_alert,
        )
        entry = {}
        for key, mask in groups.items():
            entry[key] = dict(count=int(mask.sum()), sample_ids=sorted(sample_id[mask].tolist()))
        result[name] = entry
    return result


def availability_share(score, availability, calibration):
    score = np.asarray(score, dtype=float)
    availability = np.asarray(availability, dtype=float)
    cutoff = float(np.quantile(score[calibration], PRIMARY_QUANTILE))
    top = calibration & (score >= cutoff)
    total = float(score[top].sum())
    return dict(
        windows=int(top.sum()),
        cutoff=_finite(cutoff),
        share=_finite(availability[top].sum() / total) if total > 0 else None,
    )


def false_alarm_overlap(alerts, label, evaluation, sample_id):
    sample_id = np.asarray(sample_id)
    normal = np.asarray(evaluation, dtype=bool) & (np.asarray(label, dtype=float) == 0.0)
    sets = {arm: set(sample_id[normal & alerts[arm]].tolist()) for arm in alerts}
    result = {arm: len(ids) for arm, ids in sets.items()}
    for other in ("B1", "A0"):
        result[f"M1_vs_{other}"] = dict(
            both=len(sets["M1"] & sets[other]),
            m1_only=sorted(sets["M1"] - sets[other]),
            other_only=sorted(sets[other] - sets["M1"]),
        )
    return result


def _field_drivers(core, cache, label, case, evaluation, alert):
    _, matrix = resid_q90._excess_matrix(cache["r"], cache["observed"], core["bounds"])
    label = np.asarray(label, dtype=float)
    calibration = core["calibration_mask"]
    positive = evaluation & (label == 1.0)
    groups = {
        "calibration_normal_alerts": calibration & alert,
        "test_normal_false_alarms": evaluation & (label == 0.0) & alert,
    }
    for key in PRESERVE_CASES:
        rows = positive & _matches(case, key)
        groups[f"{key}_positive_all"] = rows
        groups[f"{key}_positive_alerted"] = rows & alert
    return {name: argmax_field_counts(matrix, rows) for name, rows in groups.items()}


def diagnostics(core, cache, label, case, evaluation):
    label = np.asarray(label, dtype=float)
    calibration = core["calibration_mask"]
    scores, thresholds = core["scores"], core["thresholds"]
    alerts = {arm: scores[arm] > thresholds[arm] for arm in ARMS}
    sample_id = cache["sample_id"]
    groups = dict(calibration_normal=calibration, test_normal=evaluation & (label == 0.0))
    return dict(
        alarm_rate_by_observed=alarm_rate_by_observed(
            scores, thresholds, cache["observed"], groups
        ),
        max_field_drivers=_field_drivers(core, cache, label, case, evaluation, alerts["M1"]),
        window_changes={
            f"M1_vs_{other}": case_window_changes(
                alerts["M1"], alerts[other], label, case, evaluation, sample_id
            )
            for other in ("B1", "A0")
        },
        availability_share_top1pct={
            arm: availability_share(scores[arm], cache["availability_loss"], calibration)
            for arm in ("B1", "M1")
        },
        false_alarm_overlap=false_alarm_overlap(alerts, label, evaluation, sample_id),
    )


def _redline(per_seed, base):
    ap = [
        per_seed[s]["headline"][base]["ap"] - per_seed[s]["headline"]["M1"]["ap"] for s in per_seed
    ]
    auroc = [
        per_seed[s]["headline"][base]["auroc"] - per_seed[s]["headline"]["M1"]["auroc"]
        for s in per_seed
    ]
    result = dict(
        ap_mean_drop=float(np.mean(ap)),
        auroc_mean_drop=float(np.mean(auroc)),
        ap_max_seed_drop=float(np.max(ap)),
    )
    result["ok"] = bool(
        result["ap_mean_drop"] <= AP_MEAN_DROP + EPS
        and result["auroc_mean_drop"] <= AUROC_MEAN_DROP + EPS
        and result["ap_max_seed_drop"] <= AP_SEED_DROP + EPS
    )
    return result


def _recall_gain(per_seed, base):
    rows = {
        f"seed{seed}": {
            key: dict(
                m1=per_seed[seed]["preserve_recall"]["M1"][key]["recall"],
                base=per_seed[seed]["preserve_recall"][base][key]["recall"],
            )
            for key in PRESERVE_CASES
        }
        for seed in per_seed
    }
    ok = all(v["m1"] > v["base"] for seed in rows.values() for v in seed.values())
    return dict(ok=bool(ok), per_seed=rows)


def _mean_case_recalls(per_seed, arm):
    names = set.intersection(*(set(per_seed[s]["per_case_q99"][arm]) for s in per_seed))
    result = {}
    for name in sorted(names):
        values = [per_seed[s]["per_case_q99"][arm][name]["recall"] for s in per_seed]
        result[name] = None if any(v is None for v in values) else float(np.mean(values))
    return result


def _case_guard(per_seed):
    means = {arm: _mean_case_recalls(per_seed, arm) for arm in ARMS}
    drops, failing = {}, []
    for name, m1 in means["M1"].items():
        if any(key in name for key in PRESERVE_CASES) or m1 is None:
            continue
        base = means["B1"][name]
        if base is None:
            continue
        drops[name] = base - m1
        if drops[name] > CASE_GUARD + EPS:
            failing.append(name)
    reported = {
        name: {arm: means[arm][name] for arm in ARMS}
        for name in means["M1"]
        if any(key in name for key in REPORTED_CASES)
    }
    return dict(ok=not failing, failing_cases=failing, b1_minus_m1=drops, reported=reported)


def evaluate_gate(per_seed):
    if sorted(per_seed) != sorted(FROZEN_SEEDS):
        raise ValueError(f"gate needs exactly the frozen seeds {FROZEN_SEEDS}")
    false_alarms = {
        f"seed{seed}": dict(
            m1=per_seed[seed]["headline"]["M1"]["q99_false_alarms"],
            a0=per_seed[seed]["headline"]["A0"]["q99_false_alarms"],
        )
        for seed in per_seed
    }
    details = {
        "vs_a0.preserve_recall": _recall_gain(per_seed, "A0"),
        "vs_a0.false_alarms": dict(
            ok=all(v["m1"] <= FALSE_ALARM_RATIO * v["a0"] + EPS for v in false_alarms.values()),
            per_seed=false_alarms,
        ),
        "vs_a0.redline": _redline(per_seed, "A0"),
        "vs_b1.preserve_recall": _recall_gain(per_seed, "B1"),
        "vs_b1.redline": _redline(per_seed, "B1"),
        "guard.other_cases": _case_guard(per_seed),
    }
    failed = [name for name, entry in details.items() if not entry["ok"]]
    return dict(passed=not failed, failed_criteria=failed, details=details)


def evaluate_seed(seed, run, outer, tables, prepared_ref):
    run = Path(run)
    check_run(run)
    manifest = json.loads((run / "manifest.json").read_text())
    if manifest["provenance"]["parents"]["prepared"] != prepared_ref:
        raise ValueError(f"seed {seed}: B run prepared binding mismatch")
    b_config = json.loads((run / "run/config.json").read_text())
    cache = load_cache(artifact(run, manifest, "cache"))
    verify_cache(cache)
    ids = q_script._check_cache_identity(cache, outer, b_config, seed)
    label, case = q_script._label_tables(tables, outer, cache)
    evaluation = np.isin(cache["sample_id"], sorted(outer.lists.main_test))
    check_evaluation_counts(cache["split"], label, evaluation)

    core = score_arms(cache, label, case, evaluation)
    config = dict(schema_version=SCHEMA_VERSION, seed=seed)
    provenance = dict(parents=dict(prepared=prepared_ref, b_run=_reference(run)))
    reports, _, per_case = q_script._evaluate(
        outer, tables, cache, core, ids, label, case, evaluation, config, provenance
    )
    headline = q_script._headline(reports)
    checks = check_b_reproduction(run, manifest, cache, core, headline, per_case)
    return dict(
        seed=seed,
        reproduced_b_artifacts=checks,
        thresholds={arm: _finite(core["thresholds"][arm]) for arm in ARMS},
        headline=headline,
        per_case_q99=per_case,
        preserve_recall={
            arm: preserve_recalls(
                core["scores"][arm], core["thresholds"][arm], label, case, evaluation
            )
            for arm in ARMS
        },
        diagnostics=diagnostics(core, cache, label, case, evaluation),
    )


def _parse_runs(entries):
    runs = {}
    for entry in entries or []:
        seed, _, path = entry.partition("=")
        if not path or not seed.isdigit() or int(seed) in runs:
            raise ValueError(f"--b-run must be SEED=PATH, one per seed, got {entry!r}")
        runs[int(seed)] = Path(path)
    if sorted(runs) != sorted(FROZEN_SEEDS):
        raise ValueError(f"--b-run must cover exactly the frozen seeds {FROZEN_SEEDS}")
    return runs


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["prepared", "preparation", "label-bundle", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--b-run", action="append", metavar="SEED=PATH", required=True)
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    if args.output.exists():
        raise FileExistsError(args.output)
    runs = _parse_runs(args.b_run)

    outer_tables, outer, _ = read_prepared(args.prepared)
    tables = load_inputs(args.preparation, args.label_bundle, outer_tables.config)
    if tables.hashes != outer_tables.hashes or tables.versions != outer_tables.versions:
        raise ValueError("Input binding mismatch between prepared run and preparation/label bundle")
    prepared_ref = _reference(args.prepared)

    per_seed = {}
    for seed in FROZEN_SEEDS:
        try:
            per_seed[seed] = evaluate_seed(seed, runs[seed], outer, tables, prepared_ref)
        except Exception:
            logger.exception("seed %s failed; no output directory was created", seed)
            raise
    report = dict(
        schema_version=SCHEMA_VERSION,
        exploratory=True,
        preregistration="docs/research/service-resid-q90-20261210/max-agg-prereg.md",
        threshold_key=THRESHOLD_KEY,
        parents=dict(
            prepared=prepared_ref, b_runs={str(s): _reference(runs[s]) for s in FROZEN_SEEDS}
        ),
        per_seed={str(seed): value for seed, value in per_seed.items()},
        gate=evaluate_gate(per_seed),
    )
    args.output.mkdir(parents=True)
    (args.output / OUTPUT_NAME).write_text(json.dumps(report, indent=2, allow_nan=False))
    sys.stdout.write(json.dumps(report["gate"]["failed_criteria"]) + "\n")


if __name__ == "__main__":
    main()
