"""Read-only independent audit of a final Interface-Health v0.2 evaluation."""

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


SEEDS = (7, 13, 23, 37, 73)
FAMILIES = {
    "L3": ("L1", "L3-Dense", "L3-Linear"),
    "LBP": ("LBP-Add", "LBP-Mask", "LBP-Shift"),
    "NODE": ("NODE-Fixed", "NODE-Stump"),
}
ARM_ORDER = ("A0", "A-split", "A-Single") + tuple(
    arm for family, ablations in FAMILIES.items() for arm in (family, *ablations)
)
FULL_OFF = {
    arm: ("A-Full", "A-Off") if arm == "A-split" else (f"{arm}-Full", f"{arm}-Off")
    for arm in ARM_ORDER[1:]
}
PATH_TO_ARM = {"A0": "A0", **{path: arm for arm, paths in FULL_OFF.items() for path in paths}}
MAIN_PATHS = ["A0", "A-Full", "A-Off", *FULL_OFF["A-Single"], *(f"{arm}-Full" for arm in FAMILIES)]
VERSIONS = {
    "main": "tt_normal_test_and_controlled_positive_v3_pool_dns_excluded",
    "local": "tt_per_case_balanced_v2_pool_dns_excluded",
}
PROTECTED = (
    "Lv_D_TRANSACTION_timeout_20261017T042021Z_3fe5039544954db2_em",
    "Lv_S_HTTPABORT_preserve_20261017T072058Z_daa34643ee434ee4_em",
)
NORMAL = "normal_run_reference"
METRICS = ("auroc", "ap", "q99_recall", "q99_fpr", "q99_normal_fpr", "coverage")
IDENTITY = ["case_id", "canonical_service_id", "window_start_ms"]
LABELS = ["case_id", "label", "label_source", "scored"]
ATOL = 1e-12


def require(condition, message):
    if not condition:
        raise ValueError(message)


def equal(actual, expected, where):
    if isinstance(expected, dict) and isinstance(actual, dict):
        require(actual.keys() == expected.keys(), f"{where}: JSON keys differ")
        for key in expected:
            equal(actual[key], expected[key], f"{where}/{key}")
        return
    if type(expected) is float:
        match = type(actual) in (int, float) and math.isclose(actual, expected, rel_tol=0, abs_tol=ATOL)
    else:
        match = type(actual) is type(expected) and actual == expected
    require(match, f"{where}: published={actual!r}, recomputed={expected!r}")


def read_json(path):
    def unique_keys(items):
        result = dict(items)
        require(len(result) == len(items), f"{path}: duplicate JSON keys")
        return result

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def locked_hash(payload):
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def verify_manifest(root, pinned_digest):
    path = root / "manifest.json"
    require(path.is_file() and not path.is_symlink(), "Missing final evaluation manifest")
    digest = sha256(path)
    require(pinned_digest is None or digest == pinned_digest, "Manifest SHA256 mismatch")
    manifest = read_json(path)
    require(manifest["schema"] == "service-prior-trio-evaluation-v1", "Wrong manifest schema")
    expected = {"protocol.json", "provenance.json", "summary.json", "comparisons.json", "report.md"}
    expected.update(
        f"{seed}/{path_name}/{filename}"
        for seed in SEEDS
        for path_name in PATH_TO_ARM
        for filename in ("record.json", "calibration.parquet", "main.parquet", "local.parquet")
    )
    files = set()
    for entry in root.rglob("*"):
        require(not entry.is_symlink(), f"Symlink in evaluation directory: {entry}")
        if entry.is_file():
            files.add(entry.relative_to(root).as_posix())
    require(files == expected | {"manifest.json"}, "Wrong on-disk evaluation inventory")
    require(manifest["artifacts"].keys() == expected, "Wrong manifest inventory")
    for name in sorted(expected):
        artifact = root / name
        stamp = manifest["artifacts"][name]
        require(
            stamp["bytes"] == artifact.stat().st_size and stamp["sha256"] == sha256(artifact),
            f"Artifact checksum/size mismatch: {name}",
        )
    return digest, manifest["matrix_sha256"]


def read_table(path, identity_sha256):
    table = pd.read_parquet(path).set_index("sample_id", verify_integrity=True)
    require(
        len(table) and all(isinstance(sid, str) and sid for sid in table.index)
        and not table[IDENTITY].isna().any().any() and not table.duplicated(IDENTITY).any(),
        f"{path}: invalid window identity",
    )
    identity = table[IDENTITY].reset_index().to_dict("records")
    require(locked_hash({"rows": identity}) == identity_sha256, f"{path}: identity lock mismatch")
    return table


def verify_alarms(table, scored, q99, where):
    selected = table.loc[scored]
    scores = selected.score.to_numpy(dtype=np.float64)
    require(np.isfinite(scores).all(), f"{where}: nonfinite score")
    require(
        table.q99.notna().all() and table.q99.eq(q99).all(), f"{where}: stored q99 differs"
    )
    alarms = pd.Series(scores > q99, index=selected.index)
    require(
        selected.prediction.notna().all() and selected.prediction.eq(alarms.astype(int)).all(),
        f"{where}: prediction differs from strict score > q99",
    )
    require(
        table.loc[~scored, ["score", "value_loss", "availability_loss", "prediction"]].isna().all().all(),
        f"{where}: score or prediction on unscored row",
    )
    return selected.assign(alarm=alarms)


def calibrate(table, protocol, where):
    require(table.index.tolist() == protocol["calibration_ids"], f"{where}: calibration IDs differ")
    case_ids = table.case_id.unique()
    require(
        len(case_ids) == 1 and case_ids[0].startswith("Normal_")
        and protocol["case_splits"].get(case_ids[0]) == ["calibration"],
        f"{where}: calibration is not the independent Normal split",
    )
    scores = table.score.to_numpy(dtype=np.float64)
    require(np.isfinite(scores).all(), f"{where}: nonfinite calibration score")
    q99 = float(np.quantile(scores, 0.99, method="linear"))
    verify_alarms(table, pd.Series(True, index=table.index), q99, where)
    return q99


def cell(eligible, scored):
    positive = scored.label.eq(1)
    negative = ~positive
    normal = scored.label_source.eq(NORMAL)
    pos, neg, normal_n = (int(mask.sum()) for mask in (positive, negative, normal))
    tp, fp, normal_fp = (int((scored.alarm & mask).sum()) for mask in (positive, negative, normal))
    dual = bool(pos and neg)
    return dict(
        auroc=float(roc_auc_score(scored.label, scored.score)) if dual else None,
        ap=float(average_precision_score(scored.label, scored.score)) if dual else None,
        reason=None if dual else "single_class" if len(scored) else "empty",
        eligible=eligible, scored=len(scored), coverage=len(scored) / eligible,
        positive=pos, negative=neg, tp=tp, fp=fp, normal_scored=normal_n, normal_fp=normal_fp,
        q99_recall=tp / pos if pos else None, q99_fpr=fp / neg if neg else None,
        q99_normal_fpr=normal_fp / normal_n if normal_n else None,
    )


def score_scope(table, scope, q99, protocol, where):
    locked = protocol[scope]
    require(
        locked["evaluation_version"] == VERSIONS[scope] and table.evaluation_version.notna().all()
        and table.evaluation_version.eq(VERSIONS[scope]).all(), f"{where}: wrong evaluation version",
    )
    require(
        not table[LABELS].isna().any().any() and pd.api.types.is_bool_dtype(table.scored)
        and table.label.isin([0, 1]).all() and not (table.label_source.eq(NORMAL) & table.label.eq(1)).any(),
        f"{where}: invalid evaluation label or scored mask",
    )
    require(
        all(protocol["case_splits"].get(name) == ["test"] for name in table.case_id.unique()),
        f"{where}: non-test Case",
    )
    ids = sorted(table.index[table.scored])
    require(
        locked["rows_sha256"] == locked_hash({"rows": table[LABELS].reset_index().to_dict("records")})
        and ids == locked["ids"] and locked["ids_sha256"] == locked_hash({"ids": ids})
        and set(table.index[~table.scored]) == set(locked["unscored"])
        and (len(table), len(ids)) == (locked["eligible"], locked["scored"]),
        f"{where}: labels/scored IDs differ from locked membership",
    )
    selected = verify_alarms(table, table.scored, q99, where)
    pooled = cell(len(table), selected)
    require(pooled["reason"] is None, f"{where}: missing pooled binary metrics")
    return dict(
        pooled=pooled,
        per_case={name: cell(len(group), selected.loc[selected.case_id.eq(name)])
                  for name, group in table.groupby("case_id", sort=True)},
    )


def stats(values):
    complete = None not in values
    return dict(
        by_seed=dict(zip(map(str, SEEDS), values)),
        mean=math.fsum(values) / len(SEEDS) if complete else None,
        std=float(np.std(values, ddof=1)) if complete else None,
    )


def compare_cells(left, right):
    deltas = {
        metric: [None if None in (lhs[metric], rhs[metric]) else lhs[metric] - rhs[metric]
                 for lhs, rhs in zip(left, right)]
        for metric in METRICS
    }
    auc, ap = deltas["auroc"], deltas["ap"]
    gain = votes = stable = None
    if None not in auc and None not in ap:
        gain = bool(math.fsum(auc) > 0 and math.fsum(ap) > 0)
        votes = sum(auc_delta > 0 and ap_delta > 0 for auc_delta, ap_delta in zip(auc, ap))
        stable = gain and votes >= 4
    return {**{metric: stats(values) for metric, values in deltas.items()},
            "dual_gain": gain, "dual_votes": votes, "stable": stable}


def required_pairs():
    tags = defaultdict(list)
    for path in PATH_TO_ARM:
        for baseline, tag in (("A0", "against_a0"), ("A-Off", "against_a_off")):
            if path != baseline:
                tags[path, baseline].append(tag)
    for left, right in combinations(FAMILIES, 2):
        tags[f"{left}-Full", f"{right}-Full"].append("candidate_full_pair")
    for full, off in FULL_OFF.values():
        tags[off, full].append("same_checkpoint_off_minus_full")
    for arm, ablations in FAMILIES.items():
        full, off = FULL_OFF[arm]
        for baseline in ("A-Single-Full", "A-Full", *(f"{abl}-Full" for abl in ablations)):
            tags[full, baseline].append("structure_control")
        for baseline in ("A0", "A-Off", "A-Single-Off", *(f"{abl}-Off" for abl in ablations)):
            tags[off, baseline].append("training_control")
    tags["A-Off", "A-Single-Off"].append("split_vs_single_off")
    return tags


def cells(reports, path, scope, case=None):
    groups = [reports[path][seed][scope] for seed in SEEDS]
    return [group["pooled"] if case is None else group["per_case"][case] for group in groups]


def alarm_counts(report, key):
    if key == "normal_alarm":
        main = report["main"]["pooled"]
        return main["normal_fp"], main["normal_scored"]
    case = report["main"]["per_case"].get(key, {})
    return case.get("tp", 0), case.get("positive", 0)


def compare_paths(reports, candidate, baseline, tags):
    comparison = dict(candidate=candidate, baseline=baseline, tags=tags)
    for scope in VERSIONS:
        case_ids = reports[candidate][SEEDS[0]][scope]["per_case"]
        comparison[scope] = dict(
            pooled=compare_cells(cells(reports, candidate, scope), cells(reports, baseline, scope)),
            per_case={case: compare_cells(cells(reports, candidate, scope, case),
                                          cells(reports, baseline, scope, case)) for case in case_ids},
        )
    protection, exact_means = {}, []
    for key in ("normal_alarm", *PROTECTED):
        differences = []
        for seed in SEEDS:
            left_n, left_d = alarm_counts(reports[candidate][seed], key)
            right_n, right_d = alarm_counts(reports[baseline][seed], key)
            differences.append(Fraction(left_n, left_d) - Fraction(right_n, right_d)
                               if left_d and right_d else None)
        protection[key] = stats([float(value) if value is not None else None for value in differences])
        exact_means.append(sum(differences) / len(SEEDS) if None not in differences else None)
    comparison["protection_deltas"] = protection
    votes = comparison["main"]["pooled"]["dual_votes"]
    comparison["a0_protection_pass"] = None
    if baseline == "A0" and votes is not None and None not in exact_means:
        normal, transaction, httpabort = exact_means
        comparison["a0_protection_pass"] = (
            votes >= 4 and normal <= Fraction(1, 500) and min(transaction, httpabort) >= Fraction(-1, 100)
        )
    return comparison


def verify_summary(root, reports, comparisons, records):
    summary = read_json(root / "summary.json")
    equal(summary["main_table_paths"], MAIN_PATHS, "summary/main_table_paths")
    equal(summary["appendix_paths"], list(PATH_TO_ARM), "summary/appendix_paths")
    equal(summary["automatic_replacement"], False, "summary/automatic_replacement")
    require(summary["paths"].keys() == PATH_TO_ARM.keys(), "summary: wrong paths")
    for path, published in summary["paths"].items():
        equal(published["by_seed"], {str(seed): records[path][seed] for seed in SEEDS}, f"summary/{path}/by_seed")
        for scope in VERSIONS:
            values = cells(reports, path, scope)
            expected = {metric: stats([value[metric] for value in values]) for metric in METRICS}
            equal(published[scope], expected, f"summary/{path}/{scope}")
        for baseline, field in (("A0", "versus_a0"), ("A-Off", "versus_a_off")):
            comparison = comparisons.get(f"{path} - {baseline}", {})
            equal(published[field], comparison.get("protection_deltas"), f"summary/{path}/{field}")

    decisions = {}
    for arm, ablations in FAMILIES.items():
        full, off = FULL_OFF[arm]
        main = comparisons[f"{full} - A0"]["main"]["pooled"]
        decisions[full] = dict(
            overall_dual_gain=main["dual_gain"], stable_over_a0=main["stable"],
            stable_over_controls={
                baseline: comparisons[f"{full} - {baseline}"]["main"]["pooled"]["stable"]
                for baseline in ("A-Single-Full", "A-Full", *(f"{abl}-Full" for abl in ablations))
            },
            ablations_still_gain_vs_a0={
                f"{abl}-Full": comparisons[f"{abl}-Full - A0"]["main"]["pooled"]["dual_gain"]
                for abl in ablations
            },
            off_dual_gain_vs_a0=comparisons[f"{off} - A0"]["main"]["pooled"]["dual_gain"],
            a0_protection_pass=comparisons[f"{full} - A0"]["a0_protection_pass"],
            replacement="manual_review_only",
        )
    equal(summary["primary_decisions"], decisions, "summary/primary_decisions")


def audit(root, pinned_digest=None):
    digest, matrix_digest = verify_manifest(root, pinned_digest)
    protocol = read_json(root / "protocol.json")
    provenance = read_json(root / "provenance.json")
    require(provenance["matrix_sha256"] == matrix_digest, "Provenance matrix digest differs")
    require(provenance["checkpoints"].keys() == set(map(str, SEEDS)), "Wrong checkpoint seeds")
    cal_ids = protocol["calibration_ids"]
    require(
        cal_ids == sorted(set(cal_ids)) and protocol["calibration_ids_sha256"] == locked_hash({"ids": cal_ids}),
        "Calibration ID lock differs",
    )
    reports, records = defaultdict(dict), defaultdict(dict)
    checkpoints = set()
    counts = Counter()
    for seed in SEEDS:
        bindings = provenance["checkpoints"][str(seed)]
        require(bindings.keys() == set(ARM_ORDER), f"{seed}: wrong checkpoint arms")
        checkpoint_usage = Counter()
        for path, arm in PATH_TO_ARM.items():
            tag = f"{seed}/{path}"
            folder = root / str(seed) / path
            record = read_json(folder / "record.json")
            check = bindings[arm]
            equal(record["checkpoint"], check, f"{tag}/checkpoint")
            require(
                type(record["seed"]) is int and (record["seed"], record["path"], record["arm"]) == (seed, path, arm)
                and record["export_checked"] is path.endswith("-Off"), f"{tag}: wrong path identity",
            )
            for field in ("checkpoint_sha256", "manifest_sha256"):
                require(re.fullmatch(r"[a-f0-9]{64}", check[field]), f"{tag}: invalid {field}")
            require(check["checkpoint"] and check["manifest"], f"{tag}: empty checkpoint binding")
            checkpoint_usage[check["checkpoint"]] += 1
            cal = read_table(folder / "calibration.parquet", protocol["calibration_identity_sha256"])
            q99 = calibrate(cal, protocol, f"{tag}/calibration")
            equal(record["q99"], q99, f"{tag}/q99")
            counts["calibrations"] += 1
            rebuilt = {}
            for scope in VERSIONS:
                table = read_table(folder / f"{scope}.parquet", protocol[scope]["identity_sha256"])
                rebuilt[scope] = score_scope(table, scope, q99, protocol, f"{tag}/{scope}")
                equal(record[scope], rebuilt[scope], f"{tag}/{scope}")
                counts["score_tables"] += 1
            reports[path][seed] = rebuilt
            records[path][seed] = record
            counts["seed_paths"] += 1
        require(
            Counter(checkpoint_usage.values()) == {1: 1, 2: 13} and not checkpoints.intersection(checkpoint_usage),
            f"{seed}: not one A0 checkpoint plus 13 distinct same-weight Full/Off pairs",
        )
        checkpoints.update(checkpoint_usage)
        counts["same_checkpoint_pairs"] += sum(count == 2 for count in checkpoint_usage.values())

    require(counts == {"seed_paths": 135, "calibrations": 135, "score_tables": 270, "same_checkpoint_pairs": 65}
            and len(checkpoints) == 70, "Wrong v0.2 experiment counts")
    comparisons = {
        f"{left} - {right}": compare_paths(reports, left, right, tags)
        for (left, right), tags in required_pairs().items()
    }
    equal(read_json(root / "comparisons.json"), comparisons, "comparisons")
    verify_summary(root, reports, comparisons, records)
    return dict(status="passed", **counts, checkpoints=len(checkpoints),
                comparison_pairs=len(comparisons), manifest_sha256=digest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path, help="Final published evaluation directory")
    parser.add_argument("--manifest-sha256", help="Optional independently recorded manifest digest")
    args = parser.parse_args()
    try:
        result = audit(args.evaluation, args.manifest_sha256)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        print(f"external audit failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
