"""Post-hoc diagnostics for the resid-q90 B arm.

Not preregistered and not part of any gate. These numbers only explain the preregistered
diagnostics: why the fit/calibration q90 ratio is meaningless on constant fields, why
event_count and observation_count sit near 0.5, and why preserve windows exceed q90 without
gaining recall. Nothing here feeds back into the reference, the thresholds or the scores: the
reference, the excess and the q99 thresholds are rebuilt from the published cache and checked
against the published artifacts, and the script fails when they differ.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import service_resid_q90 as b_script
from scripts.audit_gru_candidates import artifact
from scripts.service_model import _reference, check_run, read_prepared
from src.service.modeling.data import load_inputs
from src.service.modeling.resid_q90 import QUANTILE, excess_loss, fit_q90_reference
from src.service.modeling.temporal import temporal_inputs

logger = logging.getLogger(__name__)

SEEDS = (1, 2, 42)
SPLITS = b_script.SPLITS
FIELDS = b_script.FIELDS
N_FIELDS = len(FIELDS)
PRESERVE_CASES = b_script.PRESERVE_CASES
PRIMARY_QUANTILE = b_script.PRIMARY_QUANTILE
THRESHOLD_KEY = b_script.THRESHOLD_KEY
CONSTANT_FIELDS = b_script.CONSTANT_FIELDS
# 这三个字段的 fit q90 在全局 q90 上就是浮点噪声，参照实际由下限 1e-4 决定。
DEGENERATE_FIELDS = ("process_count", "error_rate", "unmatched_count")
MIN_COUNT = 32
SHAPE_QUANTILES = (0.5, 0.75, 0.9)
SUMMARY_QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)
CONTEXT_VALUES = slice(0, N_FIELDS)
CONTEXT_OBSERVED = slice(N_FIELDS, 2 * N_FIELDS)
_finite = b_script._finite


def _keep(excluded):
    return [k for k, field in enumerate(FIELDS) if field not in excluded]


def _summary(values, probs=SUMMARY_QUANTILES):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return dict(count=0, mean=None, **{f"q{int(p * 100)}": None for p in probs})
    result = dict(count=int(len(values)), mean=_finite(values.mean()))
    result.update({f"q{int(p * 100)}": _finite(np.quantile(values, p)) for p in probs})
    return result


def _spread(values):
    values = [value for value in values if value is not None]
    return dict(
        services=len(values),
        median_ratio=_finite(np.median(values)) if values else None,
        min_ratio=_finite(min(values)) if values else None,
        max_ratio=_finite(max(values)) if values else None,
        below_0_8=sum(value < 0.8 for value in values),
    )


def coverage(r, observed, bounds, rows):
    """Share of observed positions whose residual is at or below the reference bound."""
    seen = observed[rows]
    covered = seen & (r[rows] <= bounds[rows])
    counts = seen.sum(0)
    return dict(
        windows=int(rows.sum()),
        observed_positions=int(seen.sum()),
        overall=_finite(covered.sum() / seen.sum()) if seen.any() else None,
        per_field={
            field: _finite(covered[:, k].sum() / counts[k]) if counts[k] else None
            for k, field in enumerate(FIELDS)
        },
    )


def service_coverage(r, observed, bounds, service, rows, services, min_count=MIN_COUNT):
    """Per field: the distribution of the coverage across services with enough observations."""
    per_field = {}
    for k, field in enumerate(FIELDS):
        values = []
        for name in services:
            hit = rows & (service == name)
            seen = observed[hit, k]
            if seen.sum() >= min_count:
                values.append(float((r[hit, k][seen] <= bounds[hit, k][seen]).mean()))
        per_field[field] = dict(
            services=len(values),
            median=_finite(np.median(values)) if values else None,
            min=_finite(min(values)) if values else None,
            max=_finite(max(values)) if values else None,
            below_0_8=sum(value < 0.8 for value in values),
        )
    return per_field


def reference_table(r, observed, service, reference, rows):
    """Fit vs calibration q90 per service x field.

    The ratio is reported only when the calibration q90 is at or above the scoring floor:
    below the floor the denominator is at the scale where the floor decides the score, and
    for the degenerate fields it is floating-point noise (1e-14 to 1e-38). The difference is
    always reported.
    """
    floor = np.asarray(reference.floor, dtype=float)
    by_service = {}
    for name in reference.services:
        hit = rows & (service == name)
        entry = dict(
            fit_q90=[], calibration_q90=[], diff=[], ratio=[], below_floor=[], calibration_n=[]
        )
        for k in range(N_FIELDS):
            fitted = float(reference.q90[name][k])
            seen = r[hit, k][observed[hit, k]]
            held = float(np.quantile(seen, QUANTILE)) if len(seen) else None
            entry["fit_q90"].append(fitted)
            entry["calibration_q90"].append(held)
            entry["calibration_n"].append(int(len(seen)))
            entry["diff"].append(_finite(held - fitted) if held is not None else None)
            entry["below_floor"].append(None if held is None else bool(held < floor[k]))
            entry["ratio"].append(
                _finite(fitted / held) if held is not None and held >= floor[k] else None
            )
        by_service[name] = entry
    by_field = {}
    for k, field in enumerate(FIELDS):
        entries = [
            entry for entry in by_service.values() if entry["calibration_q90"][k] is not None
        ]
        ratios = [entry["ratio"][k] for entry in entries if entry["ratio"][k] is not None]
        by_field[field] = dict(
            services_total=len(by_service),
            services_with_ratio=len(ratios),
            services_below_floor=sum(1 for entry in entries if entry["below_floor"][k]),
            services_unobserved=len(by_service) - len(entries),
            median_ratio=_finite(np.median(ratios)) if ratios else None,
            min_ratio=_finite(min(ratios)) if ratios else None,
            max_ratio=_finite(max(ratios)) if ratios else None,
            below_0_8=sum(value < 0.8 for value in ratios),
            median_diff=(
                _finite(np.median([entry["diff"][k] for entry in entries])) if entries else None
            ),
        )
    return dict(by_service=by_service, by_field=by_field)


def shape_ratios(r, observed, service, rows_fit, rows_cal, reference, min_count=MIN_COUNT):
    """Per field: median across services of the fit/calibration residual quantile ratio."""
    floor = np.asarray(reference.floor, dtype=float)
    per_field = {field: [] for field in FIELDS}
    for name in reference.services:
        fit_rows = rows_fit & (service == name)
        cal_rows = rows_cal & (service == name)
        for k, field in enumerate(FIELDS):
            a = r[fit_rows, k][observed[fit_rows, k]]
            b = r[cal_rows, k][observed[cal_rows, k]]
            if len(a) < min_count or len(b) < min_count:
                continue
            fitted = np.quantile(a, SHAPE_QUANTILES)
            held = np.quantile(b, SHAPE_QUANTILES)
            per_field[field].append(
                [_finite(x / y) if y >= floor[k] else None for x, y in zip(fitted, held)]
            )
    return {
        field: dict(
            services=len(entries),
            median_ratio={
                f"q{int(p * 100)}": (
                    _finite(np.median([entry[i] for entry in entries if entry[i] is not None]))
                    if any(entry[i] is not None for entry in entries)
                    else None
                )
                for i, p in enumerate(SHAPE_QUANTILES)
            },
        )
        for field, entries in per_field.items()
    }


def control_reference(
    values, observed, context, service, rows_fit, rows_cal, services, min_count=MIN_COUNT
):
    """Fit/calibration q90 ratio of two predictors that never saw A0.

    median: predict the service's fit median of the field. persistence: predict the previous
    window's value. A ratio near 1 means calibration is no harder than fit for that predictor,
    so a low A0 ratio is A0's in-sample fit; a ratio as low as A0's points at the split itself.
    """
    values = np.asarray(values, dtype=float)
    context = np.asarray(context)
    previous = context[:, -1, CONTEXT_VALUES].astype(float)
    previous_seen = context[:, -1, CONTEXT_OBSERVED] > 0
    has_previous = context[:, -1, -1] > 0
    by_field = {}
    for k, field in enumerate(FIELDS):
        median_ratios, persistence_ratios, level_shifts, iqr_ratios = [], [], [], []
        for name in services:
            fit_rows = rows_fit & (service == name)
            cal_rows = rows_cal & (service == name)
            a = values[fit_rows, k][observed[fit_rows, k]]
            b = values[cal_rows, k][observed[cal_rows, k]]
            if len(a) >= min_count and len(b) >= min_count:
                center = np.median(a)
                fit_q90 = np.quantile((a - center) ** 2, QUANTILE)
                cal_q90 = np.quantile((b - center) ** 2, QUANTILE)
                if cal_q90 > 0:
                    median_ratios.append(float(fit_q90 / cal_q90))
                level_shifts.append(float(np.median(b) - center))
                fit_iqr = np.quantile(a, 0.75) - np.quantile(a, 0.25)
                if fit_iqr > 0:
                    iqr_ratios.append(
                        float((np.quantile(b, 0.75) - np.quantile(b, 0.25)) / fit_iqr)
                    )
            fit_previous = fit_rows & has_previous & previous_seen[:, k] & observed[:, k]
            cal_previous = cal_rows & has_previous & previous_seen[:, k] & observed[:, k]
            if fit_previous.sum() >= min_count and cal_previous.sum() >= min_count:
                fit_q90 = np.quantile(
                    (values[fit_previous, k] - previous[fit_previous, k]) ** 2, QUANTILE
                )
                cal_q90 = np.quantile(
                    (values[cal_previous, k] - previous[cal_previous, k]) ** 2, QUANTILE
                )
                if cal_q90 > 0:
                    persistence_ratios.append(float(fit_q90 / cal_q90))
        by_field[field] = dict(
            median_predictor=_spread(median_ratios),
            persistence_predictor=_spread(persistence_ratios),
            median_level_shift=_finite(np.median(level_shifts)) if level_shifts else None,
            median_iqr_ratio=_finite(np.median(iqr_ratios)) if iqr_ratios else None,
        )
    return by_field


def rank_within(scores, reference):
    """Share of reference scores strictly below each score."""
    reference = np.sort(np.asarray(reference, dtype=float))
    if not len(reference):
        raise ValueError("rank reference must not be empty")
    return np.searchsorted(reference, np.asarray(scores, dtype=float), side="left") / len(reference)


def _case_rows(label, case, evaluation, key):
    matched = np.array([key in name for name in case.tolist()], dtype=bool)
    return evaluation & (label == 1.0) & matched


def preserve_report(
    r,
    observed,
    bounds,
    label,
    case,
    evaluation,
    excess,
    availability,
    scores,
    calibration,
    thresholds,
):
    result = {}
    for key in PRESERVE_CASES:
        hit = _case_rows(label, case, evaluation, key)
        if not hit.any():
            result[key] = dict(status="case_not_found", matched_case_ids=[], positive_windows=0)
            continue
        seen = observed[hit]
        exceeded = seen & (r[hit] > bounds[hit])
        per_window = np.where(seen, np.maximum(r[hit] - bounds[hit], 0.0), 0.0)
        total = float(per_window.sum())
        ranks = {
            name: rank_within(values[hit], values[calibration]) for name, values in scores.items()
        }
        result[key] = dict(
            status="ok",
            matched_case_ids=sorted(set(case[hit].tolist())),
            positive_windows=int(hit.sum()),
            any_field_exceed_rate=_finite(exceeded.any(1).mean()),
            any_field_exceed_rate_excluding_degenerate=_finite(
                exceeded[:, _keep(DEGENERATE_FIELDS)].any(1).mean()
            ),
            any_field_exceed_rate_excluding_constant=_finite(
                exceeded[:, _keep(CONSTANT_FIELDS)].any(1).mean()
            ),
            field_exceed_rate={
                field: (
                    _finite(exceeded[:, k].sum() / seen[:, k].sum()) if seen[:, k].any() else None
                )
                for k, field in enumerate(FIELDS)
            },
            field_share_of_excess={
                field: _finite(per_window[:, k].sum() / total) if total else 0.0
                for k, field in enumerate(FIELDS)
            },
            excess=_summary(excess[hit]),
            availability_loss=_summary(availability[hit]),
            b1=_summary(scores["B1"][hit]),
            a0=_summary(scores["A0"][hit]),
            b1_recall_q99=_finite((scores["B1"][hit] > thresholds["B1"]).mean()),
            a0_recall_q99=_finite((scores["A0"][hit] > thresholds["A0"]).mean()),
            b1_rank_in_calibration=_summary(ranks["B1"]),
            a0_rank_in_calibration=_summary(ranks["A0"]),
            b1_rank_0_90_to_0_99=int(((ranks["B1"] >= 0.9) & (ranks["B1"] < 0.99)).sum()),
        )
    return result


def group_summary(excess, label, case, evaluation, calibration):
    preserve = np.zeros(len(excess), dtype=bool)
    for key in PRESERVE_CASES:
        preserve |= _case_rows(label, case, evaluation, key)
    positive = evaluation & (label == 1.0)
    groups = dict(
        calibration_normal=calibration,
        test_normal=evaluation & (label == 0.0),
        test_positive_other=positive & ~preserve,
        preserve_positive=preserve,
    )
    return {name: _summary(excess[rows]) for name, rows in groups.items()}


def single_field_table(r, observed, bounds, label, case, evaluation, calibration):
    """Each field's own exceedance as a score, thresholded at its own calibration Normal q99."""
    per_field = np.where(observed, np.maximum(r - bounds, 0.0), 0.0)
    test_normal = evaluation & (label == 0.0)
    table = {}
    for k, field in enumerate(FIELDS):
        threshold = float(np.quantile(per_field[calibration, k], PRIMARY_QUANTILE, method="linear"))
        entry = dict(
            threshold=threshold,
            test_normal_false_alarms=int((per_field[test_normal, k] > threshold).sum()),
        )
        for key in PRESERVE_CASES:
            hit = _case_rows(label, case, evaluation, key)
            entry[f"{key}_recall"] = (
                _finite((per_field[hit, k] > threshold).mean()) if hit.any() else None
            )
        table[field] = entry
    return table


def _same_reference(left, right):
    if list(left["services"]) != list(right["services"]) or list(left["fields"]) != list(
        right["fields"]
    ):
        return False
    for name in ("global_q90", "floor"):
        if not np.allclose(left[name], right[name], rtol=1e-12, atol=0):
            return False
    for service in left["services"]:
        if not np.array_equal(left["counts"][service], right["counts"][service]):
            return False
        if not np.allclose(left["q90"][service], right["q90"][service], rtol=1e-12, atol=0):
            return False
    return True


def run_seed(cache, label, case, evaluation, values, context, published):
    label = np.asarray(label, dtype=float)
    case = np.asarray(case).astype(str)
    split = np.asarray(cache["split"])
    service = np.asarray(cache["service"])
    size = len(split)
    if label.shape != (size,) or case.shape != (size,):
        raise ValueError("label and case must have one entry per cached window")
    if set(split.tolist()) - set(SPLITS):
        raise ValueError("cache split must be fit/calibration/test")
    evaluation = split == "test" if evaluation is None else np.asarray(evaluation, dtype=bool)
    if evaluation.shape != (size,) or (split[evaluation] != "test").any():
        raise ValueError("evaluation must select test windows only")
    values = np.asarray(values, dtype=float)
    context = np.asarray(context)
    if values.shape != (size, N_FIELDS):
        raise ValueError("values must be one 12-vector per cached window")
    # 28 列 = 12 值 + 12 观测位 + 3 可用性 + 1 有效位；列布局不符时 persistence 对照会读错列。
    if context.shape != (size, 4, 2 * N_FIELDS + 4):
        raise ValueError("context must be (windows, 4, 28): values, observed, availability, flag")

    fit = b_script.fit_normal_mask(split, label)
    calibration = b_script.calibration_mask(split, label)
    r = np.asarray(cache["r"], dtype=float)
    observed = np.asarray(cache["observed"], dtype=bool)
    reference = fit_q90_reference(r, observed, service, fit)
    if not _same_reference(b_script._reference_state(reference), published["reference_state"]):
        raise ValueError("rebuilt q90 reference differs from the published B reference state")
    bounds = np.stack([reference.q90[name] for name in service.tolist()])
    excess = excess_loss(r, observed, service, reference)
    if not np.allclose(excess, np.asarray(published["excess"], dtype=float), rtol=0, atol=1e-9):
        raise ValueError("rebuilt excess differs from the published B window scores")
    availability = np.asarray(cache["availability_loss"], dtype=float)
    scores = {"A0": np.asarray(cache["a0_score"], dtype=float), "B1": excess + availability}
    thresholds = {
        name: float(np.quantile(values_[calibration], PRIMARY_QUANTILE, method="linear"))
        for name, values_ in scores.items()
    }
    for name, value in thresholds.items():
        if abs(value - published["thresholds"][name]["thresholds"][THRESHOLD_KEY]) > 1e-12:
            raise ValueError(f"{name} q99 threshold differs from the published B thresholds")
    for name, values_ in scores.items():
        table = b_script.per_case_table(values_, label, case, evaluation, thresholds[name])
        if published["per_case"].get(name) != table:
            raise ValueError(f"{name} per-case table differs from the published B per-case table")

    return dict(
        windows={part: int((split == part).sum()) for part in SPLITS},
        thresholds=thresholds,
        coverage=dict(
            fit=coverage(r, observed, bounds, fit),
            calibration=coverage(r, observed, bounds, calibration),
            calibration_by_service=service_coverage(
                r, observed, bounds, service, calibration, reference.services
            ),
        ),
        reference_table=reference_table(r, observed, service, reference, calibration),
        shape_ratios=shape_ratios(r, observed, service, fit, calibration, reference),
        control_reference=control_reference(
            values, observed, context, service, fit, calibration, reference.services
        ),
        preserve=preserve_report(
            r,
            observed,
            bounds,
            label,
            case,
            evaluation,
            excess,
            availability,
            scores,
            calibration,
            thresholds,
        ),
        excess_by_group=group_summary(excess, label, case, evaluation, calibration),
        single_field=single_field_table(r, observed, bounds, label, case, evaluation, calibration),
    )


def cross_seed(seeds):
    def per_field(pick):
        return {
            field: {seed: pick(data, field) for seed, data in seeds.items()} for field in FIELDS
        }

    return dict(
        calibration_coverage=per_field(
            lambda data, field: data["coverage"]["calibration"]["per_field"][field]
        ),
        median_ratio=per_field(
            lambda data, field: data["reference_table"]["by_field"][field]["median_ratio"]
        ),
        median_predictor_ratio=per_field(
            lambda data, field: data["control_reference"][field]["median_predictor"]["median_ratio"]
        ),
        persistence_predictor_ratio=per_field(
            lambda data, field: data["control_reference"][field]["persistence_predictor"][
                "median_ratio"
            ]
        ),
    )


def _label_tables(tables, outer, cache):
    labels = tables.labels.set_index("sample_id").loc[cache["sample_id"]]
    outer_label = outer.labels.set_index("sample_id").loc[cache["sample_id"], "label"]
    if not labels.label.fillna(-1).eq(outer_label.fillna(-1)).all():
        raise ValueError("Evaluation labels differ from the prepared run labels")
    return labels.label.to_numpy(float), labels.case_id.astype(str).to_numpy()


def _load_seed(run_dir, outer, tables):
    check_run(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    config = json.loads(artifact(run_dir, manifest, "resolved_config").read_text())
    if config.get("schema_version") != b_script.EXPECTED_CONFIG["schema_version"]:
        raise ValueError(f"{run_dir} is not a B arm run")
    cache = b_script.load_cache(artifact(run_dir, manifest, "cache"))
    b_script.verify_cache(cache)
    baseline = Path(manifest["provenance"]["parents"]["baseline"]["path"])
    check_run(baseline)
    baseline_manifest = json.loads((baseline / "manifest.json").read_text())
    checkpoint = torch.load(
        artifact(baseline, baseline_manifest, "model"), map_location="cpu", weights_only=True
    )
    if b_script._checkpoint_seed(checkpoint) != config.get("seed"):
        raise ValueError("A0 checkpoint seed does not match the B run seed")
    prior = checkpoint.get("availability_prior")
    if prior is None:
        raise ValueError("A0 checkpoint lacks its availability prior")
    inputs = temporal_inputs(outer, 4, availability_prior=prior)
    if list(inputs["feature_order"]) != list(FIELDS):
        raise ValueError("prepared feature order differs from the B arm field order")
    lookup = {sample: index for index, sample in enumerate(inputs["ids"])}
    rows = np.array([lookup[sample] for sample in cache["sample_id"].tolist()])
    if not np.array_equal(np.asarray(inputs["observed"][rows], dtype=bool), cache["observed"]):
        raise ValueError("prepared observed mask differs from the cached one")
    label, case = _label_tables(tables, outer, cache)
    evaluation = np.isin(cache["sample_id"], sorted(outer.lists.main_test))
    b_script.check_evaluation_counts(cache["split"], label, evaluation)
    published = dict(
        reference_state=json.loads(artifact(run_dir, manifest, "reference_state").read_text()),
        thresholds=json.loads(artifact(run_dir, manifest, "thresholds").read_text()),
        excess=pd.read_parquet(artifact(run_dir, manifest, "window_scores"))["excess"].to_numpy(
            float
        ),
        per_case=json.loads(artifact(run_dir, manifest, "per_case_q99").read_text()),
    )
    return dict(
        seed=config["seed"],
        device=manifest["provenance"].get("device"),
        baseline=str(baseline),
        cache=cache,
        label=label,
        case=case,
        evaluation=evaluation,
        values=inputs["values"][rows],
        context=inputs["context"][rows],
        published=published,
        prepared=manifest["provenance"]["parents"]["prepared"],
    )


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["prepared", "preparation", "label-bundle", "b-run-root", "out"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--tag", default="20261210-a")
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    if args.out.exists():
        raise FileExistsError(args.out)
    outer_tables, outer, _ = read_prepared(args.prepared)
    tables = load_inputs(args.preparation, args.label_bundle, outer_tables.config)
    if tables.hashes != outer_tables.hashes or tables.versions != outer_tables.versions:
        raise ValueError("Input binding mismatch between prepared run and preparation/label bundle")
    result = dict(
        note="post-hoc diagnostics; not preregistered, not part of any gate",
        degenerate_fields=list(DEGENERATE_FIELDS),
        constant_fields=list(CONSTANT_FIELDS),
        min_count=MIN_COUNT,
        prepared=_reference(args.prepared),
        seeds={},
    )
    for seed in SEEDS:
        loaded = _load_seed(args.b_run_root / f"resid-q90-seed{seed}-{args.tag}", outer, tables)
        if loaded["seed"] != seed:
            raise ValueError(f"B run seed {loaded['seed']} does not match directory seed {seed}")
        if loaded["prepared"] != _reference(args.prepared):
            raise ValueError("B run prepared binding mismatch")
        result["seeds"][str(seed)] = run_seed(
            loaded["cache"],
            loaded["label"],
            loaded["case"],
            loaded["evaluation"],
            loaded["values"],
            loaded["context"],
            loaded["published"],
        )
        result["seeds"][str(seed)]["device"] = loaded["device"]
        result["seeds"][str(seed)]["baseline"] = loaded["baseline"]
        logger.info("seed %s: rebuilt reference, excess, thresholds and per-case table match", seed)
    result["cross_seed"] = cross_seed(result["seeds"])
    args.out.write_text(json.dumps(result, indent=1, ensure_ascii=False, allow_nan=False))
    logger.info("wrote %s", args.out)


if __name__ == "__main__":
    main()
