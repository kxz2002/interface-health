"""B arm: fixed per-service x field q90 reference over the squared residuals of a frozen A0 GRU."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.audit_gru_candidates import artifact
from scripts.service_model import _publish, _record, _reference, check_run, read_prepared, score_ids
from src.service.modeling import resid_q90
from src.service.modeling.config import content_hash
from src.service.modeling.data import load_inputs
from src.service.modeling.evaluation import QUANTILES, annotate_calibration, calibrate, evaluate_run
from src.service.modeling.resid_q90 import excess_loss, fit_q90_reference, score_b1, score_b2
from src.service.modeling.temporal import (
    TemporalPredictor,
    restore_temporal_model,
    temporal_inputs,
    temporal_loss,
)

FIELDS = (
    "cpu_cores",
    "memory_usage_ratio",
    "process_count",
    "observation_count",
    "duration_mean_ms",
    "duration_p95_ms",
    "duration_max_ms",
    "error_rate",
    "event_count",
    "matched_template_count",
    "max_matched_fraction",
    "unmatched_count",
)
CONSTANT_FIELDS = ("process_count", "error_rate", "unmatched_count", "matched_template_count")
CONSTANT_INDEX = [FIELDS.index(name) for name in CONSTANT_FIELDS]
PRESERVE_CASES = ("CPU_preserve", "DISKIO_preserve")
SPLITS = ("fit", "calibration", "test")
PRIMARY_QUANTILE = 0.99
THRESHOLD_KEY = "0.99"
CACHE_FLOAT = ("r", "hidden", "availability_loss", "a0_score", "value_loss")
CACHE_KEYS = {"sample_id", "service", "split", "observed", *CACHE_FLOAT}
EXPECTED_CONFIG = dict(
    schema_version="service-gru-resid-q90-v1",
    shrinkage_count=32,
    relative_floor=0.1,
    absolute_floor=1e-4,
    quantile=0.9,
    variants=["B1", "B2"],
)


def validate_config(config):
    if config != EXPECTED_CONFIG:
        raise ValueError("Unsupported frozen resid q90 config")
    module = dict(
        shrinkage_count=resid_q90.SHRINKAGE_COUNT,
        relative_floor=resid_q90.RELATIVE_FLOOR,
        absolute_floor=resid_q90.ABSOLUTE_FLOOR,
        quantile=resid_q90.QUANTILE,
    )
    drift = sorted(name for name, value in module.items() if config[name] != value)
    if drift:
        raise ValueError(f"config disagrees with resid_q90 module constants: {drift}")
    return config


def _finite(value):
    value = float(value)
    return value if np.isfinite(value) else None


EXPECTED_COUNTS = (3141, 289, 2852)


def check_evaluation_counts(split, label, evaluation=None):
    # 与 service_prior_gru_paired.py 同一口径：评价集冻结为 v3 的 3141 窗 = 289 正 + 2852 负。
    # 口径漂移时 AP 不可与上一轮比较，所以在出分数前直接失败。
    split = np.asarray(split)
    label = np.asarray(label, dtype=float)
    rows = split == "test" if evaluation is None else np.asarray(evaluation, dtype=bool)
    if rows.shape != split.shape or (split[rows] != "test").any():
        raise ValueError("Evaluation rows must be test windows")
    counts = (int(rows.sum()), int((label[rows] == 1.0).sum()), int((label[rows] == 0.0).sum()))
    if counts != EXPECTED_COUNTS:
        raise ValueError(
            f"Unexpected evaluation scope (rows, pos, neg)={counts}, expected {EXPECTED_COUNTS}"
        )
    return counts


def fit_normal_mask(split, label):
    split = np.asarray(split)
    label = np.asarray(label, dtype=float)
    mask = split == "fit"
    if not mask.any():
        raise ValueError("fit rows are missing, cannot build the q90 reference")
    # NaN == 0 是 False，所以未知标签的 fit 窗也会在这里被拒绝。
    if not (label[mask] == 0.0).all():
        raise ValueError("fit rows must all be known Normal (label == 0)")
    return mask


def calibration_mask(split, label):
    split = np.asarray(split)
    label = np.asarray(label, dtype=float)
    mask = split == "calibration"
    if not mask.any():
        raise ValueError("calibration rows are missing, cannot set thresholds")
    if not (label[mask] == 0.0).all():
        raise ValueError("calibration rows must all be known Normal (label == 0)")
    return mask


def verify_cache(cache):
    missing = CACHE_KEYS - set(cache)
    if missing:
        raise ValueError(f"cache is missing keys: {sorted(missing)}")
    size = len(cache["sample_id"])
    shapes = dict(r=(size, 12), observed=(size, 12), hidden=None)
    for name in CACHE_KEYS:
        if len(cache[name]) != size:
            raise ValueError(f"cache column {name} has a different row count")
    if cache["r"].shape != shapes["r"] or cache["observed"].shape != shapes["observed"]:
        raise ValueError("cache r/observed must be (N, 12)")
    if cache["observed"].dtype != bool:
        raise ValueError("cache observed must be boolean")
    for name in CACHE_FLOAT:
        if not np.isfinite(np.asarray(cache[name], dtype=float)).all():
            raise ValueError(f"cache column {name} must be finite")
    r = np.asarray(cache["r"], dtype=float)
    observed = cache["observed"]
    # 用未掩码的行和：这样观测位外被篡改的值也会暴露，而不是被掩码悄悄吞掉。
    rebuilt = r.sum(1) / np.maximum(observed.sum(1), 1)
    if not np.allclose(rebuilt, cache["value_loss"], rtol=0, atol=1e-5):
        raise ValueError("cache r does not reproduce the stored A0 value_loss")
    total = np.asarray(cache["value_loss"], float) + np.asarray(cache["availability_loss"], float)
    if not np.allclose(total, cache["a0_score"], rtol=0, atol=1e-5):
        raise ValueError("cache a0_score differs from value_loss + availability_loss")
    if (r < 0).any() or (r[~observed] != 0).any():
        raise ValueError("cache r must be nonnegative and zero at unobserved positions")
    if set(np.asarray(cache["split"]).tolist()) - set(SPLITS):
        raise ValueError("cache split must be fit/calibration/test")


def save_cache(path, cache):
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError("cache path must end with .npz")
    np.savez(path, **cache)


def load_cache(path):
    with np.load(path, allow_pickle=False) as data:
        return {name: data[name] for name in data.files}


def build_cache(model, inputs, ids, batch_size=256):
    if set(ids) != set(SPLITS):
        raise ValueError("ids must hold exactly fit, calibration and test")
    if inputs.get("text_context") is not None or inputs.get("neighbor_features") is not None:
        raise ValueError("B arm supports the plain A0 GRU inputs only")
    flat = [sample for part in SPLITS for sample in ids[part]]
    split = np.array([part for part in SPLITS for _ in ids[part]])
    if len(set(flat)) != len(flat):
        raise ValueError("Sample IDs must not repeat or overlap across splits")
    lookup = {sample: index for index, sample in enumerate(inputs["ids"])}
    unknown = [sample for sample in flat if sample not in lookup]
    if unknown:
        raise ValueError(f"Sample IDs missing from temporal inputs: {unknown[:3]}")
    indices = np.array([lookup[sample] for sample in flat])
    device = next(model.parameters()).device

    # 与 OplPredictor 相同的取法：用 pre-hook 抓输出层的输入，和 forward 共用同一次 GRU 计算。
    captured = []
    handle = model.output.register_forward_pre_hook(
        lambda module, args: captured.append(args[0].detach().cpu().numpy())
    )
    columns = {name: [] for name in ("r", "hidden", "availability_loss", "a0_score", "value_loss")}
    model.eval()
    try:
        with torch.no_grad():
            for start in range(0, len(indices), batch_size):
                selected = indices[start : start + batch_size]
                tensors = {
                    name: torch.as_tensor(inputs[name][selected], device=device)
                    for name in ("context", "values", "observed", "availability", "prior_logits")
                }
                captured.clear()
                prediction, logits = model(tensors["context"], tensors["prior_logits"])
                if len(captured) != 1:
                    raise RuntimeError("Expected exactly one output-head call per batch")
                score, value_loss, availability_loss = temporal_loss(
                    prediction,
                    logits,
                    tensors["values"],
                    tensors["observed"],
                    tensors["availability"],
                )
                observed = tensors["observed"]
                targets = tensors["values"].masked_fill(~observed, 0)
                residual = (prediction - targets).square().masked_fill(~observed, 0)
                for name, value in (
                    ("r", residual),
                    ("availability_loss", availability_loss),
                    ("a0_score", score),
                    ("value_loss", value_loss),
                ):
                    columns[name].append(value.cpu().numpy())
                columns["hidden"].append(captured[0])
    finally:
        handle.remove()
    services = inputs["identity"].set_index("sample_id").loc[flat, "canonical_service_id"]
    cache = {name: np.concatenate(parts) for name, parts in columns.items()}
    cache.update(
        sample_id=np.array(flat),
        service=services.to_numpy().astype(str),
        split=split,
        observed=np.asarray(inputs["observed"][indices], dtype=bool),
    )
    return cache


def per_case_table(scores, label, case, mask, threshold):
    scores = np.asarray(scores, dtype=float)
    label = np.asarray(label, dtype=float)
    case = np.asarray(case).astype(str)
    mask = np.asarray(mask, dtype=bool)
    if not (scores.shape == label.shape == case.shape == mask.shape):
        raise ValueError("scores, label, case and mask must have the same shape")
    alert = scores > threshold
    table = {}
    for name in sorted(set(case[mask].tolist())):
        rows = mask & (case == name)
        positive, negative = rows & (label == 1.0), rows & (label == 0.0)
        hits, false_alarms = int((positive & alert).sum()), int((negative & alert).sum())
        table[name] = dict(
            positives=int(positive.sum()),
            negatives=int(negative.sum()),
            alerts=hits + false_alarms,
            recall=hits / int(positive.sum()) if positive.any() else None,
            false_alarms=false_alarms,
        )
    return table


def _bounds(reference, services):
    if not len(services):
        return np.zeros((0, len(FIELDS)))
    return np.stack([reference.q90[name] for name in services.tolist()])


def _stats(values):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return dict(count=0, mean=None, std=None)
    return dict(count=int(len(values)), mean=_finite(values.mean()), std=_finite(values.std()))


def _d1(cache, reference, calibration):
    r = np.asarray(cache["r"], dtype=float)
    by_service = {}
    for name in reference.services:
        rows = calibration & (cache["service"] == name)
        held_out, ratio = [], []
        for k in range(len(FIELDS)):
            seen = r[rows, k][cache["observed"][rows, k]]
            value = float(np.quantile(seen, resid_q90.QUANTILE)) if len(seen) else None
            held_out.append(value)
            fitted = float(reference.q90[name][k])
            ratio.append(_finite(fitted / value) if value else None)
        by_service[name] = dict(
            fit_q90=[float(v) for v in reference.q90[name]],
            calibration_q90=held_out,
            ratio=ratio,
        )
    by_field = {}
    for k, field in enumerate(FIELDS):
        ratios = [
            entry["ratio"][k] for entry in by_service.values() if entry["ratio"][k] is not None
        ]
        by_field[field] = dict(
            services_with_ratio=len(ratios),
            median_ratio=_finite(np.median(ratios)) if ratios else None,
            min_ratio=_finite(min(ratios)) if ratios else None,
            max_ratio=_finite(max(ratios)) if ratios else None,
        )
    return dict(by_service=by_service, by_field=by_field)


def _d2_group(cache, reference, rows):
    r = np.asarray(cache["r"], dtype=float)[rows]
    observed = cache["observed"][rows]
    bounds = _bounds(reference, cache["service"][rows])
    per_field = np.where(observed, np.maximum(r - bounds, 0.0), 0.0)
    parts = (per_field / np.maximum(observed.sum(1), 1)[:, None]).sum(0)
    total = float(parts.sum())
    if total == 0.0:
        return dict(
            windows=int(rows.sum()),
            total_excess=0.0,
            share=0.0,
            per_field={field: 0.0 for field in FIELDS},
        )
    return dict(
        windows=int(rows.sum()),
        total_excess=_finite(total),
        share=_finite(parts[CONSTANT_INDEX].sum() / total),
        per_field={field: _finite(parts[k] / total) for k, field in enumerate(FIELDS)},
    )


def _d2(cache, label, reference, excess, calibration, evaluation):
    test = evaluation
    cutoff = np.quantile(excess[calibration], PRIMARY_QUANTILE)
    # 超出量全为 0 时 cutoff 也是 0，要求 excess > 0 才不会把所有窗口都当成“最高 1%”。
    top = calibration & (excess >= cutoff) & (excess > 0)
    groups = dict(
        calibration_normal=calibration,
        calibration_normal_top1pct=top,
        test_normal=test & (label == 0.0),
        test_positive=test & (label == 1.0),
    )
    return dict(
        fields=list(CONSTANT_FIELDS),
        groups={name: _d2_group(cache, reference, rows) for name, rows in groups.items()},
    )


def _d3(cache, label, case, reference, evaluation):
    positive = evaluation & (label == 1.0)
    r = np.asarray(cache["r"], dtype=float)
    result = {}
    for key in PRESERVE_CASES:
        hit = positive & np.array([key in name for name in case.tolist()], dtype=bool)
        if not hit.any():
            result[key] = dict(status="case_not_found", matched_case_ids=[], positive_windows=0)
            continue
        observed = cache["observed"][hit]
        bounds = _bounds(reference, cache["service"][hit])
        exceeded = observed & (r[hit] > bounds)
        excess = np.where(observed, np.maximum(r[hit] - bounds, 0.0), 0.0)
        seen = observed.sum(0)
        result[key] = dict(
            status="ok",
            matched_case_ids=sorted(set(case[hit].tolist())),
            positive_windows=int(hit.sum()),
            field_exceed_rate={
                field: _finite(exceeded[:, k].sum() / seen[k]) if seen[k] else None
                for k, field in enumerate(FIELDS)
            },
            field_mean_excess={
                field: _finite(excess[:, k].sum() / seen[k]) if seen[k] else None
                for k, field in enumerate(FIELDS)
            },
            any_field_exceed_rate=_finite(exceeded.any(1).mean()),
        )
    return result


def _d4(cache, label, excess, calibration, evaluation):
    test = evaluation
    groups = dict(
        calibration_normal=calibration,
        test_normal=test & (label == 0.0),
        test_positive=test & (label == 1.0),
    )
    return {
        "b_excess": {name: _stats(excess[rows]) for name, rows in groups.items()},
        "a0_value_loss": {
            name: _stats(np.asarray(cache["value_loss"], dtype=float)[rows])
            for name, rows in groups.items()
        },
    }


def run_core(cache, label, case, evaluation=None):
    label = np.asarray(label, dtype=float)
    case = np.asarray(case).astype(str)
    split = np.asarray(cache["split"])
    size = len(split)
    if label.shape != (size,) or case.shape != (size,):
        raise ValueError("label and case must have one entry per cached window")
    if set(split.tolist()) - set(SPLITS):
        raise ValueError("cache split must be fit/calibration/test")
    evaluation = split == "test" if evaluation is None else np.asarray(evaluation, dtype=bool)
    if evaluation.shape != (size,) or (split[evaluation] != "test").any():
        raise ValueError("evaluation must select test windows only")
    fit = fit_normal_mask(split, label)
    calibration = calibration_mask(split, label)
    if not np.array_equal(fit, split == "fit") or not (label[fit] == 0.0).all():
        raise ValueError("fit mask must contain exactly the fit Normal rows")

    errors, observed, services = cache["r"], cache["observed"], cache["service"]
    reference = fit_q90_reference(errors, observed, services, fit)
    excess = excess_loss(errors, observed, services, reference)
    scores = {
        "B1": score_b1(excess, cache["availability_loss"]),
        "B2": score_b2(cache["a0_score"], excess),
    }
    thresholds = {
        name: float(np.quantile(values[calibration], PRIMARY_QUANTILE, method="linear"))
        for name, values in scores.items()
    }
    diagnostics = {
        "d1_fit_over_calibration_q90": _d1(cache, reference, calibration),
        "d2_constant_field_share": _d2(cache, label, reference, excess, calibration, evaluation),
        "d3_preserve_positive_exceedance": _d3(cache, label, case, reference, evaluation),
        "d4_value_loss_stability": _d4(cache, label, excess, calibration, evaluation),
    }
    return dict(
        reference=reference,
        excess=excess,
        scores=scores,
        thresholds=thresholds,
        diagnostics=diagnostics,
        fit_mask=fit,
        calibration_mask=calibration,
    )


def _reference_state(reference):
    return dict(
        services=list(reference.services),
        q90={name: [float(v) for v in values] for name, values in reference.q90.items()},
        counts={name: [int(v) for v in values] for name, values in reference.counts.items()},
        global_q90=[float(v) for v in reference.global_q90],
        floor=[float(v) for v in reference.floor],
        fields=list(FIELDS),
    )


def _headline(report):
    main = report["main"]
    classification = main["classification"][THRESHOLD_KEY]
    return dict(
        ap=main["ap"],
        auroc=main["auroc"],
        q99_recall=classification["recall"],
        q99_false_alarms=classification["fp"],
        positives=classification["positive_count"],
        negatives=classification["negative_count"],
    )


def _checkpoint_seed(checkpoint):
    training = checkpoint.get("config", {}).get("training", {})
    seed = checkpoint.get("settings", training).get("seed")
    if seed is None:
        raise ValueError("Checkpoint does not record its training seed")
    return seed


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["prepared", "preparation", "label-bundle", "baseline-run", "config", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=[1, 2, 42], required=True)
    parser.add_argument("--tracking-uri", required=True)
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    config = validate_config(json.loads(args.config.read_text()))
    config = {**config, "seed": args.seed}
    device = "cuda" if torch.cuda.is_available() else "cpu"

    check_run(args.baseline_run)
    outer_tables, outer, _ = read_prepared(args.prepared)
    baseline_manifest = json.loads((args.baseline_run / "manifest.json").read_text())
    if baseline_manifest["provenance"]["parents"]["prepared"] != _reference(args.prepared):
        raise ValueError("Baseline prepared binding mismatch")
    tables = load_inputs(args.preparation, args.label_bundle, outer_tables.config)
    if tables.hashes != outer_tables.hashes or tables.versions != outer_tables.versions:
        raise ValueError("Input binding mismatch between prepared run and preparation/label bundle")

    fit_ids = sorted(outer.lists.fit)
    fit_labels = outer.labels.set_index("sample_id").loc[fit_ids]
    fit_splits = outer.splits.set_index("sample_id").loc[fit_ids, "split"]
    if (
        not fit_labels.label.eq(0).all()
        or not fit_labels.label_source.eq("normal_run_reference").all()
        or not fit_splits.eq("fit").all()
    ):
        raise ValueError("q90 reference requires confirmed Normal fit membership")
    provenance = dict(
        stage="gru_resid_q90",
        exploratory=True,
        selection_scope="outer_fit_normal_only",
        versions=outer.versions,
        device=device,
        parents=dict(prepared=_reference(args.prepared), baseline=_reference(args.baseline_run)),
    )
    with _record(args.output, config, args, provenance) as recorder:
        checkpoint = torch.load(
            artifact(args.baseline_run, baseline_manifest, "model"),
            map_location=device,
            weights_only=True,
        )
        if _checkpoint_seed(checkpoint) != args.seed or checkpoint["fit_ids"] != fit_ids:
            raise ValueError("A0 checkpoint seed or fit membership mismatch")
        prior = checkpoint.get("availability_prior")
        if prior is None:
            raise ValueError("A0 checkpoint lacks its availability prior")
        inputs = temporal_inputs(outer, 4, availability_prior=prior)
        if inputs["context"].shape[1] != 4:
            raise ValueError("B arm requires the four-window A0 context")
        model = restore_temporal_model(checkpoint, inputs, device)
        if (
            type(model) is not TemporalPredictor
            or model.text_dim
            or model.value_prediction != "absolute"
        ):
            raise ValueError("Checkpoint is not the plain shared-GRU A0 model")

        ids = dict(
            fit=fit_ids,
            calibration=sorted(score_ids(outer.lists, "calibration")),
            test=sorted(score_ids(outer.lists, "test")),
        )
        cache = build_cache(model, inputs, ids)
        verify_cache(cache)
        save_cache(recorder.output / "run/cache.npz", cache)

        labels = tables.labels.set_index("sample_id").loc[cache["sample_id"]]
        outer_label = outer.labels.set_index("sample_id").loc[cache["sample_id"], "label"]
        if not labels.label.fillna(-1).eq(outer_label.fillna(-1)).all():
            raise ValueError("Evaluation labels differ from the prepared run labels")
        label = labels.label.to_numpy(float)
        case = labels.case_id.astype(str).to_numpy()
        # 主评估是固定名单 main_test(3141 窗)，不是整个 test split(10135 窗)；
        # 其余 test 窗只属于扩展/诊断范围，混进来 AP 与上一轮不可比。
        evaluation = np.isin(cache["sample_id"], sorted(outer.lists.main_test))
        check_evaluation_counts(cache["split"], label, evaluation)
        core = run_core(cache, label, case, evaluation)

        lists = outer.lists
        binding = content_hash(dict(config=config, parents=provenance["parents"]))
        position = {sample: index for index, sample in enumerate(cache["sample_id"].tolist())}
        base = {}
        for scope in ("calibration", "test"):
            frame = inputs["identity"].set_index("sample_id").loc[ids[scope]].reset_index()
            frame["model_version"] = config["schema_version"]
            frame["config_sha256"] = binding
            frame["lists_hash"] = lists.lists_hash
            for name, version in outer.versions.items():
                frame[name] = version
            base[scope] = (frame, np.array([position[s] for s in ids[scope]]))

        # A0 对照用同一条评估链重算，T5 才能确认配对基线与已存分数一致。
        variant_scores = {"A0": np.asarray(cache["a0_score"], dtype=float), **core["scores"]}
        a0_threshold = float(
            np.quantile(
                variant_scores["A0"][core["calibration_mask"]], PRIMARY_QUANTILE, method="linear"
            )
        )
        used = {**core["thresholds"], "A0": a0_threshold}
        reports, thresholds, headline, per_case = {}, {}, {}, {}
        for name, values in variant_scores.items():
            calibration_frame, calibration_rows = base["calibration"]
            annotated = annotate_calibration(
                calibration_frame.assign(score=values[calibration_rows]),
                outer,
                set(lists.calibration),
            )
            thresholds[name] = calibrate(annotated, set(lists.calibration), list(QUANTILES))
            if abs(thresholds[name]["thresholds"][THRESHOLD_KEY] - used[name]) > 1e-12:
                raise ValueError(f"{name} q99 threshold differs from the core computation")
            test_frame, test_rows = base["test"]
            reports[name] = evaluate_run(
                tables,
                lists,
                test_frame.assign(score=values[test_rows]),
                thresholds[name],
                score_scope="test",
            )
            headline[name] = _headline(reports[name])
            per_case[name] = per_case_table(values, label, case, evaluation, used[name])
        recorder.log_epoch(
            {
                f"{name}_{metric}": headline[name][metric]
                for name in headline
                for metric in ("ap", "auroc")
            },
            step=1,
        )

        window_scores = pd.DataFrame(
            dict(
                sample_id=cache["sample_id"],
                split=cache["split"],
                service=cache["service"],
                case_id=case,
                label=label,
                a0_score=variant_scores["A0"],
                excess=core["excess"],
                score_b1=variant_scores["B1"],
                score_b2=variant_scores["B2"],
            )
        )
        scores_path = recorder.output / "run/window_scores.parquet"
        window_scores.to_parquet(scores_path, index=False)
        _publish(
            recorder,
            dict(
                cache=recorder.output / "run/cache.npz",
                window_scores=scores_path,
                reference_state=_reference_state(core["reference"]),
                diagnostics=core["diagnostics"],
                headline_metrics=headline,
                per_case_q99=per_case,
                thresholds={name: thresholds[name] for name in thresholds},
                evaluation_report_a0_control=reports["A0"],
                evaluation_report_b1=reports["B1"],
                evaluation_report_b2=reports["B2"],
                fit_ids=fit_ids,
            ),
        )
    print(json.dumps(check_run(args.output)))


if __name__ == "__main__":
    main()
