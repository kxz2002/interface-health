"""C and D arms: conditional residual q90 network on frozen A0 hidden states.

Reads the B arm's cache (A0 is never re-run). C and D are trained in one process, from one seed,
with identical hyper-parameters and identical batch order; they differ only in the hidden state
the network sees (C: a within-service shuffle of it, D: the window's own).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import service_resid_q90 as b_script
from scripts.audit_gru_candidates import artifact
from scripts.service_model import _publish, _record, _reference, check_run, read_prepared, score_ids
from scripts.service_resid_q90 import (
    EXPECTED_COUNTS,
    FIELDS,
    PRESERVE_CASES,
    PRIMARY_QUANTILE,
    THRESHOLD_KEY,
    calibration_mask,
    check_evaluation_counts,
    fit_normal_mask,
    load_cache,
    per_case_table,
    verify_cache,
)
from src.service.modeling import resid_q90, resid_quantile
from src.service.modeling.config import content_hash
from src.service.modeling.data import load_inputs
from src.service.modeling.evaluation import QUANTILES, annotate_calibration, calibrate, evaluate_run
from src.service.modeling.resid_q90 import (
    excess_from_bounds,
    excess_loss,
    fit_q90_reference,
    score_b1,
)
from src.service.modeling.resid_quantile import (
    ResidualQuantileNet,
    pinball_loss,
    predict_q90,
    quantile_excess_loss,
    shuffle_hidden_within_service,
)

logger = logging.getLogger(__name__)

ARMS = ("C", "D")
SPLITS = b_script.SPLITS
FROZEN_SEEDS = (1, 2, 42)
EXPECTED_CONFIG = dict(
    schema_version="service-gru-resid-quantile-v1",
    variants=["C1", "D1"],
    embedding_dim=16,
    mlp_hidden=64,
    tau=0.9,
    optimizer="adam",
    learning_rate=1e-3,
    batch_size=256,
    epochs=50,
    shrinkage_count=32,
    relative_floor=0.1,
    absolute_floor=1e-4,
    quantile=0.9,
)
LEARNING_RATE = EXPECTED_CONFIG["learning_rate"]
BATCH_SIZE = EXPECTED_CONFIG["batch_size"]
EPOCHS = EXPECTED_CONFIG["epochs"]


def validate_config(config):
    if config != EXPECTED_CONFIG:
        raise ValueError("Unsupported frozen resid quantile config")
    module = dict(
        embedding_dim=resid_quantile.EMBEDDING_DIM,
        mlp_hidden=resid_quantile.MLP_HIDDEN,
        tau=resid_quantile.TAU,
        shrinkage_count=resid_q90.SHRINKAGE_COUNT,
        relative_floor=resid_q90.RELATIVE_FLOOR,
        absolute_floor=resid_q90.ABSOLUTE_FLOOR,
        quantile=resid_q90.QUANTILE,
    )
    drift = sorted(name for name, value in module.items() if config[name] != value)
    if drift:
        raise ValueError(f"config disagrees with module constants: {drift}")
    return config


def arm_hidden(cache, seed):
    hidden = np.asarray(cache["hidden"])
    split = np.asarray(cache["split"])
    services = np.asarray(cache["service"])
    shuffled = hidden.copy()
    # 每个 split 各自在服务内打乱：calibration/test 的评分不得借用 fit 窗的隐状态，
    # 也不让 fit 的打乱结果依赖其他 split 的行数。
    for part in SPLITS:
        rows = np.flatnonzero(split == part)
        if len(rows):
            shuffled[rows], _ = shuffle_hidden_within_service(hidden[rows], services[rows], seed)
    return {"C": shuffled, "D": hidden}


def train_arms(cache, fit, seed, epochs=EPOCHS):
    fit = np.asarray(fit)
    if fit.dtype != bool or fit.shape != (len(cache["split"]),) or not fit.any():
        raise ValueError("fit mask must be a nonempty boolean vector, one entry per window")
    services = np.asarray(cache["service"])[fit]
    # A0 的服务词表不在缓存里；A0 只在 fit 上建词表，所以这里同样取 fit 的服务。
    vocabulary = sorted(set(services.tolist()))
    hidden = arm_hidden(cache, seed)
    features = {
        arm: torch.as_tensor(np.asarray(hidden[arm])[fit], dtype=torch.float32) for arm in ARMS
    }
    target = torch.as_tensor(np.asarray(cache["r"])[fit], dtype=torch.float32)
    observed = torch.as_tensor(np.asarray(cache["observed"])[fit])
    nets = {}
    for arm in ARMS:
        # 两个臂必须从同一组初始权重出发，否则 C 与 D 的差异混入初始化噪声。
        torch.manual_seed(seed)
        nets[arm] = ResidualQuantileNet(vocabulary, features[arm].shape[1])
    index = nets["D"].encode_services(services)
    optimizers = {arm: torch.optim.Adam(nets[arm].parameters(), lr=LEARNING_RATE) for arm in ARMS}
    # 两个臂共用一个批次顺序生成器，保证“同批训练”。
    generator = torch.Generator().manual_seed(seed)
    history = {arm: [] for arm in ARMS}
    size = len(index)
    for _ in range(epochs):
        order = torch.randperm(size, generator=generator)
        totals, weight_sum = {arm: 0.0 for arm in ARMS}, 0
        for start in range(0, size, BATCH_SIZE):
            rows = order[start : start + BATCH_SIZE]
            weight = int(observed[rows].sum())
            for arm in ARMS:
                loss = pinball_loss(
                    nets[arm](features[arm][rows], index[rows]), target[rows], observed[rows]
                )
                optimizers[arm].zero_grad()
                loss.backward()
                optimizers[arm].step()
                totals[arm] += float(loss.detach()) * weight
            weight_sum += weight
        for arm in ARMS:
            history[arm].append(totals[arm] / max(weight_sum, 1))
    return dict(nets=nets, history=history, vocabulary=vocabulary)


def _fail(message):
    logger.error("training check failed: %s", message)
    raise ValueError(message)


def check_training(history, epochs):
    if set(history) != set(ARMS):
        _fail(f"training history must hold exactly arms {ARMS}")
    for arm in ARMS:
        losses = history[arm]
        if len(losses) != epochs:
            _fail(f"arm {arm} logged {len(losses)} epoch losses, expected {epochs}")
        if not np.isfinite(np.asarray(losses, dtype=float)).all():
            _fail(f"arm {arm} train pinball must be finite")
        # 只看首末 epoch：不用 loss 去挑 epoch，只确认优化确实在进行。
        if not losses[-1] < losses[0]:
            _fail(f"arm {arm} train pinball did not decrease ({losses[0]} -> {losses[-1]})")


def _threshold(values, mask):
    return float(np.quantile(values[mask], PRIMARY_QUANTILE, method="linear"))


def score_arms(nets, cache, floor, seed):
    split = np.asarray(cache["split"])
    calibration = split == "calibration"
    if not calibration.any():
        raise ValueError("calibration rows are missing, cannot set thresholds")
    hidden = arm_hidden(cache, seed)
    services = np.asarray(cache["service"])
    qhat, scores, thresholds = {}, {}, {}
    for arm in ARMS:
        qhat[arm] = predict_q90(nets[arm], hidden[arm], services)
        excess = quantile_excess_loss(qhat[arm], cache["r"], cache["observed"], floor)
        scores[f"{arm}1"] = score_b1(excess, cache["availability_loss"])
        thresholds[f"{arm}1"] = _threshold(scores[f"{arm}1"], calibration)
    return dict(scores=scores, qhat=qhat, thresholds=thresholds)


def _arm_bounds(qhat, floor):
    return np.maximum(qhat, np.asarray(floor, dtype=float))


def _group_parts(cache, bounds, rows):
    r = np.asarray(cache["r"], dtype=float)[rows]
    observed = np.asarray(cache["observed"])[rows]
    per_field = np.where(observed, np.maximum(r - bounds[rows], 0.0), 0.0)
    return (per_field / np.maximum(observed.sum(1), 1)[:, None]).sum(0)


def arm_d2(cache, label, bounds, calibration, evaluation):
    label = np.asarray(label, dtype=float)
    excess = excess_from_bounds(cache["r"], cache["observed"], bounds)
    cutoff = np.quantile(excess[calibration], PRIMARY_QUANTILE)
    top = calibration & (excess >= cutoff) & (excess > 0)
    groups = dict(
        calibration_normal=calibration,
        calibration_normal_top1pct=top,
        test_normal=evaluation & (label == 0.0),
        test_positive=evaluation & (label == 1.0),
    )
    result = {}
    for name, rows in groups.items():
        parts = _group_parts(cache, bounds, rows)
        total = float(parts.sum())
        if total == 0.0:
            result[name] = dict(
                windows=int(rows.sum()),
                total_excess=0.0,
                share=0.0,
                per_field={field: 0.0 for field in FIELDS},
            )
            continue
        result[name] = dict(
            windows=int(rows.sum()),
            total_excess=b_script._finite(total),
            share=b_script._finite(parts[b_script.CONSTANT_INDEX].sum() / total),
            per_field={field: b_script._finite(parts[k] / total) for k, field in enumerate(FIELDS)},
        )
    return dict(fields=list(b_script.CONSTANT_FIELDS), groups=result)


def arm_d3(cache, label, case, bounds, evaluation):
    label = np.asarray(label, dtype=float)
    case = np.asarray(case).astype(str)
    positive = evaluation & (label == 1.0)
    r = np.asarray(cache["r"], dtype=float)
    result = {}
    for key in PRESERVE_CASES:
        hit = positive & np.array([key in name for name in case.tolist()], dtype=bool)
        if not hit.any():
            result[key] = dict(status="case_not_found", matched_case_ids=[], positive_windows=0)
            continue
        observed = np.asarray(cache["observed"])[hit]
        exceeded = observed & (r[hit] > bounds[hit])
        excess = np.where(observed, np.maximum(r[hit] - bounds[hit], 0.0), 0.0)
        seen = observed.sum(0)
        result[key] = dict(
            status="ok",
            matched_case_ids=sorted(set(case[hit].tolist())),
            positive_windows=int(hit.sum()),
            field_exceed_rate={
                field: b_script._finite(exceeded[:, k].sum() / seen[k]) if seen[k] else None
                for k, field in enumerate(FIELDS)
            },
            field_mean_excess={
                field: b_script._finite(excess[:, k].sum() / seen[k]) if seen[k] else None
                for k, field in enumerate(FIELDS)
            },
            any_field_exceed_rate=b_script._finite(exceeded.any(1).mean()),
        )
    return result


def arm_d4(cache, label, excess, calibration, evaluation):
    label = np.asarray(label, dtype=float)
    groups = dict(
        calibration_normal=calibration,
        test_normal=evaluation & (label == 0.0),
        test_positive=evaluation & (label == 1.0),
    )
    return {
        "excess": {name: b_script._stats(excess[rows]) for name, rows in groups.items()},
        "a0_value_loss": {
            name: b_script._stats(np.asarray(cache["value_loss"], dtype=float)[rows])
            for name, rows in groups.items()
        },
    }


def _pearson(x, y):
    if len(x) < 2 or np.std(x) == 0.0 or np.std(y) == 0.0:
        return None
    return b_script._finite(np.corrcoef(x, y)[0, 1])


def d5_calibration_coverage(qhat, cache, calibration, reference):
    qhat = np.asarray(qhat, dtype=float)
    r = np.asarray(cache["r"], dtype=float)
    observed = np.asarray(cache["observed"])
    services = np.asarray(cache["service"])
    if qhat.shape != r.shape:
        raise ValueError("qhat must have one 12-vector per cached window")
    unknown = sorted(set(services[calibration].tolist()) - set(reference.q90))
    if unknown:
        raise ValueError(f"calibration service(s) missing from the B reference: {unknown}")
    rows = np.flatnonzero(calibration)
    seen = observed[rows]
    floored = _arm_bounds(qhat, reference.floor)
    covered = seen & (r[rows] <= qhat[rows])
    covered_floor = seen & (r[rows] <= floored[rows])
    b_ref = np.stack([reference.q90[name] for name in services[rows].tolist()])
    per_field, correlation = {}, {}
    for k, field in enumerate(FIELDS):
        n = int(seen[:, k].sum())
        per_field[field] = b_script._finite(covered[:, k].sum() / n) if n else None
        correlation[field] = (
            _pearson(qhat[rows][seen[:, k], k], b_ref[seen[:, k], k]) if n else None
        )
    return dict(
        overall_coverage=b_script._finite(covered.sum() / max(int(seen.sum()), 1)),
        overall_coverage_with_floor=b_script._finite(covered_floor.sum() / max(int(seen.sum()), 1)),
        per_field=per_field,
        corr_with_b_reference=correlation,
    )


def run_core(cache, label, case, evaluation=None, *, seed, epochs=EPOCHS):
    label = np.asarray(label, dtype=float)
    split = np.asarray(cache["split"])
    fit = fit_normal_mask(split, label)
    calibration = calibration_mask(split, label)
    b_core = b_script.run_core(cache, label, case, evaluation)
    evaluation = split == "test" if evaluation is None else np.asarray(evaluation, dtype=bool)
    reference = b_core["reference"]
    # 下限是 B 的 fit 全局量，C、D 与 B 共用，评分差异只能来自网络输出。
    floor = reference.floor

    trained = train_arms(cache, fit, seed, epochs)
    check_training(trained["history"], epochs)
    scored = score_arms(trained["nets"], cache, floor, seed)

    scores = {
        "A0": np.asarray(cache["a0_score"], dtype=float),
        "B1": b_core["scores"]["B1"],
        **scored["scores"],
    }
    thresholds = {
        "A0": _threshold(scores["A0"], calibration),
        "B1": b_core["thresholds"]["B1"],
        **scored["thresholds"],
    }
    diagnostics = {
        "d1_fit_over_calibration_q90": b_core["diagnostics"]["d1_fit_over_calibration_q90"],
        "B": {
            key: b_core["diagnostics"][key]
            for key in (
                "d2_constant_field_share",
                "d3_preserve_positive_exceedance",
                "d4_value_loss_stability",
            )
        },
    }
    for arm in ARMS:
        qhat = scored["qhat"][arm]
        bounds = _arm_bounds(qhat, floor)
        excess = excess_from_bounds(cache["r"], cache["observed"], bounds)
        diagnostics[arm] = dict(
            d2_constant_field_share=arm_d2(cache, label, bounds, calibration, evaluation),
            d3_preserve_positive_exceedance=arm_d3(cache, label, case, bounds, evaluation),
            d4_value_loss_stability=arm_d4(cache, label, excess, calibration, evaluation),
            d5_calibration_coverage=d5_calibration_coverage(qhat, cache, calibration, reference),
        )
    return dict(
        reference=reference,
        scores=scores,
        thresholds=thresholds,
        diagnostics=diagnostics,
        history=trained["history"],
        calibration_mask=calibration,
        fit_mask=fit,
        floor=floor,
    )


def _smoke_output(output):
    path = Path(output).resolve()
    temp = Path(tempfile.gettempdir()).resolve()
    # 冒烟用的缓存只是 seed1 副本，输出若落进 outputs/ 或仓库就可能被当成结果。
    if "outputs" in path.parts or temp not in path.parents:
        raise ValueError(f"smoke output must be a new directory under {temp}, not outputs/")
    if path.exists():
        raise FileExistsError(path)
    return path


def smoke(cache_dir, output, epochs):
    out = _smoke_output(output)
    cache_dir = Path(cache_dir)
    cache_config = json.loads((cache_dir / "config.json").read_text())
    seed = cache_config.get("seed")
    if seed not in FROZEN_SEEDS:
        raise ValueError(f"smoke cache seed {seed!r} is outside the frozen set {FROZEN_SEEDS}")
    if cache_config.get("schema_version") != b_script.EXPECTED_CONFIG["schema_version"]:
        raise ValueError("smoke cache is not a B arm cache")
    out.mkdir(parents=True)
    handler = logging.FileHandler(out / "smoke.log")
    logger.addHandler(handler)
    try:
        cache = load_cache(cache_dir / "cache.npz")
        verify_cache(cache)
        split = np.asarray(cache["split"])
        fit = split == "fit"
        calibration = split == "calibration"
        if not fit.any() or not calibration.any():
            raise ValueError("smoke cache needs fit and calibration rows")
        # 缓存不带标签，fit/calibration 全为 Normal 只能信任 B 建缓存时的校验；评价留给 gpu-b。
        logger.warning("smoke has no labels: fit/calibration Normal membership is not re-checked")
        reference = fit_q90_reference(cache["r"], cache["observed"], cache["service"], fit)
        trained = train_arms(cache, fit, seed, epochs)
        check_training(trained["history"], epochs)
        scored = score_arms(trained["nets"], cache, reference.floor, seed)
        b1 = score_b1(
            excess_loss(cache["r"], cache["observed"], cache["service"], reference),
            cache["availability_loss"],
        )
        scores = {"A0": np.asarray(cache["a0_score"], float), "B1": b1, **scored["scores"]}
        if not all(np.isfinite(values).all() for values in scores.values()):
            logger.error("smoke scores contain non-finite values")
            raise ValueError("smoke scores must be finite")
        if not all(np.isfinite(q).all() for q in scored["qhat"].values()):
            logger.error("smoke q-hat contains non-finite values")
            raise ValueError("smoke q-hat must be finite")
        report = dict(
            smoke=True,
            seed=seed,
            epochs=epochs,
            rows={part: int((split == part).sum()) for part in SPLITS},
            fit_windows=int(fit.sum()),
            services=len(set(np.asarray(cache["service"]).tolist())),
            vocabulary=len(trained["vocabulary"]),
            floor=[float(v) for v in reference.floor],
            train_pinball=trained["history"],
            thresholds={name: _threshold(values, calibration) for name, values in scores.items()},
            calibration_alert_rate={
                name: float(
                    (scores[name][calibration] > _threshold(scores[name], calibration)).mean()
                )
                for name in scores
            },
            calibration_coverage={
                arm: d5_calibration_coverage(scored["qhat"][arm], cache, calibration, reference)
                for arm in ARMS
            },
            checks=dict(
                sample_counts=bool(
                    fit.sum() + calibration.sum() + (split == "test").sum() == len(split)
                ),
                finite_scores=True,
                finite_qhat=True,
                loss_decreased=True,
            ),
            note="smoke only: no labels, no evaluation; cache is a local seed1 copy, not a result",
        )
        (out / "smoke_report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    except Exception:
        logger.exception("smoke failed")
        raise
    finally:
        logger.removeHandler(handler)
        handler.close()
    return report


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["prepared", "preparation", "label-bundle", "b-run", "output-c", "output-d"]:
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--config", type=Path, help="frozen config json")
    parser.add_argument("--seed", type=int, choices=list(FROZEN_SEEDS))
    parser.add_argument("--tracking-uri")
    parser.add_argument("--smoke-cache-dir", type=Path, help="dir with cache.npz and config.json")
    parser.add_argument("--smoke-output", type=Path, help="new dir under the system temp dir")
    parser.add_argument("--epochs", type=int, help="smoke mode only; real runs are fixed at 50")
    return parser


def _label_tables(tables, outer, cache):
    labels = tables.labels.set_index("sample_id").loc[cache["sample_id"]]
    outer_label = outer.labels.set_index("sample_id").loc[cache["sample_id"], "label"]
    if not labels.label.fillna(-1).eq(outer_label.fillna(-1)).all():
        raise ValueError("Evaluation labels differ from the prepared run labels")
    return labels.label.to_numpy(float), labels.case_id.astype(str).to_numpy()


def _check_cache_identity(cache, outer, b_config, seed):
    if b_config.get("seed") != seed or b_config.get("schema_version") != (
        b_script.EXPECTED_CONFIG["schema_version"]
    ):
        raise ValueError("B run seed or schema does not match this run")
    ids = dict(
        fit=sorted(outer.lists.fit),
        calibration=sorted(score_ids(outer.lists, "calibration")),
        test=sorted(score_ids(outer.lists, "test")),
    )
    flat = [sample for part in SPLITS for sample in ids[part]]
    expected_split = [part for part in SPLITS for _ in ids[part]]
    if not np.array_equal(cache["sample_id"], np.array(flat)) or not np.array_equal(
        cache["split"], np.array(expected_split)
    ):
        raise ValueError(
            "B cache windows differ from the prepared run's fit/calibration/test lists"
        )
    fit_labels = outer.labels.set_index("sample_id").loc[ids["fit"]]
    fit_splits = outer.splits.set_index("sample_id").loc[ids["fit"], "split"]
    if (
        not fit_labels.label.eq(0).all()
        or not fit_labels.label_source.eq("normal_run_reference").all()
        or not fit_splits.eq("fit").all()
    ):
        raise ValueError("quantile training requires confirmed Normal fit membership")
    return ids


def _headline(reports):
    return {name: b_script._headline(report) for name, report in reports.items()}


def _evaluate(outer, tables, cache, core, ids, label, case, evaluation, config, provenance):
    lists = outer.lists
    binding = content_hash(dict(config=config, parents=provenance["parents"]))
    position = {sample: index for index, sample in enumerate(cache["sample_id"].tolist())}
    base = {}
    for scope in ("calibration", "test"):
        frame = outer.identity.set_index("sample_id").loc[ids[scope]].reset_index()
        frame["model_version"] = config["schema_version"]
        frame["config_sha256"] = binding
        frame["lists_hash"] = lists.lists_hash
        for name, version in outer.versions.items():
            frame[name] = version
        base[scope] = (frame, np.array([position[s] for s in ids[scope]]))
    reports, thresholds, per_case = {}, {}, {}
    for name, values in core["scores"].items():
        calibration_frame, calibration_rows = base["calibration"]
        annotated = annotate_calibration(
            calibration_frame.assign(score=values[calibration_rows]), outer, set(lists.calibration)
        )
        thresholds[name] = calibrate(annotated, set(lists.calibration), list(QUANTILES))
        if abs(thresholds[name]["thresholds"][THRESHOLD_KEY] - core["thresholds"][name]) > 1e-12:
            raise ValueError(f"{name} q99 threshold differs from the core computation")
        test_frame, test_rows = base["test"]
        reports[name] = evaluate_run(
            tables,
            lists,
            test_frame.assign(score=values[test_rows]),
            thresholds[name],
            score_scope="test",
        )
        per_case[name] = per_case_table(values, label, case, evaluation, core["thresholds"][name])
    return reports, thresholds, per_case


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    if args.smoke_cache_dir is not None:
        if args.smoke_output is None:
            parser.error("--smoke-output is required with --smoke-cache-dir")
        smoke(args.smoke_cache_dir, args.smoke_output, args.epochs or EPOCHS)
        return
    if args.smoke_output is not None:
        parser.error("--smoke-output needs --smoke-cache-dir")
    if args.epochs is not None:
        parser.error("--epochs is only allowed in smoke mode; real runs are fixed at 50 epochs")
    required = [
        "prepared",
        "preparation",
        "label_bundle",
        "b_run",
        "config",
        "output_c",
        "output_d",
        "seed",
        "tracking_uri",
    ]
    missing = [name for name in required if getattr(args, name) is None]
    if missing:
        parser.error(f"missing arguments: {missing}")
    outputs = {"C": args.output_c, "D": args.output_d}
    if args.output_c.resolve() == args.output_d.resolve():
        raise ValueError("C and D need different output directories")
    for path in outputs.values():
        if path.exists():
            raise FileExistsError(path)
    config = validate_config(json.loads(args.config.read_text()))
    config = {**config, "seed": args.seed}

    check_run(args.b_run)
    outer_tables, outer, _ = read_prepared(args.prepared)
    b_manifest = json.loads((args.b_run / "manifest.json").read_text())
    if b_manifest["provenance"]["parents"]["prepared"] != _reference(args.prepared):
        raise ValueError("B run prepared binding mismatch")
    tables = load_inputs(args.preparation, args.label_bundle, outer_tables.config)
    if tables.hashes != outer_tables.hashes or tables.versions != outer_tables.versions:
        raise ValueError("Input binding mismatch between prepared run and preparation/label bundle")
    b_config = json.loads((args.b_run / "run/config.json").read_text())

    cache = load_cache(artifact(args.b_run, b_manifest, "cache"))
    verify_cache(cache)
    ids = _check_cache_identity(cache, outer, b_config, args.seed)
    label, case = _label_tables(tables, outer, cache)
    # 主评估是固定名单 main_test(3141 窗)，与 B 同一口径；混入其余 test 窗 AP 与 B 不可比。
    evaluation = np.isin(cache["sample_id"], sorted(outer.lists.main_test))
    check_evaluation_counts(cache["split"], label, evaluation)

    try:
        core = run_core(cache, label, case, evaluation, seed=args.seed, epochs=config["epochs"])
    except Exception:
        logger.exception("C/D training or scoring failed; no run directory was created")
        raise

    provenance_base = dict(
        stage="gru_resid_quantile",
        exploratory=True,
        selection_scope="outer_fit_normal_only",
        versions=outer.versions,
        device="cpu",
        parents=dict(prepared=_reference(args.prepared), b_run=_reference(args.b_run)),
    )
    reports, thresholds, per_case = _evaluate(
        outer, tables, cache, core, ids, label, case, evaluation, config, provenance_base
    )
    headline = _headline(reports)
    window_scores = pd.DataFrame(
        dict(
            sample_id=cache["sample_id"],
            split=cache["split"],
            service=cache["service"],
            case_id=case,
            label=label,
            **{f"score_{name.lower()}": values for name, values in core["scores"].items()},
        )
    )
    for arm in ARMS:
        variant = f"{arm}1"
        with _record(
            outputs[arm], {**config, "arm": arm}, args, {**provenance_base, "arm": arm}
        ) as recorder:
            for epoch, loss in enumerate(core["history"][arm], start=1):
                recorder.log_epoch({f"train_pinball_{arm}": loss}, step=epoch)
            recorder.log_epoch(
                {
                    f"{name}_{metric}": headline[name][metric]
                    for name in headline
                    for metric in ("ap", "auroc")
                },
                step=config["epochs"],
            )
            scores_path = recorder.output / "run/window_scores.parquet"
            window_scores.to_parquet(scores_path, index=False)
            _publish(
                recorder,
                dict(
                    window_scores=scores_path,
                    headline_metrics=headline,
                    per_case_q99=per_case,
                    thresholds=thresholds,
                    diagnostics=dict(
                        arm=arm,
                        shared=core["diagnostics"]["d1_fit_over_calibration_q90"],
                        b_reference=core["diagnostics"]["B"],
                        arm_diagnostics=core["diagnostics"][arm],
                    ),
                    training_loss_curve=dict(arm=arm, train_pinball=core["history"][arm]),
                    evaluation_report_a0_control=reports["A0"],
                    evaluation_report_b1=reports["B1"],
                    **{f"evaluation_report_{variant.lower()}": reports[variant]},
                ),
            )
        logger.info("published %s arm run to %s", arm, outputs[arm])
    for arm in ARMS:
        sys.stdout.write(json.dumps(check_run(outputs[arm])) + "\n")


if __name__ == "__main__":
    main()
