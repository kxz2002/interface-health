"""Recompute the frozen Service prior-GRU ablations from published window scores."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.service_model import _reference, check_run, read_prepared, score_ids
from scripts.service_revaluate_temporal import accepted_bundle, rebind
from scripts.service_temporal_model import validate_temporal_config
from src.service.modeling.availability import fit_availability
from src.service.modeling.config import content_hash
from src.service.modeling.data import validate_sample_lists
from src.service.modeling.evaluation import QUANTILES, calibrate
from src.service.preparation import file_digest

SEEDS = ("1", "2", "42")
MODELS = {
    "g": ("service-temporal-prior-v1", "shared_gru"),
    "ar": ("service-temporal-prior-masked-ar-v1", "masked_ar_gru"),
    "rbf": ("service-temporal-prior-rbf-v1", "rbf_gru"),
    "unordered": ("service-temporal-prior-unordered-history-v1", "unordered_history_gru"),
}
V2 = "tt_normal_test_and_controlled_positive_v2"
V3 = "tt_normal_test_and_controlled_positive_v3_pool_dns_excluded"
EXPECTED_COUNTS = (3141, 289, 2852)
IDENTITY = ["case_id", "canonical_service_id", "window_start_ms"]
CONTEXT_POLICY = "strict_past_same_case_service_split_15s_contiguous"


def _unique_object(pairs):
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return values


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object)


def _ids(values, scope):
    if any(not isinstance(value, str) or not value for value in values):
        raise ValueError(f"Missing/invalid {scope} IDs")
    unique = set(values)
    if len(unique) != len(values):
        raise ValueError(f"Duplicate {scope} IDs")
    return unique


def _exact_ids(values, expected, scope):
    actual = _ids(values, scope)
    if actual != set(expected):
        raise ValueError(
            f"{scope} ID scope mismatch: {len(set(expected) - actual)} missing, "
            f"{len(actual - set(expected))} unexpected"
        )


def _only_normal(tables, ids, role):
    labels = tables.labels.set_index("sample_id").loc[sorted(ids)]
    splits = tables.splits.set_index("sample_id").split.loc[labels.index]
    if (
        not len(labels)
        or not labels.label.eq(0).fillna(False).all()
        or not labels.label_source.eq("normal_run_reference").all()
        or not splits.eq(role).all()
    ):
        raise ValueError(f"{role} must contain only known-normal IDs from its partition")
    return set(labels.case_id)


def _scope(args):
    tables, prepared, manifest = read_prepared(args.prepared)
    if prepared.versions.get("evaluation_version") != V2:
        raise ValueError("Expected a v2 prepared source for the derived v3 evaluation")
    parent = _reference(args.prepared)
    bundle, bundle_manifest = accepted_bundle(args.bundle, args.acceptance)
    receipt = _read_json(args.acceptance)["result"]
    bundle_info = bundle["manifest"]
    if (
        bundle_info["evaluation_version"] != V3
        or bundle.get("protocol", {}).get("evaluation_version") != V3
        or bundle.get("protocol", {}).get("protocol_id") != "tt_labels_a_v3_pool_dns_excluded"
    ):
        raise ValueError("Only the frozen v3 evaluation protocol is accepted")
    if (
        receipt.get("label_version") != bundle_info["label_version"]
        or receipt.get("split_version") != bundle_info["split_version"]
        or receipt.get("rows") != len(bundle["labels"])
        or receipt.get("evaluation_coverage") != bundle["evaluation_coverage"]
    ):
        raise ValueError("Acceptance receipt disagrees with bundle semantics or coverage")
    if (
        bundle_info["inputs"]["preparation_manifest_sha256"]
        != prepared.hashes["preparation_manifest_sha256"]
        or bundle["evidence"]["preparation_manifest_sha256"]
        != prepared.hashes["preparation_manifest_sha256"]
        or manifest["provenance"]["input_hashes"] != prepared.hashes
    ):
        raise ValueError("Prepared data identity mismatch")
    updated, lists = rebind(tables, prepared, bundle)
    if prepared.lists.mode != "common" or lists.mode != "common":
        raise ValueError("Expected a common-validity prepared bundle")
    fit, calibration, main = (
        _ids(list(getattr(lists, name)), name) for name in ("fit", "calibration", "main_test")
    )
    source_test = score_ids(prepared.lists, "test")
    if (fit & calibration) or (fit | calibration) & source_test or not main <= source_test:
        raise ValueError("Incompatible fit/calibration/evaluation membership")
    eligible = updated.evaluation.set_index("sample_id").evaluation_eligible
    labels = updated.labels.set_index("sample_id")
    eligible_labels = labels.loc[eligible[eligible].index, ["case_id", "label", "label_source"]]
    evaluation = eligible_labels.loc[sorted(main)]
    if (
        (len(evaluation), int(evaluation.label.eq(1).sum()), int(evaluation.label.eq(0).sum()))
        != EXPECTED_COUNTS
        or not updated.splits.set_index("sample_id").split.loc[evaluation.index].eq("test").all()
        or not evaluation.loc[evaluation.label.eq(0), "label_source"]
        .eq("normal_run_reference")
        .all()
    ):
        raise ValueError("Unexpected frozen v3 common evaluation scope/counts")
    fit_cases = _only_normal(updated, fit, "fit")
    cal_cases = _only_normal(updated, calibration, "calibration")
    test_cases = set(labels.loc[sorted(source_test), "case_id"])
    if fit_cases & cal_cases or (fit_cases | cal_cases) & test_cases:
        raise ValueError("Case overlap between fit, calibration and test")
    return {
        "prepared": prepared,
        "parent": parent,
        "prior": fit_availability(prepared, lists.fit),
        "fit": fit,
        "calibration": calibration,
        "source_test": source_test,
        "evaluation": evaluation,
        "eligible": eligible_labels,
        "protocol": {
            "evaluation_version": V3,
            "source_versions": prepared.versions,
            "versions": updated.versions,
            "input_hashes": prepared.hashes,
            "prepared_manifest_sha256": parent["manifest_sha256"],
            "bundle_manifest_sha256": file_digest(bundle_manifest),
            "acceptance_sha256": file_digest(args.acceptance),
            "semantic_hashes": bundle_info["semantic_hashes"],
            "source_lists_hash": validate_sample_lists(prepared.lists),
            "evaluation_lists_hash": validate_sample_lists(lists),
            "ids_hashes": {
                name: content_hash({"ids": sorted(members)})
                for name, members in (
                    ("fit", fit),
                    ("calibration", calibration),
                    ("source_test", source_test),
                    ("main_test", main),
                )
            },
            "counts": dict(zip(("rows", "positive", "negative"), EXPECTED_COUNTS)),
            "excluded_cases": updated.protocol["evaluation_excluded_cases"],
        },
    }


def _artifact(root, manifest, name, expected):
    if Path(manifest["artifacts"][name]["path"]) != Path(expected):
        raise ValueError(f"Unexpected {name} artifact path")
    return root / expected


def _run_identity(config, provenance, fit_summary, role, seed, fit_count):
    settings = config["training"]
    schema, architecture = MODELS[role]
    if (config["schema_version"], settings.get("architecture", "shared_gru")) != (
        schema,
        architecture,
    ):
        raise ValueError(f"Wrong schema/architecture for {role}")
    if (
        type(settings["seed"]) is not int
        or settings["seed"] != int(seed)
        or fit_summary["seed"] != int(seed)
    ):
        raise ValueError(f"Wrong training seed for {role}/{seed}")
    if config["method"] != "gru" or provenance["method"] != "gru" or fit_summary["method"] != "gru":
        raise ValueError("Expected temporal GRU method")
    if (
        fit_summary["architecture_metadata"]["architecture"] != architecture
        or fit_summary["checkpoint"] != "last"
        or fit_summary["fit_windows"] != fit_count
    ):
        raise ValueError("Fit summary contradicts frozen model or fit scope")
    validate_temporal_config({key: value for key, value in config.items() if key != "method"})
    required = dict(
        device="cuda",
        hidden_dim=32,
        epochs=50,
        batch_size=128,
        lr=0.001,
        weight_decay=0.0001,
        gradient_clip=1.0,
        checkpoint="last",
    )
    if (
        any(settings[key] != value for key, value in required.items())
        or config["context_windows"] != 4
    ):
        raise ValueError("Run violates frozen training budget/configuration")
    if config["availability_prior"] != dict(
        source="normal_fit_per_service", smoothing=1.0, integration="logit_offset"
    ):
        raise ValueError("Wrong Normal-fit availability prior configuration")


def _score_frame(path, ids, bindings, prepared):
    frame = pd.read_parquet(path)
    if not {"sample_id", "score", *IDENTITY, *bindings} <= set(frame):
        raise ValueError(f"Missing required score columns in {path.name}")
    _exact_ids(frame.sample_id.tolist(), ids, path.name)
    if (
        not pd.api.types.is_numeric_dtype(frame.score)
        or not np.isfinite(frame.score.to_numpy(float)).all()
    ):
        raise ValueError(f"Invalid score in {path.name}")
    for key, value in bindings.items():
        if not frame[key].eq(value).fillna(False).all() or frame.attrs.get(key, value) != value:
            raise ValueError(f"Invalid score binding: {key}")
    expected = prepared.identity.set_index("sample_id").loc[frame.sample_id, IDENTITY]
    for key in IDENTITY:
        if (
            not frame[key]
            .reset_index(drop=True)
            .eq(expected[key].reset_index(drop=True))
            .fillna(False)
            .all()
        ):
            raise ValueError(f"Invalid score row identity: {key}")
    for metadata, columns in (
        (prepared.labels, ("label", "label_source")),
        (prepared.splits, ("split",)),
    ):
        expected = metadata.set_index("sample_id").loc[frame.sample_id]
        for key in set(columns) & set(frame):
            observed = frame[key].reset_index(drop=True)
            target = expected[key].reset_index(drop=True)
            if not (observed.eq(target).fillna(False) | (observed.isna() & target.isna())).all():
                raise ValueError(f"Invalid score row metadata: {key}")
    return frame


def _threshold(stored, calibration, ids):
    if not {"label", "split"} <= set(calibration):
        raise ValueError("Calibration scores lack Normal label/split annotations")
    expected = calibrate(calibration, ids, list(QUANTILES))
    if stored != expected:
        raise ValueError("Threshold artifact does not match original Normal calibration scores")
    return expected["thresholds"]["0.99"]


def _read_run(root, role, seed, scope):
    manifest = _read_json(root / "manifest.json")
    provenance = manifest["provenance"]
    prepared = scope["prepared"]
    if (manifest["stage"], provenance["stage"]) != ("temporal_experiment",) * 2:
        raise ValueError("Wrong run stage")
    if provenance["parents"] != {"prepared": scope["parent"]}:
        raise ValueError("Run was fitted with a different prepared artifact")
    if (
        provenance["lists_hash"] != prepared.lists.lists_hash
        or provenance["versions"] != prepared.versions
        or manifest["training_versions"] != prepared.versions
        or provenance["context_policy"] != CONTEXT_POLICY
    ):
        raise ValueError("Source list, context policy or semantics mismatch")
    check_run(root)

    def artifact(name, suffix="json"):
        return _artifact(root, manifest, name, f"run/{name}.{suffix}")

    resolved = _read_json(_artifact(root, manifest, "resolved_config", "run/config.json"))
    config = {
        key: value
        for key, value in resolved.items()
        if key not in {"tracking_uri", "experiment_name"}
    }
    fit_summary = _read_json(artifact("fit_summary"))
    _run_identity(config, provenance, fit_summary, role, seed, len(scope["fit"]))
    _exact_ids(_read_json(artifact("fit_ids")), scope["fit"], "fit")
    history = _read_json(artifact("training_history"))
    if [row["epoch"] for row in history] != list(range(1, 51)) or not all(
        np.isfinite(row["mean_loss"]) for row in history
    ):
        raise ValueError("Missing or invalid frozen training epochs")
    prior = _read_json(artifact("availability_prior"))
    if prior != scope["prior"]:
        raise ValueError("Run availability prior differs from the Normal-fit prior")
    binding = content_hash(dict(config=config, prepared=scope["parent"], availability_prior=prior))
    if provenance["model_sha256"] != binding:
        raise ValueError("Invalid run model/config binding")
    bindings = dict(
        model_version=config["schema_version"] + "-gru",
        config_sha256=binding,
        lists_hash=prepared.lists.lists_hash,
        **prepared.versions,
    )
    calibration = _score_frame(
        artifact("calibration_scores", "parquet"), scope["calibration"], bindings, prepared
    )
    threshold = _threshold(_read_json(artifact("thresholds")), calibration, scope["calibration"])
    scores = _score_frame(artifact("scores", "parquet"), scope["source_test"], bindings, prepared)
    _artifact(root, manifest, "model", "run/model.pt")
    artifact("context_sample_ids")
    environment = provenance["environment"]
    if (
        environment.get("cuda_available") is not True
        or not environment.get("cuda_version")
        or not environment.get("git_commit")
    ):
        raise ValueError("Missing CUDA/implementation environment declaration")
    common = {
        "feature_order": provenance["feature_order"],
        "context_ids_sha256": manifest["artifacts"]["context_sample_ids"]["sha256"],
        "environment": environment,
    }
    return (
        scores,
        threshold,
        common,
        {
            "run_id": manifest["run_id"],
            "mlflow_run_id": manifest["mlflow_run_id"],
            "path": str(root.resolve()),
            "manifest_sha256": file_digest(root / "manifest.json"),
            "config_sha256": manifest["config_sha256"],
            "model_binding_sha256": binding,
            "parameter_count": fit_summary["architecture_metadata"]["parameter_count"],
            "artifacts_sha256": {
                key: manifest["artifacts"][key]["sha256"]
                for key in (
                    "model",
                    "fit_ids",
                    "scores",
                    "calibration_scores",
                    "thresholds",
                )
            },
        },
    )


def _average_precision(labels, scores):
    positives = int(np.count_nonzero(labels))
    order = np.argsort(-scores, kind="stable")
    scores, labels = scores[order], labels[order]
    ends = np.flatnonzero(np.r_[scores[1:] != scores[:-1], True])
    cumulative = np.cumsum(labels)[ends]
    # Tied scores share one precision. Exact count ratios make equality at the
    # predeclared gates independent of floating-point cancellation across seeds.
    increments = np.diff(np.r_[0, cumulative])
    return sum(
        (
            Fraction(int(change) * int(tp), positives * (int(end) + 1))
            for change, tp, end in zip(increments, cumulative, ends)
            if change
        ),
        start=Fraction(0),
    )


def _metrics(scores, threshold, evaluation, eligible):
    frame = evaluation.join(scores.set_index("sample_id").score, how="left", validate="one_to_one")
    if frame.score.isna().any():
        raise ValueError("Missing v3 evaluation score")
    frame = frame.assign(alert=frame.score > threshold)

    def counts(part):
        positive, negative = part.label.eq(1), part.label.eq(0)
        tp, fp = int((positive & part.alert).sum()), int((negative & part.alert).sum())
        pos, neg = int(positive.sum()), int(negative.sum())
        return dict(
            tp=tp,
            fp=fp,
            fn=pos - tp,
            tn=neg - fp,
            positive_count=pos,
            negative_count=neg,
            recall=Fraction(tp, pos) if pos else None,
            fpr=Fraction(fp, neg) if neg else None,
        )

    pooled = counts(frame)
    labels, values = frame.label.to_numpy(int), frame.score.to_numpy(float)
    pooled.update(
        ap=_average_precision(labels, values),
        auc=float(roc_auc_score(labels, values)),
        q99=threshold,
    )
    cases = {}
    for case_id, base in eligible.groupby("case_id", sort=True):
        part = frame.loc[frame.case_id.eq(case_id)]
        result = counts(part)
        positive_eligible = int(base.label.eq(1).sum())
        result.update(
            eligible_rows=len(base),
            scored_rows=len(part),
            coverage=Fraction(len(part), len(base)),
            positive_eligible=positive_eligible,
            positive_coverage=(
                Fraction(result["positive_count"], positive_eligible) if positive_eligible else None
            ),
            detected=(result["tp"] > 0) if result["positive_count"] else None,
        )
        cases[case_id] = result
    return dict(pooled=pooled, per_case=cases)


def _pair(left, right):
    fields = ("ap", "auc", "recall", "fpr", "tp", "fp")
    by_seed = {
        seed: {key: left[seed]["pooled"][key] - right[seed]["pooled"][key] for key in fields}
        for seed in SEEDS
    }
    return dict(
        per_seed=by_seed,
        average={key: sum(row[key] for row in by_seed.values()) / len(SEEDS) for key in fields},
    )


def _gate(comparison, *, ordering=False):
    avg = comparison["average"]
    positive = sum(row["ap"] > 0 for row in comparison["per_seed"].values())
    checks = {"positive_seed_count_at_least_two": positive >= 2}
    if ordering:
        checks["mean_ap_strictly_positive"] = avg["ap"] > 0
    else:
        checks.update(
            mean_ap_at_least_0_005=avg["ap"] >= Fraction(5, 1000),
            mean_recall_non_decreasing=avg["recall"] >= 0,
            mean_fpr_increase_at_most_0_002=avg["fpr"] <= Fraction(2, 1000),
        )
    return {"pass": all(checks.values()), "ap_positive_seed_count": positive, "checks": checks}


def _run_paths(path):
    spec = _read_json(path)
    if not isinstance(spec, dict) or not set(MODELS) - {"unordered"} <= set(spec) <= set(MODELS):
        raise ValueError("Runs JSON requires g, ar, rbf and optionally unordered")
    for role, runs in spec.items():
        if (
            not isinstance(runs, dict)
            or set(runs) != set(SEEDS)
            or not all(isinstance(run, str) and run for run in runs.values())
        ):
            raise ValueError(f"{role} must list exactly the three seed paths: 1, 2, 42")
    return spec


def _evaluate(spec, scope):
    expected = None
    seen = set()
    runs, metrics = {}, {}

    def load(role):
        nonlocal expected
        runs[role], metrics[role] = {}, {}
        for seed in SEEDS:
            root = Path(spec[role][seed])
            try:
                scores, threshold, common, record = _read_run(root, role, seed, scope)
                if expected is not None and common != expected:
                    raise ValueError("Run environment, context IDs or feature order differs")
                expected = common
                run_id = record["mlflow_run_id"]
                if not run_id or run_id in seen:
                    raise ValueError("Missing or reused MLflow run identity")
                seen.add(run_id)
                if (
                    role != "g"
                    and record["parameter_count"] != runs["g"][seed]["parameter_count"] + 48
                ):
                    raise ValueError(
                        "Candidate parameter count does not match the frozen +48 branch"
                    )
                runs[role][seed] = record
                metrics[role][seed] = _metrics(
                    scores, threshold, scope["evaluation"], scope["eligible"]
                )
            except (OSError, ValueError, KeyError, TypeError) as error:
                raise ValueError(f"{role}/{seed} ({root}): {error}") from error

    for role in ("g", "ar", "rbf"):
        load(role)
    comparisons = {f"{role}_vs_g": _pair(metrics[role], metrics["g"]) for role in ("ar", "rbf")}
    for comparison in comparisons.values():
        comparison["main_gate"] = _gate(comparison)
    ar_main = comparisons["ar_vs_g"]["main_gate"]["pass"]
    rbf_main = comparisons["rbf_vs_g"]["main_gate"]["pass"]
    order_pass = None
    if "unordered" in spec:
        if not ar_main:
            raise ValueError("Unordered control is forbidden when the AR main gate fails")
        load("unordered")
        comparison = _pair(metrics["ar"], metrics["unordered"])
        comparison["ordering_gate"] = _gate(comparison, ordering=True)
        order_pass = comparison["ordering_gate"]["pass"]
        comparisons["ar_vs_unordered"] = comparison
    return dict(
        status="success",
        contract_version="service-prior-gru-paired-v1",
        protocol=scope["protocol"],
        common_run_binding=expected,
        runs=runs,
        metrics=metrics,
        comparisons=comparisons,
        decisions=dict(
            ar_main_gate_pass=ar_main,
            ar_order_gate_pass=order_pass,
            ar_status=(
                "pending_unordered"
                if ar_main and order_pass is None
                else "retain" if order_pass else "stop"
            ),
            ar_retained=None if ar_main and order_pass is None else bool(order_pass),
            rbf_main_gate_pass=rbf_main,
            rbf_retained=rbf_main,
        ),
    )


def _publish(path, result):
    payload = json.dumps(result, default=float, allow_nan=False, sort_keys=True, indent=2) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False, suffix=".tmp") as handle:
        staging = Path(handle.name)
        try:
            handle.write(payload.encode("utf-8"))
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            # Link a completed file without replacing a destination created by a concurrent run.
            os.link(staging, path)
        finally:
            handle.close()
            staging.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "bundle", "acceptance", "runs", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise FileExistsError(f"Refusing to overwrite {args.output}")
        spec = _run_paths(args.runs)
        result = _evaluate(spec, _scope(args))
        result["runs_spec_sha256"] = file_digest(args.runs)
        _publish(args.output, result)
    except (OSError, ValueError, KeyError, TypeError, AssertionError) as error:
        print(
            json.dumps({"status": "failed", "error": str(error)}, ensure_ascii=False),
            file=sys.stderr,
        )
        return 2
    print(
        json.dumps(
            {
                "status": "success",
                "ar_main_gate_pass": result["decisions"]["ar_main_gate_pass"],
                "output": str(args.output.resolve()),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
