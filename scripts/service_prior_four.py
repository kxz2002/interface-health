"""Preflight and score the frozen prior-GRU matrix without fitting any model."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.service_model import _reference, check_run, read_prepared, score_ids
from scripts.service_prior_gru_paired import (
    CONTEXT_POLICY,
    _artifact,
    _exact_ids,
    _only_normal,
    _publish,
    _score_frame,
    _threshold,
)
from scripts.service_revaluate_temporal import accepted_bundle
from scripts.service_temporal_model import validate_temporal_config
from src.service.labeling.bundle import _protect, read_bundle
from src.service.labeling.evaluation import _selected_ids, evaluation_counts
from src.service.labeling.evidence import KEY_COLUMNS
from src.service.modeling.availability import fit_availability
from src.service.modeling.config import content_hash
from src.service.modeling.data import build_sample_lists
from src.service.modeling.prior_four import ARMS
from src.service.modeling.prior_four_diagnostics import diagnose
from src.service.modeling.temporal import restore_temporal_model, score_temporal, temporal_inputs
from src.service.preparation import file_digest

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs/service/prior_four"
PROFILE_CONFIG = ROOT / "configs/service/tt_evaluation_splits_v1.json"
SPLIT_CONFIG = ROOT / "configs/service/tt_labels_a_v3_pool_dns_excluded.json"
SEEDS = (1, 2, 42)
ARMS_ORDER = ("A0", *ARMS)
CONTROLS = {"A-CS": "A-split", "B-RKF": "B-KF", "C-CA": "C-all", "D-DLN": "D-free"}
V3 = "tt_normal_test_and_controlled_positive_v3_pool_dns_excluded"
LOCAL = "tt_per_case_balanced_v2_pool_dns_excluded"
LOCAL_CASES = (
    "Lv_P_CPU_preserve_20261017T154808Z_021eaa51bbcb4b60_em",
    "Lv_P_DISKIO_preserve_20261018T013644Z_707c577ddacf4703_em",
)
TOLERANCE = 0.001
MAIN_COUNTS = dict(scored=3141, positive=289, negative=2852)
LOCAL_COUNTS = dict(eligible=1488, scored=1421, two_class_cases=7)
EXCLUDED_CASES = {
    "Lv_D_CONNECTION_POOL_exhaustion_20261017T102058Z_7b28ab23f0694e7f_em",
    "Lv_S_DNSFAIL_preserve_no_order_20261018T140118Z_81f642e966444fe0_em",
}
EVALUATION_KEYS = {
    "evaluation_version",
    "evaluation_excluded_cases",
    "protocol_id",
    "reference_semantics",
    "evaluation_selection",
}
METRICS = ("auroc", "ap")
COMPONENTS = ("score", "value_loss", "availability_loss")


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def frozen_config(arm, seed):
    if arm not in ARMS_ORDER or seed not in SEEDS:
        raise ValueError(f"Unknown arm or seed: {arm}/{seed}")
    config = _json(CONFIG_DIR / f"{arm}.json")
    config["training"]["seed"] = seed
    config["isolation_forest"]["random_state"] = seed
    validate_temporal_config(config)
    expected = dict(
        device="cuda",
        epochs=50,
        batch_size=128,
        lr=0.001,
        weight_decay=0.0001,
        hidden_dim=32,
        gradient_clip=1.0,
        checkpoint="last",
        paired_order=True,
    )
    training = config["training"]
    if any(training.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Incorrect experimental budget for {arm}")
    if training.get("correction", {}).get("arm", "A0") != arm:
        raise ValueError(f"Wrong correction in {arm} configuration")
    if config["context_windows"] != 4 or config["availability_prior"] != dict(
        source="normal_fit_per_service", smoothing=1.0, integration="logit_offset"
    ):
        raise ValueError(f"Wrong context or availability prior for {arm}")
    return config


def validate_matrix():
    matrix = _json(CONFIG_DIR / "matrix.json")
    if matrix != dict(
        schema="service-prior-four-matrix-v1",
        seeds=list(SEEDS),
        arms=list(ARMS_ORDER),
        main=V3,
        local=LOCAL,
        tie_tolerance=TOLERANCE,
        local_cases=list(LOCAL_CASES),
    ):
        raise ValueError("Incorrect matrix, protocols or decision rules")
    configs = {}
    for arm in ARMS_ORDER:
        configs[arm] = {}
        for seed in SEEDS:
            config = frozen_config(arm, seed)
            reference = frozen_config("A0", seed)
            comparable = dict(config, schema_version=reference["schema_version"])
            comparable["training"] = {
                k: v
                for k, v in config["training"].items()
                if k not in {"architecture", "correction"}
            }
            if comparable != reference:
                raise ValueError(f"Unexpected non-architectural change in {arm}/{seed}")
            configs[arm][str(seed)] = content_hash(config)
    return dict(matrix, config_hashes=configs, training_runs=27, training_epochs=1350)


def _same_rows(left, right, ignore=()):
    def canonical(frame):
        return frame.drop(columns=list(ignore)).sort_values("sample_id").reset_index(drop=True)

    try:
        pd.testing.assert_frame_equal(
            canonical(left), canonical(right), check_like=True, check_exact=True
        )
    except AssertionError as exc:
        raise ValueError(f"Bundle row semantics differ: {str(exc).splitlines()[0]}") from exc


def _load_bundle(path, acceptance, version, prepared):
    bundle, manifest_path = accepted_bundle(path, acceptance)
    manifest = bundle["manifest"]
    receipt = _json(acceptance)["result"]
    if (
        manifest["evaluation_version"] != version
        or bundle["protocol"]["evaluation_version"] != version
        or set(bundle["protocol"]["evaluation_excluded_cases"]) != EXCLUDED_CASES
        or receipt.get("label_version") != manifest["label_version"]
        or receipt.get("split_version") != manifest["split_version"]
        or receipt.get("rows") != len(bundle["labels"])
        or receipt.get("evaluation_coverage") != bundle["evaluation_coverage"]
    ):
        raise ValueError("Evaluation bundle or its acceptance receipt has the wrong semantics")
    if any(
        record.get("preparation_manifest_sha256") != prepared.hashes["preparation_manifest_sha256"]
        for record in (manifest["inputs"], bundle["evidence"])
    ):
        raise ValueError("Evaluation bundle uses different prepared observations")
    binding = dict(
        manifest_sha256=file_digest(manifest_path),
        acceptance_sha256=file_digest(acceptance),
        evaluation_version=version,
        semantic_hashes=manifest["semantic_hashes"],
        ancestor_manifest_hashes=sorted(_ancestors(manifest)),
    )
    return bundle, binding


def _ancestors(manifest):
    return {
        value
        for key, value in manifest.get("derivation", {}).items()
        if key in {"source_manifest_sha256", "base_source_manifest_sha256"} and value
    }


def _bind_reviewed_equivalent(prepared, bundle, source_path, resource_grid):
    source_manifest = source_path / "manifest.json"
    if not source_manifest.is_file():
        source_manifest = source_path / "labels/manifest.json"
    source_hash = file_digest(source_manifest)
    if source_hash != prepared.hashes["label_manifest_sha256"]:
        raise ValueError("Source label bundle does not match the prepared manifest hash")
    source = read_bundle(source_path)
    source_meta, reviewed_meta = source["manifest"], bundle["manifest"]
    for key in (
        "schema_version",
        "label_version",
        "split_version",
        "evaluation_version",
        "semantic_hashes",
    ):
        if source_meta[key] != reviewed_meta[key]:
            raise ValueError(f"Source and reviewed bundle differ in {key}")
    if (
        source_meta["inputs"]["preparation_manifest_sha256"]
        != prepared.hashes["preparation_manifest_sha256"]
    ):
        raise ValueError("Source bundle uses different prepared observations")
    coverage_file = "evaluation_coverage.json"
    for name, record in reviewed_meta["files"].items():
        if name != coverage_file and record != source_meta["files"][name]:
            raise ValueError(f"Source and reviewed bundle file mismatch: {name}")
    for name in ("labels", "splits", "evaluation"):
        _same_rows(source[name], bundle[name])
    resource_hash = file_digest(resource_grid)
    if resource_hash != prepared.hashes["tt/resource_windows.parquet"]:
        raise ValueError("Resource grid does not match the frozen preparation")
    grid = pd.read_parquet(resource_grid, columns=KEY_COLUMNS + ["resource_valid"])
    coverage = evaluation_counts(bundle["evaluation"], bundle["labels"], grid)
    if coverage != bundle["evaluation_coverage"]:
        raise ValueError("Reviewed coverage failed replay against the frozen grid")
    before = dict(source["evaluation_coverage"])
    if before.pop("evaluation_version", None) != V3 or before.pop("excluded_cases", None) != (
        bundle["protocol"]["evaluation_excluded_cases"]
    ):
        raise ValueError("Source coverage metadata conflicts with the frozen protocol")
    original_reasons = before.pop("exclusion_reasons")
    if before != {key: value for key, value in coverage.items() if key != "exclusion_reasons"}:
        raise ValueError("Source coverage disagrees with replayed evaluation membership")
    return dict(
        mode="equivalent_reviewed_package",
        source_manifest_sha256=source_hash,
        source_coverage_sha256=source_meta["files"][coverage_file]["sha256"],
        reviewed_coverage_sha256=reviewed_meta["files"][coverage_file]["sha256"],
        resource_grid_sha256=resource_hash,
        source_exclusion_reasons=original_reasons,
        replayed_exclusion_reasons=coverage["exclusion_reasons"],
    )


def _bind_main(tables, prepared, bundle, binding, source=None, resource_grid=None):
    prepared_label_manifest = prepared.hashes["label_manifest_sha256"]
    if (source is None) != (resource_grid is None):
        raise ValueError("The source label bundle and resource grid must travel together")
    if source is not None:
        binding["reviewed_equivalence"] = _bind_reviewed_equivalent(
            prepared, bundle, source, resource_grid
        )
    elif prepared_label_manifest not in {
        binding["manifest_sha256"],
        *_ancestors(bundle["manifest"]),
    }:
        raise ValueError("Main bundle is not bound to the original v3 prepared labels")
    if tables.protocol != bundle["protocol"] or prepared.lists.mode != "common":
        raise ValueError("Main bundle protocol does not match the frozen v3 sample lists")
    for table, key in (("labels", "label"), ("splits", "split"), ("evaluation", "evaluation")):
        _same_rows(getattr(tables, table), bundle[table])
        if (
            prepared.hashes[f"{key}_sha256"]
            != bundle["manifest"]["files"][f"{table}.parquet"]["sha256"]
        ):
            raise ValueError(f"Prepared {table} hash mismatch")
    for table in ("labels", "splits"):
        _same_rows(getattr(prepared, table), bundle[table])
    lists = build_sample_lists(
        tables, prepared.numeric, pd.Series(prepared.logs["masks"]), "common"
    )
    if lists != prepared.lists:
        raise ValueError("Original prepared sample lists do not reproduce")
    return lists


def _bind_local(tables, prepared, main, main_binding, local):
    _validate_local_selection(local)
    if not (
        _ancestors(local["manifest"])
        & (
            _ancestors(main["manifest"])
            | {main_binding["manifest_sha256"], prepared.hashes["label_manifest_sha256"]}
        )
    ):
        raise ValueError("Cannot prove the local bundle shares the original label lineage")
    for key in ("evidence", "grid", "labels", "splits", "rules"):
        if main["manifest"]["semantic_hashes"][key] != local["manifest"]["semantic_hashes"][key]:
            raise ValueError(f"Local bundle changed {key} semantics")
    protocols = [
        {key: value for key, value in bundle["protocol"].items() if key not in EVALUATION_KEYS}
        for bundle in (main, local)
    ]
    if protocols[0] != protocols[1]:
        raise ValueError("Local bundle changed label or split protocol")
    _same_rows(tables.labels, local["labels"], ("label_version",))
    _same_rows(tables.splits, local["splits"])
    updated = replace(
        tables,
        labels=local["labels"],
        splits=local["splits"],
        evaluation=local["evaluation"],
        protocol=local["protocol"],
    )
    lists = build_sample_lists(
        updated, prepared.numeric, pd.Series(prepared.logs["masks"]), "common"
    )
    if lists.fit != prepared.lists.fit or lists.calibration != prepared.lists.calibration:
        raise ValueError("The local bundle changed fit or calibration membership")
    return lists


def _validate_local_selection(local):
    profile = _json(PROFILE_CONFIG)["profiles"][LOCAL]
    selection = local["protocol"].get("evaluation_selection")
    expected = {
        "mode": profile["kind"],
        "normal_case_id": profile["normal_case_id"],
        "excluded_cases": profile["excluded_cases"],
        "protocol_excluded_cases": profile["excluded_cases"],
        "normal_case_quota": profile["normal_case_quota"],
        "selection_order": profile["selection_order"],
        "matching": profile["matching"],
        "normal_sampling": profile["normal_sampling"],
    }
    if not isinstance(selection, dict) or any(
        selection.get(key) != value for key, value in expected.items()
    ):
        raise ValueError("Local bundle does not use the frozen per-case selection profile")
    if set(selection) != {*expected, "frozen_fault_sample_ids"}:
        raise ValueError("Local bundle selection contains unexpected or missing freeze fields")

    frame = local["labels"].merge(
        local["splits"][list(KEY_COLUMNS) + ["split"]],
        on=list(KEY_COLUMNS),
        validate="one_to_one",
    )
    deterministic, _ = _selected_ids(
        frame, {key: value for key, value in selection.items() if key != "frozen_fault_sample_ids"}
    )
    eligible = set(local["evaluation"].loc[local["evaluation"].evaluation_eligible, "sample_id"])
    if eligible != deterministic:
        raise ValueError("Local bundle evaluation membership differs from frozen selection")
    normal_case = profile["normal_case_id"]
    fault_ids = deterministic - set(frame.loc[frame.case_id.eq(normal_case), "sample_id"])
    if set(selection["frozen_fault_sample_ids"]) != fault_ids:
        raise ValueError("Local bundle frozen fault selection is not reproducible")


def _freeze_scope(bundle, lists):
    labels, splits, evaluation = (
        bundle[name].set_index("sample_id", verify_integrity=True)
        for name in ("labels", "splits", "evaluation")
    )
    eligible = evaluation.index[evaluation.evaluation_eligible.eq(True)]
    rows = labels.loc[sorted(eligible), ["case_id", "label", "label_source"]].copy()
    if (
        not rows.label.isin([0, 1]).all()
        or not splits.loc[rows.index, "split"].eq("test").all()
        or rows.case_id.isin(EXCLUDED_CASES).any()
    ):
        raise ValueError("Evaluation contains unknown labels or non-test rows")
    ids = sorted(lists.main_test)
    if not ids or not set(ids) <= set(rows.index):
        raise ValueError("Fixed scoring scope is empty or outside eligible rows")
    rows["scored"] = rows.index.isin(ids)
    missing = {sid: lists.reasons[sid] for sid in rows.index[~rows.scored]}
    if any(not reasons for reasons in missing.values()):
        raise ValueError("Missing fixed eligibility exclusion reason")
    return rows, dict(
        ids=ids,
        ids_sha256=content_hash({"ids": ids}),
        eligible=len(rows),
        scored=len(ids),
        unscored=missing,
    )


def preflight(args):
    tables, prepared, manifest = read_prepared(args.prepared)
    if (
        prepared.versions.get("evaluation_version") != V3
        or manifest["provenance"]["input_hashes"] != prepared.hashes
    ):
        raise ValueError("Expected the frozen v3 prepared artifact")
    main, binding = _load_bundle(args.bundle, args.acceptance, V3, prepared)
    lists = _bind_main(
        tables, prepared, main, binding, args.prepared_label_bundle, args.resource_grid
    )
    fit = _only_normal(tables, set(lists.fit), "fit")
    cal = _only_normal(tables, set(lists.calibration), "calibration")
    test = set(tables.splits.loc[tables.splits.split.eq("test"), "case_id"])
    expected_normal_splits = _json(SPLIT_CONFIG)["normal_splits"]
    observed_case_splits = {
        case_id: sorted(group.split.unique().tolist())
        for case_id, group in tables.splits.groupby("case_id", sort=True)
    }
    for case_id, role in expected_normal_splits.items():
        if observed_case_splits.get(case_id) != [role]:
            raise ValueError(f"Normal case {case_id} is not fixed to {role}")
    if any(
        set(roles) != {"test"}
        for case_id, roles in observed_case_splits.items()
        if case_id not in expected_normal_splits
    ):
        raise ValueError("Fault cases must remain test-only")
    if fit & cal or (fit | cal) & test:
        raise ValueError("Case overlap between fit/calibration and test")
    main_rows, main_scope = _freeze_scope(main, lists)
    main_scope.update(binding)
    main_scope["historical_counts"] = MAIN_COUNTS
    main_scope["observed_counts"] = dict(
        scored=int(main_rows.scored.sum()),
        positive=int((main_rows.scored & main_rows.label.eq(1)).sum()),
        negative=int((main_rows.scored & main_rows.label.eq(0)).sum()),
    )
    if main_scope["observed_counts"] != main_scope["historical_counts"]:
        raise ValueError(f"Unexpected v3 replay counts: {main_scope['observed_counts']}")
    local_rows, local_scope = None, {"status": "pending", "reason": "local bundle not supplied"}
    if (args.local_bundle is None) != (args.local_acceptance is None):
        raise ValueError("Local bundle and its acceptance must be supplied together")
    if args.local_bundle is not None:
        try:
            local, local_binding = _load_bundle(
                args.local_bundle, args.local_acceptance, LOCAL, prepared
            )
            lists_local = _bind_local(tables, prepared, main, binding, local)
            rows_local, local_scope = _freeze_scope(local, lists_local)
            counts = rows_local[rows_local.scored].groupby("case_id").label.nunique()
            dual = sorted(counts[counts == 2].index)
            observed = dict(
                eligible=len(rows_local),
                scored=int(rows_local.scored.sum()),
                two_class_cases=len(dual),
            )
            local_scope.update(
                local_binding,
                two_class_cases=dual,
                historical_counts=LOCAL_COUNTS,
                observed_counts=observed,
            )
            if observed == LOCAL_COUNTS:
                local_rows = rows_local
                local_scope["status"] = "ready"
            else:
                local_scope.update(
                    status="pending", reason="Unresolved local replay count difference"
                )
        except (ValueError, KeyError, OSError) as exc:
            local_scope = {"status": "pending", "reason": str(exc)}
    prior = fit_availability(prepared, lists.fit)
    inputs = temporal_inputs(prepared, 4, availability_prior=prior)
    protocol = dict(
        prepared=_reference(args.prepared),
        input_hashes=prepared.hashes,
        versions=prepared.versions,
        lists_hash=lists.lists_hash,
        fit_ids_sha256=content_hash({"ids": sorted(lists.fit)}),
        calibration_ids_sha256=content_hash({"ids": sorted(lists.calibration)}),
        case_splits=observed_case_splits,
        context_sha256=content_hash(inputs["history_ids"]),
        feature_order=inputs["feature_order"],
        main=main_scope,
        local=local_scope,
    )
    return protocol, prepared, inputs, prior, main_rows, local_rows


def _read_runs(path):
    raw = _json(path)
    if (
        not isinstance(raw, dict)
        or set(raw) != set(ARMS_ORDER)
        or any(
            not isinstance(raw[arm], dict) or set(raw[arm]) != set(map(str, SEEDS))
            for arm in ARMS_ORDER
        )
    ):
        raise ValueError("Run matrix must contain exactly all frozen arms and seeds")
    runs = {
        (arm, seed): (path.resolve().parent / raw[arm][str(seed)]).resolve()
        for arm in ARMS_ORDER
        for seed in SEEDS
    }
    if len(set(runs.values())) != len(runs):
        raise ValueError("Run directory was reused by multiple arms or seeds")
    return runs


def _read_run(root, arm, seed, protocol, prepared, inputs, prior):
    check_run(root)
    manifest = _json(root / "manifest.json")
    provenance = manifest["provenance"]
    if (
        manifest["stage"] != "temporal_experiment"
        or provenance["method"] != "gru"
        or provenance["parents"] != {"prepared": protocol["prepared"]}
        or provenance["versions"] != prepared.versions
        or manifest["training_versions"] != prepared.versions
        or provenance["lists_hash"] != prepared.lists.lists_hash
        or provenance["context_policy"] != CONTEXT_POLICY
    ):
        raise ValueError(f"Wrong run or protocol: {arm}/{seed}")

    def artifact(name, suffix="json"):
        path = "run/config.json" if name == "resolved_config" else f"run/{name}.{suffix}"
        return _artifact(root, manifest, name, path)

    config = dict(frozen_config(arm, seed), method="gru")
    resolved = _json(artifact("resolved_config"))
    if config != {
        key: value
        for key, value in resolved.items()
        if key not in {"tracking_uri", "experiment_name"}
    }:
        raise ValueError(f"Wrong resolved configuration: {arm}/{seed}")
    if (
        provenance["feature_order"] != inputs["feature_order"]
        or _json(artifact("feature_order")) != inputs["feature_order"]
        or _json(artifact("context_sample_ids")) != inputs["history_ids"]
        or _json(artifact("availability_prior")) != prior
    ):
        raise ValueError(f"Run inputs or Normal-fit prior differ: {arm}/{seed}")
    fit_ids = sorted(prepared.lists.fit)
    if _json(artifact("fit_ids")) != fit_ids:
        raise ValueError("Run fit IDs do not match the frozen ordered membership")
    summary = _json(artifact("fit_summary"))
    if (
        summary["seed"] != seed
        or summary["method"] != "gru"
        or summary["checkpoint"] != "last"
        or summary["fit_windows"] != len(fit_ids)
        or not np.isfinite(summary["elapsed_seconds"])
        or summary["elapsed_seconds"] < 0
    ):
        raise ValueError("Fit summary conflicts with the frozen settings")
    history = _json(artifact("training_history"))
    if [row["epoch"] for row in history] != list(range(1, 51)) or not all(
        np.isfinite(row["mean_loss"]) for row in history
    ):
        raise ValueError("Run is missing finite metrics for all 50 epochs")
    initial = {row["initial_backbone_sha256"] for row in history}
    order = [row["ordered_fit_ids_sha256"] for row in history]
    if len(initial) != 1 or any(
        len(value) != 64 or any(c not in "0123456789abcdef" for c in value)
        for value in (*initial, *order)
    ):
        raise ValueError("Incomplete paired initialization or shuffle evidence")
    binding = content_hash(
        dict(config=config, prepared=protocol["prepared"], availability_prior=prior)
    )
    if provenance["model_sha256"] != binding:
        raise ValueError("Invalid model/config binding")
    bindings = dict(
        model_version=config["schema_version"] + "-gru",
        config_sha256=binding,
        lists_hash=prepared.lists.lists_hash,
        **prepared.versions,
    )
    calibration_ids = set(prepared.lists.calibration)
    calibration = _score_frame(
        artifact("calibration_scores", "parquet"), calibration_ids, bindings, prepared
    )
    q99 = _threshold(_json(artifact("thresholds")), calibration, calibration_ids)
    scores = _score_frame(
        artifact("scores", "parquet"), score_ids(prepared.lists, "test"), bindings, prepared
    )
    if any(
        not np.isfinite(frame[list(COMPONENTS)].to_numpy(float)).all()
        or not np.allclose(
            frame.score, frame.value_loss + frame.availability_loss, rtol=1e-6, atol=1e-7
        )
        for frame in (calibration, scores)
    ):
        raise ValueError("Invalid original score components")
    return (
        manifest,
        artifact("model", "pt"),
        config,
        summary,
        scores,
        calibration,
        q99,
        (next(iter(initial)), order),
    )


def _replay_scores(model, inputs, published, source):
    expected = published.set_index("sample_id").sort_index()
    replay = score_temporal(model, inputs, list(expected.index)).set_index("sample_id")
    _exact_ids(replay.index.tolist(), set(expected.index), source)
    # CUDA and CPU kernels can accumulate in a different order. The published
    # scores and q99 remain the evaluation inputs after a successful replay.
    error = {}
    for component in COMPONENTS:
        actual = replay.loc[expected.index, component].to_numpy(float)
        original = expected[component].to_numpy(float)
        if not np.allclose(actual, original, rtol=2e-5, atol=2e-6):
            raise ValueError(f"Checkpoint score replay mismatch: {source}/{component}")
        error[component] = float(np.max(np.abs(actual - original)))
    return error


def _metrics(rows, scores, q99):
    selected = rows[rows.scored].join(
        scores.set_index("sample_id")[list(COMPONENTS)], validate="one_to_one"
    )
    if not np.isfinite(selected[list(COMPONENTS)].to_numpy(float)).all():
        raise ValueError("Missing or nonfinite required evaluation score")

    def summarize(all_rows, part):
        pos, neg = part.label.eq(1), part.label.eq(0)
        alerts = part.score.gt(q99)
        dual = pos.any() and neg.any()
        return dict(
            auroc=float(roc_auc_score(part.label, part.score)) if dual else None,
            ap=float(average_precision_score(part.label, part.score)) if dual else None,
            reason=None if dual else "single_class" if len(part) else "empty",
            eligible=len(all_rows),
            scored=len(part),
            coverage=len(part) / len(all_rows),
            positive=int(pos.sum()),
            negative=int(neg.sum()),
            q99_recall=float(alerts[pos].mean()) if pos.any() else None,
            q99_fpr=float(alerts[neg].mean()) if neg.any() else None,
            q99_normal_fpr=(
                float(alerts[part.label_source.eq("normal_run_reference")].mean())
                if part.label_source.eq("normal_run_reference").any()
                else None
            ),
        )

    report = dict(
        pooled=summarize(rows, selected),
        per_case={
            case: summarize(group, selected[selected.case_id.eq(case)])
            for case, group in rows.groupby("case_id")
        },
    )
    scored = rows.join(selected[list(COMPONENTS)], validate="one_to_one")
    scored["prediction"] = scored.score.gt(q99).astype("Int8").where(scored.scored)
    return report, scored.reset_index()


def _aggregate(values):
    if len(values) != len(SEEDS) or any(value is None for value in values):
        return dict(mean=None, std=None, by_seed=dict(zip(map(str, SEEDS), values)))
    return dict(
        mean=statistics.mean(values),
        std=statistics.stdev(values),
        by_seed=dict(zip(map(str, SEEDS), values)),
        positive_seeds=sum(v > 0 for v in values),
    )


def _at(record, scope, case, metric):
    report = record.get(scope)
    cell = (
        (report["pooled"] if case is None else report["per_case"].get(case, {})) if report else {}
    )
    return cell.get(metric)


def _effects(records, arm, baseline=None):
    def stats(scope, case):
        result = {}
        for metric in METRICS:
            candidate = [_at(records[arm][str(seed)], scope, case, metric) for seed in SEEDS]
            if baseline is not None:
                reference = [
                    _at(records[baseline][str(seed)], scope, case, metric) for seed in SEEDS
                ]
                candidate = [
                    x - y if x is not None and y is not None else None
                    for x, y in zip(candidate, reference)
                ]
            result[metric] = _aggregate(candidate)
        return result

    local_cases = set(LOCAL_CASES)
    for record in records[arm].values():
        local_cases.update((record.get("local") or {}).get("per_case", {}))
    main_cases = sorted(next(iter(records[arm].values()))["main"]["per_case"])
    return dict(
        main=stats("main", None),
        main_per_case={case: stats("main", case) for case in main_cases},
        local={case: stats("local", case) for case in sorted(local_cases)},
    )


def _decision(effects, margin=TOLERANCE):
    deltas = [effects["main"][metric]["mean"] for metric in METRICS]
    if None in deltas:
        return dict(path="pending", local_paths=[])
    if all(delta > 0 for delta in deltas):
        return dict(path="overall", local_paths=[])
    if any(abs(delta) > margin for delta in deltas):
        return dict(path="failed", local_paths=[])
    local = [
        (case, metric)
        for case in LOCAL_CASES
        for metric in METRICS
        if (effects["local"][case][metric]["mean"] or 0) > 0
    ]
    missing = [
        case
        for case in LOCAL_CASES
        if any(effects["local"][case][metric]["mean"] is None for metric in METRICS)
    ]
    return dict(
        path="local" if local else "pending" if missing else "failed",
        local_paths=local,
        unjudgeable_cases=missing,
    )


def _mechanism(x, y, x_y):
    candidate, control = _decision(x), _decision(y)
    if control["path"] == "pending":
        return dict(supported=None, local_paths=[])
    if control["path"] in {"overall", "local"}:
        return dict(supported=False, local_paths=[])
    if candidate["path"] == "overall":
        supported = all((x_y["main"][metric]["mean"] or 0) > 0 for metric in METRICS)
        return dict(supported=supported, local_paths=[])
    if candidate["path"] == "local":
        # X tying A0 does not imply it ties the mechanism control Y (spec §4.4).
        gaps = [x_y["main"][metric]["mean"] for metric in METRICS]
        if None in gaps:
            return dict(supported=None, local_paths=[])
        if any(abs(gap) > TOLERANCE for gap in gaps):
            return dict(supported=False, local_paths=[])
        paths = [
            (case, metric)
            for case, metric in candidate["local_paths"]
            if y["local"][case][metric]["mean"] is not None
            and (x_y["local"][case][metric]["mean"] or 0) > 0
        ]
        return dict(supported=bool(paths), local_paths=paths)
    return dict(supported=None, local_paths=[])


def evaluate_matrix(args, staging):
    matrix = validate_matrix()
    protocol, prepared, inputs, prior, main, local = preflight(args)
    _publish(staging / "protocol.json", protocol)
    runs, evidence = _read_runs(args.runs), {}
    records = {arm: {} for arm in ARMS_ORDER}
    for (arm, seed), root in runs.items():
        manifest, path, config, summary, scores, calibration, q99, pairing = _read_run(
            root, arm, seed, protocol, prepared, inputs, prior
        )
        if pairing != evidence.setdefault(seed, pairing):
            raise ValueError(f"Unpaired GRU initialization or epoch shuffle: {arm}/{seed}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if (
            checkpoint["config"] != config
            or checkpoint["fit_ids"] != sorted(prepared.lists.fit)
            or checkpoint["availability_prior"] != prior
            or checkpoint["architecture_metadata"] != summary["architecture_metadata"]
        ):
            raise ValueError("Checkpoint does not match the published run")
        model = restore_temporal_model(checkpoint, inputs, device=args.device)
        parameter_count = sum(p.numel() for p in model.parameters())
        if parameter_count != summary["architecture_metadata"]["parameter_count"]:
            raise ValueError("Checkpoint parameter count differs from fit summary")
        record = dict(
            source=_reference(root),
            source_hashes={
                name: manifest["artifacts"][name]["sha256"]
                for name in (
                    "model",
                    "scores",
                    "calibration_scores",
                    "thresholds",
                    "training_history",
                )
            },
            parameter_count=parameter_count,
            fit_elapsed_seconds=summary["elapsed_seconds"],
            q99=q99,
        )
        record["checkpoint_replay_max_abs"] = {
            "test": _replay_scores(model, inputs, scores, f"{arm}/{seed}/test"),
            "calibration": _replay_scores(model, inputs, calibration, f"{arm}/{seed}/calibration"),
        }
        score_artifacts = {}
        for scope, rows in (("main", main), ("local", local)):
            if rows is None:
                continue
            ids = set(rows.index[rows.scored])
            available = scores[scores.sample_id.isin(ids)][["sample_id", *COMPONENTS]]
            missing = ids - set(available.sample_id)
            if missing:
                if scope == "main":
                    raise ValueError("Missing original main-table scores")
                inferred = score_temporal(model, inputs, missing)[["sample_id", *COMPONENTS]]
                available = pd.concat([available, inferred], ignore_index=True)
            _exact_ids(available.sample_id.tolist(), ids, f"{arm}/{seed}/{scope}")
            record[scope], scored = _metrics(rows, available, q99)
            scored["score_source"] = np.select(
                [~scored.scored, scored.sample_id.isin(missing)],
                ["unscored", "checkpoint"],
                default="published",
            )
            output = staging / f"{arm}-{seed}-{scope}.parquet"
            scored.to_parquet(output, index=False)
            score_artifacts[scope] = scored[scored.scored]
            record[scope]["scores"] = dict(
                path=output.name, sha256=file_digest(output), added=len(missing)
            )
        diagnostics, trajectories = diagnose(
            model, arm, inputs, prepared, score_artifacts["main"], score_artifacts.get("local"), q99
        )
        record["diagnostics"] = diagnostics
        if trajectories is not None:
            output = staging / f"{arm}-{seed}-trajectories.parquet"
            trajectories.to_parquet(output, index=False)
            record["trajectories"] = dict(path=output.name, sha256=file_digest(output))
        records[arm][str(seed)] = record
        print(f"validated {arm}/{seed}", flush=True)
    absolute = {arm: _effects(records, arm) for arm in ARMS_ORDER}
    comparisons = {arm: _effects(records, arm, "A0") for arm in ARMS}
    decisions = {}
    for arm, control in CONTROLS.items():
        contrast = _effects(records, arm, control)
        decisions[arm] = dict(
            control=control,
            success=_decision(comparisons[arm]),
            mechanism=_mechanism(comparisons[arm], comparisons[control], contrast),
            versus_control=contrast,
        )
    return dict(
        status="success",
        matrix=matrix,
        protocol_sha256=file_digest(staging / "protocol.json"),
        runs=records,
        metrics=absolute,
        versus_a0=comparisons,
        decisions=decisions,
        pairing=evidence,
        source_list_sha256=file_digest(args.runs),
    )


def main(argv=None):
    import shutil
    import tempfile

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("validate-matrix")
    for command in ("preflight", "evaluate"):
        entry = sub.add_parser(command)
        for name in ("prepared", "bundle", "acceptance", "output"):
            entry.add_argument(f"--{name}", required=True, type=Path)
        entry.add_argument("--local-bundle", type=Path)
        entry.add_argument("--local-acceptance", type=Path)
        entry.add_argument("--prepared-label-bundle", type=Path)
        entry.add_argument("--resource-grid", type=Path)
        if command == "evaluate":
            entry.add_argument("--runs", required=True, type=Path)
            entry.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args(argv)
    if args.command == "validate-matrix":
        print(json.dumps(validate_matrix(), indent=2, sort_keys=True))
        return 0
    protected = [args.prepared, args.bundle, args.acceptance]
    protected += [
        item
        for item in (
            args.local_bundle,
            args.local_acceptance,
            args.prepared_label_bundle,
            args.resource_grid,
        )
        if item is not None
    ]
    if args.command == "evaluate":
        protected += [args.runs, *_read_runs(args.runs).values()]
    output = _protect(args.output, protected)
    if args.command == "preflight":
        protocol, *_ = preflight(args)
        _publish(output, dict(matrix=validate_matrix(), protocol=protocol))
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=".prior-four-", dir=output.parent))
        try:
            result = evaluate_matrix(args, staging)
            _publish(staging / "summary.json", result)
            output.mkdir()
            try:
                for path in sorted(staging.iterdir(), key=lambda p: p.name == "summary.json"):
                    path.rename(output / path.name)
            except BaseException:
                shutil.rmtree(output)
                raise
        finally:
            shutil.rmtree(staging)
    print(json.dumps(dict(status="success", output=str(output))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
