"""Score and independently audit the locked prior-trio matrix (no training)."""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import statistics
import tempfile
import time
from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from scripts.service_prior_four import _metrics as base_metrics
from scripts.service_prior_off import PROTECTED_CASES, _protect_output, calibrate_q99
from scripts.service_prior_off_eval_audit import METRIC_ATOL, audit_auc_ap
from src.service.modeling.availability import availability_prior_logits
from src.service.modeling.config import content_hash
from src.service.modeling.prior_trio import ARMS, MATRIX_SHA256, SEEDS, inference_paths, load_matrix
from src.service.modeling.temporal import temporal_loss
from src.service.preparation import file_digest

MATRIX = load_matrix()
SCOPES = {scope: MATRIX[scope] for scope in ("main", "local")}
PATHS = tuple(path for arm in ARMS for path in inference_paths(arm))
PRIMARY = tuple(MATRIX["primary_full"])
MAIN_PATHS = ("A0", "A-Full", "A-Off", "A-Single-Full", "A-Single-Off", *PRIMARY)
NORMAL_SOURCE = "normal_run_reference"
IDENTITY = ["case_id", "canonical_service_id", "window_start_ms"]
LABELS = ["case_id", "label", "label_source", "scored"]
COMPONENTS = ["score", "value_loss", "availability_loss"]
METRICS = ("auroc", "ap", "q99_recall", "q99_fpr", "q99_normal_fpr", "coverage")
SCHEMA = "service-prior-trio-evaluation-v1"
BATCH = 256


def _check_ids(ids, scope: str) -> list[str]:
    ids = list(ids)
    if not ids or any(not isinstance(sid, str) or not sid for sid in ids):
        raise ValueError(f"Missing or invalid stable IDs: {scope}")
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate stable IDs: {scope}")
    return ids


def _rows_hash(rows: pd.DataFrame) -> str:
    return content_hash({"rows": rows.reset_index().to_dict("records")})


def _array_hash(array: np.ndarray) -> str:
    digest = hashlib.sha256(f"{array.dtype.str}:{array.shape}:".encode())
    digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def bind_evaluation_protocol(protocol, inputs, main_rows, local_rows, calibration_ids) -> dict:
    """Attach score-time data after the CLI verifies the prepared/accepted bundles."""
    if main_rows is None or local_rows is None:
        raise ValueError("Both frozen scopes are required")
    return {
        **protocol,
        "main": {**protocol["main"], "rows_sha256": _rows_hash(main_rows[LABELS])},
        "local": {**protocol["local"], "rows_sha256": _rows_hash(local_rows[LABELS])},
        "main_rows": main_rows,
        "local_rows": local_rows,
        "calibration_ids": sorted(_check_ids(calibration_ids, "calibration")),
        "temporal_array_sha256": {
            name: _array_hash(inputs[name])
            for name in ("context", "values", "observed", "availability", "prior_logits")
        },
    }


def _scope_rows(rows: pd.DataFrame) -> pd.DataFrame:
    if rows.index.name != "sample_id" or not set(LABELS) <= set(rows.columns):
        raise ValueError("Expected scope rows indexed by stable sample IDs")
    _check_ids(rows.index, "scope")
    if (
        not pd.api.types.is_bool_dtype(rows.scored)
        or rows[LABELS].isna().any().any()
        or not rows.label.isin([0, 1]).all()
        or (rows.label_source.eq(NORMAL_SOURCE) & rows.label.ne(0)).any()
    ):
        raise ValueError("Invalid frozen evaluation labels or scored mask")
    return rows[LABELS].copy()


def _validate_inputs(inputs, protocol) -> tuple[pd.DataFrame, dict]:
    ids = _check_ids(inputs["ids"], "temporal input")
    identity = inputs["identity"][["sample_id", *IDENTITY]].set_index("sample_id")
    if ids != identity.index.tolist() or identity.duplicated().any() or identity.isna().any().any():
        raise ValueError("Misaligned temporal stable IDs or identity")
    if inputs.get("text_context") is not None or inputs.get("neighbor_features") is not None:
        raise ValueError("Trio requires numeric history only")
    for key, shape in {
        "context": (4, 28),
        "values": (12,),
        "observed": (12,),
        "availability": (3,),
        "prior_logits": (3,),
    }.items():
        array = inputs[key]
        dtype = np.bool_ if key == "observed" else np.float32
        if (
            array.shape != (len(ids), *shape)
            or array.dtype != dtype
            or not np.isfinite(array).all()
        ):
            raise ValueError(f"Invalid temporal input: {key}")
        if _array_hash(array) != protocol["temporal_array_sha256"][key]:
            raise ValueError(f"Frozen temporal input mismatch: {key}")
    if (
        inputs["feature_order"] != protocol["feature_order"]
        or content_hash(inputs["history_ids"]) != protocol["context_sha256"]
    ):
        raise ValueError("Frozen features or history mismatch")
    prior = inputs["availability_prior"]
    fit = _check_ids(prior["fit_ids"], "prior fit")
    cal = _check_ids(protocol["calibration_ids"], "calibration")
    case_splits = protocol["case_splits"]
    for split, split_ids in (("fit", fit), ("calibration", cal)):
        if (
            not set(split_ids) <= set(ids)
            or any(
                case_splits.get(case) != [split] or not case.startswith("Normal_")
                for case in identity.loc[split_ids, "case_id"]
            )
            or content_hash({"ids": sorted(split_ids)}) != protocol[f"{split}_ids_sha256"]
        ):
            raise ValueError(f"Frozen Normal {split} IDs mismatch")
    prepared_view = SimpleNamespace(identity=inputs["identity"], lists=SimpleNamespace(fit=fit))
    if not np.array_equal(
        availability_prior_logits(prior, prepared_view, ids), inputs["prior_logits"]
    ):
        raise ValueError("Wrong per-service Normal-fit prior logits")
    scopes = {}
    for scope, version in SCOPES.items():
        locked = protocol[scope]
        rows = _scope_rows(protocol[f"{scope}_rows"])
        scored_ids = sorted(rows.index[rows.scored])
        if (
            locked.get("evaluation_version") != version
            or not set(rows.index) <= set(ids)
            or not rows.case_id.equals(identity.loc[rows.index, "case_id"])
            or any(case_splits.get(case) != ["test"] for case in rows.case_id)
            or locked["ids"] != scored_ids
            or locked["eligible"] != len(rows)
            or locked["scored"] != len(scored_ids)
            or set(locked["unscored"]) != set(rows.index[~rows.scored])
            or locked["ids_sha256"] != content_hash({"ids": scored_ids})
            or locked["rows_sha256"] != _rows_hash(rows)
        ):
            raise ValueError(f"Frozen {scope} version, case, labels, or IDs mismatch")
        if not scored_ids or rows.loc[scored_ids, "label"].nunique() != 2:
            raise ValueError(f"Missing pooled binary metrics: {scope}")
        scopes[scope] = rows
    return identity, scopes


def _forward(model, context, prior, mode):
    if mode is None:
        return model(context, prior)
    return model(context, prior, correction_mode=mode)


def score_trio(
    model,
    inputs,
    ids,
    *,
    correction_mode=None,
    batch_size: int = BATCH,
    _capture_predictions: bool = False,
) -> pd.DataFrame:
    """Score current-window targets; only historical context and fit prior reach the model."""
    if (
        correction_mode not in (None, "full", "off")
        or type(batch_size) is not int
        or batch_size < 1
    ):
        raise ValueError("Invalid trio correction mode or batch size")
    ids = sorted(_check_ids(ids, "score request"))
    lookup = {sid: index for index, sid in enumerate(_check_ids(inputs["ids"], "score inputs"))}
    if not set(ids) <= lookup.keys():
        raise ValueError("Unknown IDs in trio score request")
    device = next(model.parameters()).device
    components = []
    raw = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(ids), batch_size):
            indices = [lookup[sid] for sid in ids[start : start + batch_size]]
            context, prior, values, observed, availability = (
                torch.as_tensor(inputs[name][indices], device=device)
                for name in ("context", "prior_logits", "values", "observed", "availability")
            )
            predicted, logits = _forward(model, context, prior, correction_mode)
            if predicted.shape != values.shape or logits.shape != availability.shape:
                raise ValueError("Invalid trio prediction shape")
            if not torch.isfinite(predicted).all() or not torch.isfinite(logits).all():
                raise ValueError("Nonfinite trio predictions")
            if _capture_predictions:
                raw.extend(torch.cat((predicted, logits), dim=1).cpu().tolist())
            components.extend(
                torch.stack(temporal_loss(predicted, logits, values, observed, availability), dim=1)
                .cpu()
                .tolist()
            )
    frame = inputs["identity"].set_index("sample_id", verify_integrity=True).loc[ids].reset_index()
    frame[COMPONENTS] = components
    if not np.isfinite(frame[COMPONENTS].to_numpy()).all():
        raise ValueError("Nonfinite trio scores")
    if _capture_predictions:
        frame[[f"raw_prediction_{index}" for index in range(15)]] = raw
    return frame


def _parts(frame: pd.DataFrame) -> dict:
    return {"pooled": frame, "per_case": dict(tuple(frame.groupby("case_id", sort=True)))}


def score_scope(rows: pd.DataFrame, scores: pd.DataFrame, q99: float) -> tuple[dict, pd.DataFrame]:
    rows = _scope_rows(rows)
    if not math.isfinite(q99) or set(_check_ids(scores.sample_id, "scope scores")) != set(
        rows.index[rows.scored]
    ):
        raise ValueError("Scope score IDs or threshold differ from the frozen population")
    report, frame = base_metrics(rows, scores, q99)
    parts = _parts(frame)
    for part, metrics in [
        (frame, report["pooled"]),
        *((part, report["per_case"][case]) for case, part in parts["per_case"].items()),
    ]:
        scored = part.loc[part.scored]
        alert = scored.prediction.eq(1)
        pos = scored.label.eq(1)
        normal = scored.label_source.eq(NORMAL_SOURCE)
        metrics.update(
            tp=int((alert & pos).sum()),
            fp=int((alert & ~pos).sum()),
            normal_scored=int(normal.sum()),
            normal_fp=int((alert & normal).sum()),
        )
    return report, frame


def _verify_float(actual, expected, field: str) -> None:
    if type(expected) is not float:
        valid = type(actual) is type(expected) and actual == expected
    else:
        valid = type(actual) in (int, float) and math.isclose(
            actual, expected, rel_tol=0, abs_tol=METRIC_ATOL
        )
    if not valid:
        raise ValueError(f"Independent audit mismatch: {field}")


def audit_scope(frame: pd.DataFrame, report: Mapping, q99: float) -> None:
    """Audit raw scores with a tie-aware ranking implementation independent of sklearn."""
    audit_auc_ap(frame, report)
    parts = _parts(frame)
    for part, stored in [
        (frame, report["pooled"]),
        *((part, report["per_case"][case]) for case, part in parts["per_case"].items()),
    ]:
        selected = part[part.scored]
        pos = neg = tp = fp = normal_count = normal_fp = 0
        for row in selected.itertuples():
            alarm = row.score > q99
            if pd.isna(row.prediction) or row.prediction != int(alarm):
                raise ValueError("Independent prediction mismatch")
            pos += int(row.label == 1)
            neg += int(row.label == 0)
            tp += int(row.label == 1 and alarm)
            fp += int(row.label == 0 and alarm)
            normal_count += int(row.label_source == NORMAL_SOURCE)
            normal_fp += int(row.label_source == NORMAL_SOURCE and alarm)
        if part.loc[~part.scored, [*COMPONENTS, "prediction"]].notna().any().any():
            raise ValueError("Unscored windows cannot have scores or predictions")
        expected = dict(
            eligible=len(part),
            scored=len(selected),
            positive=pos,
            negative=neg,
            coverage=len(selected) / len(part),
            tp=tp,
            fp=fp,
            normal_scored=normal_count,
            normal_fp=normal_fp,
            reason=None if pos and neg else "single_class" if len(selected) else "empty",
            q99_recall=tp / pos if pos else None,
            q99_fpr=fp / neg if neg else None,
            q99_normal_fpr=normal_fp / normal_count if normal_count else None,
        )
        for key, value in expected.items():
            _verify_float(stored[key], value, key)


def _stats(values: list) -> dict:
    present = all(value is not None for value in values)
    return dict(
        by_seed=dict(zip(map(str, SEEDS), values)),
        mean=statistics.mean(values) if present else None,
        std=statistics.stdev(values) if present else None,
    )


def direction(candidate: Mapping, baseline: Mapping) -> dict:
    """Evaluate a single paired path; missing seeds or metrics cannot contribute votes."""
    pairs = [
        (candidate.get(seed, (None, None)), baseline.get(seed, (None, None))) for seed in SEEDS
    ]
    if any(
        value is None or not math.isfinite(value) for pair in pairs for row in pair for value in row
    ):
        return dict(dual_gain=None, dual_votes=None, stable=None)
    deltas = [(left[0] - right[0], left[1] - right[1]) for left, right in pairs]
    dual_gain = all(statistics.mean(component) > 0 for component in zip(*deltas))
    votes = sum(auc > 0 and ap > 0 for auc, ap in deltas)
    return dict(dual_gain=dual_gain, dual_votes=votes, stable=dual_gain and votes >= 4)


def protection_passes(deltas: list, votes: int | None) -> bool | None:
    if votes is None or len(deltas) != 3 or any(value is None for value in deltas):
        return None
    normal, transaction, httpabort = deltas
    return (
        normal <= Fraction(1, 500)
        and min(transaction, httpabort) >= Fraction(-1, 100)
        and votes >= 4
    )


def _cells(reports, scope, case=None):
    return [
        (
            reports[str(seed)][scope]["pooled"]
            if case is None
            else reports[str(seed)][scope]["per_case"][case]
        )
        for seed in SEEDS
    ]


def _protected_rates(reports):
    cells = [
        _cells(reports, "main"),
        *[
            [reports[str(seed)]["main"]["per_case"].get(case, {}) for seed in SEEDS]
            for case in PROTECTED_CASES
        ],
    ]
    measures = [("normal_fp", "normal_scored"), ("tp", "positive"), ("tp", "positive")]
    return [
        [Fraction(cell[num], cell[den]) if cell.get(den) else None for cell in series]
        for series, (num, den) in zip(cells, measures)
    ]


def _compare_cell(candidate, baseline, stats=_stats, votes=direction) -> dict:
    result = {
        metric: stats(
            [
                (
                    left[metric] - right[metric]
                    if left[metric] is not None and right[metric] is not None
                    else None
                )
                for left, right in zip(candidate, baseline)
            ]
        )
        for metric in METRICS
    }
    return {
        **result,
        **votes(
            {seed: (cell["auroc"], cell["ap"]) for seed, cell in zip(SEEDS, candidate)},
            {seed: (cell["auroc"], cell["ap"]) for seed, cell in zip(SEEDS, baseline)},
        ),
    }


def _comparisons(records, *, stats=_stats, votes=direction, protect=protection_passes) -> dict:
    pairs: dict[tuple[str, str], list[str]] = {}

    def add(candidate, baseline, tag):
        if candidate != baseline:
            pairs.setdefault((candidate, baseline), []).append(tag)

    for path in PATHS:
        add(path, "A0", "against_a0")
        add(path, "A-Off", "against_a_off")
    for left, right in MATRIX["full_contrasts"]:
        add(f"{left}-Full", f"{right}-Full", "candidate_full_pair")
    for arm in ARMS[1:]:
        full, off = inference_paths(arm)
        add(off, full, "same_checkpoint_off_minus_full")
    for arm, ablations in MATRIX["family_controls"].items():
        for baseline in (*MATRIX["common_full_controls"], *(f"{abl}-Full" for abl in ablations)):
            add(f"{arm}-Full", baseline, "structure_control")
        for baseline in ("A0", "A-Off", "A-Single-Off", *(f"{abl}-Off" for abl in ablations)):
            add(f"{arm}-Off", baseline, "training_control")
    add("A-Off", "A-Single-Off", "split_vs_single_off")

    comparisons = {}
    for (candidate, baseline), tags in pairs.items():
        left, right = records[candidate], records[baseline]
        row = dict(candidate=candidate, baseline=baseline, tags=tags)
        for scope in SCOPES:
            cases = left[str(SEEDS[0])][scope]["per_case"]
            row[scope] = dict(
                pooled=_compare_cell(_cells(left, scope), _cells(right, scope), stats, votes),
                per_case={
                    case: _compare_cell(
                        _cells(left, scope, case), _cells(right, scope, case), stats, votes
                    )
                    for case in cases
                },
            )
        guard = []
        rates = {}
        for label, lhs, rhs in zip(
            ("normal_alarm", *PROTECTED_CASES), _protected_rates(left), _protected_rates(right)
        ):
            exact = [
                aa - bb if aa is not None and bb is not None else None for aa, bb in zip(lhs, rhs)
            ]
            guard.append(sum(exact, Fraction()) / len(SEEDS) if None not in exact else None)
            rates[label] = stats([float(value) if value is not None else None for value in exact])
        row["protection_deltas"] = rates
        row["a0_protection_pass"] = (
            protect(guard, row["main"]["pooled"]["dual_votes"]) if baseline == "A0" else None
        )
        comparisons[f"{candidate} - {baseline}"] = row
    return comparisons


def _summarize(records, comparisons, *, stats=_stats) -> dict:
    paths = {}
    for path, reports in records.items():
        paths[path] = dict(
            by_seed=reports,
            **{
                scope: {
                    metric: stats([cell[metric] for cell in _cells(reports, scope)])
                    for metric in METRICS
                }
                for scope in SCOPES
            },
            versus_a0=comparisons.get(f"{path} - A0", {}).get("protection_deltas"),
            versus_a_off=comparisons.get(f"{path} - A-Off", {}).get("protection_deltas"),
        )
    decisions = {}
    for path in PRIMARY:
        full = comparisons[f"{path} - A0"]
        result = full["main"]["pooled"]
        off = path.removesuffix("-Full") + "-Off"
        controls = {
            row["baseline"]: row["main"]["pooled"]["stable"]
            for row in comparisons.values()
            if row["candidate"] == path and "structure_control" in row["tags"]
        }
        ablations = {
            f"{arm}-Full": comparisons[f"{arm}-Full - A0"]["main"]["pooled"]["dual_gain"]
            for arm in MATRIX["family_controls"][path.removesuffix("-Full")]
        }
        decisions[path] = dict(
            overall_dual_gain=result["dual_gain"],
            stable_over_a0=result["stable"],
            stable_over_controls=controls,
            ablations_still_gain_vs_a0=ablations,
            off_dual_gain_vs_a0=comparisons[f"{off} - A0"]["main"]["pooled"]["dual_gain"],
            a0_protection_pass=full["a0_protection_pass"],
            replacement="manual_review_only",
        )
    return dict(
        main_table_paths=list(MAIN_PATHS),
        appendix_paths=list(PATHS),
        paths=paths,
        primary_decisions=decisions,
        automatic_replacement=False,
        limitations=[
            "Controlled-association labels on already examined fault cases.",
            "Main negatives come from one held-out Normal case.",
            "Local negatives include pre-exposure proxies; no automatic local success rule.",
            "Seed pairs are not independent collections; no generalization claim.",
        ],
    )


def _audit_stats(values: list) -> dict:
    result = dict(by_seed=dict(zip(map(str, SEEDS), values)), mean=None, std=None)
    if None not in values:
        mean = math.fsum(values) / len(values)
        result.update(
            mean=mean,
            std=math.sqrt(math.fsum((value - mean) ** 2 for value in values) / (len(values) - 1)),
        )
    return result


def _audit_direction(candidate: Mapping, baseline: Mapping) -> dict:
    auroc, ap = [], []
    for seed in SEEDS:
        if (
            seed not in candidate
            or seed not in baseline
            or None in (*candidate[seed], *baseline[seed])
        ):
            return dict(dual_gain=None, dual_votes=None, stable=None)
        auroc.append(candidate[seed][0] - baseline[seed][0])
        ap.append(candidate[seed][1] - baseline[seed][1])
    gain = sum(map(Fraction, auroc)) > 0 and sum(map(Fraction, ap)) > 0
    positive_seeds = {seed for seed, value in zip(SEEDS, auroc) if value > 0}
    positive_seeds.intersection_update(seed for seed, value in zip(SEEDS, ap) if value > 0)
    return dict(
        dual_gain=gain, dual_votes=len(positive_seeds), stable=gain and len(positive_seeds) > 3
    )


def _audit_protection(rates: list, votes: int | None) -> bool | None:
    if votes is None or None in rates:
        return None
    return votes in (4, 5) and rates[0] * 500 <= 1 and all(rate * 100 >= -1 for rate in rates[1:])


def _audit_tree(actual, expected, path: str) -> None:
    if isinstance(expected, dict) and isinstance(actual, dict) and actual.keys() == expected.keys():
        for key in expected:
            _audit_tree(actual[key], expected[key], f"{path}/{key}")
    elif isinstance(expected, list) and isinstance(actual, list) and len(actual) == len(expected):
        for index, (observed, reference) in enumerate(zip(actual, expected)):
            _audit_tree(observed, reference, f"{path}/{index}")
    else:
        _verify_float(actual, expected, path)


def _write_json(path: Path, value) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )


def _json(path: Path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _artifacts(root: Path) -> set[str]:
    files = set()
    for entry in root.rglob("*"):
        if entry.is_symlink():
            raise ValueError(f"Symlinks are not accepted artifacts: {entry}")
        if entry.is_file():
            files.add(entry.relative_to(root).as_posix())
    return files


def _stamp(path: Path) -> dict:
    return dict(sha256=file_digest(path), bytes=path.stat().st_size)


def _keys():
    return {(arm, seed) for arm in ARMS for seed in SEEDS}


def _read_checkpoint(arm, seed, lock, model, prior) -> dict:
    manifest_path = Path(lock["manifest"]).resolve(strict=True)
    if file_digest(manifest_path) != lock["manifest_sha256"]:
        raise ValueError(f"Checkpoint manifest differs from lock: {arm}/{seed}")
    manifest = _json(manifest_path)
    checkpoints = []
    root = manifest_path.parent
    for artifact in manifest["artifacts"].values():
        path = (root / artifact["path"]).resolve(strict=True)
        if not path.is_relative_to(root) or file_digest(path) != artifact["sha256"]:
            raise ValueError(f"Training artifact mismatch: {arm}/{seed}/{artifact['path']}")
        if "bytes" in artifact and path.stat().st_size != artifact["bytes"]:
            raise ValueError(f"Training artifact size mismatch: {path}")
        if path.name == "checkpoint.pt":
            checkpoints.append((path, artifact["sha256"]))
    if len(checkpoints) != 1 or checkpoints[0][1] != lock["checkpoint_sha256"]:
        raise ValueError(f"Checkpoint differs from lock: {arm}/{seed}")
    checkpoint, digest = checkpoints[0]
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = payload["config"]
    training = config["training"]
    checkpoint_arm = config.get("arm", training.get("correction", {}).get("arm", "A0"))
    if checkpoint_arm != arm or type(training.get("seed")) is not int or training["seed"] != seed:
        raise ValueError(f"Wrong checkpoint arm/seed: {arm}/{seed}")
    if payload.get("availability_prior") != prior:
        raise ValueError(f"Wrong checkpoint prior: {arm}/{seed}")
    actual = model.state_dict()
    frozen = payload["model_state"]
    if actual.keys() != frozen.keys() or any(
        actual[key].dtype != value.dtype
        or actual[key].shape != value.shape
        or (
            value.is_floating_point()
            and (value.dtype != torch.float32 or not torch.isfinite(value).all())
        )
        or not torch.equal(actual[key].detach().cpu(), value)
        for key, value in frozen.items()
    ):
        raise ValueError(f"Model weights differ from checkpoint: {arm}/{seed}")
    return dict(
        manifest=str(manifest_path),
        manifest_sha256=lock["manifest_sha256"],
        checkpoint=str(checkpoint),
        checkpoint_sha256=digest,
    )


def scoring_runtime(model) -> dict:
    """Describe the actual loaded-model replay device and floating dtype."""
    parameter = next(model.parameters())
    device = parameter.device
    return dict(
        device=str(device),
        dtype=str(parameter.dtype),
        torch=str(torch.__version__),
        hardware=(
            torch.cuda.get_device_name(device) if device.type == "cuda" else platform.machine()
        ),
        capability=(
            list(torch.cuda.get_device_capability(device)) if device.type == "cuda" else None
        ),
    )


def _benchmark(model, inputs, calibration_ids, mode) -> dict:
    if len(calibration_ids) < BATCH:
        return {"status": "unavailable", "reason": "fewer_than_256_calibration_ids"}
    ids = calibration_ids[:BATCH]
    indices = pd.Index(inputs["ids"]).get_indexer(ids)
    device = next(model.parameters()).device
    context, prior = (
        torch.as_tensor(inputs[name][indices], device=device)
        for name in ("context", "prior_logits")
    )
    is_cuda = device.type == "cuda"
    elapsed = []
    baseline_bytes = None
    model.eval()
    with torch.inference_mode():
        for _ in range(20):
            _forward(model, context, prior, mode)
        if is_cuda:
            torch.cuda.synchronize(device)
            baseline_bytes = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        for _ in range(100):
            start = time.perf_counter_ns()
            _forward(model, context, prior, mode)
            if is_cuda:
                torch.cuda.synchronize(device)
            elapsed.append((time.perf_counter_ns() - start) / 1e6)
    peak_bytes = torch.cuda.max_memory_allocated(device) if is_cuda else None
    return dict(
        status="measured",
        calibration_ids_sha256=content_hash({"ids": ids}),
        batch_size=BATCH,
        warmup=20,
        repetitions=100,
        median_ms=float(np.median(elapsed)),
        p95_ms=float(np.quantile(elapsed, 0.95)),
        peak_cuda_bytes=peak_bytes,
        peak_above_resident_cuda_bytes=peak_bytes - baseline_bytes if is_cuda else None,
    )


def _validate_score_identity(frame, identity, ids, name):
    if _check_ids(frame.sample_id, name) != list(ids) or not frame.set_index("sample_id")[
        IDENTITY
    ].equals(identity.loc[ids, IDENTITY]):
        raise ValueError(f"Misaligned score identity: {name}")


def _score_path(model, inputs, grouped_ids, identity, mode, runtime, tag):
    backbone = model.export_backbone() if mode == "off" else None
    frames = {}
    for scope, ids in grouped_ids.items():
        name = f"{tag}/{scope}"
        capture = backbone is not None
        scores = score_trio(model, inputs, ids, correction_mode=mode, _capture_predictions=capture)
        _validate_score_identity(scores, identity, ids, name)
        replay = score_trio(model, inputs, ids, correction_mode=mode, _capture_predictions=capture)
        if scoring_runtime(model) != runtime or not scores.equals(replay):
            raise ValueError(f"Same-device score replay mismatch: {name}")
        if capture:
            exported = score_trio(backbone, inputs, ids, _capture_predictions=True)
            if scoring_runtime(backbone) != runtime or not scores.equals(exported):
                raise ValueError(f"Exported backbone mismatch: {name}")
        frames[scope] = scores[["sample_id", *IDENTITY, *COMPONENTS]]
    return frames, backbone


def _historical_binding(metadata, runtime):
    supplied = metadata.get("historical_evaluation")
    if supplied is None:
        if runtime["device"].startswith("cuda"):
            raise ValueError("GPU evaluation requires the locked #53 historical evaluation")
        return None
    root = Path(supplied).resolve(strict=True)
    manifest_path = root / "manifest.json"
    digest = file_digest(manifest_path)
    source_lock = metadata.get("source", {}).get("data", {})
    locks = (
        metadata.get("historical_evaluation_sha256"),
        source_lock.get("historical_evaluation_sha256"),
    )
    if any(lock is not None and lock != digest for lock in locks):
        raise ValueError("Historical evaluation manifest differs from the #53 lock")
    manifest = _json(manifest_path)
    if (
        manifest.get("schema") != "service-prior-off-evaluation-v1"
        or not manifest.get("has_local")
        or manifest["audit"]["score_device"] != runtime["device"]
        or manifest["audit"]["score_dtype"] != runtime["dtype"]
    ):
        raise ValueError("Historical evaluation scope or replay runtime mismatch")
    return root, manifest["artifacts"], digest


def _check_historical(binding, path, seed, scope, actual):
    if binding is None or path not in ("A0", "A-Full", "A-Off"):
        return None
    root, artifacts, _ = binding
    name = f"{path}-{seed}-{scope}.parquet"
    source = root / name
    expected = artifacts[name]
    if expected["path"] != name or _stamp(source) != {
        key: expected[key] for key in ("bytes", "sha256")
    }:
        raise ValueError(f"Historical score artifact mismatch: {name}")
    columns = [*COMPONENTS, "prediction"]
    columns += ["q99"] if scope == "calibration" else LABELS
    historical = pd.read_parquet(source).set_index("sample_id", verify_integrity=True).sort_index()
    current = actual.set_index("sample_id", verify_integrity=True).sort_index()
    try:
        pd.testing.assert_frame_equal(current[columns], historical[columns], check_exact=True)
    except AssertionError as exc:
        raise ValueError(f"Historical anchor replay mismatch: {name}") from exc
    return expected["sha256"]


def _validate_components(frame):
    values = frame[COMPONENTS].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid persisted score components")
    if not np.array_equal(values[:, 0], values[:, 1:].astype(np.float32).sum(1)):
        raise ValueError("Score does not equal the float32 sum of its components")


def _persist_scope(frame, identity, path: Path, version: str, q99: float):
    frame = frame.join(identity.drop(columns="case_id"), on="sample_id", validate="one_to_one")
    frame["evaluation_version"] = version
    frame["q99"] = q99
    frame.to_parquet(path, index=False)


def _audit_q99(scores) -> float:
    ordered = sorted(scores)
    index = (len(ordered) - 1) * 0.99
    left, right = ordered[math.floor(index)], ordered[math.ceil(index)]
    fraction = index - math.floor(index)
    # Interpolate from the nearer endpoint so a score exactly at q99 remains a non-alarm.
    return (
        left + (right - left) * fraction
        if fraction < 0.5
        else right - (right - left) * (1 - fraction)
    )


def _expected_inventory() -> set[str]:
    names = {"protocol.json", "provenance.json", "summary.json", "comparisons.json", "report.md"}
    for seed in SEEDS:
        for path in PATHS:
            names.update(
                f"{seed}/{path}/{name}"
                for name in ("record.json", "calibration.parquet", "main.parquet", "local.parquet")
            )
    return names


def _check_persisted_q99(frame, threshold, scope):
    if frame.q99.isna().any() or not frame.q99.eq(threshold).all():
        raise ValueError(f"Wrong path-specific q99: {scope}")


def audit_evaluation(output, *, expected_manifest_sha256: str | None = None) -> dict:
    """Read-only M3/M5 audit of a published (or staged) evaluation; does not score models."""
    root = Path(output)
    manifest_path = root / "manifest.json"
    if (
        expected_manifest_sha256 is not None
        and file_digest(manifest_path) != expected_manifest_sha256
    ):
        raise ValueError("Evaluation manifest differs from external lock")
    manifest = _json(manifest_path)
    inventory = _expected_inventory()
    if (
        manifest.get("schema") != SCHEMA
        or manifest.get("matrix_sha256") != MATRIX_SHA256
        or set(manifest["artifacts"]) != inventory
        or _artifacts(root) != inventory | {"manifest.json"}
    ):
        raise ValueError("Evaluation manifest or artifact inventory mismatch")
    for name, expected in manifest["artifacts"].items():
        if _stamp(root / name) != expected:
            raise ValueError(f"Evaluation artifact checksum mismatch: {name}")
    protocol = _json(root / "protocol.json")
    provenance = _json(root / "provenance.json")
    records = {path: {} for path in PATHS}
    for seed in SEEDS:
        for arm in ARMS:
            lock = provenance["checkpoints"][str(seed)][arm]
            for path in inference_paths(arm):
                tag = f"{seed}/{path}"
                folder = root / tag
                record = _json(folder / "record.json")
                if (record["seed"], record["arm"], record["path"], record["checkpoint"]) != (
                    seed,
                    arm,
                    path,
                    lock,
                ):
                    raise ValueError(f"Wrong path/checkpoint binding: {tag}")
                cal = pd.read_parquet(folder / "calibration.parquet")
                if (
                    _check_ids(cal.sample_id, tag) != protocol["calibration_ids"]
                    or _rows_hash(cal.set_index("sample_id")[IDENTITY])
                    != protocol["calibration_identity_sha256"]
                ):
                    raise ValueError(f"Wrong persisted calibration IDs or identity: {tag}")
                _validate_components(cal)
                q99 = _audit_q99(cal.score.tolist())
                if (
                    record["q99"] != q99
                    or not cal.prediction.eq(cal.score.gt(q99).astype(int)).all()
                ):
                    raise ValueError(
                        f"Independent calibration threshold or prediction mismatch: {tag}"
                    )
                _check_persisted_q99(cal, q99, tag)
                for scope, version in SCOPES.items():
                    frame = pd.read_parquet(folder / f"{scope}.parquet")
                    locked = protocol[scope]
                    if (
                        locked["evaluation_version"] != version
                        or frame.evaluation_version.isna().any()
                        or not frame.evaluation_version.eq(version).all()
                    ):
                        raise ValueError(f"Wrong persisted scope version: {tag}/{scope}")
                    rows = _scope_rows(frame.set_index("sample_id"))
                    if (
                        _rows_hash(rows) != locked["rows_sha256"]
                        or _rows_hash(frame.set_index("sample_id")[IDENTITY])
                        != locked["identity_sha256"]
                        or sorted(rows.index[rows.scored]) != locked["ids"]
                    ):
                        raise ValueError(
                            f"Wrong persisted scope IDs/labels/identity: {tag}/{scope}"
                        )
                    _check_persisted_q99(frame, q99, f"{tag}/{scope}")
                    _validate_components(frame.loc[frame.scored])
                    audit_scope(frame, record[scope], q99)
                records[path][str(seed)] = record
    comparisons = _comparisons(
        records, stats=_audit_stats, votes=_audit_direction, protect=_audit_protection
    )
    _audit_tree(_json(root / "comparisons.json"), comparisons, "comparisons")
    _audit_tree(
        _json(root / "summary.json"),
        _summarize(records, comparisons, stats=_audit_stats),
        "summary",
    )
    return dict(
        status="passed",
        manifest_sha256=file_digest(manifest_path),
        score_tables=len(PATHS) * len(SEEDS) * len(SCOPES),
        calibrations=len(PATHS) * len(SEEDS),
        metric_atol=METRIC_ATOL,
    )


def _write_report(path, summary, comparisons):
    def render(stat):
        return "null" if stat["mean"] is None else f"{stat['mean']:.6f} ± {stat['std']:.6f}"

    def cost(records, field):
        return render(_stats([record["inference_cost"].get(field) for record in records]))

    lines = [
        "# Prior-trio evaluation",
        "",
        "No automatic replacement. See the JSON tables for each seed,"
        "all per-Case statistics, all contrasts, calibration and cost.",
        "",
    ]
    for title, paths in [("Primary table", MAIN_PATHS), ("Appendix", PATHS)]:
        lines.extend(
            [
                f"## {title}",
                "",
                "| Path | AUROC | AP | Δ AUROC / AP vs A0 | Dual votes vs A0 | "
                "Δ AUROC / AP vs A-Off | Dual votes vs A-Off | q99 recall | Normal alarm | "
                "Transaction recall | HTTP abort recall | Coverage | Trainable params | "
                "Deployed params | Median (ms) | p95 (ms) | Peak CUDA (MiB) |",
                "|" + "---|" * 17,
            ]
        )
        for method in paths:
            row = summary["paths"][method]
            main = row["main"]
            contrasts = []
            for control in ("A0", "A-Off"):
                paired = comparisons.get(f"{method} - {control}")
                pooled = paired["main"]["pooled"] if paired else None
                contrasts.extend(
                    [
                        f"{render(pooled['auroc'])} / {render(pooled['ap'])}",
                        str(pooled["dual_votes"]),
                    ]
                    if pooled
                    else ["—", "—"]
                )
            recall = [
                render(
                    _stats(
                        [
                            cell.get("q99_recall")
                            for cell in (
                                row["by_seed"][str(seed)]["main"]["per_case"].get(case, {})
                                for seed in SEEDS
                            )
                        ]
                    )
                )
                for case in PROTECTED_CASES
            ]
            records = [row["by_seed"][str(seed)] for seed in SEEDS]
            params = [
                " / ".join(map(str, sorted({record[key] for record in records})))
                for key in ("training_parameters", "inference_parameters")
            ]
            memory = _stats(
                [
                    (
                        None
                        if (peak := record["inference_cost"].get("peak_cuda_bytes")) is None
                        else peak / 2**20
                    )
                    for record in records
                ]
            )
            cells = [
                method,
                render(main["auroc"]),
                render(main["ap"]),
                *contrasts,
                render(main["q99_recall"]),
                render(main["q99_normal_fpr"]),
                *recall,
                render(main["coverage"]),
                *params,
                cost(records, "median_ms"),
                cost(records, "p95_ms"),
                render(memory),
            ]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    lines.extend(
        [
            "## Candidate Full contrasts",
            "",
            "Unrounded paired values are in `comparisons.json`.",
            "",
            "| Contrast | Δ AUROC | Δ AP | Dual votes |",
            "|---|---|---|---|",
        ]
    )
    for name, contrast in comparisons.items():
        if "candidate_full_pair" in contrast["tags"]:
            pooled = contrast["main"]["pooled"]
            lines.append(
                f"| {name} | {render(pooled['auroc'])} | {render(pooled['ap'])} | {pooled['dual_votes']} |"
            )
    lines.extend(
        ["", "## Interpretation limits", "", *(f"- {item}" for item in summary["limitations"])]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate(models, inputs, protocol, output, metadata) -> dict:
    """Publish the complete locked matrix or nothing.

    ``models`` maps (arm, seed) to a loaded model; A0 needs no correction keyword.
    Build ``protocol`` with :func:`bind_evaluation_protocol` after data preflight.
    ``metadata['checkpoints']`` maps the same keys to ``manifest`` (file path),
    ``manifest_sha256`` and ``checkpoint_sha256``. The caller must have checked
    source provenance and paired training histories. Set ``historical_evaluation``
    to the #53 evaluation directory to compare all three anchor scopes exactly;
    ``historical_evaluation_sha256`` (top-level or under ``source.data``) pins its
    manifest to a previously verified lock.
    Optional ``score_runtime`` pins the device identity from :func:`scoring_runtime`;
    other metadata is persisted as JSON (e.g. source/code hashes and pairing).
    """
    if set(models) != _keys() or set(metadata["checkpoints"]) != _keys():
        raise ValueError("Expected exactly 70 locked (arm, seed) models and checkpoints")
    protected = [Path(lock["manifest"]).parent for lock in metadata["checkpoints"].values()]
    protected.extend(Path(path) for path in metadata.get("protected_inputs", ()))
    if metadata.get("historical_evaluation") is not None:
        protected.append(Path(metadata["historical_evaluation"]))
    if os.path.lexists(output):
        raise FileExistsError(output)
    output = _protect_output(Path(output), protected)
    identity, scopes = _validate_inputs(inputs, protocol)
    cal_ids = protocol["calibration_ids"]
    serialized = {
        key: value for key, value in protocol.items() if key not in {"main_rows", "local_rows"}
    }
    serialized["calibration_identity_sha256"] = _rows_hash(identity.loc[cal_ids])
    for scope, rows in scopes.items():
        serialized[scope] = {
            **serialized[scope],
            "identity_sha256": _rows_hash(identity.loc[rows.index]),
        }

    runtime = metadata.get("score_runtime", scoring_runtime(models["A0", SEEDS[0]]))
    historical = _historical_binding(metadata, runtime)
    bindings = {str(seed): {} for seed in SEEDS}
    for seed in SEEDS:
        for arm in ARMS:
            model = models[arm, seed]
            if scoring_runtime(model) != runtime or runtime["dtype"] != "torch.float32":
                raise ValueError(f"Trio model runtime mismatch: {arm}/{seed}")
            bindings[str(seed)][arm] = _read_checkpoint(
                arm, seed, metadata["checkpoints"][arm, seed], model, inputs["availability_prior"]
            )
    if len({value["checkpoint"] for group in bindings.values() for value in group.values()}) != len(
        _keys()
    ):
        raise ValueError("Multiple arm/seed keys refer to the same checkpoint file")
    provenance = {
        **metadata,
        "checkpoints": bindings,
        "score_runtime": runtime,
        "matrix_sha256": MATRIX_SHA256,
        "replay": "exact_same_device_and_dtype",
        "score_batch_size": BATCH,
        "score_batch_policy": "separate_sorted_ids_per_scope",
        "statistical_atol": METRIC_ATOL,
    }
    if historical is not None:
        provenance.update(
            historical_evaluation=str(historical[0]), historical_evaluation_sha256=historical[2]
        )
    records = {path: {} for path in PATHS}
    grouped_ids = {
        "calibration": cal_ids,
        **{scope: sorted(rows.index[rows.scored]) for scope, rows in scopes.items()},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prior-trio-", dir=output.parent) as temp:
        staging = Path(temp) / "evaluation"
        staging.mkdir()
        _write_json(staging / "protocol.json", serialized)
        _write_json(staging / "provenance.json", provenance)
        for seed in SEEDS:
            for arm in ARMS:
                model = models[arm, seed]
                for path in inference_paths(arm):
                    mode = None if arm == "A0" else "off" if path.endswith("-Off") else "full"
                    scored, backbone = _score_path(
                        model, inputs, grouped_ids, identity, mode, runtime, f"{path}/{seed}"
                    )
                    benchmark_model, benchmark_mode = (
                        (backbone, None) if backbone is not None else (model, mode)
                    )
                    folder = staging / str(seed) / path
                    folder.mkdir(parents=True)
                    calibration = scored["calibration"]
                    q99 = calibrate_q99(calibration, set(cal_ids))
                    calibration["q99"] = q99
                    calibration["prediction"] = calibration.score.gt(q99).astype("int8")
                    history = {
                        "calibration": _check_historical(
                            historical, path, seed, "calibration", calibration
                        )
                    }
                    calibration.to_parquet(folder / "calibration.parquet", index=False)
                    record = dict(
                        seed=seed,
                        path=path,
                        arm=arm,
                        q99=q99,
                        checkpoint=bindings[str(seed)][arm],
                        export_checked=mode == "off",
                        no_history=dict(
                            calibration=sum(not inputs["history_ids"][sid] for sid in cal_ids)
                        ),
                        inference_parameters=sum(p.numel() for p in benchmark_model.parameters()),
                        training_parameters=sum(
                            p.numel() for p in model.parameters() if p.requires_grad
                        ),
                        inference_cost=_benchmark(benchmark_model, inputs, cal_ids, benchmark_mode),
                    )
                    for scope, rows in scopes.items():
                        scored_ids = rows.index[rows.scored]
                        record[scope], frame = score_scope(rows, scored[scope], q99)
                        history[scope] = _check_historical(historical, path, seed, scope, frame)
                        record["no_history"][scope] = sum(
                            not inputs["history_ids"][sid] for sid in scored_ids
                        )
                        _persist_scope(
                            frame, identity, folder / f"{scope}.parquet", SCOPES[scope], q99
                        )
                    record["historical_anchor_replay_sha256"] = (
                        history if history["calibration"] else None
                    )
                    _write_json(folder / "record.json", record)
                    records[path][str(seed)] = record
        comparisons = _comparisons(records)
        summary = _summarize(records, comparisons)
        _write_json(staging / "comparisons.json", comparisons)
        _write_json(staging / "summary.json", summary)
        _write_report(staging / "report.md", summary, comparisons)
        _write_json(
            staging / "manifest.json",
            dict(
                schema=SCHEMA,
                matrix_sha256=MATRIX_SHA256,
                artifacts={name: _stamp(staging / name) for name in sorted(_expected_inventory())},
            ),
        )
        audit = audit_evaluation(staging)
        from scripts.service_prior_trio_train import _publish_directory

        _publish_directory(staging, output)
    return audit
