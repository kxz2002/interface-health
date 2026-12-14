"""Independent M3 replay, ranking metric, and artifact integrity checks."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from numbers import Real
from pathlib import Path

import numpy as np
import pandas as pd

STAGE = "service_prior_off_evaluation"
SCHEMA = "service-prior-off-evaluation-v1"
METRIC_ATOL = 1e-12
SCORE_COLUMNS = ("score", "value_loss", "availability_loss")
_METADATA_FILES = {"manifest.json", "status.json"}


def _require_columns(frame: pd.DataFrame, columns: Iterable[str], scope: str) -> None:
    if not frame.columns.is_unique or not set(columns).issubset(frame.columns):
        raise ValueError(f"Missing or duplicate columns: {scope}")


def _require_ids(values: pd.Series, scope: str) -> None:
    if (
        not values.is_unique
        or not values.map(lambda item: isinstance(item, str) and bool(item)).all()
    ):
        raise ValueError(f"Expected unique nonempty stable IDs: {scope}")


def compare_same_device_replay(
    reference: pd.DataFrame,
    replay: pd.DataFrame,
    *,
    reference_device: str,
    replay_device: str,
    reference_dtype: str,
    replay_dtype: str,
    score_columns: Sequence[str] = SCORE_COLUMNS,
    scope: str = "evaluation",
) -> None:
    """Require exact finite scores/components for the same IDs and runtime."""
    if not reference_device or reference_device != replay_device:
        raise ValueError(f"Same-device replay requires matching devices: {scope}")
    if not reference_dtype or reference_dtype != replay_dtype:
        raise ValueError(f"Same-device replay requires matching dtypes: {scope}")
    columns = list(score_columns)
    if not columns or len(set(columns)) != len(columns) or "sample_id" in columns:
        raise ValueError(f"Invalid replay score columns: {scope}")
    aligned = []
    for name, frame in (("reference", reference), ("replay", replay)):
        _require_columns(frame, ["sample_id", *columns], f"{scope}/{name}")
        _require_ids(frame.sample_id, f"{scope}/{name}")
        part = frame.set_index("sample_id")[columns].sort_index()
        if (
            any(dtype.kind not in "iuf" for dtype in part.dtypes)
            or not np.isfinite(part.to_numpy(dtype=float, na_value=np.nan)).all()
        ):
            raise ValueError(f"Repeat inference has invalid or nonfinite scores: {scope}/{name}")
        aligned.append(part)
    left, right = aligned
    if not left.index.equals(right.index):
        raise ValueError(f"Replay stable-ID sets differ: {scope}")
    if not left.equals(right):
        raise ValueError(f"Repeat inference score mismatch: {scope}")


def _rank_metrics(rows: pd.DataFrame, scope: str) -> dict:
    if not rows.label.isin([0, 1]).all():
        raise ValueError(f"Invalid scored labels or scores: {scope}")
    if len(rows) and (rows.score.dtype.kind not in "iuf" or rows.score.isna().any()):
        raise ValueError(f"Invalid scored labels or scores: {scope}")
    scores = rows.score.to_numpy()
    if len(scores) and not np.isfinite(scores).all():
        raise ValueError(f"Invalid scored labels or scores: {scope}")
    labels = rows.label.to_numpy(dtype=np.int64)
    positives = int(labels.sum())
    negatives = len(labels) - positives
    result = {
        "auroc": None,
        "ap": None,
        "scored": len(labels),
        "positive": positives,
        "negative": negatives,
    }
    if not positives or not negatives:
        return result

    order = np.argsort(scores)[::-1]
    sorted_scores = scores[order]
    ends = np.r_[np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]) + 1, len(labels)]
    cumulative_positives = np.cumsum(labels[order])[ends - 1]
    seen_pos = seen_neg = twice_wins = 0
    ap_terms = []
    for end, total_pos in zip(ends, cumulative_positives):
        end, total_pos = int(end), int(total_pos)
        total_neg = end - total_pos
        group_pos, group_neg = total_pos - seen_pos, total_neg - seen_neg
        # A positive beats every lower-scored negative and half of the tied ones.
        twice_wins += group_pos * (2 * (negatives - total_neg) + group_neg)
        # AP counts one precision value per threshold; splitting ties is order-dependent.
        ap_terms.append(group_pos * (total_pos / end))
        seen_pos, seen_neg = total_pos, total_neg
    result.update(
        auroc=twice_wins / (2 * positives * negatives), ap=math.fsum(ap_terms) / positives
    )
    return result


def independent_binary_metrics(scored: pd.DataFrame) -> dict:
    """Return pooled metrics for a table whose unscored rows remain in scope."""
    return _rank_metrics(_select_scored(scored, "pooled"), "pooled")


def _select_scored(rows: pd.DataFrame, scope: str) -> pd.DataFrame:
    _require_columns(rows, ("label", "score", "scored"), scope)
    if not pd.api.types.is_bool_dtype(rows.scored) or rows.scored.isna().any():
        raise ValueError(f"Expected a non-null boolean scored mask: {scope}")
    return rows.loc[rows.scored]


def audit_auc_ap(scored: pd.DataFrame, report: Mapping, scope: str = "evaluation") -> dict:
    """Verify the pooled and per-Case metrics against the persisted score table."""
    _require_columns(scored, ("sample_id", "case_id", "label", "score", "scored"), scope)
    _require_ids(scored.sample_id, scope)
    if not scored.case_id.map(lambda item: isinstance(item, str) and bool(item)).all():
        raise ValueError(f"Expected nonempty Case IDs: {scope}")
    selected = _select_scored(scored, scope)
    pooled = _rank_metrics(selected, f"{scope}/pooled")
    per_case = {
        case: _rank_metrics(part.loc[part.scored], f"{scope}/{case}")
        for case, part in scored.groupby("case_id", observed=True)
    }
    reported_cases = report.get("per_case")
    if not isinstance(reported_cases, Mapping) or set(reported_cases) != set(per_case):
        raise ValueError(f"Independent metric Case scope mismatch: {scope}")

    def check(expected: dict, actual: Mapping | None, name: str) -> None:
        for metric, value in expected.items():
            if not isinstance(actual, Mapping):
                raise ValueError(f"Missing metric report: {scope}/{name}")
            if metric not in ("auroc", "ap"):
                if metric in actual and actual[metric] != value:
                    raise ValueError(f"Independent {metric} count mismatch: {scope}/{name}")
                continue
            observed = actual.get(metric)
            matches = (
                observed is None
                if value is None
                else (
                    isinstance(observed, Real)
                    and not isinstance(observed, (bool, np.bool_))
                    and math.isclose(observed, value, rel_tol=0.0, abs_tol=METRIC_ATOL)
                )
            )
            if metric not in actual or not matches:
                raise ValueError(f"Independent {metric} mismatch: {scope}/{name}")

    check(pooled, report.get("pooled"), "pooled")
    for case, metrics in per_case.items():
        check(metrics, reported_cases[case], case)
    return {"pooled": pooled, "per_case": per_case}


def evaluation_artifact_names(
    has_local: bool, *, seeds: Sequence[int], inference_paths: Sequence[str]
) -> set[str]:
    scopes = ("calibration", "main", "local") if has_local else ("calibration", "main")
    return {
        "comparisons.json",
        "protocol.json",
        "provenance.json",
        "summary.json",
        *(f"{path}.json" for path in inference_paths),
        *(
            f"{path}-{seed}-{scope}.parquet"
            for path in inference_paths
            for seed in seeds
            for scope in scopes
        ),
    }


def _artifact_record(path: Path) -> dict:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": path.name, "sha256": digest, "bytes": path.stat().st_size}


def _inventory(root: Path) -> set[str]:
    if root.is_symlink() or not root.is_dir():
        raise ValueError(f"Expected an evaluation directory: {root}")
    entries = list(root.iterdir())
    if any(path.is_symlink() or not path.is_file() for path in entries):
        raise ValueError("Evaluation inventory must contain only regular top-level files")
    return {path.name for path in entries}


def write_evaluation_manifest(
    root: Path,
    run_id: str,
    has_local: bool,
    scoring_runtime: tuple[str, str],
    *,
    seeds: Sequence[int],
    inference_paths: Sequence[str],
) -> dict:
    """Bind the complete staged output inventory; write success status last."""
    root = Path(root)
    files = _inventory(root)
    if files & _METADATA_FILES:
        raise FileExistsError("Published evaluation manifest/status already exists")
    expected = evaluation_artifact_names(has_local, seeds=seeds, inference_paths=inference_paths)
    if files != expected:
        raise ValueError("Evaluation manifest artifact inventory mismatch")
    score_device, score_dtype = scoring_runtime
    if (
        not run_id
        or not isinstance(has_local, bool)
        or not score_device
        or score_dtype != "torch.float32"
    ):
        raise ValueError("Invalid evaluation identity or scoring runtime")
    identity = {"stage": STAGE, "run_id": run_id, "status": "success"}
    manifest = {
        **identity,
        "schema": SCHEMA,
        "seeds": list(seeds),
        "inference_paths": list(inference_paths),
        "has_local": has_local,
        "audit": _audit_metadata(score_device, score_dtype),
        "artifacts": {name: _artifact_record(root / name) for name in sorted(expected)},
    }
    with (root / "manifest.json").open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n")
    status = {**identity, "manifest": _artifact_record(root / "manifest.json")}
    with (root / "status.json").open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(status, indent=2, sort_keys=True) + "\n")
    return manifest


def _audit_metadata(score_device: str, score_dtype: str) -> dict:
    return {
        "score_device": score_device,
        "score_dtype": score_dtype,
        "inference_passes_per_scope": 2,
        "score_comparison": "exact_by_sample_id",
        "metric_recomputation": "parquet_roc_curve_auc_pr_step_integral_pooled_and_per_case",
        "metric_absolute_tolerance": METRIC_ATOL,
    }


def verify_evaluation_manifest(
    root: Path, *, seeds: Sequence[int], inference_paths: Sequence[str], run_id: str | None = None
) -> dict:
    """Verify staging (explicit run ID) or published output (directory name)."""
    root = Path(root)
    files = _inventory(root)
    if not _METADATA_FILES <= files:
        raise ValueError("Missing evaluation manifest or status")
    identity = {
        "stage": STAGE,
        "run_id": root.name if run_id is None else run_id,
        "status": "success",
    }
    manifest_path = root / "manifest.json"
    status = json.loads((root / "status.json").read_text(encoding="utf-8"))
    if status != {**identity, "manifest": _artifact_record(manifest_path)}:
        raise ValueError("Evaluation status identity or manifest digest mismatch")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    protocol = {
        **identity,
        "schema": SCHEMA,
        "seeds": list(seeds),
        "inference_paths": list(inference_paths),
    }
    if (
        not isinstance(manifest, dict)
        or any(manifest.get(key) != value for key, value in protocol.items())
        or not isinstance(manifest.get("has_local"), bool)
    ):
        raise ValueError("Evaluation manifest identity or protocol mismatch")
    audit = manifest.get("audit")
    device = audit.get("score_device") if isinstance(audit, dict) else None
    if (
        not isinstance(device, str)
        or not device
        or audit != _audit_metadata(device, "torch.float32")
    ):
        raise ValueError("Evaluation manifest audit metadata mismatch")
    expected = evaluation_artifact_names(
        manifest["has_local"], seeds=seeds, inference_paths=inference_paths
    )
    artifacts = manifest.get("artifacts")
    if (
        not isinstance(artifacts, dict)
        or set(artifacts) != expected
        or files != expected | _METADATA_FILES
    ):
        raise ValueError("Evaluation manifest artifact inventory mismatch")
    for name in sorted(expected):
        if artifacts[name] != _artifact_record(root / name):
            raise ValueError(f"Evaluation artifact hash or size mismatch: {name}")
    return manifest
