"""Independently audit a frozen Service prior-off M4 A-Stop batch."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.service_prior_off_eval_audit import audit_auc_ap  # noqa: E402

REQUIRED_SEEDS = (7, 13, 23, 37, 73)
REQUIRED_PATHS = ("A0", "A-Full", "A-Off", "A-Stop")
M3_TRAINING_ARMS = ("A0", "A-split")
METRICS = ("auroc", "ap")
LOCAL_CASES = (
    "Lv_P_CPU_preserve_20261017T154808Z_021eaa51bbcb4b60_em",
    "Lv_P_DISKIO_preserve_20261018T013644Z_707c577ddacf4703_em",
)
PROTECTED_CASES = (
    "Lv_D_TRANSACTION_timeout_20261017T042021Z_3fe5039544954db2_em",
    "Lv_S_HTTPABORT_preserve_20261017T072058Z_daa34643ee434ee4_em",
)
TOLERANCE = 0.001
METRIC_ATOL = 1e-12
EXPECTED_CORRECTION_MODES = {
    "A0": None,
    "A-Full": "full",
    "A-Off": "off",
    "A-Stop": "off",
}


class AuditError(ValueError):
    """Raised when a published M4 batch is incomplete or inconsistent."""


def _same_runtime_device(left: Any, right: Any) -> bool:
    if not isinstance(left, str) or not isinstance(right, str):
        return False
    if left == right:
        return True
    if left == "cuda" and right == "cuda:0":
        return True
    if right == "cuda" and left == "cuda:0":
        return True
    return False


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AuditError(f"invalid JSON: {path}") from exc
    if not isinstance(value, dict):
        raise AuditError(f"expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise AuditError(f"missing locked file: {path}") from exc
    return digest.hexdigest()


def _resolve_reference(path: str | Path, base: Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else base / value


def _resolve_batch(path: Path) -> tuple[Path, Path]:
    path = path.resolve()
    if path.name.startswith("evaluation") and (path / "manifest.json").is_file():
        batch, evaluation = path.parent, path
    else:
        batch, evaluation = path, path / "evaluation-r2"
        if not evaluation.is_dir():
            evaluation = path / "evaluation"
    if not evaluation.is_dir():
        raise AuditError(f"M4 batch/evaluation directory does not exist: {path}")
    return batch, evaluation


def _verify_checksum_file(checksum_file: Path, *, base: Path | None = None) -> dict[Path, str]:
    if not checksum_file.is_file():
        raise AuditError(f"missing checksum lock: {checksum_file}")
    result: dict[Path, str] = {}
    for line in checksum_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise AuditError(f"invalid checksum lock entry: {checksum_file}")
        target = Path(parts[1].strip())
        if base is not None and not target.is_absolute():
            target = base / target
        target = target.resolve()
        if _sha256(target) != parts[0]:
            raise AuditError(f"locked file changed: {target}")
        if target in result:
            raise AuditError(f"duplicate checksum lock entry: {target}")
        result[target] = parts[0]
    return result


def _verify_sidecar(path: Path, target: Path) -> None:
    if not path.is_file():
        raise AuditError(f"missing checksum sidecar: {path}")
    tokens = path.read_text(encoding="utf-8").split()
    if not tokens or len(tokens[0]) != 64 or _sha256(target) != tokens[0]:
        raise AuditError(f"checksum sidecar mismatch: {path}")


def _parse_tsv(path: Path, required: tuple[str, ...]) -> list[dict[str, str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise AuditError(f"empty lock table: {path}")
    header = lines[0].split("\t")
    if tuple(header[: len(required)]) != required:
        raise AuditError(f"invalid lock table header: {path}")
    rows = []
    for line in lines[1:]:
        fields = line.split("\t")
        if len(fields) < len(required):
            raise AuditError(f"invalid lock table row: {path}")
        rows.append(dict(zip(header, fields)))
    return rows


def _verify_m3_lock(
    batch: Path, provenance: dict[str, Any]
) -> dict[tuple[str, str], tuple[str, str, Path]]:
    lock = provenance.get("m3_lock")
    if not isinstance(lock, dict):
        raise AuditError("missing M3 parent lock in provenance")
    lock_path = _resolve_reference(lock.get("path", ""), batch)
    declared_path = (batch / "m3-lock-dir.txt").read_text(encoding="utf-8").strip()
    if lock_path.resolve() != _resolve_reference(declared_path, batch).resolve():
        raise AuditError("M3 lock path disagreement")
    if not lock_path.is_dir():
        raise AuditError(f"M3 lock directory does not exist: {lock_path}")

    lock_hashes = lock.get("lock_sha256")
    if not isinstance(lock_hashes, dict):
        raise AuditError("missing M3 lock digests")
    for name, expected in lock_hashes.items():
        target = lock_path / name
        if not isinstance(expected, str) or _sha256(target) != expected:
            raise AuditError(f"M3 lock digest mismatch: {name}")
    _verify_sidecar(lock_path / "checkpoint-sha256.sha256", lock_path / "checkpoint-sha256.tsv")
    _verify_checksum_file(
        lock_path / "code.sha256",
        base=_resolve_reference(
            (lock_path / "code-path.txt").read_text(encoding="utf-8").strip(), lock_path
        ),
    )

    rows = _parse_tsv(
        lock_path / "checkpoint-sha256.tsv",
        ("arm", "seed", "manifest_sha256", "checkpoint_sha256"),
    )
    expected = {(arm, str(seed)) for arm in M3_TRAINING_ARMS for seed in REQUIRED_SEEDS}
    records: dict[tuple[str, str], tuple[str, str, Path]] = {}
    for row in rows:
        key = (row["arm"], row["seed"])
        if key in records or key not in expected:
            raise AuditError(f"invalid or duplicate M3 checkpoint row: {key}")
        output = Path(row.get("output", ""))
        manifest_path = output / "manifest.json"
        checkpoint_path = output / "run" / "checkpoint.pt"
        if _sha256(manifest_path) != row["manifest_sha256"]:
            raise AuditError(f"M3 manifest lock mismatch: {key}")
        if _sha256(checkpoint_path) != row["checkpoint_sha256"]:
            raise AuditError(f"M3 checkpoint lock mismatch: {key}")
        records[key] = (row["manifest_sha256"], row["checkpoint_sha256"], output)
    if set(records) != expected:
        raise AuditError("M3 checkpoint lock is incomplete")
    return records


def _verify_code_lock(batch: Path, provenance: dict[str, Any]) -> None:
    code_path_file = batch / "code-path.txt"
    code_lock = batch / "code.sha256"
    if not code_path_file.is_file() or not code_lock.is_file():
        raise AuditError("M4 code lock is incomplete")
    code_root = _resolve_reference(code_path_file.read_text(encoding="utf-8").strip(), batch)
    locked = _verify_checksum_file(code_lock, base=code_root)
    declared = provenance.get("code_sha256")
    if isinstance(declared, str) and declared not in locked.values():
        raise AuditError("M4 provenance code digest is not in code lock")
    m4 = provenance.get("m4")
    if not isinstance(m4, dict):
        raise AuditError("missing M4 provenance")
    temporal = m4.get("temporal_sha256")
    if not isinstance(temporal, str) or temporal not in locked.values():
        raise AuditError("M4 temporal source is not locked")
    stop_hashes = m4.get("stop_config_hashes")
    if not isinstance(stop_hashes, dict) or set(stop_hashes) != {
        str(seed) for seed in REQUIRED_SEEDS
    }:
        raise AuditError("M4 Stop config lock is incomplete")
    if any(not isinstance(value, str) or len(value) != 64 for value in stop_hashes.values()):
        raise AuditError("invalid M4 Stop config lock")


def _artifact_record(path: Path) -> dict[str, Any]:
    return {"path": path.name, "sha256": _sha256(path), "bytes": path.stat().st_size}


def _verify_evaluation_manifest(evaluation: Path) -> dict[str, Any]:
    manifest = _load_json(evaluation / "manifest.json")
    status = _load_json(evaluation / "status.json")
    identity = {
        "stage": "service_prior_off_evaluation",
        "run_id": evaluation.name,
        "status": "success",
    }
    if {key: status.get(key) for key in identity} != identity:
        raise AuditError("evaluation status identity mismatch")
    if status.get("manifest") != _artifact_record(evaluation / "manifest.json"):
        raise AuditError("evaluation status manifest digest mismatch")
    if any(manifest.get(key) != value for key, value in identity.items()):
        raise AuditError("evaluation manifest identity mismatch")
    if manifest.get("schema") != "service-prior-off-evaluation-v1":
        raise AuditError("evaluation schema mismatch")
    if manifest.get("seeds") != list(REQUIRED_SEEDS) or manifest.get("inference_paths") != list(
        REQUIRED_PATHS
    ):
        raise AuditError("evaluation seed/path matrix mismatch")
    if manifest.get("include_stop") is not True or manifest.get("has_local") is not True:
        raise AuditError("evaluation is not a four-path M4 publication")
    audit = manifest.get("audit")
    if not isinstance(audit, dict) or audit.get("score_dtype") != "torch.float32":
        raise AuditError("evaluation audit metadata is incomplete")
    expected_audit = {
        "score_device": audit.get("score_device"),
        "score_dtype": "torch.float32",
        "inference_passes_per_scope": 2,
        "score_comparison": "exact_by_sample_id",
        "metric_recomputation": "parquet_roc_curve_auc_pr_step_integral_pooled_and_per_case",
        "metric_absolute_tolerance": METRIC_ATOL,
    }
    if not isinstance(audit.get("score_device"), str) or audit != expected_audit:
        raise AuditError("evaluation audit metadata mismatch")
    expected_files = {
        "comparisons.json",
        "protocol.json",
        "provenance.json",
        "summary.json",
        *(f"{path_name}.json" for path_name in REQUIRED_PATHS),
        *(
            f"{path_name}-{seed}-{scope}.parquet"
            for path_name in REQUIRED_PATHS
            for seed in REQUIRED_SEEDS
            for scope in ("calibration", "main", "local")
        ),
    }
    actual_files = {path.name for path in evaluation.iterdir() if path.is_file()}
    if actual_files != expected_files | {"manifest.json", "status.json"}:
        raise AuditError("evaluation artifact inventory mismatch")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, dict) or set(artifacts) != expected_files:
        raise AuditError("evaluation manifest artifact inventory mismatch")
    for name in expected_files:
        if artifacts[name] != _artifact_record(evaluation / name):
            raise AuditError(f"evaluation artifact hash mismatch: {name}")
    return manifest


def _verify_m4_training_lock(
    batch: Path,
    reports: dict[str, dict[str, Any]],
    m3_records: dict[tuple[str, str], tuple[str, str, Path]],
) -> None:
    runs_path = batch / "runs.json"
    runs = _load_json(runs_path)
    _verify_sidecar(batch / "runs.sha256", runs_path)
    expected_keys = set(M3_TRAINING_ARMS) | {"A-Stop"}
    if set(runs) != expected_keys:
        raise AuditError("M4 run map must contain A0, A-split, and A-Stop")
    for arm in expected_keys:
        values = runs[arm]
        if not isinstance(values, dict) or set(values) != {str(seed) for seed in REQUIRED_SEEDS}:
            raise AuditError(f"M4 run map is incomplete: {arm}")

    m3_expected = {("A0", str(seed)): m3_records[("A0", str(seed))] for seed in REQUIRED_SEEDS} | {
        ("A-split", str(seed)): m3_records[("A-split", str(seed))] for seed in REQUIRED_SEEDS
    }
    for arm, path_name in (("A0", "A0"), ("A-split", "A-Full")):
        for seed in REQUIRED_SEEDS:
            record = reports[path_name][str(seed)]
            expected = m3_expected[(arm, str(seed))]
            if record.get("checkpoint_sha256") != expected[1]:
                raise AuditError(f"{path_name} does not use the locked M3 checkpoint: {seed}")
            training = record.get("training_run")
            if not isinstance(training, dict) or training.get("manifest_sha256") != expected[0]:
                raise AuditError(f"{path_name} training manifest is not M3-locked: {seed}")
            if Path(training.get("path", "")).resolve() != expected[2].resolve():
                raise AuditError(f"{path_name} training path is not M3-locked: {seed}")
            if Path(str(runs[arm][str(seed)])).resolve() != expected[2].resolve():
                raise AuditError(f"M4 run map disagrees with M3 lock: {arm}/{seed}")

    m3_hashes = {value[1] for value in m3_records.values()}
    stop_hashes = set()
    for seed in REQUIRED_SEEDS:
        path = _resolve_reference(runs["A-Stop"][str(seed)], batch)
        manifest_path, checkpoint_path, status_path = (
            path / "manifest.json",
            path / "run" / "checkpoint.pt",
            path / "status.json",
        )
        manifest = _load_json(manifest_path)
        status = _load_json(status_path)
        if manifest.get("status") != "success" or status.get("status") != "success":
            raise AuditError(f"A-Stop run is not published-success: {seed}")
        checkpoint_hash = _sha256(checkpoint_path)
        stop_hashes.add(checkpoint_hash)
        record = reports["A-Stop"][str(seed)]
        training = record.get("training_run")
        if record.get("checkpoint_sha256") != checkpoint_hash:
            raise AuditError(f"A-Stop checkpoint record mismatch: {seed}")
        if not isinstance(training, dict) or training.get("manifest_sha256") != _sha256(
            manifest_path
        ):
            raise AuditError(f"A-Stop manifest record mismatch: {seed}")
        if Path(training.get("path", "")).resolve() != path.resolve():
            raise AuditError(f"A-Stop training path mismatch: {seed}")
    if stop_hashes & m3_hashes:
        raise AuditError("A-Stop checkpoint is confused with an M3 checkpoint")


def _require_frame(frame: pd.DataFrame, scope: str) -> None:
    required = {"sample_id", "case_id", "label", "label_source", "scored", "score", "prediction"}
    if not required.issubset(frame.columns) or not frame.sample_id.is_unique:
        raise AuditError(f"invalid stable-ID score table: {scope}")
    if not frame.sample_id.map(lambda value: isinstance(value, str) and bool(value)).all():
        raise AuditError(f"invalid sample IDs: {scope}")
    if not frame.case_id.map(lambda value: isinstance(value, str) and bool(value)).all():
        raise AuditError(f"invalid Case IDs: {scope}")
    if not pd.api.types.is_bool_dtype(frame.scored) or frame.scored.isna().any():
        raise AuditError(f"invalid scored mask: {scope}")
    if (
        frame.loc[frame.scored, "label"].isna().any()
        or not frame.loc[frame.scored, "label"].isin([0, 1]).all()
    ):
        raise AuditError(f"invalid scored labels: {scope}")
    if not np.isfinite(frame.loc[frame.scored, "score"].to_numpy(float)).all():
        raise AuditError(f"nonfinite scores: {scope}")


def _threshold_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    scored = frame.loc[frame.scored]

    def summarize(part: pd.DataFrame) -> dict[str, float | None]:
        positives = part.label.eq(1)
        negatives = part.label.eq(0)
        normal = part.label_source.eq("normal_run_reference")
        return {
            "q99_recall": (
                float(part.loc[positives, "prediction"].mean()) if positives.any() else None
            ),
            "q99_fpr": float(part.loc[negatives, "prediction"].mean()) if negatives.any() else None,
            "q99_normal_fpr": (
                float(part.loc[normal, "prediction"].mean()) if normal.any() else None
            ),
        }

    return {
        "pooled": summarize(scored),
        "per_case": {
            case: summarize(part) for case, part in scored.groupby("case_id", observed=True)
        },
    }


def _check_report_value(actual: Any, expected: Any, scope: str) -> None:
    if expected is None:
        if actual is not None:
            raise AuditError(f"reported metric mismatch: {scope}")
    elif not isinstance(actual, (int, float)) or not math.isclose(
        float(actual), float(expected), abs_tol=METRIC_ATOL, rel_tol=0.0
    ):
        raise AuditError(f"reported metric mismatch: {scope}")


def _audit_path_seed(evaluation: Path, path_name: str, seed: int) -> dict[str, Any]:
    record = _load_json(evaluation / f"{path_name}.json").get(str(seed))
    if not isinstance(record, dict):
        raise AuditError(f"missing path/seed report: {path_name}/{seed}")
    if record.get("correction_mode") != EXPECTED_CORRECTION_MODES[path_name]:
        raise AuditError(f"invalid correction mode: {path_name}/{seed}")
    q99 = record.get("q99")
    if not isinstance(q99, (int, float)) or not math.isfinite(q99):
        raise AuditError(f"invalid q99: {path_name}/{seed}")

    calibration_artifact = record.get("score_artifacts", {}).get("calibration")
    calibration_path = evaluation / f"{path_name}-{seed}-calibration.parquet"
    if not isinstance(calibration_artifact, dict):
        raise AuditError(f"missing calibration artifact metadata: {path_name}/{seed}")
    if calibration_artifact.get("path") != calibration_path.name:
        raise AuditError(f"calibration artifact path mismatch: {path_name}/{seed}")
    if calibration_artifact.get("bytes") != calibration_path.stat().st_size:
        raise AuditError(f"calibration artifact size metadata mismatch: {path_name}/{seed}")
    if calibration_artifact.get("sha256") != _sha256(calibration_path):
        raise AuditError(f"calibration artifact digest mismatch: {path_name}/{seed}")
    calibration = pd.read_parquet(calibration_path)
    if calibration_artifact.get("rows") != len(calibration):
        raise AuditError(f"calibration artifact row metadata mismatch: {path_name}/{seed}")
    if (
        not {"sample_id", "score"}.issubset(calibration.columns)
        or not calibration.sample_id.is_unique
    ):
        raise AuditError(f"invalid calibration table: {path_name}/{seed}")
    calibration_ids = record.get("calibration_ids")
    if not isinstance(calibration_ids, list) or calibration_ids != calibration.sample_id.tolist():
        raise AuditError(f"calibration IDs mismatch: {path_name}/{seed}")
    calibration_scores = calibration.score.to_numpy(float)
    if not len(calibration_scores) or not np.isfinite(calibration_scores).all():
        raise AuditError(f"invalid calibration scores: {path_name}/{seed}")
    recalculated_q99 = float(np.quantile(calibration_scores, 0.99, method="linear"))
    if not math.isclose(recalculated_q99, float(q99), abs_tol=METRIC_ATOL, rel_tol=0.0):
        raise AuditError(f"q99 mismatch: {path_name}/{seed}")

    result: dict[str, Any] = {"record": record, "calibration": calibration, "q99": float(q99)}
    for scope in ("main", "local"):
        artifact = record.get("score_artifacts", {}).get(scope)
        if not isinstance(artifact, dict):
            raise AuditError(f"missing score artifact metadata: {path_name}/{seed}/{scope}")
        artifact_path = evaluation / f"{path_name}-{seed}-{scope}.parquet"
        if artifact.get("path") != artifact_path.name:
            raise AuditError(f"score artifact path mismatch: {path_name}/{seed}/{scope}")
        if artifact.get("bytes") != artifact_path.stat().st_size or artifact.get("rows") is None:
            raise AuditError(f"score artifact size metadata mismatch: {path_name}/{seed}/{scope}")
        if artifact.get("sha256") != _sha256(artifact_path):
            raise AuditError(f"score artifact digest mismatch: {path_name}/{seed}/{scope}")
        frame = pd.read_parquet(artifact_path)
        if artifact.get("rows") != len(frame):
            raise AuditError(f"score artifact row metadata mismatch: {path_name}/{seed}/{scope}")
        _require_frame(frame, f"{path_name}/{seed}/{scope}")
        report = record.get(scope)
        if not isinstance(report, dict):
            raise AuditError(f"missing report: {path_name}/{seed}/{scope}")
        metrics = audit_auc_ap(frame, report, f"{path_name}/{seed}/{scope}")
        expected_prediction = frame.loc[frame.scored, "score"].gt(q99).astype("int8").to_numpy()
        if not np.array_equal(
            expected_prediction, frame.loc[frame.scored, "prediction"].astype(int).to_numpy()
        ):
            raise AuditError(f"prediction/q99 mismatch: {path_name}/{seed}/{scope}")
        threshold = _threshold_metrics(frame)
        for group in ("pooled", "per_case"):
            actual_group = report.get(group)
            if group == "pooled":
                actual_group = {"pooled": actual_group}
                expected_group = {"pooled": threshold["pooled"]}
            else:
                expected_group = threshold["per_case"]
            for case, values in expected_group.items():
                if case not in actual_group:
                    raise AuditError(f"missing threshold report: {path_name}/{seed}/{scope}/{case}")
                for name, value in values.items():
                    _check_report_value(
                        actual_group[case].get(name),
                        value,
                        f"{path_name}/{seed}/{scope}/{case}/{name}",
                    )
                    if group == "pooled":
                        metrics["pooled"][name] = value
                    else:
                        metrics["per_case"][case][name] = value
        if scope == "main":
            missed = sorted(
                frame.loc[frame.scored & frame.label.eq(1) & frame.prediction.eq(0), "sample_id"]
            )
            if missed != sorted(record.get("missed_positive_ids", [])):
                raise AuditError(f"missed-positive report mismatch: {path_name}/{seed}")
            normal = (
                frame.scored & frame.label.eq(0) & frame.label_source.eq("normal_run_reference")
            )
            normal_alarm_ids = sorted(frame.loc[normal & frame.prediction.eq(1), "sample_id"])
            if normal_alarm_ids != sorted(record.get("normal_alarm_ids", [])):
                raise AuditError(f"normal alarm report mismatch: {path_name}/{seed}")
            if int(normal.sum()) != record.get("normal_population_count"):
                raise AuditError(f"normal population report mismatch: {path_name}/{seed}")
        result[scope] = {**metrics, "frame": frame}
    return result


def _assert_same_membership(frames: dict[str, pd.DataFrame], scope: str) -> None:
    reference = frames[REQUIRED_PATHS[0]].sort_values("sample_id").reset_index(drop=True)
    for path_name, frame in frames.items():
        candidate = frame.sort_values("sample_id").reset_index(drop=True)
        for column in ("sample_id", "case_id", "label", "label_source", "scored"):
            if not candidate[column].equals(reference[column]):
                raise AuditError(f"stable-ID/label coverage differs: {scope}/{path_name}/{column}")


def _mean_std(values: list[float | None]) -> dict[str, Any]:
    result = dict(zip(map(str, REQUIRED_SEEDS), values))
    if any(value is None for value in values):
        return {"mean": None, "std": None, "by_seed": result}
    return {"mean": statistics.mean(values), "std": statistics.stdev(values), "by_seed": result}


def _delta(
    audited: dict[str, dict[int, dict[str, Any]]],
    candidate: str,
    baseline: str,
    scope: str,
    metric: str,
    case: str | None = None,
) -> dict[str, Any]:
    values: list[float | None] = []
    for seed in REQUIRED_SEEDS:
        left = (
            audited[candidate][seed][scope]["per_case"].get(case)
            if case
            else audited[candidate][seed][scope]["pooled"]
        )
        right = (
            audited[baseline][seed][scope]["per_case"].get(case)
            if case
            else audited[baseline][seed][scope]["pooled"]
        )
        values.append(
            None
            if left.get(metric) is None or right.get(metric) is None
            else left[metric] - right[metric]
        )
    return _mean_std(values)


def _compare(
    audited: dict[str, dict[int, dict[str, Any]]], candidate: str, baseline: str
) -> dict[str, Any]:
    main = {metric: _delta(audited, candidate, baseline, "main", metric) for metric in METRICS}
    local = {
        case: {
            metric: _delta(audited, candidate, baseline, "local", metric, case)
            for metric in METRICS
        }
        for case in LOCAL_CASES
    }
    means = [main[metric]["mean"] for metric in METRICS]
    if any(value is None for value in means):
        decision = {"path": "pending", "local_paths": []}
    elif all(value > 0 for value in means):
        decision = {"path": "overall", "local_paths": []}
    elif any(abs(value) > TOLERANCE for value in means):
        decision = {"path": "failed", "local_paths": []}
    else:
        local_paths = [
            [case, metric]
            for case, values in local.items()
            for metric, delta in values.items()
            if delta["mean"] is not None and delta["mean"] > 0
        ]
        missing = [
            case
            for case, values in local.items()
            if any(values[metric]["mean"] is None for metric in METRICS)
        ]
        decision = {
            "path": "local" if local_paths else "pending" if missing else "failed",
            "local_paths": local_paths,
            "unjudgeable_cases": missing,
        }
    return {"main": main, "local": local, "decision": decision}


def _protection(
    audited: dict[str, dict[int, dict[str, Any]]], candidate: str, comparison: dict[str, Any]
) -> dict[str, Any]:
    rates: list[float] = []
    recall_deltas: dict[str, list[float | None]] = {case: [] for case in PROTECTED_CASES}
    transitions: dict[str, dict[str, Any]] = {}
    for seed in REQUIRED_SEEDS:
        base = audited["A0"][seed]["main"]["frame"]
        current = audited[candidate][seed]["main"]["frame"]
        normal = base.scored & base.label.eq(0) & base.label_source.eq("normal_run_reference")
        current_normal = (
            current.scored & current.label.eq(0) & current.label_source.eq("normal_run_reference")
        )
        if int(normal.sum()) != int(current_normal.sum()) or int(normal.sum()) == 0:
            raise AuditError(f"Normal denominator differs: {candidate}/{seed}")
        base_ids = set(base.loc[normal & base.prediction.eq(1), "sample_id"])
        candidate_ids = set(current.loc[current_normal & current.prediction.eq(1), "sample_id"])
        base_missed = set(audited["A0"][seed]["record"].get("missed_positive_ids", []))
        candidate_missed = set(audited[candidate][seed]["record"].get("missed_positive_ids", []))
        rates.append((len(candidate_ids) - len(base_ids)) / int(normal.sum()))
        transitions[str(seed)] = {
            "added": sorted(candidate_ids - base_ids),
            "canceled": sorted(base_ids - candidate_ids),
            "common": sorted(base_ids & candidate_ids),
            "recovered": sorted(base_missed - candidate_missed),
            "newly_missed": sorted(candidate_missed - base_missed),
            "delta_rate": rates[-1],
        }
        for case in PROTECTED_CASES:
            left = audited[candidate][seed]["main"]["per_case"].get(case, {}).get("q99_recall")
            right = audited["A0"][seed]["main"]["per_case"].get(case, {}).get("q99_recall")
            recall_deltas[case].append(None if left is None or right is None else left - right)
    recalls = {case: _mean_std(values) for case, values in recall_deltas.items()}
    if comparison["decision"]["path"] == "overall":
        same_direction = [
            all(
                comparison["main"][metric]["by_seed"][str(seed)] is not None
                and comparison["main"][metric]["by_seed"][str(seed)] > 0
                for metric in METRICS
            )
            for seed in REQUIRED_SEEDS
        ]
    elif comparison["decision"]["path"] == "local":
        same_direction = [
            sum(
                value is not None and value > 0
                for value in comparison["local"][case][metric]["by_seed"].values()
            )
            >= 4
            for case, metric in comparison["decision"].get("local_paths", [])
        ]
    else:
        same_direction = [False] * 5
    recall_ok = all(
        values["mean"] is not None and values["mean"] >= -0.01 for values in recalls.values()
    )
    normal_mean = statistics.mean(rates)
    same_direction_ok = bool(same_direction) and sum(same_direction) >= 4
    return {
        "normal_alarm_delta_mean": normal_mean,
        "normal_alarm_delta_by_seed": dict(zip(map(str, REQUIRED_SEEDS), rates)),
        "normal_alarm_rate_ok": normal_mean <= 0.002,
        "protected_recall_deltas": recalls,
        "protected_recall_ok": recall_ok,
        "same_direction_by_winning_path": same_direction,
        "same_direction_ok": same_direction_ok,
        "all_protection_passed": normal_mean <= 0.002 and recall_ok and same_direction_ok,
        "transitions": transitions,
    }


def _json_close(actual: Any, expected: Any, scope: str) -> None:
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual) != set(expected):
            raise AuditError(f"published summary mismatch: {scope}")
        for key in expected:
            _json_close(actual[key], expected[key], f"{scope}/{key}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise AuditError(f"published summary mismatch: {scope}")
        for index, (left, right) in enumerate(zip(actual, expected)):
            _json_close(left, right, f"{scope}/{index}")
    elif isinstance(expected, float):
        if not isinstance(actual, (int, float)) or not math.isclose(
            actual, expected, abs_tol=METRIC_ATOL, rel_tol=0.0
        ):
            raise AuditError(f"published summary mismatch: {scope}")
    elif actual != expected:
        raise AuditError(f"published summary mismatch: {scope}")


def audit_batch(path: str | Path) -> dict[str, Any]:
    batch, evaluation = _resolve_batch(Path(path))
    manifest = _verify_evaluation_manifest(evaluation)
    provenance = _load_json(evaluation / "provenance.json")
    m3_records = _verify_m3_lock(batch, provenance)
    _verify_code_lock(batch, provenance)
    reports = {
        path_name: _load_json(evaluation / f"{path_name}.json") for path_name in REQUIRED_PATHS
    }
    if any(set(report) != {str(seed) for seed in REQUIRED_SEEDS} for report in reports.values()):
        raise AuditError("path report does not contain exactly five seeds")
    _verify_m4_training_lock(batch, reports, m3_records)

    audited: dict[str, dict[int, dict[str, Any]]] = {path_name: {} for path_name in REQUIRED_PATHS}
    runtimes = set()
    for path_name in REQUIRED_PATHS:
        for seed in REQUIRED_SEEDS:
            item = _audit_path_seed(evaluation, path_name, seed)
            audited[path_name][seed] = item
            record = item["record"]
            runtimes.add((record.get("score_device"), record.get("score_dtype")))
    expected_runtime = (manifest["audit"]["score_device"], manifest["audit"]["score_dtype"])
    if runtimes != {expected_runtime}:
        raise AuditError("score device/dtype is not shared by every M4 path")

    for seed in REQUIRED_SEEDS:
        pairings = []
        calibration_paths = []
        calibration_id_sets = []
        for path_name in REQUIRED_PATHS:
            record = audited[path_name][seed]["record"]
            pairing = record.get("pairing")
            if (
                not isinstance(pairing, dict)
                or not _same_runtime_device(pairing.get("device"), record.get("score_device"))
                or pairing.get("dtype") != record.get("score_dtype")
            ):
                raise AuditError(f"paired replay runtime mismatch: {path_name}/{seed}")
            pairings.append((pairing.get("device"), pairing.get("dtype")))
            calibration_paths.append(
                record.get("score_artifacts", {}).get("calibration", {}).get("path")
            )
            calibration_id_sets.append(tuple(record.get("calibration_ids", [])))
        normalized_pairings = {
            ("cuda:0" if device == "cuda" else device, dtype) for device, dtype in pairings
        }
        if len(normalized_pairings) != 1:
            raise AuditError(f"paired replay device/dtype differs: {seed}")
        if len(set(calibration_paths)) != 4 or any(not value for value in calibration_paths):
            raise AuditError(f"Normal calibration artifacts are not path-independent: {seed}")
        if len(set(calibration_id_sets)) != 1 or not calibration_id_sets[0]:
            raise AuditError(f"Normal calibration IDs are not shared: {seed}")
        frames = {
            path_name: audited[path_name][seed]["main"]["frame"] for path_name in REQUIRED_PATHS
        }
        _assert_same_membership(frames, f"{seed}/main")
        local_frames = {
            path_name: audited[path_name][seed]["local"]["frame"] for path_name in REQUIRED_PATHS
        }
        _assert_same_membership(local_frames, f"{seed}/local")
        evaluation_ids = set().union(
            *(set(frame.loc[frame.scored, "sample_id"]) for frame in frames.values())
        )
        for path_name in REQUIRED_PATHS:
            if set(audited[path_name][seed]["calibration"].sample_id) & evaluation_ids:
                raise AuditError(f"Normal calibration overlaps evaluation IDs: {path_name}/{seed}")

    comparisons = {
        "A-Full_vs_A0": _compare(audited, "A-Full", "A0"),
        "A-Off_vs_A0": _compare(audited, "A-Off", "A0"),
        "A-Off_vs_A-Full": _compare(audited, "A-Off", "A-Full"),
        "A-Stop_vs_A0": _compare(audited, "A-Stop", "A0"),
        "A-Stop_vs_A-Off": _compare(audited, "A-Stop", "A-Off"),
    }
    protection = {
        candidate: _protection(audited, candidate, comparisons[f"{candidate}_vs_A0"])
        for candidate in ("A-Off", "A-Stop")
    }
    published_comparisons = _load_json(evaluation / "comparisons.json")
    _json_close(published_comparisons, comparisons, "comparisons")
    published_summary = _load_json(evaluation / "summary.json")
    summary_protection = published_summary.get("replacement_protection")
    if not isinstance(summary_protection, dict):
        raise AuditError("missing replacement protection summary")
    for candidate in ("A-Off", "A-Stop"):
        published = summary_protection.get(candidate)
        independent = protection[candidate]
        if not isinstance(published, dict):
            raise AuditError(f"missing replacement protection: {candidate}")
        for key in ("all_protection_passed", "normal_alarm_delta_mean"):
            _json_close(
                published.get(key),
                independent[key],
                f"summary/replacement_protection/{candidate}/{key}",
            )

    return {
        "status": "success",
        "batch": str(batch),
        "evaluation": str(evaluation),
        "manifest": {
            "run_id": manifest["run_id"],
            "schema": manifest["schema"],
            "seeds": REQUIRED_SEEDS,
            "paths": REQUIRED_PATHS,
            "score_device": manifest["audit"]["score_device"],
            "score_dtype": manifest["audit"]["score_dtype"],
        },
        "comparisons": comparisons,
        "protection": protection,
        "m3_lock": {"path": str(provenance["m3_lock"]["path"])},
        "m4_lock": {
            "code_path": str((batch / "code-path.txt").read_text(encoding="utf-8").strip())
        },
    }


def _fmt(value: Any) -> str:
    return "null" if value is None else f"{value:.6f}" if isinstance(value, float) else str(value)


def render_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Service prior-off M4 audit",
        "",
        f"- Status: `{result['status']}`",
        f"- Batch: `{result['batch']}`",
        f"- Seeds: `{', '.join(map(str, result['manifest']['seeds']))}`",
        "",
        "## Four-path deltas",
    ]
    for name, comparison in result["comparisons"].items():
        lines.append(f"### {name}")
        for metric in METRICS:
            cell = comparison["main"][metric]
            lines.append(
                f"- `main/{metric}` mean `{_fmt(cell['mean'])}`, std `{_fmt(cell['std'])}`, by seed `{', '.join(_fmt(cell['by_seed'][str(seed)]) for seed in REQUIRED_SEEDS)}`"
            )
        lines.append(f"- Decision: `{comparison['decision']['path']}`")
    lines.extend(["", "## Protection"])
    for candidate, gate in result["protection"].items():
        lines.append(
            f"- `{candidate}`: `{gate['all_protection_passed']}`; normal delta `{_fmt(gate['normal_alarm_delta_mean'])}`; same-direction `{gate['same_direction_ok']}`"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "batch", type=Path, help="completed M4 batch root or its evaluation directory"
    )
    parser.add_argument("--format", choices=("markdown", "json"), default="markdown")
    args = parser.parse_args(argv)
    try:
        result = audit_batch(args.batch)
    except (AuditError, OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    if args.format == "json":
        print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False, default=list))
    else:
        print(render_markdown(result), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
