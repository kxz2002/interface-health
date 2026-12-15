"""Read-only independent auditor for a completed Service prior-off M3 batch."""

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

from scripts.service_prior_off_eval_audit import (  # noqa: E402
    audit_auc_ap,
    verify_evaluation_manifest,
)

REQUIRED_SEEDS = (7, 13, 23, 37, 73)
REQUIRED_PATHS = ("A0", "A-Full", "A-Off")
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
LOCK_FILES = (
    "artifact-files.txt",
    "artifact-sha256.txt",
    "artifact-sha256.sha256",
    "checkpoint-sha256.tsv",
    "checkpoint-sha256.sha256",
    "code.sha256",
    "code-path.txt",
    "code-head.txt",
    "matrix.tsv",
)


class AuditError(ValueError):
    """Raised when a published batch cannot be independently audited."""


def _same_runtime_device(left: Any, right: Any) -> bool:
    if not isinstance(left, str) or not isinstance(right, str):
        return False
    if left == right:
        return True
    if left == "cuda" and right.startswith("cuda:"):
        return right == "cuda:0"
    if right == "cuda" and left.startswith("cuda:"):
        return left == "cuda:0"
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


def _resolve_batch(path: Path) -> tuple[Path, Path]:
    path = path.resolve()
    if path.name == "evaluation" and (path / "manifest.json").is_file():
        batch, evaluation = path.parent, path
    else:
        batch, evaluation = path, path / "evaluation"
        if not evaluation.is_dir() and (path / "manifest.json").is_file():
            batch, evaluation = path.parent, path
    if not evaluation.is_dir():
        raise AuditError(f"M3 batch/evaluation directory does not exist: {path}")
    return batch, evaluation


def _verify_lock_file(checksum_file: Path, *, base: Path | None = None) -> None:
    if not checksum_file.is_file():
        raise AuditError(f"missing lock file: {checksum_file}")
    for line in checksum_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2 or len(parts[0]) != 64:
            raise AuditError(f"invalid checksum lock entry: {checksum_file}")
        locked_path = Path(parts[1].strip())
        if base is not None and not locked_path.is_absolute():
            locked_path = base / locked_path
        if _sha256(locked_path) != parts[0]:
            raise AuditError(f"locked file changed: {locked_path}")


def _locked_paths(checksum_file: Path, *, base: Path | None = None) -> set[Path]:
    paths = set()
    for line in checksum_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            raise AuditError(f"invalid checksum lock entry: {checksum_file}")
        locked_path = Path(parts[1].strip())
        if base is not None and not locked_path.is_absolute():
            locked_path = base / locked_path
        paths.add(locked_path.resolve())
    return paths


def _verify_digest_sidecar(path: Path, target: Path) -> None:
    expected = path.read_text(encoding="utf-8").strip().split()[0]
    if len(expected) != 64 or _sha256(target) != expected:
        raise AuditError(f"lock digest mismatch: {path}")


def _verify_training_lock(batch: Path, records: dict[str, dict[str, Any]]) -> None:
    for name in LOCK_FILES:
        if not (batch / name).is_file():
            raise AuditError(f"incomplete M3 batch: missing {name}")

    _verify_lock_file(batch / "artifact-sha256.txt")
    artifact_root = batch / "train"
    actual_artifacts = {path.resolve() for path in artifact_root.rglob("*") if path.is_file()}
    listed_artifacts = {
        Path(line.strip()).resolve()
        for line in (batch / "artifact-files.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    }
    locked_artifacts = _locked_paths(batch / "artifact-sha256.txt")
    artifact_lines = [
        line
        for line in (batch / "artifact-sha256.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if (
        listed_artifacts != actual_artifacts
        or locked_artifacts != actual_artifacts
        or len(artifact_lines) != len(actual_artifacts)
    ):
        raise AuditError("training artifact inventory changed after lock")
    _verify_digest_sidecar(batch / "artifact-sha256.sha256", batch / "artifact-sha256.txt")
    _verify_digest_sidecar(batch / "checkpoint-sha256.sha256", batch / "checkpoint-sha256.tsv")
    code_root = Path((batch / "code-path.txt").read_text(encoding="utf-8").strip())
    if not code_root.is_dir():
        raise AuditError(f"locked code root does not exist: {code_root}")
    _verify_lock_file(batch / "code.sha256", base=code_root)

    expected_rows = {(arm, str(seed)) for arm in ("A0", "A-split") for seed in REQUIRED_SEEDS}
    matrix_lines = (batch / "matrix.tsv").read_text(encoding="utf-8").splitlines()
    if not matrix_lines or matrix_lines[0].split("\t")[:3] != ["arm", "seed", "status"]:
        raise AuditError("invalid M3 matrix lock")
    matrix_rows = {}
    for line in matrix_lines[1:]:
        fields = line.split("\t")
        if len(fields) < 6:
            raise AuditError("invalid M3 matrix row")
        arm, seed, status = fields[:3]
        if (arm, seed) in matrix_rows:
            raise AuditError(f"duplicate M3 matrix row: {(arm, seed)}")
        matrix_rows[(arm, seed)] = fields
        if status != "success":
            raise AuditError(f"training arm is not frozen-success: {arm}/{seed}")
    if set(matrix_rows) != expected_rows:
        raise AuditError("M3 training matrix is incomplete")

    checkpoint_lines = (batch / "checkpoint-sha256.tsv").read_text(encoding="utf-8").splitlines()
    if not checkpoint_lines or checkpoint_lines[0].split("\t")[:4] != [
        "arm",
        "seed",
        "manifest_sha256",
        "checkpoint_sha256",
    ]:
        raise AuditError("invalid checkpoint lock")
    checkpoint_rows = {}
    for line in checkpoint_lines[1:]:
        fields = line.split("\t")
        if len(fields) < 5:
            raise AuditError("invalid checkpoint lock row")
        arm, seed, manifest_hash, checkpoint_hash, output = fields[:5]
        key = (arm, seed)
        if key in checkpoint_rows:
            raise AuditError(f"duplicate checkpoint lock row: {key}")
        checkpoint_rows[key] = (manifest_hash, checkpoint_hash, Path(output))
        output_path = Path(output)
        manifest_path = output_path / "manifest.json"
        checkpoint_path = output_path / "run" / "checkpoint.pt"
        if _sha256(manifest_path) != manifest_hash or _sha256(checkpoint_path) != checkpoint_hash:
            raise AuditError(f"checkpoint lock changed: {arm}/{seed}")
        matrix = matrix_rows.get(key)
        if matrix is None or matrix[4] != manifest_hash or matrix[5] != checkpoint_hash:
            raise AuditError(f"matrix/checkpoint lock mismatch: {arm}/{seed}")
    if set(checkpoint_rows) != expected_rows:
        raise AuditError("checkpoint lock is incomplete")

    for seed in REQUIRED_SEEDS:
        expected_a0 = checkpoint_rows[("A0", str(seed))][1]
        expected_split = checkpoint_rows[("A-split", str(seed))][1]
        if records["A0"][str(seed)].get("checkpoint_sha256") != expected_a0:
            raise AuditError(f"A0 checkpoint record mismatch: seed {seed}")
        for path in ("A-Full", "A-Off"):
            if records[path][str(seed)].get("checkpoint_sha256") != expected_split:
                raise AuditError(f"{path} checkpoint record mismatch: seed {seed}")


def _check_manifest(batch: Path, evaluation: Path) -> dict[str, Any]:
    manifest = verify_evaluation_manifest(
        evaluation,
        seeds=REQUIRED_SEEDS,
        inference_paths=REQUIRED_PATHS,
        run_id=evaluation.name,
    )
    status = _load_json(evaluation / "status.json")
    if manifest.get("status") != "success" or status.get("status") != "success":
        raise AuditError("evaluation is not published-success")
    if manifest.get("seeds") != list(REQUIRED_SEEDS) or manifest.get("inference_paths") != list(
        REQUIRED_PATHS
    ):
        raise AuditError("evaluation is not the frozen five-seed M3 matrix")
    if manifest.get("has_local") is not True:
        raise AuditError("M3 local evaluation scope is missing")
    summary = _load_json(evaluation / "summary.json")
    if summary.get("status") != "success":
        raise AuditError("evaluation summary is incomplete")
    protocol = _load_json(evaluation / "protocol.json")
    if protocol.get("main") is None or protocol.get("local") is None:
        raise AuditError("evaluation protocol is not frozen")
    return manifest


def _require_frame(frame: pd.DataFrame, scope: str) -> None:
    required = {"sample_id", "case_id", "label", "label_source", "scored", "score"}
    if not required.issubset(frame.columns) or not frame.sample_id.is_unique:
        raise AuditError(f"invalid stable-ID score table: {scope}")
    if not frame.sample_id.map(lambda value: isinstance(value, str) and bool(value)).all():
        raise AuditError(f"invalid stable IDs: {scope}")
    if not pd.api.types.is_bool_dtype(frame.scored) or frame.scored.isna().any():
        raise AuditError(f"invalid scored mask: {scope}")
    if (
        frame.loc[frame.scored, "label"].isna().any()
        or not frame.loc[frame.scored, "label"].isin([0, 1]).all()
    ):
        raise AuditError(f"invalid scored labels: {scope}")
    if not np.isfinite(frame.loc[frame.scored, "score"].to_numpy(float)).all():
        raise AuditError(f"nonfinite scored values: {scope}")


def _assert_same_membership(frames: dict[str, pd.DataFrame], scope: str) -> None:
    reference = frames["A0"].sort_values("sample_id").reset_index(drop=True)
    for path, frame in frames.items():
        candidate = frame.sort_values("sample_id").reset_index(drop=True)
        for column in ("sample_id", "case_id", "label", "scored"):
            if not candidate[column].equals(reference[column]):
                raise AuditError(f"stable-ID/label coverage differs: {scope}/{path}/{column}")
        if "label_source" in reference.columns and not candidate["label_source"].equals(
            reference["label_source"]
        ):
            raise AuditError(f"label provenance differs: {scope}/{path}")


def _check_predictions(frame: pd.DataFrame, q99: float, scope: str) -> None:
    if "prediction" not in frame:
        raise AuditError(f"missing persisted predictions: {scope}")
    expected = frame.loc[frame.scored, "score"].gt(q99).astype("int8").to_numpy()
    actual = frame.loc[frame.scored, "prediction"].astype(int).to_numpy()
    if not np.array_equal(expected, actual):
        raise AuditError(f"prediction/q99 mismatch: {scope}")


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


def _audit_path_seed(evaluation: Path, path: str, seed: int) -> dict[str, Any]:
    record = _load_json(evaluation / f"{path}.json").get(str(seed))
    if not isinstance(record, dict):
        raise AuditError(f"missing path/seed report: {path}/{seed}")
    q99 = record.get("q99")
    if not isinstance(q99, (int, float)) or not math.isfinite(q99):
        raise AuditError(f"invalid q99: {path}/{seed}")
    calibration = pd.read_parquet(evaluation / f"{path}-{seed}-calibration.parquet")
    if (
        not {"sample_id", "score"}.issubset(calibration.columns)
        or not calibration.sample_id.is_unique
    ):
        raise AuditError(f"invalid calibration table: {path}/{seed}")
    ids = record.get("calibration_ids")
    if (
        not isinstance(ids, list)
        or set(ids) != set(calibration.sample_id)
        or len(ids) != len(calibration)
    ):
        raise AuditError(f"independent calibration IDs mismatch: {path}/{seed}")
    values = calibration.score.to_numpy(float)
    if not len(values) or not np.isfinite(values).all():
        raise AuditError(f"invalid calibration scores: {path}/{seed}")
    recalculated = float(np.quantile(values, 0.99, method="linear"))
    if not math.isclose(recalculated, q99, rel_tol=0.0, abs_tol=1e-12):
        raise AuditError(f"q99 mismatch: {path}/{seed}")

    result = {"q99": q99, "calibration": calibration}
    for scope in ("main", "local"):
        frame = pd.read_parquet(evaluation / f"{path}-{seed}-{scope}.parquet")
        _require_frame(frame, f"{path}/{seed}/{scope}")
        report = record.get(scope)
        if not isinstance(report, dict):
            raise AuditError(f"missing report: {path}/{seed}/{scope}")
        independent = audit_auc_ap(frame, report, f"{path}/{seed}/{scope}")
        _check_predictions(frame, q99, f"{path}/{seed}/{scope}")
        threshold_metrics = _threshold_metrics(frame)
        for name, value in threshold_metrics["pooled"].items():
            if report.get("pooled", {}).get(name) != value:
                raise AuditError(f"independent {name} mismatch: {path}/{seed}/{scope}/pooled")
            independent["pooled"][name] = value
        for case, values in threshold_metrics["per_case"].items():
            for name, value in values.items():
                if report.get("per_case", {}).get(case, {}).get(name) != value:
                    raise AuditError(f"independent {name} mismatch: {path}/{seed}/{scope}/{case}")
                independent["per_case"][case][name] = value
        if scope == "main":
            missed = sorted(
                frame.loc[frame.scored & frame.label.eq(1) & frame.prediction.eq(0), "sample_id"]
            )
            if missed != sorted(record.get("missed_positive_ids", [])):
                raise AuditError(f"missed-positive report mismatch: {path}/{seed}")
        result[scope] = independent
        result[f"{scope}_frame"] = frame
    return {**result, "record": record}


def _mean_std(values: list[float | None]) -> dict[str, Any]:
    by_seed = dict(zip(map(str, REQUIRED_SEEDS), values))
    if any(value is None for value in values):
        return {"mean": None, "std": None, "by_seed": by_seed}
    return {"mean": statistics.mean(values), "std": statistics.stdev(values), "by_seed": by_seed}


def _delta(
    audited: dict, candidate: str, baseline: str, scope: str, metric: str, case: str | None = None
) -> dict[str, Any]:
    values = []
    for seed in REQUIRED_SEEDS:
        cell = (
            audited[candidate][seed][scope]["per_case"].get(case)
            if case
            else audited[candidate][seed][scope]["pooled"]
        )
        base = (
            audited[baseline][seed][scope]["per_case"].get(case)
            if case
            else audited[baseline][seed][scope]["pooled"]
        )
        left, right = cell.get(metric), base.get(metric)
        values.append(None if left is None or right is None else left - right)
    return _mean_std(values)


def _compare(audited: dict, candidate: str, baseline: str) -> dict[str, Any]:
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
            if any(values[m]["mean"] is None for m in METRICS)
        ]
        decision = {
            "path": "local" if local_paths else "pending" if missing else "failed",
            "local_paths": local_paths,
            "unjudgeable_cases": missing,
        }
    return {"main": main, "local": local, "decision": decision}


def _protection(audited: dict, candidate: str, off_comparison: dict) -> dict[str, Any]:
    transitions = {}
    rates = []
    recall_deltas = {}
    for seed in REQUIRED_SEEDS:
        key = str(seed)
        base = audited["A0"][seed]["main_frame"]
        current = audited[candidate][seed]["main_frame"]
        normal = base.scored & base.label.eq(0) & base.label_source.eq("normal_run_reference")
        current_normal = (
            current.scored & current.label.eq(0) & current.label_source.eq("normal_run_reference")
        )
        if int(normal.sum()) != int(current_normal.sum()) or int(normal.sum()) == 0:
            raise AuditError(f"Normal denominator differs: {candidate}/{seed}")
        baseline_ids = set(base.loc[normal & base.prediction.eq(1), "sample_id"])
        candidate_ids = set(current.loc[current_normal & current.prediction.eq(1), "sample_id"])
        added, canceled, common = (
            candidate_ids - baseline_ids,
            baseline_ids - candidate_ids,
            baseline_ids & candidate_ids,
        )
        rate = (len(candidate_ids) - len(baseline_ids)) / int(normal.sum())
        rates.append(rate)
        base_missed = set(audited["A0"][seed]["record"].get("missed_positive_ids", []))
        candidate_missed = set(audited[candidate][seed]["record"].get("missed_positive_ids", []))
        transitions[key] = {
            "added": sorted(added),
            "canceled": sorted(canceled),
            "common": sorted(common),
            "recovered": sorted(base_missed - candidate_missed),
            "newly_missed": sorted(candidate_missed - base_missed),
            "delta_rate": rate,
        }
        for case in PROTECTED_CASES:
            base_cell = audited["A0"][seed]["main"]["per_case"].get(case, {})
            cand_cell = audited[candidate][seed]["main"]["per_case"].get(case, {})
            left, right = cand_cell.get("q99_recall"), base_cell.get("q99_recall")
            recall_deltas.setdefault(case, []).append(
                None if left is None or right is None else left - right
            )

    recalls = {case: _mean_std(values) for case, values in recall_deltas.items()}
    same_direction = []
    if off_comparison["decision"]["path"] == "overall":
        for seed in REQUIRED_SEEDS:
            same_direction.append(
                all(
                    off_comparison["main"][metric]["by_seed"][str(seed)] is not None
                    and off_comparison["main"][metric]["by_seed"][str(seed)] > 0
                    for metric in METRICS
                )
            )
    elif off_comparison["decision"]["path"] == "local":
        for case, metric in off_comparison["decision"].get("local_paths", []):
            values = off_comparison["local"][case][metric]["by_seed"]
            same_direction.append(
                sum(value is not None and value > 0 for value in values.values()) >= 4
            )
    else:
        same_direction = [False] * 5
    recall_ok = set(recall_deltas) == set(PROTECTED_CASES) and all(
        values["mean"] is not None and values["mean"] >= -0.01 for values in recalls.values()
    )
    return {
        "normal_alarm_delta_mean": statistics.mean(rates),
        "normal_alarm_delta_by_seed": dict(zip(map(str, REQUIRED_SEEDS), rates)),
        "normal_alarm_rate_ok": statistics.mean(rates) <= 0.002,
        "protected_recall_deltas": recalls,
        "protected_recall_ok": recall_ok,
        "same_direction_by_winning_path": same_direction,
        "same_direction_ok": bool(same_direction) and sum(same_direction) >= 4,
        "all_protection_passed": statistics.mean(rates) <= 0.002
        and recall_ok
        and bool(same_direction)
        and sum(same_direction) >= 4,
        "transitions": transitions,
    }


def _necessity(comparisons: dict[str, dict[str, Any]]) -> dict[str, Any]:
    off = comparisons["A-Off_vs_A0"]["decision"]
    full = comparisons["A-Full_vs_A0"]["decision"]
    contrast = comparisons["A-Off_vs_A-Full"]["decision"]
    if full["path"] in {"overall", "local"}:
        return {"supported": False, "reason": "A-Full_also_improves_over_A0"}
    if "pending" in {off["path"], full["path"], contrast["path"]}:
        return {"supported": None, "reason": "incomplete_primary_decision"}
    shared = sorted(
        {tuple(item) for item in off.get("local_paths", [])}
        & {tuple(item) for item in contrast.get("local_paths", [])}
    )
    if off["path"] == contrast["path"] == "overall" or shared:
        return {
            "supported": True,
            "path": off["path"],
            "local_paths": [list(item) for item in shared],
        }
    return {"supported": False, "reason": "no_common_winning_path"}


def audit_batch(path: str | Path) -> dict[str, Any]:
    batch, evaluation = _resolve_batch(Path(path))
    manifest = _check_manifest(batch, evaluation)
    reports = {
        path_name: _load_json(evaluation / f"{path_name}.json") for path_name in REQUIRED_PATHS
    }
    if any(set(report) != {str(seed) for seed in REQUIRED_SEEDS} for report in reports.values()):
        raise AuditError("path report does not contain exactly five seeds")
    audited = {path_name: {} for path_name in REQUIRED_PATHS}
    runtimes = set()
    for path_name in REQUIRED_PATHS:
        for seed in REQUIRED_SEEDS:
            item = _audit_path_seed(evaluation, path_name, seed)
            audited[path_name][seed] = item
            record = item["record"]
            runtimes.add((record.get("score_device"), record.get("score_dtype")))
    if runtimes != {(manifest["audit"]["score_device"], manifest["audit"]["score_dtype"])}:
        raise AuditError("score device/dtype is not shared by every path")

    for seed in REQUIRED_SEEDS:
        pairings = []
        for path_name in REQUIRED_PATHS:
            record = audited[path_name][seed]["record"]
            pairing = record.get("pairing")
            if not isinstance(pairing, dict):
                raise AuditError(f"missing paired replay metadata: {path_name}/{seed}")
            if not _same_runtime_device(
                pairing.get("device"), record.get("score_device")
            ) or pairing.get("dtype") != record.get("score_dtype"):
                raise AuditError(f"paired replay runtime mismatch: {path_name}/{seed}")
            pairings.append(pairing)
        runtime_pairings = {(item.get("device"), item.get("dtype")) for item in pairings}
        if len(runtime_pairings) != 1:
            raise AuditError(f"paired replay device/dtype differs: {seed}")

    for seed in REQUIRED_SEEDS:
        for scope in ("main", "local"):
            frames = {
                path_name: audited[path_name][seed][f"{scope}_frame"]
                for path_name in REQUIRED_PATHS
            }
            _assert_same_membership(frames, f"{seed}/{scope}")
            evaluation_ids = set().union(
                *(set(frame.loc[frame.scored, "sample_id"]) for frame in frames.values())
            )
            for path_name in REQUIRED_PATHS:
                calibration_ids = set(audited[path_name][seed]["calibration"].sample_id)
                if calibration_ids & evaluation_ids:
                    raise AuditError(
                        f"Normal calibration overlaps evaluation IDs: {path_name}/{seed}/{scope}"
                    )
        full_hash = audited["A-Full"][seed]["record"].get("checkpoint_sha256")
        off_hash = audited["A-Off"][seed]["record"].get("checkpoint_sha256")
        if not full_hash or full_hash != off_hash:
            raise AuditError(f"A-Full/A-Off checkpoint mismatch: seed {seed}")
        calibration_hashes = [
            audited[path_name][seed]["record"]
            .get("score_artifacts", {})
            .get("calibration", {})
            .get("path")
            for path_name in REQUIRED_PATHS
        ]
        if len(set(calibration_hashes)) != 3:
            raise AuditError(f"Normal calibration is not path-independent: seed {seed}")
        calibration_id_sets = [
            tuple(audited[path_name][seed]["record"].get("calibration_ids", []))
            for path_name in REQUIRED_PATHS
        ]
        if len(set(calibration_id_sets)) != 1 or not calibration_id_sets[0]:
            raise AuditError(f"Normal calibration IDs are not shared and independent: seed {seed}")

    _verify_training_lock(
        batch,
        {
            path_name: {str(seed): audited[path_name][seed]["record"] for seed in REQUIRED_SEEDS}
            for path_name in REQUIRED_PATHS
        },
    )
    comparisons = {
        "A-Full_vs_A0": _compare(audited, "A-Full", "A0"),
        "A-Off_vs_A0": _compare(audited, "A-Off", "A0"),
        "A-Off_vs_A-Full": _compare(audited, "A-Off", "A-Full"),
    }
    protection = {
        candidate: _protection(audited, candidate, comparisons[f"{candidate}_vs_A0"])
        for candidate in ("A-Full", "A-Off")
    }
    necessity = _necessity(comparisons)
    off_decision = comparisons["A-Off_vs_A0"]["decision"]
    recommend = bool(
        off_decision["path"] in {"overall", "local"}
        and protection["A-Off"]["all_protection_passed"]
        and necessity["supported"] is True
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
        },
        "comparisons": comparisons,
        "protection": protection,
        "necessity": necessity,
        "m4_recommendation": (
            "enter M4 A-Stop review"
            if recommend
            else "stop or review protocol; retain A-Off as result"
        ),
    }


def _fmt(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def render_markdown(result: dict[str, Any]) -> str:
    lines = [
        "# Service prior-off M3 audit",
        "",
        f"- Status: `{result['status']}`",
        f"- Batch: `{result['batch']}`",
        f"- Seeds: `{', '.join(map(str, result['manifest']['seeds']))}`",
        "",
        "## Five-seed deltas",
    ]
    for name, comparison in result["comparisons"].items():
        lines.append(f"### {name}")
        for scope_name in ("main", "local"):
            values = comparison[scope_name]
            if scope_name == "main":
                for metric in METRICS:
                    cell = values[metric]
                    lines.append(
                        f"- `{scope_name}/{metric}` mean `{_fmt(cell['mean'])}`, std `{_fmt(cell['std'])}`, by seed `{', '.join(_fmt(cell['by_seed'][str(seed)]) for seed in REQUIRED_SEEDS)}`"
                    )
            else:
                for case, metrics in values.items():
                    for metric in METRICS:
                        cell = metrics[metric]
                        lines.append(
                            f"- `{case}/{metric}` mean `{_fmt(cell['mean'])}`, by seed `{', '.join(_fmt(cell['by_seed'][str(seed)]) for seed in REQUIRED_SEEDS)}`"
                        )
        lines.append(f"- Decision: `{comparison['decision']['path']}`")
    lines.extend(["", "## Protection and necessity"])
    for candidate, gate in result["protection"].items():
        lines.append(
            f"- `{candidate}` protection: `{gate['all_protection_passed']}`; normal delta mean `{_fmt(gate['normal_alarm_delta_mean'])}`; same-direction `{gate['same_direction_ok']}`"
        )
        for seed, transition in gate["transitions"].items():
            lines.append(
                f"  - seed `{seed}` transitions: added `{len(transition['added'])}`, canceled `{len(transition['canceled'])}`, common `{len(transition['common'])}`, recovered `{len(transition['recovered'])}`, newly missed `{len(transition['newly_missed'])}`"
            )
    lines.append(
        f"- Necessity: `{result['necessity']['supported']}` ({result['necessity'].get('reason', result['necessity'].get('path', ''))})"
    )
    lines.extend(["", "## Recommendation", f"- `{result['m4_recommendation']}`"])
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "batch", type=Path, help="completed M3 batch root, or its evaluation directory"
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
