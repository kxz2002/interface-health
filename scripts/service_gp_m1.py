"""Run the CPU B-GP supporter-layer M1 on a verified frozen A0 export."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import re
import sys
from pathlib import Path

import numpy as np

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.service.modeling import prior_exploration_gp as gp
from src.service.modeling.config import content_hash

LOGGER = logging.getLogger(__name__)
SEEDS = (7, 13, 23, 37, 73)
MODALITIES = ("resource", "execution", "log")
PREPARED_SHA256 = "cbcfd4b7556d0972b791c19193fe4e11fef32888051d6e7b1c5f96f48232bc74"
HISTORY_LAGS = (60000, 45000, 30000, 15000)
SHARED_FIELDS = (
    "sample_id",
    "case_ids",
    "service_ids",
    "split_ids",
    "window_start_ms",
    "history_ids",
    "history_valid",
    "target_valid",
    "target_summary",
)
EXPORT_FIELDS = (*SHARED_FIELDS, "hidden_state", "numeric_prediction", "a0_prediction")
RATE_COUNTS = {
    "effective_window_coverage": ("paired_windows", "windows"),
    "effective_cell_coverage": ("available", "observed_cells"),
    "coverage_90": ("gp_interval_hits", "available"),
}
MATCHED_MEANS = (
    "gp_mse",
    "linear_mse",
    "gp_gate_mse",
    "linear_gate_mse",
    "const_mse",
    "a0_mse",
    "gp_minus_linear_mse",
    "gp_minus_const_gate_mse",
    "mean_interval_width",
    "linear_interval_width",
    "linear_coverage_90",
    "mean_gp_std",
    "mean_gate",
)


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _read_manifest(root: Path) -> tuple[dict, str]:
    raw = (root / "manifest.json").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if (root / "manifest.sha256").read_text(encoding="ascii").split() != [digest, "manifest.json"]:
        raise ValueError("Export manifest SHA256 sidecar mismatch")
    manifest = json.loads(raw)
    if (
        manifest["schema_version"] != "service-a0-m1-export-v1"
        or manifest["scope"] != "normal_fit_only"
        or manifest["seeds"] != list(SEEDS)
        or set(manifest["runs"]) != {str(seed) for seed in SEEDS}
    ):
        raise ValueError("Expected the Normal-fit-only A0 v1 export for all five frozen seeds")
    cases = manifest["normal_fit_cases"]
    if (
        manifest["prepared"]["manifest_sha256"] != PREPARED_SHA256
        or len(cases) != 4
        or not all(isinstance(case, str) and case.strip() for case in cases)
        or len(set(cases)) != 4
        or type(manifest["rows"]) is not int
        or manifest["rows"] < 4
        or manifest["window_ms"] != 15000
        or manifest["history_lags_ms"] != list(HISTORY_LAGS)
        or manifest["modality_order"] != list(MODALITIES)
        or manifest["modality_column_bounds"] != [0, 3, 8, 12]
        or len(manifest["feature_order"]) != 12
        or len(set(manifest["feature_order"])) != 12
    ):
        raise ValueError("Export prepared, window, or modality contract mismatch")
    if (
        not manifest["code_sha256"]
        or not all(_is_sha256(value) for value in manifest["code_sha256"].values())
        or manifest["runtime_sha256"] != content_hash(manifest["runtime"])
    ):
        raise ValueError("Invalid export code or runtime hash metadata")
    return manifest, digest


def _read_seed(root: Path, manifest: dict, seed: int) -> dict[str, np.ndarray]:
    record = manifest["runs"][str(seed)]
    artifact = record["artifact"]
    expected = f"A0-s{seed}.npz"
    if artifact["path"] != expected or not all(
        _is_sha256(value)
        for value in (record["checkpoint_sha256"], record["training"]["manifest_sha256"])
    ):
        raise ValueError(f"Invalid artifact or checkpoint binding for seed {seed}")
    path = root / expected
    if path.is_symlink():
        raise ValueError(f"Expected a local NPZ artifact for seed {seed}")
    with path.open("rb") as stream:
        if (
            path.stat().st_size != artifact["bytes"]
            or hashlib.file_digest(stream, "sha256").hexdigest() != artifact["sha256"]
        ):
            raise ValueError(f"Export artifact hash or size mismatch for seed {seed}")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as archive:
            if sorted(archive.files) != sorted(EXPORT_FIELDS):
                raise ValueError(f"Export NPZ fields differ for seed {seed}")
            return {field: archive[field] for field in EXPORT_FIELDS}


def _validate_arrays(arrays: dict[str, np.ndarray], manifest: dict) -> None:
    size = manifest["rows"]
    for name in ("sample_id", "case_ids", "service_ids", "split_ids"):
        column = arrays[name]
        if column.shape != (size,) or column.dtype.kind != "U" or np.any(column == ""):
            raise ValueError(f"Expected {name} to contain nonempty Unicode window identifiers")
    ids = arrays["sample_id"].tolist()
    if ids != sorted(set(ids)) or content_hash({"ids": ids}) != manifest["fit_ids_sha256"]:
        raise ValueError("Normal-fit sample ID order, uniqueness, or hash mismatch")
    if set(arrays["case_ids"]) != set(manifest["normal_fit_cases"]) or not np.all(
        arrays["split_ids"] == "fit"
    ):
        raise ValueError("NPZ must contain only and all four declared Normal fit Cases")
    timestamps = arrays["window_start_ms"]
    if timestamps.shape != (size,) or timestamps.dtype.kind not in "iu":
        raise ValueError("Expected integer window_start_ms")
    keys = list(zip(arrays["case_ids"], arrays["service_ids"], timestamps.tolist()))
    lookup = dict(zip(keys, ids))
    if len(lookup) != size:
        raise ValueError("Duplicate window key")
    history, history_valid = arrays["history_ids"], arrays["history_valid"]
    if (
        history.shape != (size, len(HISTORY_LAGS))
        or history.dtype.kind != "U"
        or history_valid.shape != history.shape
        or history_valid.dtype.kind != "b"
        or not np.array_equal(history_valid, history != "")
    ):
        raise ValueError("Invalid exported history padding or mask")
    for index, (case, service, timestamp) in enumerate(keys):
        for slot in reversed(range(len(HISTORY_LAGS))):
            contiguous = slot == len(HISTORY_LAGS) - 1 or history_valid[index, slot + 1]
            expected = lookup.get((case, service, timestamp - HISTORY_LAGS[slot]), "")
            if history[index, slot] != (expected if contiguous else ""):
                raise ValueError(f"Noncausal or misaligned history for {ids[index]}")
    if (
        content_hash(
            dict(zip(ids, [row[mask].tolist() for row, mask in zip(history, history_valid)]))
        )
        != manifest["fit_context_sha256"]
    ):
        raise ValueError("Normal-fit history hash mismatch")
    hidden = arrays["hidden_state"]
    if hidden.ndim != 2 or hidden.shape[0] != size or not hidden.shape[1]:
        raise ValueError("Invalid hidden_state shape")
    for name, shape in (
        ("hidden_state", hidden.shape),
        ("numeric_prediction", (size, 12)),
        ("a0_prediction", (size, 3)),
    ):
        array = arrays[name]
        if array.shape != shape or array.dtype.kind != "f" or not np.isfinite(array).all():
            raise ValueError(f"Expected finite floating-point {name} of shape {shape}")
    target, valid, a0 = arrays["target_summary"], arrays["target_valid"], arrays["a0_prediction"]
    if (
        target.shape != (size, 3)
        or target.dtype.kind != "f"
        or valid.shape != target.shape
        or valid.dtype.kind != "b"
        or not np.isfinite(target[valid]).all()
        or not np.isnan(target[~valid]).all()
        or np.any(a0[~valid] != 0)
    ):
        raise ValueError("Invalid target summaries or masked A0 placeholders")


def _missingness_status(value: float | None) -> str:
    if value is None:
        return "not_estimable"
    return "above_limit" if value >= gp.MISSINGNESS_R2_LIMIT else "below_limit"


def _pooled(rows: list[dict]) -> dict:
    counts = {
        key: sum(row[key] for row in rows)
        for key in ("paired_windows", "windows", "available", "observed_cells", "gp_interval_hits")
    }
    return {
        **counts,
        **{
            metric: counts[num] / counts[den] if counts[den] else None
            for metric, (num, den) in RATE_COUNTS.items()
        },
        **{
            key: (
                sum(row[key] * row["available"] for row in rows if row["available"])
                / counts["available"]
                if counts["available"]
                else None
            )
            for key in MATCHED_MEANS
        },
    }


def _across_seeds(rows: list[dict]) -> dict:
    summary = {}
    for metric in (*RATE_COUNTS, *MATCHED_MEANS):
        values = [row[metric] for row in rows if row[metric] is not None]
        summary[metric] = {
            "n_seeds": len(values),
            "mean": float(np.mean(values)) if values else None,
            "seed_sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
        }
    return summary


def _run_seed(arrays: dict[str, np.ndarray], cases: list[str]) -> dict:
    report = gp.run_gp_m1(
        hidden_state=arrays["hidden_state"],
        target_summary=arrays["target_summary"],
        target_valid=arrays["target_valid"],
        a0_prediction=arrays["a0_prediction"],
        service_ids=arrays["service_ids"],
        stable_ids=arrays["sample_id"],
        case_ids=arrays["case_ids"],
        normal_fit_cases=cases,
        history_available=arrays["history_valid"][:, -1],
    )
    if [fold["held_out_case"] for fold in report["folds"]] != sorted(cases):
        raise ValueError("GP M1 did not return four complete held-out folds")
    for fold in report["folds"]:
        fold["missingness"]["status"] = _missingness_status(fold["missingness"]["r2"])
        fold["modalities"] = dict(zip(MODALITIES, fold["modalities"]))
        for row in (fold["overall"], *fold["strata"].values(), *fold["modalities"].values()):
            row["gp_minus_linear_mse"] = (
                row["gp_mse"] - row["linear_mse"] if row["available"] else None
            )
    report["gate"]["missingness_status"] = _missingness_status(
        report["gate"]["pooled_missingness_r2"]
    )
    report["pooled_folds"] = _pooled([fold["overall"] for fold in report["folds"]])
    return report


def _write_json(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def run(export_dir: Path, output_dir: Path) -> dict:
    root, output = export_dir.resolve(), output_dir.resolve()
    if output.exists():
        raise FileExistsError(f"M1 output already exists: {output}")
    manifest, manifest_hash = _read_manifest(root)
    inputs = [
        root,
        Path(manifest["prepared"]["path"]).resolve(),
        Path(manifest["m3_lock"]["path"]).resolve(),
    ]
    if any(output == path or path in output.parents for path in inputs):
        raise ValueError("M1 output cannot be inside an input run")

    bundles = {}
    for seed in SEEDS:
        arrays = _read_seed(root, manifest, seed)
        _validate_arrays(arrays, manifest)
        baseline = bundles.get(SEEDS[0])
        if baseline is not None and any(
            not np.array_equal(
                arrays[field], baseline[field], equal_nan=(field == "target_summary")
            )
            for field in SHARED_FIELDS
        ):
            raise ValueError(
                f"Normal-fit identity, history, or targets differ across seeds: {seed}"
            )
        bundles[seed] = arrays

    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    cases = sorted(manifest["normal_fit_cases"])
    runtime = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
    }
    provenance = {
        "export": {"path": str(root), "manifest_sha256": manifest_hash},
        "prepared": manifest["prepared"],
        "fit_ids_sha256": manifest["fit_ids_sha256"],
        "fit_context_sha256": manifest["fit_context_sha256"],
        "runtime": runtime,
        "runtime_sha256": content_hash(runtime),
        "code_sha256": {
            source.name: _digest(source) for source in (Path(__file__), Path(gp.__file__))
        },
    }
    seed_reports, seed_summary = {}, {}
    for seed, arrays in bundles.items():
        LOGGER.info("B-GP M1 seed %d: running four Normal-fit held-out folds", seed)
        report = _run_seed(arrays, cases)
        filename = f"seed-{seed}.json"
        binding = manifest["runs"][str(seed)]
        _write_json(
            output / filename, {**report, "seed": seed, "input": binding, "provenance": provenance}
        )
        seed_reports[seed] = report
        seed_summary[seed] = {
            "gate": report["gate"],
            "pooled_folds": report["pooled_folds"],
            "report": {"path": filename, "sha256": _digest(output / filename)},
            "input": binding,
        }
        LOGGER.info("B-GP M1 seed %d: %s", seed, report["gate"]["status"])

    passed = [seed for seed in SEEDS if seed_summary[seed]["gate"]["status"] == "pass"]
    result = {
        "schema_version": "service-b-gp-m1-v1",
        "scope": "supporter_layer_leave_one_normal_fit_case_out",
        "limitation": "Frozen A0 may have seen the held-out Case; this is not end-to-end held-out validation.",
        "decision_rule": "M0 gate separately per seed; all five seeds must pass for route admission.",
        "missingness_rule": "Null R² is not estimable and does not establish absence of confounding.",
        "aggregation": "Within seed: pool matched counts/cells. Across seeds: equal-weight mean and sample SD.",
        "gate": {
            "status": "pass" if passed == list(SEEDS) else "stop",
            "passed_seeds": passed,
            "failed_seeds": [seed for seed in SEEDS if seed not in passed],
        },
        "normal_fit_cases": cases,
        "config": seed_reports[SEEDS[0]]["config"],
        "provenance": provenance,
        "seeds": seed_summary,
        "across_seeds": _across_seeds([record["pooled_folds"] for record in seed_summary.values()]),
        "by_held_out_case": {
            case: _across_seeds(
                [report["folds"][index]["overall"] for report in seed_reports.values()]
            )
            for index, case in enumerate(cases)
        },
    }
    _write_json(output / "summary.json", result)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-dir", required=True, type=Path)
    parser.add_argument("--output-dir", "--output", required=True, type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        result = run(args.export_dir, args.output_dir)
    except (OSError, KeyError, TypeError, ValueError, np.linalg.LinAlgError):
        LOGGER.exception("B-GP M1 failed; no completed summary was published")
        return 1
    LOGGER.info("B-GP M1 finished: %s (%s)", result["gate"]["status"], args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
