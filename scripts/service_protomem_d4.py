"""T2 / D4 diagnostic for H0 (read-only): do missed positives have more in-injection context?

Frozen rule (spec 6.1, plan T2): difference = miss_rate(c>=2) - miss_rate(c<=1) on E1 positives
at the run's own outer-Normal q99 threshold; case-block bootstrap (2000 draws, seed 0);
H0 holds iff difference > 0 and the 95% CI lower bound > 0.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
from pathlib import Path
from typing import Collection, Mapping, Sequence

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)

PRIMARY_QUANTILE = "0.99"
CONTEXT_WINDOWS = 4
WINDOW_MS = 15_000
HIGH_MIN_C = 2
N_BOOT = 2000
BOOT_SEED = 0
N_HI, MISS_HI, N_LO, MISS_LO = range(4)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def injection_context_counts(
    frame: pd.DataFrame,
    bounds: Mapping[str, tuple[int, int]],
    context_windows: int = CONTEXT_WINDOWS,
    step_ms: int = WINDOW_MS,
    context_keys: Collection[tuple[str, str, int]] | None = None,
) -> np.ndarray:
    """c = number of context windows whose start is in [inject_start, inject_end).

    The context is rebuilt exactly like ``temporal_inputs`` (src/service/modeling/temporal.py
    lines 102-114): lag 1..context_windows within the same case/service at start - lag*step,
    stopping at the first missing lag so older windows are never used across a gap.

    ``context_keys`` is the set of (case, service, window_start) the model can see as history.
    The model looks up every prepared test window, while scores.parquet only holds windows in
    the evaluation lists, so deriving existence from the scored frame truncates chains and
    underestimates c. When omitted, existence falls back to the frame itself.
    """
    keys = list(zip(frame.case_id, frame.canonical_service_id, frame.window_start_ms.astype(int)))
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate case/service/window_start keys")
    if context_keys is None:
        present = set(keys)
    else:
        present = set(context_keys)
        uncovered = set(keys) - present
        if uncovered:
            raise ValueError(f"{len(uncovered)} frame windows not in context_keys")
    counts = np.zeros(len(keys), dtype=int)
    for index, (case, service, start) in enumerate(keys):
        inject_start, inject_end = bounds[case]
        for lag in range(1, context_windows + 1):
            previous = start - lag * step_ms
            if (case, service, previous) not in present:
                break
            counts[index] += int(inject_start <= previous < inject_end)
    return counts


def missed(scores: pd.Series, threshold: float) -> pd.Series:
    # 与评价管线一致：strict_greater 才报警，因此 score <= 阈值即漏报。
    return ~(scores > threshold)


def case_tensor(frames: Sequence[pd.DataFrame], cases: Sequence[str]) -> np.ndarray:
    """(seed, case, [n_hi, miss_hi, n_lo, miss_lo]) from frames with case_id/high/miss."""
    tensor = np.zeros((len(frames), len(cases), 4))
    for seed_index, frame in enumerate(frames):
        for case_index, case in enumerate(cases):
            rows = frame[frame.case_id == case]
            high, miss = rows.high.to_numpy(bool), rows.miss.to_numpy(bool)
            tensor[seed_index, case_index] = [
                high.sum(),
                (high & miss).sum(),
                (~high).sum(),
                (~high & miss).sum(),
            ]
    return tensor


def _mean_seed_rates(sums: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """sums[..., seed, 4] -> per-seed hi/lo rates (NaN if a group is empty)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        hi = sums[..., MISS_HI] / sums[..., N_HI]
        lo = sums[..., MISS_LO] / sums[..., N_LO]
    return hi, lo, np.isfinite(hi).all(-1) & np.isfinite(lo).all(-1)


def bootstrap_difference(
    tensor: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED, return_draws: bool = False
) -> dict:
    """Case-block bootstrap of mean-over-seeds(hi rate) - mean-over-seeds(lo rate).

    Each draw resamples case indices with replacement, shared across seeds. Draws in which any
    seed has an empty group are discarded (and counted) instead of being imputed.
    """
    n_seeds, n_cases, _ = tensor.shape
    hi, lo, ok = _mean_seed_rates(tensor.sum(1))
    if not ok:
        raise ValueError("empty group in a seed: point estimate undefined")
    rng = np.random.default_rng(seed)
    draws_idx = rng.integers(0, n_cases, size=(n_boot, n_cases))
    sums = tensor[:, draws_idx].sum(2).transpose(1, 0, 2)  # (boot, seed, 4)
    boot_hi, boot_lo, valid = _mean_seed_rates(sums)
    diffs = (boot_hi.mean(1) - boot_lo.mean(1))[valid]
    if not len(diffs):
        raise ValueError("all bootstrap draws discarded")
    low, high = np.percentile(diffs, [2.5, 97.5])
    result = dict(
        rate_hi_mean=float(hi.mean()),
        rate_lo_mean=float(lo.mean()),
        difference=float(hi.mean() - lo.mean()),
        ci_low=float(low),
        ci_high=float(high),
        n_boot=int(n_boot),
        n_valid=int(valid.sum()),
        n_discarded=int(n_boot - valid.sum()),
        boot_seed=int(seed),
    )
    if return_draws:
        result["draws"] = diffs
    return result


def h0_holds(difference: float, ci_low: float) -> bool:
    return bool(difference > 0 and ci_low > 0)


def load_context_keys(path: Path, expected_sha256: str) -> set[tuple[str, str, int]]:
    """Test-split windows the model can see as history, from the prepared splits table."""
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(f"{path}: SHA256 {actual} != expected {expected_sha256}")
    splits = pd.read_parquet(
        path, columns=["case_id", "canonical_service_id", "window_start_ms", "split"]
    )
    keys = list(
        zip(splits.case_id, splits.canonical_service_id, splits.window_start_ms.astype(int))
    )
    if len(set(keys)) != len(keys):
        raise ValueError(f"{path}: duplicate case/service/window_start keys in splits")
    is_test = (splits.split == "test").to_numpy()
    return {key for key, keep in zip(keys, is_test) if keep}


def load_bounds(data_root: Path, cases: Sequence[str]) -> tuple[dict, dict]:
    bounds, meta = {}, {}
    for case in cases:
        path = data_root / case / "trace_data" / "case_metadata.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["case_id"] != case:
            raise ValueError(f"case_id mismatch in {path}")
        if data.get("is_anomaly_case"):
            bounds[case] = (int(data["inject_start_ms"]), int(data["inject_end_ms"]))
        else:
            bounds[case] = (0, 0)
        meta[case] = dict(
            anomaly_type=data.get("anomaly_type"),
            is_anomaly_case=bool(data.get("is_anomaly_case")),
            inject_start_ms=data.get("inject_start_ms"),
            inject_end_ms=data.get("inject_end_ms"),
            metadata_sha256=sha256_file(path),
        )
    return bounds, meta


def load_run(run_dir: Path) -> dict:
    """Read one A0 run's artifacts and verify them against the run's own manifest and report."""
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    status = json.loads((run_dir / "status.json").read_text(encoding="utf-8"))
    report = json.loads((run_dir / "report.json").read_text(encoding="utf-8"))
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    if status["status"] != "success" or status["run_id"] != run_dir.name:
        raise ValueError(f"{run_dir}: run did not finish successfully or run_id mismatch")
    hashes = {}
    for name, relative in dict(
        scores="scores.parquet", thresholds="thresholds.json", report="report.json"
    ).items():
        hashes[name] = sha256_file(run_dir / relative)
    declared = manifest["artifacts"]
    for name, key in dict(scores="scores", thresholds="thresholds").items():
        if declared[key]["sha256"] != hashes[name]:
            raise ValueError(f"{run_dir}: {name} SHA256 differs from manifest")
    if report["score_scope"] != "test":
        raise ValueError(f"{run_dir}: report score_scope is not test")
    threshold_report = report["thresholds"]["thresholds"][PRIMARY_QUANTILE]
    threshold_file = json.loads((run_dir / "thresholds.json").read_text(encoding="utf-8"))
    threshold = threshold_file["thresholds"][PRIMARY_QUANTILE]
    if threshold != threshold_report:
        raise ValueError(f"{run_dir}: threshold differs between report and thresholds.json")
    if threshold_file["comparison"] != "strict_greater":
        raise ValueError(f"{run_dir}: unexpected threshold comparison")
    scores = pd.read_parquet(run_dir / "scores.parquet")
    return dict(
        run_id=status["run_id"],
        seed=int(config["training"]["seed"]),
        method=config["method"],
        status=status,
        manifest=manifest,
        report=report,
        scores=scores,
        threshold=float(threshold),
        hashes=hashes,
        calibration_count=int(threshold_file["count"]),
    )


def positives_frame(
    run: dict,
    bounds: Mapping[str, tuple[int, int]],
    context_keys: Collection[tuple[str, str, int]],
) -> pd.DataFrame:
    """E1 main-set positives with c, miss flag; validated against the report's own counts."""
    main = run["report"]["main"]
    scores = run["scores"]
    pos_ids: dict[str, str] = {}
    for case, entry in main["by_case"].items():
        counts = entry["classification"][PRIMARY_QUANTILE]
        if counts["positive_count"] and counts["negative_count"]:
            raise ValueError(f"mixed-label case {case}")
        if counts["positive_count"]:
            pos_ids.update({sample_id: case for sample_id in entry["sample_ids"]})
    if len(pos_ids) != main["classification"][PRIMARY_QUANTILE]["positive_count"]:
        raise ValueError("positive sample count differs from report")
    positives = scores[scores.sample_id.isin(pos_ids)].copy()
    if len(positives) != len(pos_ids):
        raise ValueError("positive windows missing from scores")
    # scores.parquet 可能含 report 主集之外的 case（它们没有 bounds），
    # 必须先筛出主集 positives 再算 c，否则 bounds[case] 会 KeyError，
    # 而放宽 bounds 又会让冻结规则之外的 case 悄悄进入分析。
    positives = positives.assign(
        c=injection_context_counts(positives, bounds, context_keys=context_keys),
        miss=missed(positives.score, run["threshold"]),
    )
    if (positives.case_id != positives.sample_id.map(pos_ids)).any():
        raise ValueError("positive case mismatch between report and scores")
    positives["high"] = positives.c >= HIGH_MIN_C
    reported_fn = main["classification"][PRIMARY_QUANTILE]["fn"]
    if int(positives.miss.sum()) != reported_fn:
        raise ValueError(
            f"recomputed misses {int(positives.miss.sum())} != report fn {reported_fn}"
        )
    return positives


def summarize(
    run_dirs: Mapping[int, Path],
    data_root: Path,
    context_keys: Collection[tuple[str, str, int]],
) -> dict:
    runs = {seed: load_run(path) for seed, path in sorted(run_dirs.items())}
    for seed, run in runs.items():
        if run["seed"] != seed or run["method"] != "gru":
            raise ValueError(f"run {run['run_id']}: expected gru seed {seed}")
    case_ids = sorted({case for run in runs.values() for case in run["report"]["main"]["by_case"]})
    bounds, meta = load_bounds(data_root, case_ids)
    frames = {seed: positives_frame(run, bounds, context_keys) for seed, run in runs.items()}
    cases = sorted({case for frame in frames.values() for case in frame.case_id})
    tensor = case_tensor([frames[seed] for seed in sorted(frames)], cases)
    boot = bootstrap_difference(tensor)

    per_seed = {}
    for index, seed in enumerate(sorted(frames)):
        frame, run = frames[seed], runs[seed]
        t = tensor[index].sum(0)
        per_seed[str(seed)] = dict(
            run_id=run["run_id"],
            git_commit=run["manifest"]["provenance"]["environment"]["git_commit"],
            scores_sha256=run["hashes"]["scores"],
            thresholds_sha256=run["hashes"]["thresholds"],
            report_sha256=run["hashes"]["report"],
            q99_threshold=run["threshold"],
            calibration_windows=run["calibration_count"],
            positives=int(len(frame)),
            misses=int(frame.miss.sum()),
            high=dict(n=int(t[N_HI]), miss=int(t[MISS_HI]), rate=float(t[MISS_HI] / t[N_HI])),
            low=dict(n=int(t[N_LO]), miss=int(t[MISS_LO]), rate=float(t[MISS_LO] / t[N_LO])),
            by_c={
                str(c): dict(n=int((frame.c == c).sum()), miss=int(frame[frame.c == c].miss.sum()))
                for c in range(CONTEXT_WINDOWS + 1)
            },
        )
        per_seed[str(seed)]["difference"] = (
            per_seed[str(seed)]["high"]["rate"] - per_seed[str(seed)]["low"]["rate"]
        )
    by_case = {}
    for case_index, case in enumerate(cases):
        by_case[case] = dict(
            anomaly_type=meta[case]["anomaly_type"],
            inject_start_ms=meta[case]["inject_start_ms"],
            inject_end_ms=meta[case]["inject_end_ms"],
            per_seed={
                str(seed): dict(
                    n_high=int(tensor[i, case_index, N_HI]),
                    miss_high=int(tensor[i, case_index, MISS_HI]),
                    n_low=int(tensor[i, case_index, N_LO]),
                    miss_low=int(tensor[i, case_index, MISS_LO]),
                )
                for i, seed in enumerate(sorted(frames))
            },
        )
    boot.pop("draws", None)
    return dict(
        rule=dict(
            high_group="c>=2",
            low_group="c<=1",
            difference="miss_rate(high) - miss_rate(low), mean over seeds of per-seed rates",
            bootstrap="resample cases with replacement, shared across seeds",
            n_boot=N_BOOT,
            boot_seed=BOOT_SEED,
            ci="percentile 2.5/97.5",
            h0_holds_if="difference > 0 and ci_low > 0",
            threshold="each run's own outer-Normal calibration q99 (strict_greater alarm)",
            context_windows=CONTEXT_WINDOWS,
            window_ms=WINDOW_MS,
            note="E1 has been viewed repeatedly; motivation evidence, not validation",
        ),
        seeds=per_seed,
        cases=cases,
        by_case=by_case,
        pooled=boot,
        h0_holds=h0_holds(boot["difference"], boot["ci_low"]),
        case_metadata_sha256={case: meta[case]["metadata_sha256"] for case in case_ids},
    )


def _parse_runs(items: Sequence[str]) -> dict[int, Path]:
    runs = {}
    for item in items:
        seed, _, path = item.partition("=")
        if not path:
            raise argparse.ArgumentTypeError(f"--run expects SEED=DIR, got {item!r}")
        runs[int(seed)] = Path(path)
    return runs


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True, metavar="SEED=DIR")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--splits-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.output.exists():
        LOGGER.error("refusing to overwrite %s", args.output)
        return 2
    try:
        context_keys = load_context_keys(args.splits, args.splits_sha256)
        summary = summarize(_parse_runs(args.run), args.data_root, context_keys)
    except (OSError, KeyError, ValueError) as error:
        LOGGER.error("D4 diagnosis failed: %r", error)
        return 1
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    LOGGER.info("pooled %s", json.dumps(summary["pooled"], sort_keys=True))
    LOGGER.info("H0 holds: %s", summary["h0_holds"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
