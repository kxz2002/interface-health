"""T2 signal checks S3/S4 and frozen neighbour files for the GAF/GPG prior-module study.

Only fit-Normal and calibration-Normal windows of selected17 are read. Neighbour selection uses
fit-Normal windows alone; no fault window, label or detection metric is touched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

LOGGER = logging.getLogger(__name__)

STEP_MS = 15000
N_PATTERNS = 8
SEEDS = (1, 2, 42)
A0_RUN_TEMPLATE = "temporal-multiseed-a7e7794-gru-seed{seed}-20261023-a"
MASKS_DEFAULT = (
    "outputs/service/preparation-exploratory-20261020-task4/tt/eligibility_masks.parquet"
)
SUMMARY_DEFAULT = "docs/research/service-prior-module-20261207/t2_summary.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _encode(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def write_frozen_json(path: Path, payload: Any) -> None:
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.write_text(_encode(payload), encoding="utf-8")


def ensure_frozen_json(path: Path, payload: Any) -> None:
    """Write once; a rerun may only reproduce the identical bytes."""
    path = Path(path)
    if not path.exists():
        write_frozen_json(path, payload)
        return
    if path.read_text(encoding="utf-8") != _encode(payload):
        raise ValueError(f"Existing frozen file differs from regenerated content: {path}")


def availability_pattern_codes(masks: pd.DataFrame) -> np.ndarray:
    """resource*4 + execution*2 + log, the same 8-state code as availability.py."""
    needed = {"resource_valid", "execution_quality_status", "log_quality_status"}
    if not needed <= set(masks.columns):
        raise ValueError(f"Eligibility masks lack columns: {sorted(needed - set(masks.columns))}")
    return (
        masks.resource_valid.to_numpy(bool).astype(int) * 4
        + (masks.execution_quality_status == "OBSERVED").to_numpy(int) * 2
        + (masks.log_quality_status == "OBSERVED").to_numpy(int)
    )


def mutual_information(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=int)
    y = np.asarray(y, dtype=int)
    if x.shape != y.shape or x.ndim != 1:
        raise ValueError("Mutual information requires one-dimensional arrays of equal length")
    if not len(x):
        raise ValueError("Mutual information requires at least one window")
    joint = np.bincount(x * N_PATTERNS + y, minlength=N_PATTERNS**2).reshape(N_PATTERNS, -1)
    joint = joint / joint.sum()
    px = joint.sum(1, keepdims=True)
    py = joint.sum(0, keepdims=True)
    nonzero = joint > 0
    return float((joint[nonzero] * np.log(joint[nonzero] / (px @ py)[nonzero])).sum())


def _fit_rows(table: pd.DataFrame, fit_ids: Iterable[str]) -> pd.DataFrame:
    fit = table[table.sample_id.isin(set(fit_ids))]
    if fit.duplicated(["run_id", "canonical_service_id", "window_start_ms"]).any():
        raise ValueError("Duplicate run/service/window key among fit windows")
    return fit


def common_window_counts(table: pd.DataFrame, fit_ids: Iterable[str]) -> pd.DataFrame:
    fit = _fit_rows(table, fit_ids)
    grid = pd.crosstab([fit.run_id, fit.window_start_ms], fit.canonical_service_id)
    presence = (grid.to_numpy() > 0).astype(np.int64)
    services = list(grid.columns)
    return pd.DataFrame(presence.T @ presence, index=services, columns=services)


def _eligible_candidates(
    counts: pd.DataFrame, target: str, min_common: int
) -> list[tuple[str, int]]:
    return [
        (candidate, int(counts.loc[target, candidate]))
        for candidate in counts.columns
        if candidate != target and counts.loc[target, candidate] >= min_common
    ]


def _wide_patterns(table: pd.DataFrame, fit_ids: Iterable[str]) -> pd.DataFrame:
    fit = _fit_rows(table, fit_ids)
    return fit.pivot(
        index=["run_id", "window_start_ms"], columns="canonical_service_id", values="pattern"
    )


def select_neighbors(
    table: pd.DataFrame,
    fit_ids: Iterable[str],
    targets: Sequence[str] | None = None,
    m: int = 3,
    min_common: int = 200,
) -> dict[str, list[dict[str, Any]]]:
    wide = _wide_patterns(table, fit_ids)
    counts = common_window_counts(table, fit_ids)
    chosen: dict[str, list[dict[str, Any]]] = {}
    for target in sorted(targets if targets is not None else counts.index):
        scored = []
        for candidate, common in _eligible_candidates(counts, target, min_common):
            pair = wide[[target, candidate]].dropna()
            scored.append(
                dict(
                    service=candidate,
                    mutual_information=mutual_information(
                        pair[target].to_numpy(int), pair[candidate].to_numpy(int)
                    ),
                    common_windows=common,
                )
            )
        if len(scored) < m:
            raise ValueError(
                f"Target {target}: only {len(scored)} candidates reach "
                f"{min_common} common fit windows, need {m}"
            )
        # 12 位取整让数值上并列的互信息落入「服务 ID 字典序」规则，而不是由浮点噪声决定。
        scored.sort(key=lambda item: (-round(item["mutual_information"], 12), item["service"]))
        chosen[target] = scored[:m]
    return chosen


def select_random_neighbors(
    table: pd.DataFrame,
    fit_ids: Iterable[str],
    targets: Sequence[str] | None = None,
    m: int = 3,
    min_common: int = 200,
    seed: int = 0,
) -> dict[str, list[dict[str, Any]]]:
    counts = common_window_counts(table, fit_ids)
    chosen: dict[str, list[dict[str, Any]]] = {}
    for target in sorted(targets if targets is not None else counts.index):
        pool = sorted(_eligible_candidates(counts, target, min_common))
        if len(pool) < m:
            raise ValueError(
                f"Target {target}: only {len(pool)} candidates reach "
                f"{min_common} common fit windows, need {m}"
            )
        # 每个目标独立播种，使结果不依赖 targets 的传入范围或顺序。
        rng = np.random.default_rng([seed, zlib.crc32(target.encode())])
        picked = sorted(rng.choice(len(pool), size=m, replace=False).tolist())
        chosen[target] = [dict(service=pool[i][0], common_windows=pool[i][1]) for i in picked]
    return chosen


def neighbor_context(
    part: pd.DataFrame,
    neighbors: dict[str, Sequence[str]],
    mode: str,
    granularity: str,
) -> pd.DataFrame:
    if mode not in {"history", "same_window"}:
        raise ValueError(f"Unsupported neighbour mode: {mode}")
    if granularity not in {"full", "coarse"}:
        raise ValueError(f"Unsupported context granularity: {granularity}")
    lag = STEP_MS if mode == "history" else 0
    lookup = {
        (row.run_id, row.canonical_service_id, int(row.window_start_ms)): int(row.pattern)
        for row in part.itertuples()
    }
    base = N_PATTERNS + 1 if granularity == "full" else 3
    rows = part[part.canonical_service_id.isin(set(neighbors))].copy()
    codes = []
    for row in rows.itertuples():
        code = 0
        for service in neighbors[row.canonical_service_id]:
            pattern = lookup.get((row.run_id, service, int(row.window_start_ms) - lag))
            if granularity == "full":
                level = N_PATTERNS if pattern is None else pattern
            else:
                level = 0 if pattern is None else (2 if pattern == N_PATTERNS - 1 else 1)
            code = code * base + level
        codes.append(code)
    rows["context"] = codes
    return rows.reset_index(drop=True)


def conditional_log_losses(
    fit: pd.DataFrame, evaluation: pd.DataFrame, kappa: float
) -> pd.DataFrame:
    """Pattern log loss of a per-service Laplace prior vs the same prior refined by context.

    The refined model shrinks toward the Laplace prior with strength kappa, so an unseen
    context reproduces the prior exactly instead of getting an arbitrary probability.
    """
    prior_counts: dict[str, np.ndarray] = {}
    context_counts: dict[tuple[str, int], np.ndarray] = {}
    for service, pattern, context in zip(fit.service, fit.pattern, fit.context):
        prior_counts.setdefault(service, np.zeros(N_PATTERNS))[pattern] += 1
        context_counts.setdefault((service, int(context)), np.zeros(N_PATTERNS))[pattern] += 1
    loss_prior, loss_neighbors = [], []
    for service, pattern, context in zip(
        evaluation.service, evaluation.pattern, evaluation.context
    ):
        if service not in prior_counts:
            raise ValueError(f"Service {service} has no fit windows")
        counts = prior_counts[service]
        prior = (counts + 1.0) / (counts.sum() + N_PATTERNS)
        refined_counts = context_counts.get((service, int(context)), np.zeros(N_PATTERNS))
        refined = (refined_counts + kappa * prior) / (refined_counts.sum() + kappa)
        loss_prior.append(-np.log(prior[pattern]))
        loss_neighbors.append(-np.log(refined[pattern]))
    result = evaluation.copy()
    result["loss_prior"] = loss_prior
    result["loss_neighbors"] = loss_neighbors
    return result


def block_bootstrap_ci(
    values: np.ndarray, blocks: np.ndarray, n_boot: int = 2000, seed: int = 0
) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    blocks = np.asarray(blocks)
    if values.shape != blocks.shape or not len(values):
        raise ValueError("Bootstrap values and blocks must be nonempty and aligned")
    labels = np.unique(blocks)
    sums = np.asarray([values[blocks == label].sum() for label in labels])
    sizes = np.asarray([(blocks == label).sum() for label in labels])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(labels), size=(n_boot, len(labels)))
    means = sums[draws].sum(1) / sizes[draws].sum(1)
    low, high = np.percentile(means, [2.5, 97.5])
    return dict(
        mean=float(values.mean()),
        ci_low=float(low),
        ci_high=float(high),
        n_blocks=int(len(labels)),
        n_boot=int(n_boot),
    )


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[index]))
        adjusted[index] = running
    return adjusted.tolist()


def within_stratum_permutation_test(
    values: np.ndarray,
    groups: np.ndarray,
    strata: np.ndarray,
    n_perm: int = 2000,
    seed: int = 0,
    min_group: int = 30,
) -> dict[str, Any]:
    """Do group means differ after removing each stratum's own mean?

    Group labels are shuffled within a service, so services with different residual scales or
    different pattern mixes cannot masquerade as a pattern effect.
    """
    values = np.asarray(values, dtype=float)
    groups = np.asarray(groups)
    strata = np.asarray(strata)
    if not (values.shape == groups.shape == strata.shape) or values.ndim != 1:
        raise ValueError("Permutation inputs must be aligned one-dimensional arrays")
    labels, sizes = np.unique(groups, return_counts=True)
    skipped = {str(int(g)): int(n) for g, n in zip(labels, sizes) if n < min_group}
    keep = ~np.isin(groups, [int(g) for g in skipped])
    values, groups, strata = values[keep], groups[keep], strata[keep]
    labels, sizes = np.unique(groups, return_counts=True)
    result: dict[str, Any] = dict(
        n=int(len(values)), n_perm=int(n_perm), min_group=int(min_group), skipped_groups=skipped
    )
    if len(labels) < 2:
        return dict(
            result,
            p_value=None,
            statistic=None,
            eta_squared=None,
            groups=[],
            reason="fewer than two groups reach min_group",
        )
    codes = np.searchsorted(labels, groups)
    deviation = values.copy()
    stratum_index = []
    for stratum in np.unique(strata):
        index = np.flatnonzero(strata == stratum)
        deviation[index] -= deviation[index].mean()
        stratum_index.append(index)

    def group_means(assigned: np.ndarray) -> np.ndarray:
        return np.bincount(assigned, weights=deviation, minlength=len(labels)) / sizes

    observed = group_means(codes)
    statistic = float((sizes * observed**2).sum())
    rng = np.random.default_rng(seed)
    at_least_stat = 0
    at_least_group = np.zeros(len(labels), dtype=int)
    # 相对容差：置换前后统计量是同一批浮点数的不同求和顺序，比较需容忍舍入但不能依赖量纲。
    for _ in range(n_perm):
        shuffled = codes.copy()
        for index in stratum_index:
            shuffled[index] = rng.permutation(codes[index])
        means = group_means(shuffled)
        at_least_stat += (sizes * means**2).sum() >= statistic * (1 - 1e-9)
        at_least_group += np.abs(means) >= np.abs(observed) * (1 - 1e-9)
    total = float((deviation**2).sum())
    result.update(
        p_value=float((1 + at_least_stat) / (1 + n_perm)),
        statistic=statistic,
        eta_squared=float(statistic / total) if total > 0 else 0.0,
        groups=[
            dict(
                group=int(label),
                n=int(size),
                mean=float(values[codes == i].mean()),
                mean_deviation=float(observed[i]),
                p_value=float((1 + at_least_group[i]) / (1 + n_perm)),
            )
            for i, (label, size) in enumerate(zip(labels, sizes))
        ],
    )
    return result


def squared_residuals(model, inputs: dict, ids: Iterable[str]):
    import torch

    ids = sorted(ids)
    lookup = {sample_id: index for index, sample_id in enumerate(inputs["ids"])}
    indices = [lookup[sample_id] for sample_id in ids]
    device = next(model.parameters()).device
    chunks = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(indices), 256):
            selected = indices[start : start + 256]
            prediction, _ = model(
                torch.as_tensor(inputs["context"][selected], device=device),
                torch.as_tensor(inputs["prior_logits"][selected], device=device),
            )
            chunks.append(prediction.cpu().numpy())
    prediction = np.concatenate(chunks)
    observed = inputs["observed"][indices]
    errors = np.where(observed, (prediction - inputs["values"][indices]) ** 2, 0.0)
    value_loss = errors.sum(1) / np.maximum(observed.sum(1), 1)
    services = inputs["identity"].set_index("sample_id").loc[ids, "canonical_service_id"]
    return errors, observed, value_loss, services.astype(str).to_numpy()


def _git_head() -> str:
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()


def _load_run_inputs(a0_root: Path, seeds: Sequence[int]) -> dict[int, dict[str, Any]]:
    runs = {}
    for seed in seeds:
        run = a0_root / A0_RUN_TEMPLATE.format(seed=seed) / "run"
        runs[seed] = dict(
            run=run,
            fit_ids=json.loads((run / "fit_ids.json").read_text()),
            calibration=pd.read_parquet(
                run / "calibration_scores.parquet",
                columns=["sample_id", "case_id", "canonical_service_id", "value_loss"],
            ),
            fit_sha256=sha256_file(run / "fit_ids.json"),
            model_sha256=sha256_file(run / "model.pt"),
        )
    first = runs[seeds[0]]
    for seed in seeds[1:]:
        other = runs[seed]
        same_calibration = set(other["calibration"].sample_id) == set(
            first["calibration"].sample_id
        )
        if other["fit_sha256"] != first["fit_sha256"] or not same_calibration:
            raise ValueError(f"Seed {seed} fit/calibration membership differs from seed {seeds[0]}")
    return runs


def _block_ids(frame: pd.DataFrame, block_windows: int) -> np.ndarray:
    start = frame.window_start_ms.min()
    return ((frame.window_start_ms - start) // (block_windows * STEP_MS)).to_numpy()


def _diff_summary(frame: pd.DataFrame) -> dict[str, float]:
    return dict(
        n=int(len(frame)),
        mean_loss_prior=float(frame.loss_prior.mean()),
        mean_loss_neighbors=float(frame.loss_neighbors.mean()),
        mean_diff=float((frame.loss_prior - frame.loss_neighbors).mean()),
    )


def run_s4(
    table: pd.DataFrame,
    fit_ids: set[str],
    calibration_ids: set[str],
    neighbors: dict[str, list[str]],
    kappa: float,
    block_windows: int,
    n_boot: int,
) -> dict[str, Any]:
    fit_part = table[table.sample_id.isin(fit_ids)]
    calibration_cases = set(table[table.sample_id.isin(calibration_ids)].run_id)
    if len(calibration_cases) != 1:
        raise ValueError(f"Expected one calibration Case, got {sorted(calibration_cases)}")
    calibration_part = table[table.run_id.isin(calibration_cases)]
    out: dict[str, Any] = {}
    for mode in ("history", "same_window"):
        for granularity in ("full", "coarse"):
            fit_frame = neighbor_context(fit_part, neighbors, mode, granularity).rename(
                columns={"canonical_service_id": "service"}
            )
            cal_frame = neighbor_context(calibration_part, neighbors, mode, granularity).rename(
                columns={"canonical_service_id": "service"}
            )
            cal_frame = cal_frame[cal_frame.sample_id.isin(calibration_ids)]
            calibration = conditional_log_losses(fit_frame, cal_frame, kappa)
            diff = (calibration.loss_prior - calibration.loss_neighbors).to_numpy()
            held_out, folds = [], []
            for case in sorted(fit_frame.run_id.unique()):
                result = conditional_log_losses(
                    fit_frame[fit_frame.run_id != case], fit_frame[fit_frame.run_id == case], kappa
                )
                held_out.append(result)
                folds.append(dict(case=case, **_diff_summary(result)))
            entry = dict(
                calibration=dict(
                    **_diff_summary(calibration),
                    bootstrap=block_bootstrap_ci(
                        diff, _block_ids(calibration, block_windows), n_boot, seed=0
                    ),
                ),
                fit_in_sample=_diff_summary(conditional_log_losses(fit_frame, fit_frame, kappa)),
                fit_leave_one_case_out=dict(pooled=_diff_summary(pd.concat(held_out)), folds=folds),
                n_context_values_fit=int(fit_frame.context.nunique()),
                unseen_context_share_calibration=float(
                    (~cal_frame.context.isin(set(fit_frame.context))).mean()
                ),
            )
            if (mode, granularity) == ("history", "full"):
                entry["per_service_calibration"] = {
                    service: _diff_summary(group)
                    for service, group in calibration.groupby("service")
                }
            out[f"{mode}/{granularity}"] = entry
    return out


def verify_artifacts(root: Path, manifest: dict, prefix: str) -> list[str]:
    """Hash-check every manifest artifact under `prefix`; return records absent from the copy.

    The local prepared copy omits run/, so run_dir identity checks of check_run cannot pass;
    the data/ artifacts that read_prepared actually consumes are verified here instead.
    """
    unchecked = []
    for record in manifest["artifacts"].values():
        path = Path(root) / record["path"]
        if not record["path"].startswith(prefix):
            if not path.is_file():
                unchecked.append(record["path"])
            continue
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size != record["bytes"] or sha256_file(path) != record["sha256"]:
            raise ValueError(f"Prepared artifact hash mismatch: {record['path']}")
    return unchecked


def read_prepared_copy(root: Path):
    """read_prepared without check_run (see verify_artifacts)."""
    from scripts.service_model import _lists, _unpack
    from src.service.modeling.data import InputTables, PreparedData

    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["stage"] != "prepare" or manifest["status"] != "success":
        raise ValueError("Expected a successful prepared run")
    unchecked = verify_artifacts(root, manifest, prefix="data/")
    value = _unpack(json.loads((root / "data/prepared.json").read_text()), root)
    if value["schema_version"] != "service-model-prepared-v1":
        raise ValueError("Unsupported prepared artifact schema")
    value["prepared"]["sample_ids"] = tuple(value["prepared"]["sample_ids"])
    prepared = PreparedData(**value["prepared"], lists=_lists(value["lists"]))
    empty = pd.DataFrame()
    tables = InputTables(
        **value["tables"], resource=empty, execution=empty, log=empty, feature_tables={}
    )
    if tables.versions != prepared.versions or tables.hashes != prepared.hashes:
        raise ValueError("Prepared input identity mismatch")
    if manifest["provenance"]["lists_hash"] != prepared.lists.lists_hash:
        raise ValueError("Prepared lists manifest mismatch")
    return prepared, manifest, unchecked


def run_s3(
    prepared_dir: Path, runs: dict[int, dict[str, Any]], patterns: pd.DataFrame, n_perm: int
) -> dict[str, Any]:
    import torch

    from src.service.modeling.temporal import TemporalPredictor, score_temporal, temporal_inputs

    prepared, manifest, unchecked = read_prepared_copy(prepared_dir)
    LOGGER.info("prepared artifacts not present in local copy: %s", unchecked)
    checkpoints = {
        seed: torch.load(info["run"] / "model.pt", map_location="cpu", weights_only=True)
        for seed, info in runs.items()
    }
    reference = checkpoints[min(checkpoints)]
    for seed, checkpoint in checkpoints.items():
        if checkpoint["availability_prior"] != reference["availability_prior"]:
            raise ValueError(f"Seed {seed} availability prior differs")
    inputs = temporal_inputs(prepared, 4, availability_prior=reference["availability_prior"])
    calibration_ids = sorted(runs[min(runs)]["calibration"].sample_id)
    position = {sample_id: index for index, sample_id in enumerate(inputs["ids"])}
    availability = inputs["availability"][[position[i] for i in calibration_ids]]
    codes = (availability @ np.asarray([4, 2, 1])).astype(int)
    expected = patterns.set_index("sample_id").pattern.loc[calibration_ids].to_numpy()
    if not np.array_equal(codes, expected):
        raise ValueError("Prepared availability disagrees with eligibility_masks patterns")
    out: dict[str, Any] = dict(
        prepared_dir=str(prepared_dir),
        prepared_manifest_sha256=sha256_file(prepared_dir / "manifest.json"),
        prepared_run_id=manifest["run_id"],
        artifacts_absent_from_copy=unchecked,
        n_calibration_windows=len(calibration_ids),
        pattern_counts={str(p): int(c) for p, c in zip(*np.unique(codes, return_counts=True))},
        feature_order=inputs["feature_order"],
        seeds={},
    )
    for seed, checkpoint in checkpoints.items():
        settings = checkpoint["config"]["training"]
        if (
            checkpoint["config"]["schema_version"] != "service-temporal-prior-v1"
            or checkpoint["config"]["context_windows"] != 4
        ):
            raise ValueError("S3 requires the original four-window prior GRU")
        model = TemporalPredictor(hidden_dim=settings["hidden_dim"])
        model.load_state_dict(checkpoint["model_state"])
        errors, observed, value_loss, services = squared_residuals(model, inputs, calibration_ids)
        replay = score_temporal(model, inputs, calibration_ids)
        if not np.allclose(replay.value_loss.to_numpy(), value_loss, rtol=1e-6):
            raise ValueError("Residual decomposition disagrees with score_temporal")
        stored = runs[seed]["calibration"].set_index("sample_id").value_loss.loc[calibration_ids]
        tests = {
            "window_value_loss": within_stratum_permutation_test(
                value_loss, codes, services, n_perm=n_perm, seed=0
            )
        }
        for dim, name in enumerate(inputs["feature_order"]):
            mask = observed[:, dim]
            tests[name] = within_stratum_permutation_test(
                errors[mask, dim], codes[mask], services[mask], n_perm=n_perm, seed=0
            )
        names = [n for n, t in tests.items() if t["p_value"] is not None]
        for name, adjusted in zip(names, holm_adjust([tests[n]["p_value"] for n in names])):
            tests[name]["p_value_holm"] = adjusted
        gap = float(np.abs(stored.to_numpy() - value_loss).max())
        out["seeds"][str(seed)] = dict(
            model_sha256=runs[seed]["model_sha256"],
            max_abs_value_loss_gap_vs_stored_cuda_scores=gap,
            holm_family=names,
            tests=tests,
        )
        LOGGER.info("S3 seed %s done, CPU-vs-stored max gap %.3g", seed, gap)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a0-root", type=Path, default=Path("outputs/service"))
    parser.add_argument("--masks", type=Path, default=Path(MASKS_DEFAULT))
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument(
        "--neighbors-top", type=Path, default=Path("configs/service/gpg_neighbors_top_v1.json")
    )
    parser.add_argument(
        "--neighbors-random",
        type=Path,
        default=Path("configs/service/gpg_neighbors_random_v1.json"),
    )
    parser.add_argument("--summary", type=Path, default=Path(SUMMARY_DEFAULT))
    parser.add_argument("--m", type=int, default=3)
    parser.add_argument("--min-common", type=int, default=200)
    parser.add_argument("--random-seed", type=int, default=0)
    parser.add_argument("--kappa", type=float, default=8.0)
    parser.add_argument("--block-windows", type=int, default=10)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--n-perm", type=int, default=2000)
    parser.add_argument("--skip-s3", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.summary.exists():
        raise FileExistsError(args.summary)

    runs = _load_run_inputs(args.a0_root, SEEDS)
    fit_ids = set(runs[SEEDS[0]]["fit_ids"])
    calibration_ids = set(runs[SEEDS[0]]["calibration"].sample_id)
    masks = pd.read_parquet(args.masks)
    masks["pattern"] = availability_pattern_codes(masks)
    fit_cases = set(masks[masks.sample_id.isin(fit_ids)].run_id)
    cal_cases = set(masks[masks.sample_id.isin(calibration_ids)].run_id)
    if int(masks.sample_id.isin(fit_ids).sum()) != len(fit_ids):
        raise ValueError("Some fit IDs are missing from eligibility masks")
    if fit_cases & cal_cases:
        raise ValueError("Fit and calibration Normal Cases overlap")
    table = masks[masks.run_id.isin(fit_cases | cal_cases)][
        ["sample_id", "run_id", "canonical_service_id", "window_start_ms", "pattern"]
    ].reset_index(drop=True)
    LOGGER.info(
        "fit cases=%s calibration cases=%s rows=%d",
        sorted(fit_cases),
        sorted(cal_cases),
        len(table),
    )

    counts = common_window_counts(table, fit_ids)
    off_diagonal = counts.to_numpy()[~np.eye(len(counts), dtype=bool)]
    below = int((off_diagonal < args.min_common).sum() // 2)
    LOGGER.info("service pairs below %d common windows: %d", args.min_common, below)
    top = select_neighbors(table, fit_ids, m=args.m, min_common=args.min_common)
    rand = select_random_neighbors(
        table, fit_ids, m=args.m, min_common=args.min_common, seed=args.random_seed
    )
    fit_digest = hashlib.sha256("\n".join(sorted(fit_ids)).encode()).hexdigest()
    common_meta = dict(
        schema_version="service-gpg-neighbors-v1",
        m=args.m,
        min_common_windows=args.min_common,
        pattern_definition="8-state resource*4+execution*2+log",
        estimation_scope="fit Normal windows only",
        fit_ids_count=len(fit_ids),
        fit_ids_sha256=fit_digest,
        fit_cases=sorted(fit_cases),
        dataset="selected17 data/tt_service_20261017_004546",
    )
    ensure_frozen_json(
        args.neighbors_top,
        dict(
            **common_meta,
            selection="top mutual information, ties by service id ascending, self excluded",
            neighbors={t: [i["service"] for i in items] for t, items in top.items()},
            details=top,
        ),
    )
    ensure_frozen_json(
        args.neighbors_random,
        dict(
            **common_meta,
            selection="uniform without replacement, per-target rng seeded by [seed, crc32(target)]",
            seed=args.random_seed,
            neighbors={t: [i["service"] for i in items] for t, items in rand.items()},
            details=rand,
        ),
    )
    names_top = {t: [i["service"] for i in v] for t, v in top.items()}
    names_random = {t: [i["service"] for i in v] for t, v in rand.items()}
    s4_args = (fit_ids, calibration_ids)
    summary: dict[str, Any] = dict(
        schema_version="service-prior-module-t2-v1",
        git_head=_git_head(),
        command=" ".join(sys.argv),
        inputs=dict(
            masks=str(args.masks),
            masks_sha256=sha256_file(args.masks),
            a0_runs={str(s): str(r["run"]) for s, r in runs.items()},
            fit_ids_sha256_file=runs[SEEDS[0]]["fit_sha256"],
            fit_ids_sha256_sorted_ids=fit_digest,
            calibration_case=sorted(cal_cases),
            n_fit=len(fit_ids),
            n_calibration=len(calibration_ids),
        ),
        neighbor_files=dict(
            top=dict(path=str(args.neighbors_top), sha256=sha256_file(args.neighbors_top)),
            random=dict(path=str(args.neighbors_random), sha256=sha256_file(args.neighbors_random)),
        ),
        common_window_check=dict(
            threshold=args.min_common,
            n_services=int(len(counts)),
            min_pair=int(off_diagonal.min()),
            median_pair=float(np.median(off_diagonal)),
            pairs_below_threshold=below,
            min_eligible_candidates_top=min(
                len(_eligible_candidates(counts, t, args.min_common)) for t in counts.index
            ),
            top_min_common_among_selected=min(i["common_windows"] for v in top.values() for i in v),
            random_min_common_among_selected=min(
                i["common_windows"] for v in rand.values() for i in v
            ),
        ),
        s4=dict(
            kappa=args.kappa,
            block_windows=args.block_windows,
            primary_variant="history/full",
            variants=run_s4(
                table, *s4_args, names_top, args.kappa, args.block_windows, args.n_boot
            ),
            random_neighbors_control=run_s4(
                table, *s4_args, names_random, args.kappa, args.block_windows, args.n_boot
            ),
        ),
    )
    if not args.skip_s3:
        summary["s3"] = run_s3(args.prepared, runs, table, args.n_perm)
    args.summary.write_text(_encode(summary), encoding="utf-8")
    LOGGER.info("wrote %s", args.summary)


if __name__ == "__main__":
    main()
