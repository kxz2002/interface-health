"""Run the preregistered C-HMM supported-layer M1 on a frozen A0 export."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import logging
import platform
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __package__ in {None, ""}:
    sys.path.insert(0, str(ROOT))

from src.service.modeling.prior_exploration_hmm import CHMMModel, HMMConfig

LOGGER = logging.getLogger(__name__)
SEEDS = (7, 13, 23, 37, 73)
CASES = (
    "Normal_20261017T020706Z_95064d21e8204018",
    "Normal_20261017T110632Z_4c14d1c71d664ca9",
    "Normal_20261017T115148Z_cc9a6da5e99a4263",
    "Normal_20261018T030819Z_9adec05d73684fb6",
)
MODALITIES = ("resource", "execution", "log")
ARMS = ("C-HMM", "C-NoTransition", "C-SingleState")
WINDOW_MS = 15_000
LAGS = (60_000, 45_000, 30_000, 15_000)
FROZEN_ROWS = 10_148
PREPARED_SHA = "cbcfd4b7556d0972b791c19193fe4e11fef32888051d6e7b1c5f96f48232bc74"
PREREG = "docs/research/service-prior-off-20261214/hmm-m1-prereg.md"
GATE = dict(
    coverage=0.80,
    relative_mse_gain=0.01,
    min_pairs=20,
    min_map_occupancy=0.10,
    min_map_same=0.70,
    min_map_same_above_chance=0.10,
    min_fit_self_transition=0.55,
    min_alignment_gain=0.10,
    max_transition_difference=0.15,
    min_service_fraction=0.80,
)
IDENTITY = ("sample_id", "case_ids", "service_ids", "split_ids", "window_start_ms")
SHARED = (*IDENTITY, "history_ids", "history_valid", "target_summary", "target_valid")
FIELDS = (*SHARED, "hidden_state", "numeric_prediction", "a0_prediction")


def _sha(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _content_sha(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _is_sha(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _manifest(path: Path) -> tuple[dict, str]:
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if path.with_name("manifest.sha256").read_text(encoding="ascii").split() != [sha, path.name]:
        raise ValueError("A0 export manifest sidecar mismatch")
    info = json.loads(data)
    if not (
        info["schema_version"] == "service-a0-m1-export-v1"
        and info["scope"] == "normal_fit_only"
        and info["prepared"]["manifest_sha256"] == PREPARED_SHA
        and info["seeds"] == list(SEEDS)
        and set(info["runs"]) == set(map(str, SEEDS))
        and info["rows"] == FROZEN_ROWS
        and info["normal_fit_cases"] == list(CASES)
        and info["window_ms"] == WINDOW_MS
        and info["history_lags_ms"] == list(LAGS)
        and info["modality_order"] == list(MODALITIES)
        and info["modality_column_bounds"] == [0, 3, 8, 12]
        and len(info["feature_order"]) == len(set(info["feature_order"])) == 12
        and _content_sha(info["runtime"]) == info["runtime_sha256"]
    ):
        raise ValueError("Unexpected frozen Normal-fit A0 manifest protocol")
    return info, sha


def _load(path: Path, info: dict, seed: int) -> tuple[dict[str, np.ndarray], np.ndarray]:
    run = info["runs"][str(seed)]
    record = run["artifact"]
    filename = f"A0-s{seed}.npz"
    if record["path"] != filename or not _is_sha(run["checkpoint_sha256"]):
        raise ValueError(f"Unexpected provenance for A0 seed {seed}")
    artifact = path.parent / filename
    if (
        artifact.is_symlink()
        or artifact.stat().st_size != record["bytes"]
        or _sha(artifact) != record["sha256"]
    ):
        raise ValueError(f"A0 seed {seed} artifact checksum or size mismatch")
    with np.load(artifact, allow_pickle=False) as stored:
        if sorted(stored.files) != sorted(FIELDS):
            raise ValueError(f"Unexpected NPZ fields for A0 seed {seed}")
        arrays = {key: stored[key] for key in FIELDS}
    return arrays, _validate_arrays(arrays, info)


def _validate_arrays(data: dict[str, np.ndarray], info: dict) -> np.ndarray:
    count = info["rows"]
    for key in IDENTITY[:-1]:
        values = data[key]
        if values.dtype.kind != "U" or values.shape != (count,) or np.any(values == ""):
            raise ValueError(f"{key} must be a nonempty Unicode identity vector")
    ids = data["sample_id"].tolist()
    if ids != sorted(set(ids)) or _content_sha({"ids": ids}) != info["fit_ids_sha256"]:
        raise ValueError("Frozen fit IDs are duplicated, unsorted, or not bound to manifest")
    if set(data["case_ids"]) != set(CASES) or set(data["split_ids"]) != {"fit"}:
        raise ValueError("Input must contain only the four frozen Normal-fit Cases")
    times = data["window_start_ms"]
    if times.shape != (count,) or times.dtype.kind != "i":
        raise ValueError("window_start_ms must be an integer vector")
    history_ids, valid = data["history_ids"], data["history_valid"]
    if (
        history_ids.shape != (count, 4)
        or history_ids.dtype.kind != "U"
        or valid.shape != history_ids.shape
        or valid.dtype != bool
        or not np.array_equal(valid, history_ids != "")
    ):
        raise ValueError("Invalid history ID or mask representation")
    keys = list(zip(*(data[field].tolist() for field in IDENTITY[1:])))
    positions = {key: index for index, key in enumerate(keys)}
    if len(positions) != count:
        raise ValueError("Duplicate window key")
    indices = np.full(history_ids.shape, -1, dtype=int)
    for index, (case, service, split, timestamp) in enumerate(keys):
        for lag in range(1, 5):
            source = positions.get((case, service, split, timestamp - lag * WINDOW_MS))
            if source is None:
                break
            indices[index, -lag] = source
    if not np.array_equal(valid, indices >= 0) or not np.array_equal(
        history_ids[valid], data["sample_id"][indices[valid]]
    ):
        raise ValueError("History is not the exact same-group contiguous causal suffix")
    context = {
        identity: slots[mask].tolist() for identity, slots, mask in zip(ids, history_ids, valid)
    }
    if _content_sha(context) != info["fit_context_sha256"]:
        raise ValueError("Frozen context hash mismatch")

    hidden = data["hidden_state"]
    if hidden.ndim != 2 or hidden.shape[0] != count or hidden.shape[1] < 2:
        raise ValueError("Invalid hidden_state shape")
    for key, shape in (
        ("hidden_state", hidden.shape),
        ("numeric_prediction", (count, 12)),
        ("a0_prediction", (count, 3)),
    ):
        array = data[key]
        if array.dtype.kind != "f" or array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f"Invalid numeric field: {key}")
    target, observed = data["target_summary"], data["target_valid"]
    if (
        observed.shape != (count, 3)
        or observed.dtype != bool
        or target.shape != observed.shape
        or target.dtype.kind != "f"
        or not np.isfinite(target[observed]).all()
        or not np.isnan(target[~observed]).all()
        or np.any(data["a0_prediction"][~observed] != 0)
    ):
        raise ValueError("Invalid target summary, observation mask, or A0 placeholder")
    return indices


def _persistence(posterior: np.ndarray, times: np.ndarray) -> dict:
    order = np.argsort(times)
    posterior = posterior[order]
    available = np.isfinite(posterior).all(axis=1)
    confident = available & (np.abs(posterior[:, 0] - posterior[:, 1]) > 1e-12)
    states = posterior.argmax(axis=1)
    pairs = (np.diff(times[order]) == WINDOW_MS) & confident[1:] & confident[:-1]
    occupancy = np.bincount(states[confident], minlength=2) / max(1, confident.sum())
    count = int(pairs.sum())
    reasons = []
    if count < GATE["min_pairs"]:
        reasons.append("too_few_adjacent_posterior_pairs")
    if occupancy.min() < GATE["min_map_occupancy"]:
        reasons.append("held_out_state_occupancy_degenerate")
    same = chance = None
    if count:
        left, right = states[:-1][pairs], states[1:][pairs]
        same = float(np.mean(left == right))
        chance = float(
            np.dot(np.bincount(left, minlength=2), np.bincount(right, minlength=2)) / count**2
        )
        if same < GATE["min_map_same"] or same - chance < GATE["min_map_same_above_chance"]:
            reasons.append("insufficient_held_out_persistence")
    return dict(
        rows=len(times),
        posterior_rows=int(available.sum()),
        ambiguous_rows=int((available & ~confident).sum()),
        mean_posterior=posterior[available].mean(axis=0).tolist() if available.any() else None,
        map_occupancy=occupancy.tolist(),
        adjacent_pairs=count,
        map_same=same,
        independent_map_same=chance,
        failure_reasons=reasons,
    )


def _align_states(records: dict[str, dict | None]) -> dict:
    absent = [case for case, record in records.items() if record is None]
    if absent:
        return dict(failure_reasons=["missing_fold_service"], missing_folds=absent)
    anchor = np.asarray(records[CASES[0]]["emission_hidden_centroids"])
    matrices = {}
    permutations = {}
    reasons = []
    for case, record in records.items():
        centroids = np.asarray(record["emission_hidden_centroids"])
        options = [(0, 1), (1, 0)]
        costs = [float(np.square(anchor - centroids[list(option)]).sum()) for option in options]
        best = int(np.argmin(costs))
        worst_cost = max(costs)
        gain = (worst_cost - costs[best]) / worst_cost if worst_cost else 0.0
        if gain < GATE["min_alignment_gain"]:
            reasons.append(f"{case}:ambiguous_emission_alignment")
        order = options[best]
        matrices[case] = np.asarray(record["transition"])[np.ix_(order, order)]
        permutations[case] = dict(order=list(order), squared_costs=costs, alignment_gain=gain)
    maximum = max(
        float(np.abs(left - right).max())
        for left, right in itertools.combinations(matrices.values(), 2)
    )
    if maximum > GATE["max_transition_difference"]:
        reasons.append("unstable_aligned_transition")
    return dict(
        alignment=permutations,
        aligned_transition={case: matrix.tolist() for case, matrix in matrices.items()},
        max_pairwise_transition_difference=maximum,
        failure_reasons=reasons,
    )


def _mse_metrics(target, eligible, matched, reference, fused, a0) -> dict:
    denominator = int(eligible.sum())
    count = int(matched.sum())
    return dict(
        target_valid=denominator,
        matched_cells=count,
        coverage=count / denominator if denominator else None,
        reference_mse={
            arm: float(np.mean((values[matched] - target[matched]) ** 2)) if count else None
            for arm, values in reference.items()
        },
        fused_mse={
            arm: float(np.mean((values[matched] - target[matched]) ** 2)) if count else None
            for arm, values in {"A0": a0, **fused}.items()
        },
    )


def _fold_error_failures(modalities: dict, overall: dict) -> tuple[list[str], dict]:
    reasons = []
    for name, values in modalities.items():
        coverage = values["coverage"]
        if coverage is None or coverage < GATE["coverage"]:
            reasons.append(f"{name}:insufficient_matched_coverage")
    mse = overall["reference_mse"]
    gains = {}
    for control in ARMS[1:]:
        gain = (mse[control] - mse[ARMS[0]]) / mse[control] if mse[control] else None
        gains[control] = gain
        if gain is None or gain <= GATE["relative_mse_gain"]:
            reasons.append(f"{control}:insufficient_paired_reference_mse_gain")
    return reasons, gains


def _parameters(model: CHMMModel, service: str) -> dict:
    fit = model.models[service]
    origin, basis = model.pca.means[service], model.pca.components[service]
    return dict(
        initial=fit.initial.tolist(),
        transition=fit.transition.tolist(),
        state_means=fit.means.tolist(),
        state_variances=fit.variances.tolist(),
        references=fit.references.tolist(),
        reference_valid=fit.reference_valid.tolist(),
        pca_mean=origin.tolist(),
        pca_components=basis.tolist(),
        emission_hidden_centroids=(fit.means @ basis + origin).tolist(),
        effective_states=fit.effective_states,
    )


def _fold(data: dict, indices: np.ndarray, case: str, audit_path: Path) -> dict:
    test = data["case_ids"] == case
    common = {key: data[key] for key in ("service_ids", "case_ids", "split_ids")}
    hidden, target, observed = (
        data[key] for key in ("hidden_state", "target_summary", "target_valid")
    )
    fit_args = (hidden, target, observed)
    fit_kwargs = dict(**common, sequence_order=data["window_start_ms"], fit_mask=~test)
    model = CHMMModel.fit(*fit_args, **fit_kwargs)
    no_transition = CHMMModel(
        replace(model.config, transition_mode="uniform"), model.pca, model.models
    )
    single = CHMMModel.fit(*fit_args, **fit_kwargs, config=HMMConfig(n_states=1))
    services = data["service_ids"][test]
    valid_history = data["history_valid"][test]
    history = np.zeros((*valid_history.shape, hidden.shape[1]), dtype=hidden.dtype)
    history[valid_history] = hidden[indices[test][valid_history]]
    a0, target, eligible = data["a0_prediction"][test], target[test], observed[test]
    outputs = {
        arm: fitted.predict(history, services, valid_history, a0)
        for arm, fitted in zip(ARMS, (model, no_transition, single))
    }
    reference = {arm: values.normal_reference for arm, values in outputs.items()}
    fused = {arm: values.prediction for arm, values in outputs.items()}
    matched = eligible.copy()
    for output in outputs.values():
        matched &= (
            output.available & np.isfinite(output.normal_reference) & np.isfinite(output.prediction)
        )

    def metrics(rows, columns):
        return _mse_metrics(
            target[rows, columns],
            eligible[rows, columns],
            matched[rows, columns],
            {arm: values[rows, columns] for arm, values in reference.items()},
            {arm: values[rows, columns] for arm, values in fused.items()},
            a0[rows, columns],
        )

    overall = metrics(slice(None), slice(None))
    modalities = {name: metrics(slice(None), index) for index, name in enumerate(MODALITIES)}
    reasons, gains = _fold_error_failures(modalities, overall)
    state_records = {}
    for service in sorted(set(services)):
        rows = services == service
        persistence = _persistence(
            outputs["C-HMM"].posterior[rows], data["window_start_ms"][test][rows]
        )
        params = _parameters(model, service) if service in model.models else None
        state_reasons = list(persistence["failure_reasons"])
        if params is None:
            state_reasons.append("service_not_fitted")
        else:
            if params["effective_states"] != 2:
                state_reasons.append("fit_state_occupancy_degenerate")
            if np.diag(params["transition"]).min() <= GATE["min_fit_self_transition"]:
                state_reasons.append("transition_not_persistent_or_near_uniform")
        state_records[service] = dict(
            modalities={name: metrics(rows, index) for index, name in enumerate(MODALITIES)},
            persistence=persistence,
            parameters=params,
            single_state_parameters=(
                _parameters(single, service) if service in single.models else None
            ),
            failure_reasons=state_reasons,
        )

    audit = {key: data[key][test] for key in (*IDENTITY, "history_ids", "history_valid")}
    audit.update(target_summary=target, target_valid=eligible, a0_prediction=a0, matched=matched)
    for arm, output in outputs.items():
        audit[f"{arm}_posterior"] = output.posterior
        audit[f"{arm}_reference"] = output.normal_reference
        audit[f"{arm}_prediction"] = output.prediction
        audit[f"{arm}_available"] = output.available
        audit[f"{arm}_reason"] = output.reasons.astype(str)
    np.savez_compressed(audit_path, **audit)
    return dict(
        held_out_case=case,
        fit_cases=[name for name in CASES if name != case],
        fit_rows=int((~test).sum()),
        held_out_rows=int(test.sum()),
        audit=dict(path=audit_path.name, sha256=_sha(audit_path)),
        overall=overall,
        modalities=modalities,
        services=state_records,
        relative_reference_mse_gain=gains,
        failure_reasons=reasons,
    )


def _seed(data: dict, indices: np.ndarray, output: Path, seed: int) -> dict:
    folds = {}
    for index, case in enumerate(CASES, start=1):
        LOGGER.info("Seed %d fold %d/%d: hold out %s", seed, index, len(CASES), case)
        folds[case] = _fold(data, indices, case, output / f"s{seed}-fold{index}.npz")
    failures = {
        case: fold["failure_reasons"] for case, fold in folds.items() if fold["failure_reasons"]
    }
    states = {}
    for service in sorted(set(data["service_ids"])):
        records = {case: fold["services"].get(service) for case, fold in folds.items()}
        alignment = _align_states(
            {case: record["parameters"] if record else None for case, record in records.items()}
        )
        fold_failures = {
            case: record["failure_reasons"] if record else ["missing_held_out_service"]
            for case, record in records.items()
            if record is None or record["failure_reasons"]
        }
        states[service] = dict(
            alignment=alignment,
            fold_failures=fold_failures,
            passed=not (alignment["failure_reasons"] or fold_failures),
        )
    passed = sum(record["passed"] for record in states.values())
    fraction = passed / len(states)
    reasons = []
    if failures:
        reasons.append("one_or_more_fold_metrics_failed")
    if fraction < GATE["min_service_fraction"]:
        reasons.append("insufficient_services_with_persistent_stable_transition")
    return dict(
        status="fail" if reasons else "pass",
        failure_reasons=reasons,
        fold_failures=failures,
        folds=folds,
        service_pass_count=passed,
        service_denominator=len(states),
        service_pass_fraction=fraction,
        service_stability=states,
    )


def run(manifest_path: Path, output: Path) -> dict:
    manifest_path, output = manifest_path.resolve(), output.resolve()
    if output.is_relative_to(manifest_path.parent) or output.exists():
        raise ValueError("Output must be a new directory outside the frozen export")
    info, manifest_sha = _manifest(manifest_path)
    loaded = {}
    for seed in SEEDS:
        data, indices = _load(manifest_path, info, seed)
        if loaded:
            first = loaded[SEEDS[0]][0]
            if any(
                not np.array_equal(data[key], first[key], equal_nan=data[key].dtype.kind == "f")
                for key in SHARED
            ):
                raise ValueError(
                    f"Normal fit identity, history, or targets drifted for seed {seed}"
                )
        loaded[seed] = (data, indices)

    output.mkdir(parents=True, exist_ok=False)
    results = {}
    for seed, (data, indices) in loaded.items():
        results[str(seed)] = _seed(data, indices, output, seed)
    failed_seeds = [seed for seed, result in results.items() if result["status"] != "pass"]
    code = (
        Path(__file__).resolve().relative_to(ROOT).as_posix(),
        "src/service/modeling/prior_exploration_hmm.py",
        "src/service/modeling/prior_exploration_gp.py",
        PREREG,
    )
    report = dict(
        schema_version="service-hmm-m1-v1",
        status="fail" if failed_seeds else "pass",
        scope="normal_fit_only_support_layer_leave_one_case_out",
        limitation="Frozen A0 and preprocessing may have seen the held-out Normal Case.",
        export_manifest_sha256=manifest_sha,
        export_runs=info["runs"],
        prepared=info["prepared"],
        fit_ids_sha256=info["fit_ids_sha256"],
        fit_context_sha256=info["fit_context_sha256"],
        code_sha256={path: _sha(ROOT / path) for path in code},
        runtime=dict(python=sys.version, numpy=np.__version__, platform=platform.platform()),
        modalities=list(MODALITIES),
        config=asdict(HMMConfig()),
        thresholds=GATE,
        failed_seeds=failed_seeds,
        seeds=results,
    )
    report_path = output / "manifest.json"
    report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / "manifest.sha256").write_text(
        f"{_sha(report_path)}  manifest.json\n", encoding="ascii"
    )
    LOGGER.info("C-HMM M1: %s (%s)", report["status"], report_path)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", required=True, type=Path, help="Frozen A0 export manifest.json"
    )
    parser.add_argument("--output", required=True, type=Path, help="New sibling result directory")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(args.manifest, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
