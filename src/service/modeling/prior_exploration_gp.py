"""CPU-only B-GP support prototypes for the prior-GRU exploration.

The module deliberately stops at pure numerical functions.  It does not load
prepared data, checkpoints, labels, calibration rows, or Fault cases.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np

DEFAULT_INTERVAL_Z = 1.6448536269514722
DEFAULT_MAX_FIT_POINTS = 256
DEFAULT_MAX_INDUCING_POINTS = 32
INDUCING_JITTER = 1e-8
MIN_EFFECTIVE_COVERAGE = 0.8
NOMINAL_COVERAGE = 0.9
MISSINGNESS_R2_LIMIT = 0.95
LOSS_TOLERANCE = 1e-12


@dataclass(frozen=True)
class GPConfig:
    max_fit_points: int = DEFAULT_MAX_FIT_POINTS
    max_inducing_points: int = DEFAULT_MAX_INDUCING_POINTS
    length_scale: float = 1.0
    signal_variance: float = 1.0
    noise_variance: float = 0.05
    linear_ridge: float = 1e-3
    interval_z: float = DEFAULT_INTERVAL_Z

    def validate(self) -> None:
        if any(
            type(limit) is not int or limit < 1
            for limit in (self.max_fit_points, self.max_inducing_points)
        ):
            raise ValueError("GP point limits must be positive")
        if self.max_inducing_points > self.max_fit_points:
            raise ValueError("inducing point limit cannot exceed fit point limit")
        if (
            not np.isfinite(
                [
                    self.length_scale,
                    self.signal_variance,
                    self.noise_variance,
                    self.linear_ridge,
                    self.interval_z,
                ]
            ).all()
            or min(
                self.length_scale,
                self.signal_variance,
                self.noise_variance,
                self.linear_ridge,
                self.interval_z,
            )
            <= 0
        ):
            raise ValueError("GP numeric configuration must be finite and positive")


@dataclass(frozen=True)
class ServicePCA:
    services: tuple[str, ...]
    means: dict[str, np.ndarray]
    components: dict[str, np.ndarray]

    @classmethod
    def fit(
        cls, hidden_state: np.ndarray, service_ids: Iterable[str], fit_mask: np.ndarray
    ) -> "ServicePCA":
        hidden = _finite_matrix(hidden_state, "hidden_state")
        services = _string_vector(service_ids, hidden.shape[0], "service_ids")
        fit_mask = _bool_vector(fit_mask, hidden.shape[0], "fit_mask")
        means: dict[str, np.ndarray] = {}
        components: dict[str, np.ndarray] = {}
        if not fit_mask.any():
            raise ValueError("no Normal fit hidden states")
        for service in sorted(set(services[fit_mask])):
            rows = fit_mask & (services == service)
            values = hidden[rows]
            mean = values.mean(axis=0)
            centered = values - mean
            _, _, right_singular_vectors = np.linalg.svd(centered, full_matrices=False)
            basis = right_singular_vectors[:2]
            if basis.shape[0] < 2:
                basis = np.vstack([basis, np.zeros((2 - basis.shape[0], hidden.shape[1]))])
            means[service] = mean
            components[service] = basis
        return cls(tuple(sorted(means)), means, components)

    def transform(self, hidden_state: np.ndarray, service_ids: Iterable[str]) -> np.ndarray:
        hidden = _finite_matrix(hidden_state, "hidden_state")
        services = _string_vector(service_ids, hidden.shape[0], "service_ids")
        output = np.empty((hidden.shape[0], 2), dtype=float)
        for service in set(services):
            if service not in self.means:
                raise ValueError(f"service {service!r} was not present in Normal fit")
            rows = services == service
            output[rows] = (hidden[rows] - self.means[service]) @ self.components[service].T
        return output


@dataclass(frozen=True)
class SupportPrediction:
    prediction: np.ndarray
    mean: np.ndarray
    standard_deviation: np.ndarray
    gate: np.ndarray
    available: np.ndarray
    reasons: np.ndarray


def deterministic_sample_indices(stable_ids: Iterable[str], limit: int) -> np.ndarray:
    ids = np.asarray([str(value) for value in stable_ids], dtype=object)
    if ids.ndim != 1 or len(ids) == 0 or len(set(ids)) != len(ids):
        raise ValueError("stable_ids must be a nonempty unique vector")
    if type(limit) is not int or limit < 1:
        raise ValueError("limit must be a positive integer")
    ordered = np.argsort(ids, kind="mergesort")
    if len(ordered) <= limit:
        return ordered
    positions = np.linspace(0, len(ordered) - 1, limit, dtype=int)
    return ordered[positions]


def modality_summary(
    values: np.ndarray,
    observed: np.ndarray,
    modality_slices: tuple[tuple[int, int], ...],
    means: np.ndarray | None = None,
    scales: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=float)
    observed = _bool_array(observed, values.shape, "observed")
    if values.ndim != 2 or not values.size or not np.isfinite(values[observed]).all():
        raise ValueError("observed values must be finite in a nonempty matrix")
    if means is None:
        means = np.zeros(values.shape[1], dtype=float)
    if scales is None:
        scales = np.ones(values.shape[1], dtype=float)
    means = _finite_vector(means, values.shape[1], "means")
    scales = _finite_vector(scales, values.shape[1], "scales")
    if (scales <= 0).any():
        raise ValueError("scales must be positive")
    standardized = (values - means) / scales
    summaries = np.full((len(values), len(modality_slices)), np.nan, dtype=float)
    valid = np.zeros_like(summaries, dtype=bool)
    for modality, (start, stop) in enumerate(modality_slices):
        if not 0 <= start < stop <= values.shape[1]:
            raise ValueError("invalid modality slice")
        mask = observed[:, start:stop]
        count = mask.sum(axis=1)
        valid[:, modality] = count > 0
        summaries[:, modality] = np.divide(
            np.where(mask, standardized[:, start:stop], 0.0).sum(axis=1),
            np.maximum(count, 1),
        )
        summaries[~valid[:, modality], modality] = np.nan
    return summaries, valid


class _SparseRBF:
    def __init__(self, config: GPConfig):
        self.config = config

    def fit(self, x: np.ndarray, y: np.ndarray, inducing_indices: np.ndarray) -> "_SparseRBF":
        self.inducing = x[inducing_indices]
        kernel = _rbf(self.inducing, self.inducing, self.config)
        kernel.flat[:: len(kernel) + 1] += INDUCING_JITTER
        self.inducing_cholesky = np.linalg.cholesky(kernel)
        design, noise = self._features(x)
        # FITC retains the conditional prior diagonal; all sampled targets
        # condition the posterior, not just the targets at inducing locations.
        weighted = design.T / noise
        self.posterior_cholesky = np.linalg.cholesky(np.eye(len(kernel)) + weighted @ design)
        self.alpha = np.linalg.solve(
            self.posterior_cholesky.T,
            np.linalg.solve(self.posterior_cholesky, weighted @ y),
        )
        return self

    def _features(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        design = np.linalg.solve(self.inducing_cholesky, _rbf(self.inducing, x, self.config)).T
        residual = self.config.signal_variance - np.sum(design**2, axis=1)
        return design, np.maximum(residual, 0.0) + self.config.noise_variance

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        design, noise = self._features(x)
        whitened = np.linalg.solve(self.posterior_cholesky, design.T)
        return design @ self.alpha, np.sqrt(noise + np.sum(whitened**2, axis=0))


class _LinearSupport:
    def __init__(self, config: GPConfig):
        self.config = config
        self.coefficients: np.ndarray | None = None
        self.residual_scale: float | None = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "_LinearSupport":
        x = _finite_matrix(x, "linear inputs")
        y = _finite_vector(y, len(x), "linear targets")
        design = np.column_stack([np.ones(len(x)), x])
        regularizer = np.eye(design.shape[1]) * self.config.linear_ridge
        regularizer[0, 0] = 0.0
        self.coefficients = np.linalg.solve(design.T @ design + regularizer, design.T @ y)
        residual = y - design @ self.coefficients
        self.residual_scale = max(float(np.sqrt(np.mean(residual**2))), 1e-6)
        return self

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.coefficients is None or self.residual_scale is None:
            raise RuntimeError("linear support model is not fitted")
        x = _finite_matrix(x, "linear query inputs")
        prediction = np.column_stack([np.ones(len(x)), x]) @ self.coefficients
        return prediction, np.full(len(x), self.residual_scale)


@dataclass(frozen=True)
class _Support:
    model: _SparseRBF | _LinearSupport
    center: np.ndarray
    scale: np.ndarray
    reference: float
    q95: float


@dataclass(frozen=True)
class _SupportBundle:
    pca: ServicePCA
    supports: dict[tuple[str, int], _Support]
    sample_manifest: dict[str, dict[str, list[str]]]
    modalities: int

    def predict(
        self,
        hidden_state: np.ndarray,
        service_ids: Iterable[str],
        a0_prediction: np.ndarray,
        *,
        history_available: np.ndarray | None = None,
    ) -> SupportPrediction:
        a0 = _finite_matrix(a0_prediction, "A0 prediction")
        n = len(a0)
        if a0.shape[1] != self.modalities or len(hidden_state) != n:
            raise ValueError("prediction shape must match hidden rows and fitted modalities")
        services = _string_vector(service_ids, n, "service_ids")
        history = _history_vector(history_available, n)
        mean = np.full_like(a0, np.nan)
        std = np.full_like(a0, np.nan)
        gate = np.zeros_like(a0)
        available = np.zeros_like(a0, dtype=bool)
        reasons = np.full(a0.shape, "missing_support", dtype=object)
        reasons[~history] = "missing_history"
        prediction = a0.copy()
        for service in self.pca.services:
            rows = history & (services == service)
            if not rows.any():
                continue
            projected = self.pca.transform(hidden_state[rows], services[rows])
            for modality in range(self.modalities):
                support = self.supports.get((service, modality))
                if support is None:
                    continue
                if not np.isfinite(support.q95) or support.q95 <= 0:
                    reasons[rows, modality] = "invalid_q95"
                    continue
                values, deviations = support.model.predict(
                    (projected - support.center) / support.scale
                )
                weights = np.clip(deviations / support.q95, 0.0, 1.0)
                mean[rows, modality] = values
                std[rows, modality] = deviations
                gate[rows, modality] = weights
                prediction[rows, modality] = (1.0 - weights) * a0[
                    rows, modality
                ] + weights * support.reference
                available[rows, modality] = True
                reasons[rows, modality] = "ok"
        return SupportPrediction(prediction, mean, std, gate, available, reasons)

    @classmethod
    def fit(
        cls,
        hidden_state: np.ndarray,
        target_summary: np.ndarray,
        target_valid: np.ndarray,
        *,
        service_ids: Iterable[str],
        fit_mask: np.ndarray,
        stable_ids: Iterable[str] | None = None,
        config: GPConfig = GPConfig(),
    ) -> "_SupportBundle":
        config.validate()
        hidden = _finite_matrix(hidden_state, "hidden_state")
        targets, valid = _targets(target_summary, target_valid, len(hidden))
        services = _string_vector(service_ids, len(hidden), "service_ids")
        ids = _sample_ids(stable_ids, len(hidden))
        fit = _bool_vector(fit_mask, len(hidden), "fit_mask")
        fit_rows = np.flatnonzero(fit)
        fit_rows = fit_rows[np.argsort(ids[fit_rows])]
        if not len(fit_rows):
            raise ValueError("no Normal fit hidden states")
        gp, linear = _fit_pair(
            hidden[fit_rows],
            targets[fit_rows],
            valid[fit_rows],
            services[fit_rows],
            ids[fit_rows],
            config,
            fit_gp=issubclass(cls, BGPModel),
            fit_linear=issubclass(cls, BLinearModel),
        )
        result = gp if issubclass(cls, BGPModel) else linear
        if not result.supports:
            raise ValueError("Normal fit contains no valid service/modality targets")
        return result


class BGPModel(_SupportBundle):
    """Fixed RBF FITC GP normal-support conditioner."""


class BLinearModel(_SupportBundle):
    """Fixed-ridge linear conditioner with homoscedastic residual scale."""


def _fit_pair(hidden, targets, valid, services, ids, config, *, fit_gp=True, fit_linear=True):
    n, modalities = targets.shape
    if n:
        pca = ServicePCA.fit(hidden, services, np.ones(n, dtype=bool))
        projected = pca.transform(hidden, services)
    else:
        pca = ServicePCA((), {}, {})
    gp_supports, linear_supports, samples = {}, {}, {}
    for service in pca.services:
        for modality in range(modalities):
            rows = np.flatnonzero((services == service) & valid[:, modality])
            if not len(rows):
                continue
            selected = rows[deterministic_sample_indices(ids[rows], config.max_fit_points)]
            fit_ids = ids[selected]
            inducing = deterministic_sample_indices(fit_ids, config.max_inducing_points)
            key = (service, modality)
            samples[f"{service}::{modality}"] = {
                "fit_candidate_ids": sorted(ids[rows].tolist()),
                "fit_ids": fit_ids.tolist(),
                "inducing_ids": fit_ids[inducing].tolist() if fit_gp else [],
            }
            x = projected[selected]
            center = x.mean(axis=0)
            scale = x.std(axis=0)
            scale = np.where(scale > 1e-12, scale, 1.0)
            x = (x - center) / scale
            y = targets[selected, modality]
            reference = float(y.mean())
            if fit_gp:
                model = _SparseRBF(config).fit(x, y, inducing)
                _, deviations = model.predict((projected[rows] - center) / scale)
                q95 = float(np.quantile(deviations, 0.95))
                gp_supports[key] = _Support(model, center, scale, reference, q95)
            if fit_linear:
                model = _LinearSupport(config).fit(x, y)
                linear_supports[key] = _Support(
                    model, center, scale, reference, model.residual_scale
                )
    return (
        BGPModel(pca, gp_supports, samples, modalities),
        BLinearModel(pca, linear_supports, samples, modalities),
    )


def constant_gate_prediction(
    a0_prediction: np.ndarray,
    normal_reference: np.ndarray,
    available: np.ndarray,
    gate: float = 0.5,
) -> np.ndarray:
    a0 = _finite_matrix(a0_prediction, "A0 prediction")
    reference = _finite_matrix(normal_reference, "normal_reference")
    available = np.asarray(available, dtype=bool)
    if reference.shape != a0.shape or available.shape != a0.shape:
        raise ValueError("constant gate inputs must have the same shape")
    if not np.isfinite(gate) or not 0 <= gate <= 1:
        raise ValueError("gate must be between zero and one")
    return np.where(available, (1.0 - gate) * a0 + gate * reference, a0)


def run_gp_m1(
    hidden_state: np.ndarray | None = None,
    target_summary: np.ndarray | None = None,
    target_valid: np.ndarray | None = None,
    a0_prediction: np.ndarray | None = None,
    *,
    service_ids: Iterable[str] | None = None,
    stable_ids: Iterable[str] | None = None,
    case_ids: Iterable[str] | None = None,
    normal_fit_cases: Iterable[str] | None = None,
    history_available: np.ndarray | None = None,
) -> dict:
    """M1 array runner: exactly four Normal fit cases, no file I/O or A0 fitting."""
    config = GPConfig()
    report = {
        "scope": "supporter_layer_leave_one_normal_fit_case_out",
        "config": {
            **asdict(config),
            "backend": f"numpy {np.__version__}",
            "gp": "FITC",
            "inducing_jitter": INDUCING_JITTER,
            "minimum_effective_coverage": MIN_EFFECTIVE_COVERAGE,
            "nominal_predictive_coverage": NOMINAL_COVERAGE,
            "missingness_r2_limit": MISSINGNESS_R2_LIMIT,
            "loss_tolerance": LOSS_TOLERANCE,
        },
        "folds": [],
    }
    if hidden_state is None:
        return {**report, "gate": {"status": "blocked", "reasons": ["blocked_missing_a0_hidden"]}}
    inputs = (
        target_summary,
        target_valid,
        a0_prediction,
        service_ids,
        stable_ids,
        case_ids,
        normal_fit_cases,
        history_available,
    )
    if any(value is None for value in inputs):
        return {
            **report,
            "gate": {"status": "blocked", "reasons": ["blocked_incomplete_normal_fit_bundle"]},
        }
    fit_cases = tuple(str(case) for case in normal_fit_cases)
    if len(fit_cases) != 4 or len(set(fit_cases)) != 4:
        raise ValueError("M1 requires exactly four distinct Normal fit cases")
    if np.ndim(target_summary) != 2 or np.shape(target_summary)[1] != 3:
        raise ValueError("M1 target_summary must have exactly three modalities")
    folds = leave_one_case_out(
        hidden_state,
        target_summary,
        target_valid,
        a0_prediction,
        service_ids=service_ids,
        stable_ids=stable_ids,
        case_ids=case_ids,
        normal_fit_cases=fit_cases,
        history_available=history_available,
        config=config,
    )
    return {**report, "folds": folds, "gate": _m1_gate(folds)}


def leave_one_case_out(
    hidden_state: np.ndarray,
    target_summary: np.ndarray,
    target_valid: np.ndarray,
    a0_prediction: np.ndarray,
    *,
    service_ids: Iterable[str],
    stable_ids: Iterable[str],
    case_ids: Iterable[str],
    normal_fit_cases: Iterable[str],
    history_available: np.ndarray | None = None,
    config: GPConfig = GPConfig(),
) -> list[dict]:
    """Low-level, in-memory supporter evaluation; input must already be Normal fit only."""
    cases = np.asarray(list(case_ids), dtype=str)
    fit_cases = {str(value) for value in normal_fit_cases}
    if cases.ndim != 1 or len(fit_cases) < 2 or set(cases) != fit_cases:
        raise ValueError(
            "case_ids must contain only and all declared Normal fit cases (at least two)"
        )
    n = len(cases)
    config.validate()
    history = _history_vector(history_available, n)
    hidden = np.asarray(hidden_state, dtype=float)
    if (
        hidden.ndim != 2
        or hidden.shape[0] != n
        or not hidden.shape[1]
        or not np.isfinite(hidden[history]).all()
    ):
        raise ValueError("hidden_state must be finite on rows with valid history")
    targets, valid = _targets(target_summary, target_valid, n)
    a0 = _finite_matrix(a0_prediction, "A0 prediction")
    if a0.shape != targets.shape:
        raise ValueError("A0 prediction must match target_summary")
    services = _string_vector(service_ids, n, "service_ids")
    ids = _sample_ids(stable_ids, n)
    results = []
    for held_out in sorted(fit_cases):
        fit = np.flatnonzero((cases != held_out) & history)
        fit = fit[np.argsort(ids[fit])]
        test = np.flatnonzero(cases == held_out)
        test = test[np.argsort(ids[test])]
        gp, linear = _fit_pair(
            hidden[fit], targets[fit], valid[fit], services[fit], ids[fit], config
        )
        gp_out = gp.predict(hidden[test], services[test], a0[test], history_available=history[test])
        linear_out = linear.predict(
            hidden[test], services[test], a0[test], history_available=history[test]
        )
        reference = a0[test].copy()
        for (service, modality), support in gp.supports.items():
            reference[services[test] == service, modality] = support.reference
        const = constant_gate_prediction(
            a0[test], reference, gp_out.available & linear_out.available
        )
        fold = _fold_metrics(
            targets[test],
            valid[test],
            gp_out,
            linear_out,
            const,
            a0[test],
            services[test],
            config.interval_z,
        )
        results.append(
            {
                "held_out_case": held_out,
                "fit_cases": sorted(fit_cases - {held_out}),
                "held_out_ids": ids[test].tolist(),
                "pca_fit_ids": ids[fit].tolist(),
                "sampling": gp.sample_manifest,
                **fold,
            }
        )
    return results


def _fold_metrics(target, valid, gp, linear, const, a0, services, z):
    common = valid & gp.available & linear.available
    half_width = z * gp.standard_deviation
    hits = np.abs(target - gp.mean) <= half_width
    linear_hits = np.abs(target - linear.mean) <= z * linear.standard_deviation
    complete = valid.all(axis=1)
    losses = {
        "gp_mse": np.square(target - gp.mean),
        "linear_mse": np.square(target - linear.mean),
        "gp_gate_mse": np.square(target - gp.prediction),
        "linear_gate_mse": np.square(target - linear.prediction),
        "const_mse": np.square(target - const),
        "a0_mse": np.square(target - a0),
    }

    def metrics(valid_cells, paired_cells, window_count):
        n = int(paired_cells.sum())
        observed = int(valid_cells.sum())
        paired_windows = int(paired_cells.any(axis=1).sum())
        reasons, reason_counts = np.unique(
            gp.reasons[valid_cells & ~paired_cells], return_counts=True
        )
        return {
            "windows": window_count,
            "paired_windows": paired_windows,
            "effective_window_coverage": paired_windows / window_count if window_count else None,
            "observed_cells": observed,
            "available": n,
            "effective_cell_coverage": n / observed if observed else None,
            "gp_interval_hits": int(hits[paired_cells].sum()),
            "coverage_90": _mean(hits[paired_cells]),
            "linear_coverage_90": _mean(linear_hits[paired_cells]),
            "mean_interval_width": _mean(2 * half_width[paired_cells]),
            "linear_interval_width": _mean(2 * z * linear.standard_deviation[paired_cells]),
            "mean_gp_std": _mean(gp.standard_deviation[paired_cells]),
            "mean_gate": _mean(gp.gate[paired_cells]),
            "unavailable_gp_reasons": dict(zip(reasons.tolist(), reason_counts.tolist())),
            **{key: _mean(value[paired_cells]) for key, value in losses.items()},
            "gp_minus_const_gate_mse": _mean(
                (losses["gp_gate_mse"] - losses["const_mse"])[paired_cells]
            ),
        }

    modalities = []
    for modality in range(target.shape[1]):
        columns = slice(modality, modality + 1)
        # Keep the masks on the full shape so all statistics use the same cells.
        selected = np.zeros_like(valid)
        selected[:, columns] = True
        modalities.append(metrics(valid & selected, common & selected, len(valid)))
    return {
        "overall": metrics(valid, common, len(valid)),
        "strata": {
            name: metrics(valid & rows[:, None], common & rows[:, None], int(rows.sum()))
            for name, rows in (("complete", complete), ("missing", ~complete))
        },
        "modalities": modalities,
        "missingness": _missingness_variation(gp.standard_deviation, common, valid, services),
    }


def _missingness_variation(std, common, valid, services):
    # Compare missing modality counts within a service/target modality, so
    # between-service differences do not look like a missingness effect.
    missing_count = (~valid).sum(axis=1)
    total = residual = 0.0
    groups = 0
    for service in sorted(set(services)):
        for modality in range(valid.shape[1]):
            mask = (services == service) & common[:, modality]
            values, counts = std[mask, modality], missing_count[mask]
            levels, sizes = np.unique(counts, return_counts=True)
            supported = levels[sizes >= 2]
            if len(supported) < 2:
                continue
            groups += 1
            keep = np.isin(counts, supported)
            total += float(np.sum((values[keep] - values[keep].mean()) ** 2))
            for level in supported:
                subset = values[counts == level]
                residual += float(np.sum((subset - subset.mean()) ** 2))
    return {
        "comparable_groups": groups,
        "total_ss": total,
        "residual_ss": residual,
        "r2": float(np.clip(1 - residual / total, 0, 1)) if total > 1e-12 else None,
    }


def _m1_gate(folds):
    data = [fold["overall"] for fold in folds]
    covered = [row for row in data if row["available"]]
    tol = LOSS_TOLERANCE
    wins = [
        fold["held_out_case"]
        for fold in folds
        if fold["overall"]["available"]
        and fold["overall"]["gp_mse"] < fold["overall"]["linear_mse"] - tol
    ]
    losses = [
        fold["held_out_case"]
        for fold in folds
        if fold["overall"]["available"]
        and fold["overall"]["gp_mse"] > fold["overall"]["linear_mse"] + tol
    ]
    const_wins = sum(row["gp_minus_const_gate_mse"] < -tol for row in covered)
    n = sum(row["available"] for row in covered)
    coverage_90 = sum(row["gp_interval_hits"] for row in covered) / n if n else None
    undercovered = sum(row["coverage_90"] < NOMINAL_COVERAGE for row in covered)
    missingness = [fold["missingness"] for fold in folds]
    total = sum(row["total_ss"] for row in missingness)
    r2 = (
        float(np.clip(1 - sum(row["residual_ss"] for row in missingness) / total, 0, 1))
        if total > tol
        else None
    )
    reasons = []
    low_coverage = [
        fold["held_out_case"]
        for fold in folds
        if any(
            (fold["overall"][metric] or 0.0) < MIN_EFFECTIVE_COVERAGE
            for metric in ("effective_window_coverage", "effective_cell_coverage")
        )
    ]
    if low_coverage:
        reasons.append("effective_coverage_below_80pct")
    if coverage_90 is None or coverage_90 < NOMINAL_COVERAGE or undercovered * 2 > len(folds):
        reasons.append("gp_90pct_interval_coverage_failed")
    if not wins:
        reasons.append("no_fold_gp_beats_linear")
    if len(losses) * 2 > len(folds):
        reasons.append("gp_degrades_in_majority_of_folds")
    if not const_wins:
        reasons.append("no_fold_gp_gate_beats_constgate")
    if r2 is not None and r2 >= MISSINGNESS_R2_LIMIT:
        reasons.append("gp_uncertainty_explained_by_missingness")
    return {
        "status": "stop" if reasons else "pass",
        "reasons": reasons,
        "low_coverage_folds": low_coverage,
        "gp_win_folds": wins,
        "gp_loss_folds": losses,
        "gp_gate_const_win_count": const_wins,
        "pooled_coverage_90": coverage_90,
        "undercovered_folds": undercovered,
        "pooled_missingness_r2": r2,
    }


def _mean(values: np.ndarray) -> float | None:
    return float(values.mean()) if values.size else None


def _targets(targets, valid, n):
    targets = np.asarray(targets, dtype=float)
    if targets.ndim != 2 or targets.shape[0] != n or not targets.shape[1]:
        raise ValueError("target_summary must have shape (n_samples, n_modalities)")
    valid = _bool_array(valid, targets.shape, "target_valid")
    if not np.isfinite(targets[valid]).all():
        raise ValueError("valid target summaries must be finite")
    return targets, valid


def _sample_ids(values, n):
    ids = _string_vector(values if values is not None else range(n), n, "stable_ids")
    if len(set(ids)) != n or not all(value.strip() for value in ids):
        raise ValueError("stable_ids must be nonempty and unique")
    return ids


def _history_vector(value, n):
    return np.ones(n, dtype=bool) if value is None else _bool_vector(value, n, "history_available")


def _rbf(left: np.ndarray, right: np.ndarray, config: GPConfig) -> np.ndarray:
    distance = left[:, None, :] - right[None, :, :]
    squared = np.sum(distance**2, axis=2)
    return config.signal_variance * np.exp(-0.5 * squared / config.length_scale**2)


def _finite_matrix(value, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim != 2 or not array.size or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a nonempty finite matrix")
    return array


def _finite_vector(value, length: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=float)
    if array.ndim != 1 or len(array) != length or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite vector of length {length}")
    return array


def _string_vector(value, length: int, name: str) -> np.ndarray:
    array = np.asarray([str(item) for item in value], dtype=object)
    if array.ndim != 1 or len(array) != length:
        raise ValueError(f"{name} must be a vector of length {length}")
    return array


def _bool_vector(value, length: int, name: str) -> np.ndarray:
    return _bool_array(value, (length,), name)


def _bool_array(value, shape, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.shape != shape or array.dtype.kind != "b":
        raise ValueError(f"{name} must be a boolean array with shape {shape}")
    return array
