"""CPU-only C-HMM support prototype for the prior-GRU exploration.

The module only operates on arrays supplied by an adapter.  It does not load
prepared data, checkpoints, labels, calibration rows, or Fault cases.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable

import numpy as np

from .prior_exploration_gp import ServicePCA

_WINDOW_STEP_MS = 15_000
_MAX_HISTORY_WIDTH = 4


@dataclass(frozen=True)
class HMMConfig:
    n_states: int = 2
    transition_smoothing: float = 0.01
    max_iter: int = 50
    tolerance: float = 1e-5
    min_variance: float = 1e-6
    reference_weight: float = 0.5
    transition_mode: str = "learned"

    def validate(self) -> None:
        if type(self.n_states) is not int or self.n_states < 1:
            raise ValueError("n_states must be a positive integer")
        if type(self.max_iter) is not int or self.max_iter < 1:
            raise ValueError("max_iter must be a positive integer")
        if not np.isfinite(
            [
                self.transition_smoothing,
                self.tolerance,
                self.min_variance,
                self.reference_weight,
            ]
        ).all():
            raise ValueError("HMM numeric configuration must be finite")
        if self.transition_smoothing <= 0 or self.tolerance <= 0 or self.min_variance <= 0:
            raise ValueError("HMM smoothing, tolerance, and variance must be positive")
        if not 0 <= self.reference_weight <= 1:
            raise ValueError("reference_weight must be in [0, 1]")
        if self.transition_mode not in {"learned", "uniform"}:
            raise ValueError("transition_mode must be 'learned' or 'uniform'")


@dataclass(frozen=True)
class HMMOutput:
    prediction: np.ndarray
    normal_reference: np.ndarray
    posterior: np.ndarray
    available: np.ndarray
    reasons: np.ndarray


@dataclass(frozen=True)
class _ServiceHMM:
    initial: np.ndarray
    transition: np.ndarray
    means: np.ndarray
    variances: np.ndarray
    references: np.ndarray
    reference_valid: np.ndarray
    effective_states: int


class CHMMModel:
    """Normal-only hidden Markov support model over service-specific PCA states."""

    def __init__(self, config: HMMConfig, pca: ServicePCA, models: dict[str, _ServiceHMM]):
        self.config = config
        self.pca = pca
        self.models = models

    @classmethod
    def fit(
        cls,
        hidden_state: np.ndarray,
        target_summary: np.ndarray,
        target_valid: np.ndarray,
        *,
        service_ids: Iterable[str],
        case_ids: Iterable[str],
        split_ids: Iterable[str],
        sequence_order: Iterable[int],
        fit_mask: np.ndarray,
        config: HMMConfig = HMMConfig(),
    ) -> "CHMMModel":
        """Fit on Normal rows; sequence_order is window start time in milliseconds."""
        config.validate()
        hidden = _finite_matrix(hidden_state, "hidden_state")
        target = _target_matrix(target_summary, "target_summary")
        if len(target) != len(hidden):
            raise ValueError("target_summary must match hidden_state rows")
        valid = _bool_matrix(target_valid, target.shape, "target_valid")
        services = _string_vector(service_ids, len(hidden), "service_ids")
        cases = _string_vector(case_ids, len(hidden), "case_ids")
        order = _window_times(sequence_order, len(hidden))
        splits = _string_vector(split_ids, len(hidden), "split_ids")
        mask = _bool_vector(fit_mask, len(hidden), "fit_mask")
        if not mask.any():
            raise ValueError("Normal fit contains no rows")
        if config.n_states > 1 and int(mask.sum()) < config.n_states:
            raise ValueError("Normal fit has fewer rows than HMM states")

        sequences_by_service: dict[str, list[np.ndarray]] = {}
        for sequence in _contiguous_sequences(cases, services, splits, order, mask):
            sequences_by_service.setdefault(services[sequence[0]], []).append(sequence)

        pca = ServicePCA.fit(hidden, services, mask)
        models: dict[str, _ServiceHMM] = {}
        for service in pca.services:
            sequences = sequences_by_service[service]
            model, posteriors = _fit_service_hmm(
                [pca.transform(hidden[index], services[index]) for index in sequences],
                config,
            )
            references, reference_valid = _fit_references(
                sequences, posteriors, target, valid, model.means.shape[0]
            )
            models[service] = _ServiceHMM(
                initial=model.initial,
                transition=model.transition,
                means=model.means,
                variances=model.variances,
                references=references,
                reference_valid=reference_valid,
                effective_states=model.effective_states,
            )
        return cls(config, pca, models)

    def predict(
        self,
        history_hidden_state: np.ndarray,
        service_ids: Iterable[str],
        history_valid: np.ndarray,
        a0_prediction: np.ndarray,
    ) -> HMMOutput:
        """Filter aligned 15-second slots, using only the suffix ending at t-15s."""
        history = np.asarray(history_hidden_state, dtype=float)
        if (
            history.ndim != 3
            or not history.shape[0]
            or not 1 <= history.shape[1] <= _MAX_HISTORY_WIDTH
        ):
            raise ValueError("history_hidden_state must be nonempty with one to four slots")
        valid_history = np.asarray(history_valid, dtype=bool)
        if valid_history.shape != history.shape[:2]:
            raise ValueError("history_valid must match history_hidden_state's first two dimensions")
        if not np.isfinite(history[valid_history]).all():
            raise ValueError("history_hidden_state contains nonfinite valid observations")
        a0 = _finite_matrix(a0_prediction, "a0_prediction")
        if len(a0) != len(history):
            raise ValueError("a0_prediction must match history_hidden_state rows")
        services = _string_vector(service_ids, len(history), "service_ids")
        output = a0.copy()
        reference = np.full_like(a0, np.nan)
        posterior = np.full((len(history), self.config.n_states), np.nan, dtype=float)
        available = np.zeros_like(a0, dtype=bool)
        reasons = np.full(a0.shape, "no_history", dtype=object)

        for row, service in enumerate(services):
            model = self.models.get(service)
            if model is None:
                reasons[row, :] = "missing_service"
                continue
            if not valid_history[row, -1]:
                continue
            # A state from before a missing slot cannot serve as the previous state.
            missing = np.flatnonzero(~valid_history[row])
            start = missing[-1] + 1 if len(missing) else 0
            observations = history[row, start:]
            projected = self.pca.transform(observations, [service] * len(observations))
            state_posterior = _filter_next_state(model, projected, self.config.transition_mode)
            posterior[row, : len(state_posterior)] = state_posterior
            row_reference = state_posterior @ model.references
            row_available = model.reference_valid.any(axis=0)
            reference[row, row_available] = row_reference[row_available]
            available[row, row_available] = True
            output[row, row_available] = (1.0 - self.config.reference_weight) * a0[
                row, row_available
            ] + self.config.reference_weight * row_reference[row_available]
            reasons[row, row_available] = "ok"
            reasons[row, ~row_available] = "missing_reference"
        return HMMOutput(output, reference, posterior, available, reasons)

    @property
    def diagnostics(self) -> dict[str, dict[str, object]]:
        return {
            service: {
                "effective_states": model.effective_states,
                "initial": model.initial.copy(),
                "transition": model.transition.copy(),
                "state_means": model.means.copy(),
                "state_variances": model.variances.copy(),
            }
            for service, model in self.models.items()
        }


def build_causal_history(
    hidden_state: np.ndarray,
    *,
    service_ids: Iterable[str],
    case_ids: Iterable[str],
    split_ids: Iterable[str],
    sequence_order: Iterable[int],
    width: int = _MAX_HISTORY_WIDTH,
) -> tuple[np.ndarray, np.ndarray]:
    """Build history in exact 15-second slots, oldest first; times are in ms."""
    hidden = _finite_matrix(hidden_state, "hidden_state")
    services = _string_vector(service_ids, len(hidden), "service_ids")
    cases = _string_vector(case_ids, len(hidden), "case_ids")
    order = _window_times(sequence_order, len(hidden))
    splits = _string_vector(split_ids, len(hidden), "split_ids")
    if type(width) is not int or not 1 <= width <= _MAX_HISTORY_WIDTH:
        raise ValueError("width must be an integer from one to four")
    history = np.full((len(hidden), width, hidden.shape[1]), np.nan, dtype=float)
    valid = np.zeros((len(hidden), width), dtype=bool)
    for sequence in _contiguous_sequences(cases, services, splits, order):
        for position, current in enumerate(sequence):
            previous = sequence[max(0, position - width) : position]
            start = width - len(previous)
            history[current, start:] = hidden[previous]
            valid[current, start:] = True
    return history, valid


def leave_one_case_out(
    hidden_state: np.ndarray,
    target_summary: np.ndarray,
    target_valid: np.ndarray,
    a0_prediction: np.ndarray,
    *,
    service_ids: Iterable[str],
    case_ids: Iterable[str],
    split_ids: Iterable[str],
    sequence_order: Iterable[int],
    normal_fit_cases: Iterable[str],
    config: HMMConfig = HMMConfig(),
    compare_controls: bool = False,
) -> list[dict[str, object]]:
    """Evaluate only the support layer with Normal Case leave-out folds."""
    hidden = _finite_matrix(hidden_state, "hidden_state")
    cases = _string_vector(case_ids, len(hidden), "case_ids")
    services = _string_vector(service_ids, len(hidden), "service_ids")
    order = _window_times(sequence_order, len(hidden))
    splits = _string_vector(split_ids, len(hidden), "split_ids")
    fit_cases = {str(value) for value in normal_fit_cases}
    if len(fit_cases) < 2 or not fit_cases.issubset(set(cases)):
        raise ValueError("normal_fit_cases must identify at least two Cases in case_ids")
    if compare_controls and (config.n_states != 2 or config.transition_mode != "learned"):
        raise ValueError(
            "control comparison requires only declared Normal-fit Cases and a learned two-state HMM"
        )
    history, history_valid = build_causal_history(
        hidden,
        service_ids=services,
        case_ids=cases,
        sequence_order=order,
        split_ids=splits,
    )
    target = _target_matrix(target_summary, "target_summary")
    valid = _bool_matrix(target_valid, target.shape, "target_valid")
    a0 = _finite_matrix(a0_prediction, "a0_prediction")
    if target.shape != a0.shape or len(target) != len(hidden):
        raise ValueError("target_summary and a0_prediction must align with hidden_state")
    results: list[dict[str, object]] = []
    for held_out in sorted(fit_cases):
        fit_mask = np.isin(cases, list(fit_cases - {held_out}))
        fit_kwargs = dict(
            service_ids=services,
            case_ids=cases,
            sequence_order=order,
            fit_mask=fit_mask,
            split_ids=splits,
        )
        model = CHMMModel.fit(hidden, target, valid, config=config, **fit_kwargs)
        rows = cases == held_out
        predict_args = (history[rows], services[rows], history_valid[rows], a0[rows])
        prediction = model.predict(*predict_args)
        fold: dict[str, object] = {
            "held_out_case": held_out,
            "diagnostics": model.diagnostics,
        }
        controls = {}
        if compare_controls:
            # Change only the inference transition, so the emission and state references are identical.
            no_transition = CHMMModel(
                replace(config, transition_mode="uniform"), model.pca, model.models
            )
            single_state = CHMMModel.fit(
                hidden, target, valid, config=replace(config, n_states=1), **fit_kwargs
            )
            controls = {
                "C-NoTransition": no_transition.predict(*predict_args),
                "C-SingleState": single_state.predict(*predict_args),
            }
            fold["compared_controls"] = tuple(controls)
        held_out_target = target[rows]
        observed = valid[rows] & np.isfinite(held_out_target)
        modalities: list[dict[str, object]] = []
        for modality in range(target.shape[1]):
            scored = observed[:, modality] & prediction.available[:, modality]
            for control in controls.values():
                scored &= control.available[:, modality]
            if not scored.any():
                modalities.append({"available": 0})
                continue
            expected = held_out_target[scored, modality]
            error = expected - prediction.normal_reference[scored, modality]
            metrics = {
                "available": int(scored.sum()),
                "mse": float(np.mean(error**2)),
                "mean_absolute_error": float(np.mean(np.abs(error))),
            }
            if compare_controls:
                metrics["control_mse"] = {
                    name: float(
                        np.mean((expected - control.normal_reference[scored, modality]) ** 2)
                    )
                    for name, control in controls.items()
                }
            modalities.append(metrics)
        fold["modalities"] = modalities
        results.append(fold)
    return results


def normal_fit_gate(
    folds: list[dict[str, object]] | None = None,
    *,
    uniform_atol: float | None = None,
    min_mse_gain: float | None = None,
) -> dict[str, object]:
    """Decide the prototype gate from comparable fold results; never fit or load data."""
    if not folds:
        return {"status": "not_run", "reason": "no_normal_fit_control_results"}
    controls = ("C-NoTransition", "C-SingleState")
    if any(fold.get("compared_controls") != controls for fold in folds):
        return {"status": "not_run", "reason": "missing_matched_controls"}
    if uniform_atol is None or min_mse_gain is None:
        return {"status": "not_run", "reason": "missing_preregistered_tolerances"}
    if not (np.isfinite(uniform_atol) and 0 <= uniform_atol < 0.5):
        raise ValueError("uniform_atol must be in [0, 0.5)")
    if not (np.isfinite(min_mse_gain) and min_mse_gain >= 0):
        raise ValueError("min_mse_gain must be finite and nonnegative")
    names = ("C-HMM", *controls)
    squared_errors = dict.fromkeys(names, 0.0)
    count = 0
    checks = []
    for fold in folds:
        reasons = []
        for service, diagnostic in fold["diagnostics"].items():
            if diagnostic["effective_states"] < 2:
                reasons.append(f"{service}:degenerate_states")
            if np.max(np.abs(diagnostic["transition"] - 0.5)) <= uniform_atol:
                reasons.append(f"{service}:near_uniform_transition")
        fold_count = 0
        for metrics in fold["modalities"]:
            n = metrics["available"]
            if not n:
                continue
            mse = {"C-HMM": metrics["mse"], **metrics["control_mse"]}
            if not all(np.isfinite(mse[name]) for name in names):
                reasons.append("nonfinite_mse")
                continue
            for name in names:
                squared_errors[name] += n * mse[name]
            fold_count += n
        if not fold_count:
            reasons.append("no_comparable_rows")
        count += fold_count
        checks.append(
            {"held_out_case": fold["held_out_case"], "available": fold_count, "reasons": reasons}
        )
    pooled_mse = {name: squared_errors[name] / count for name in names} if count else {}
    reasons = [
        f"not_better_than:{name}"
        for name in controls
        if pooled_mse and pooled_mse[name] - pooled_mse["C-HMM"] <= min_mse_gain
    ]
    return {
        "status": "fail" if reasons or any(check["reasons"] for check in checks) else "pass",
        "pooled_reference_mse": pooled_mse,
        "reasons": reasons,
        "folds": checks,
        "uniform_atol": uniform_atol,
        "min_mse_gain": min_mse_gain,
    }


def _fit_service_hmm(
    sequences: list[np.ndarray], config: HMMConfig
) -> tuple[_ServiceHMM, list[np.ndarray]]:
    observations = np.concatenate(sequences, axis=0)
    n_states = config.n_states
    n_features = observations.shape[1]
    means = _initial_means(observations, n_states)
    global_variance = np.maximum(observations.var(axis=0), config.min_variance)
    variances = np.repeat(global_variance[None, :], n_states, axis=0)
    initial = np.full(n_states, 1.0 / n_states)
    transition = _sticky_transition(n_states)
    previous = -np.inf
    posteriors: list[np.ndarray] = []
    for _ in range(config.max_iter):
        posteriors, initial_counts, transition_counts, log_likelihood = _expectation(
            sequences, initial, transition, means, variances
        )
        initial = _normalize(initial_counts + config.transition_smoothing)
        transition = _normalize_rows(transition_counts + config.transition_smoothing)
        weights = np.concatenate(posteriors, axis=0)
        for state in range(n_states):
            mass = weights[:, state].sum()
            if mass <= 1e-12:
                continue
            means[state] = (weights[:, state, None] * observations).sum(axis=0) / mass
            residual = observations - means[state]
            variances[state] = np.maximum(
                (weights[:, state, None] * residual**2).sum(axis=0) / mass,
                config.min_variance,
            )
        if log_likelihood - previous <= config.tolerance:
            break
        previous = log_likelihood
    posteriors, _, _, _ = _expectation(sequences, initial, transition, means, variances)
    occupation = np.concatenate(posteriors, axis=0).sum(axis=0)
    effective_states = int((occupation > 0.01 * len(observations)).sum())
    return (
        _ServiceHMM(
            initial=initial,
            transition=transition,
            means=means,
            variances=variances,
            references=np.empty((n_states, 0)),
            reference_valid=np.empty((n_states, 0), dtype=bool),
            effective_states=effective_states,
        ),
        posteriors,
    )


def _expectation(sequences, initial, transition, means, variances):
    log_transition = np.log(np.maximum(transition, 1e-300))
    log_initial = np.log(np.maximum(initial, 1e-300))
    posteriors = []
    initial_counts = np.zeros_like(initial)
    transition_counts = np.zeros_like(transition)
    total_log_likelihood = 0.0
    for sequence in sequences:
        log_emission = _log_emission(sequence, means, variances)
        alpha = np.empty_like(log_emission)
        alpha[0] = log_initial + log_emission[0]
        for index in range(1, len(sequence)):
            alpha[index] = log_emission[index] + _logsumexp(
                alpha[index - 1][:, None] + log_transition, axis=0
            )
        log_likelihood = float(_logsumexp(alpha[-1], axis=0))
        beta = np.zeros_like(log_emission)
        for index in range(len(sequence) - 2, -1, -1):
            beta[index] = _logsumexp(
                log_transition + log_emission[index + 1][None, :] + beta[index + 1][None, :],
                axis=1,
            )
        gamma = np.exp(alpha + beta - log_likelihood)
        gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-300)
        posteriors.append(gamma)
        initial_counts += gamma[0]
        for index in range(len(sequence) - 1):
            log_xi = (
                alpha[index][:, None]
                + log_transition
                + log_emission[index + 1][None, :]
                + beta[index + 1][None, :]
                - log_likelihood
            )
            transition_counts += np.exp(log_xi)
        total_log_likelihood += log_likelihood
    return posteriors, initial_counts, transition_counts, total_log_likelihood


def _filter_next_state(model: _ServiceHMM, observations: np.ndarray, transition_mode: str):
    posterior = model.initial.copy()
    transition = model.transition
    if transition_mode == "uniform":
        transition = np.full_like(transition, 1.0 / transition.shape[1])
    for observation in observations:
        log_weights = (
            np.log(np.maximum(posterior, 1e-300))
            + _log_emission(observation[None, :], model.means, model.variances)[0]
        )
        posterior = _normalize(np.exp(log_weights - np.max(log_weights)))
        # Even after the final observation, advance from the historical state to the target state.
        posterior = _normalize(posterior @ transition)
    return posterior


def _fit_references(sequences, posteriors, target, valid, n_states):
    indices = np.concatenate(sequences)
    weights = np.concatenate(posteriors, axis=0)
    modalities = target.shape[1]
    references = np.zeros((n_states, modalities), dtype=float)
    reference_valid = np.zeros((n_states, modalities), dtype=bool)
    for modality in range(modalities):
        observed = valid[indices, modality] & np.isfinite(target[indices, modality])
        if not observed.any():
            continue
        global_value = float(np.mean(target[indices[observed], modality]))
        for state in range(n_states):
            state_weights = weights[observed, state]
            mass = state_weights.sum()
            references[state, modality] = (
                float(np.sum(state_weights * target[indices[observed], modality]) / mass)
                if mass > 1e-12
                else global_value
            )
            reference_valid[state, modality] = True
    return references, reference_valid


def _contiguous_sequences(cases, services, splits, order, included=None):
    groups: dict[tuple[str, str], list[int]] = {}
    for row, key in enumerate(zip(cases, services)):
        groups.setdefault(key, []).append(row)
    for group in groups.values():
        ordered = np.asarray(sorted(group, key=order.__getitem__), dtype=int)
        steps = np.diff(order[ordered])
        if np.any(steps == 0):
            raise ValueError("sequence_order must be unique within each Case and Service")
        boundaries = (steps != _WINDOW_STEP_MS) | (splits[ordered[:-1]] != splits[ordered[1:]])
        if included is not None:
            # Split before dropping masked rows so even an off-grid excluded row
            # cannot join fit rows on opposite sides of an exclusion boundary.
            boundaries |= ~(included[ordered[:-1]] & included[ordered[1:]])
        for segment in np.split(ordered, np.flatnonzero(boundaries) + 1):
            if included is None or included[segment[0]]:
                yield segment


def _initial_means(observations, n_states):
    ordering = np.argsort(observations[:, 0], kind="mergesort")
    means = []
    for state in range(n_states):
        position = int(round((state + 0.5) * len(ordering) / n_states - 0.5))
        means.append(observations[ordering[np.clip(position, 0, len(ordering) - 1)]])
    return np.asarray(means, dtype=float)


def _sticky_transition(n_states):
    transition = np.full((n_states, n_states), 1.0 / n_states)
    if n_states > 1:
        transition.fill(0.2 / (n_states - 1))
        np.fill_diagonal(transition, 0.8)
    return transition


def _log_emission(observations, means, variances):
    residual = observations[:, None, :] - means[None, :, :]
    return -0.5 * np.sum(
        residual**2 / variances[None, :, :] + np.log(2.0 * np.pi * variances[None, :, :]),
        axis=2,
    )


def _logsumexp(values, axis):
    maximum = np.max(values, axis=axis, keepdims=True)
    result = maximum + np.log(np.sum(np.exp(values - maximum), axis=axis, keepdims=True))
    return np.squeeze(result, axis=axis)


def _normalize(values):
    values = np.asarray(values, dtype=float)
    total = values.sum()
    if not np.isfinite(total) or total <= 0:
        return np.full_like(values, 1.0 / len(values))
    return values / total


def _normalize_rows(values):
    values = np.asarray(values, dtype=float)
    totals = values.sum(axis=1, keepdims=True)
    return values / np.maximum(totals, 1e-300)


def _finite_matrix(value, name):
    array = np.asarray(value, dtype=float)
    if array.ndim != 2 or not len(array) or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a nonempty finite matrix")
    return array


def _target_matrix(value, name):
    array = np.asarray(value, dtype=float)
    if array.ndim != 2 or not len(array):
        raise ValueError(f"{name} must be a nonempty matrix")
    return array


def _window_times(value, length):
    array = np.asarray(list(value))
    if (
        array.shape != (length,)
        or array.dtype.kind not in "iu"
        or np.any(array < 0)
        or np.any(array > np.iinfo(np.int64).max)
    ):
        raise ValueError(f"sequence_order must contain {length} integer window starts in ms")
    return array.astype(np.int64, copy=False)


def _string_vector(value, length, name):
    array = np.asarray([str(item) for item in value], dtype=object)
    if array.ndim != 1 or len(array) != length:
        raise ValueError(f"{name} must be a vector of length {length}")
    return array


def _bool_vector(value, length, name):
    array = np.asarray(value, dtype=bool)
    if array.ndim != 1 or len(array) != length:
        raise ValueError(f"{name} must be a boolean vector of length {length}")
    return array


def _bool_matrix(value, shape, name):
    array = np.asarray(value, dtype=bool)
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    return array
