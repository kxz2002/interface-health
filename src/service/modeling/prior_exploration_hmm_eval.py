"""Normal-fit C-HMM adapter for downstream frozen-A0 numeric predictions."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np

from .prior_exploration_hmm import CHMMModel, HMMConfig

_STEP_MS = 15_000
_HISTORY_WIDTH = 4
_MODALITY_COLUMNS = ((0, 3), (3, 8), (8, 12))


def _window_identity(data: dict[str, np.ndarray]) -> tuple[np.ndarray, list[tuple]]:
    ids = data["sample_id"]
    fields = ("sample_id", "case_ids", "service_ids", "split_ids")
    if ids.ndim != 1 or not ids.size:
        raise ValueError("Expected a nonempty sample_id vector")
    for field in fields:
        column = data[field]
        if column.shape != ids.shape or column.dtype.kind != "U" or np.any(column == ""):
            raise ValueError(f"{field} must be a nonempty Unicode identity vector")
    times = data["window_start_ms"]
    if times.shape != ids.shape or times.dtype.kind != "i" or np.any(times < 0):
        raise ValueError("window_start_ms must be nonnegative integer milliseconds")
    keys = list(zip(*(data[field].tolist() for field in fields[1:]), times.tolist()))
    if len(set(ids)) != len(ids) or len(set(keys)) != len(ids):
        raise ValueError("Duplicate sample_id or window key")
    return ids, keys


def _history_indices(batch: dict[str, np.ndarray], ids: np.ndarray, keys: list[tuple]):
    history_ids = batch["history_ids"]
    valid = batch["history_valid"]
    shape = (len(ids), _HISTORY_WIDTH)
    if (
        history_ids.shape != shape
        or history_ids.dtype.kind != "U"
        or valid.shape != shape
        or valid.dtype != bool
        or not np.array_equal(valid, history_ids != "")
    ):
        raise ValueError("Expected four Unicode history IDs with matching boolean mask")

    positions = {key: index for index, key in enumerate(keys)}
    indices = np.full(shape, -1, dtype=np.intp)
    for index, (case, service, split, timestamp) in enumerate(keys):
        for lag in range(1, _HISTORY_WIDTH + 1):
            previous = positions.get((case, service, split, timestamp - lag * _STEP_MS))
            if previous is None:
                break
            indices[index, -lag] = previous
    if not np.array_equal(valid, indices >= 0) or not np.array_equal(
        history_ids[valid], ids[indices[valid]]
    ):
        raise ValueError("History must be the exact same-group causal suffix within the batch")
    return indices, valid


@dataclass(frozen=True)
class HMMTransformer:
    _models: dict[str, CHMMModel]
    _hidden_width: int
    _fit_rows: int
    _fit_cases: tuple[str, ...]

    def predict(self, batch: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Return predictions in batch order; include context-only rows in the batch."""
        ids, keys = _window_identity(batch)
        indices, valid = _history_indices(batch, ids, keys)
        hidden = batch["hidden_state"]
        baseline = batch["numeric_prediction"]
        if hidden.shape != (len(ids), self._hidden_width) or hidden.dtype.kind != "f":
            raise ValueError("hidden_state must match the frozen A0 fit width")
        if (
            baseline.shape != (len(ids), _MODALITY_COLUMNS[-1][1])
            or baseline.dtype.kind != "f"
            or not np.isfinite(baseline).all()
        ):
            raise ValueError("numeric_prediction must contain 12 finite numeric columns")
        history = np.zeros((*valid.shape, self._hidden_width), dtype=hidden.dtype)
        history[valid] = hidden[indices[valid]]

        # M1 could summarize only observed columns. Scoring must not consult the
        # current mask, so anchor each shift to the entire predicted modality.
        a0 = np.column_stack(
            [
                baseline[:, start:stop].mean(axis=1, dtype=np.float64)
                for start, stop in _MODALITY_COLUMNS
            ]
        )
        predictions = {}
        for arm, model in self._models.items():
            result = model.predict(history, batch["service_ids"], valid, a0)
            revised = baseline.copy()
            for column, (start, stop) in enumerate(_MODALITY_COLUMNS):
                rows = result.available[:, column]
                delta = result.prediction[rows, column] - a0[rows, column]
                revised[rows, start:stop] += delta[:, None]
            predictions[arm] = revised
        return predictions

    def manifest(self) -> dict:
        arms = {}
        for arm, model in self._models.items():
            arms[arm] = {"config": asdict(model.config)}
            if arm == "C-NoTransition":
                arms[arm]["parameters_from"] = "C-HMM"
                continue
            arms[arm]["services"] = {
                service: {
                    **{
                        key: value.tolist() if isinstance(value, np.ndarray) else int(value)
                        for key, value in diagnostics.items()
                    },
                    "pca_mean": model.pca.means[service].tolist(),
                    "pca_components": model.pca.components[service].tolist(),
                    "references": model.models[service].references.tolist(),
                    "reference_valid": model.models[service].reference_valid.tolist(),
                }
                for service, diagnostics in model.diagnostics.items()
            }
        return {
            "scope": "normal_fit_only",
            "fit_rows": self._fit_rows,
            "fit_cases": list(self._fit_cases),
            "hidden_width": self._hidden_width,
            "history_width": _HISTORY_WIDTH,
            "window_ms": _STEP_MS,
            "modality_columns": [list(window) for window in _MODALITY_COLUMNS],
            "numeric_mapping": "uniform_shift_from_unmasked_a0_modality_mean",
            "arms": arms,
        }


def fit_transformer(fit: dict[str, np.ndarray]) -> HMMTransformer:
    """Fit the frozen three-arm HMM design on verified Normal-fit export rows."""
    ids, _ = _window_identity(fit)
    cases = tuple(sorted(set(fit["case_ids"].tolist())))
    if set(fit["split_ids"]) != {"fit"} or not all(
        case.lower().startswith(("normal_", "normal-")) for case in cases
    ):
        raise ValueError("HMM fitting accepts only Normal fit rows")

    hidden = fit["hidden_state"]
    target, valid = fit["target_summary"], fit["target_valid"]
    if hidden.ndim != 2 or hidden.shape[0] != len(ids) or hidden.shape[1] < 2:
        raise ValueError("hidden_state must have at least two fitted dimensions")
    if (
        target.shape != (len(ids), len(_MODALITY_COLUMNS))
        or target.dtype.kind != "f"
        or valid.shape != target.shape
        or valid.dtype != bool
        or not np.isfinite(target[valid]).all()
    ):
        raise ValueError("Expected three Normal-fit target summaries with a boolean mask")

    fit_args = (hidden, target, valid)
    fit_kwargs = dict(
        service_ids=fit["service_ids"],
        case_ids=fit["case_ids"],
        split_ids=fit["split_ids"],
        sequence_order=fit["window_start_ms"],
        fit_mask=np.ones(len(ids), dtype=bool),
    )
    learned = CHMMModel.fit(*fit_args, **fit_kwargs)
    models = {
        "C-HMM": learned,
        "C-NoTransition": CHMMModel(
            replace(learned.config, transition_mode="uniform"), learned.pca, learned.models
        ),
        "C-SingleState": CHMMModel.fit(*fit_args, **fit_kwargs, config=HMMConfig(n_states=1)),
    }
    return HMMTransformer(models, hidden.shape[1], len(ids), cases)
