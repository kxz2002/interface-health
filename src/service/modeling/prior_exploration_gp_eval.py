"""Exploratory downstream numeric adapters for the frozen B-GP M1 arms."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from src.service.modeling.prior_exploration_gp import (
    INDUCING_JITTER,
    BGPModel,
    BLinearModel,
    GPConfig,
    _fit_pair,
    constant_gate_prediction,
)

_MODALITIES = {"resource": slice(0, 3), "execution": slice(3, 8), "log": slice(8, 12)}
_ARMS = ("B-GP", "B-ConstGate", "B-Linear")


def _ids(data: dict[str, np.ndarray], name: str, rows: int) -> np.ndarray:
    column = np.asarray(data[name])
    if column.shape != (rows,) or column.dtype.kind != "U" or np.any(column == ""):
        raise ValueError(f"{name} must contain {rows} nonempty Unicode IDs")
    return column


def _inputs(data: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hidden = np.asarray(data["hidden_state"])
    if hidden.ndim != 2 or not hidden.shape[1] or hidden.dtype.kind != "f":
        raise ValueError("hidden_state must be a floating-point matrix")
    services = _ids(data, "service_ids", len(hidden))
    history = np.asarray(data["history_valid"])
    if history.shape != (len(hidden), 4) or history.dtype.kind != "b":
        raise ValueError("history_valid must be a boolean matrix with four slots")
    available = history[:, -1]
    if not np.isfinite(hidden[available]).all():
        raise ValueError("hidden_state must be finite where history is available")
    return hidden, services, available


@dataclass(frozen=True)
class _Transformer:
    gp: BGPModel
    linear: BLinearModel
    config: GPConfig
    fit_rows: int
    pca_fit_ids: tuple[str, ...]
    fit_cases: tuple[str, ...]

    def predict(self, batch: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        hidden, services, history = _inputs(batch)
        if hidden.shape[1] != len(next(iter(self.gp.pca.means.values()))):
            raise ValueError("hidden_state width differs from Normal fit")
        base = np.asarray(batch["numeric_prediction"])
        if base.shape != (len(hidden), 12) or base.dtype.kind != "f" or not np.isfinite(base).all():
            raise ValueError("numeric_prediction must be a finite floating-point [N, 12] matrix")
        if not len(base):
            return {arm: base.copy() for arm in _ARMS}

        # No query mask: broadcast the modality mean shift so every observed
        # subset gets the same correction and within-modality contrasts remain.
        summaries = np.column_stack(
            [base[:, fields].mean(axis=1, dtype=float) for fields in _MODALITIES.values()]
        )
        gp = self.gp.predict(hidden, services, summaries, history_available=history)
        linear = self.linear.predict(hidden, services, summaries, history_available=history)
        references = summaries.copy()
        supported = np.zeros(summaries.shape, dtype=bool)
        for (service, modality), support in self.gp.supports.items():
            rows = history & (services == service)
            references[rows, modality] = support.reference
            supported[rows, modality] = True
        const = constant_gate_prediction(summaries, references, supported)

        outputs = {}
        for arm, mixed in zip(_ARMS, (gp.prediction, const, linear.prediction)):
            result = base.copy()
            for modality, fields in enumerate(_MODALITIES.values()):
                shift = mixed[:, modality] - summaries[:, modality]
                changed = shift != 0
                result[changed, fields] = base[changed, fields] + shift[changed, None]
            if not np.isfinite(result).all():
                raise ValueError(f"{arm} correction produced non-finite numeric predictions")
            outputs[arm] = result
        return outputs

    def manifest(self) -> dict:
        return {
            "schema_version": "service-prior-exploration-gp-eval-v1",
            "scope": "normal_fit_only",
            "arms": list(_ARMS),
            "numeric_lift": "broadcast_modality_mean_shift",
            "modality_fields": {
                name: [fields.start, fields.stop] for name, fields in _MODALITIES.items()
            },
            "config": asdict(self.config),
            "inducing_jitter": INDUCING_JITTER,
            "gp_q95_quantile": 0.95,
            "constant_gate": 0.5,
            "numpy_version": np.__version__,
            "fit_cases": list(self.fit_cases),
            "fit_rows": self.fit_rows,
            "pca_fit_ids": list(self.pca_fit_ids),
            "pca": {
                service: {
                    "mean": self.gp.pca.means[service].tolist(),
                    "components": self.gp.pca.components[service].tolist(),
                }
                for service in self.gp.pca.services
            },
            "supports": {
                f"{service}::{modality}": {
                    "fit_ids": self.gp.sample_manifest[f"{service}::{modality}"]["fit_ids"].copy(),
                    "inducing_ids": self.gp.sample_manifest[f"{service}::{modality}"][
                        "inducing_ids"
                    ].copy(),
                    "reference": support.reference,
                    "center": support.center.tolist(),
                    "scale": support.scale.tolist(),
                    "gp_q95": support.q95 if np.isfinite(support.q95) else None,
                    "linear_q95": self.linear.supports[service, modality].q95,
                }
                for (service, modality), support in self.gp.supports.items()
            },
        }


def fit_transformer(fit: dict[str, np.ndarray]) -> _Transformer:
    """Fit the frozen M1 supports on caller-validated Normal-fit rows only."""
    hidden, services, history = _inputs(fit)
    rows = len(hidden)
    if not np.all(_ids(fit, "split_ids", rows) == "fit"):
        raise ValueError("B-GP input must contain only Normal fit rows")
    cases = _ids(fit, "case_ids", rows)
    sample_ids = _ids(fit, "sample_id", rows)
    if len(np.unique(sample_ids)) != rows:
        raise ValueError("Normal fit sample_id must be unique")
    targets = np.asarray(fit["target_summary"], dtype=float)
    valid = np.asarray(fit["target_valid"])
    if (
        targets.shape != (rows, len(_MODALITIES))
        or valid.shape != targets.shape
        or valid.dtype.kind != "b"
        or not np.isfinite(targets[valid]).all()
    ):
        raise ValueError("Invalid Normal fit modality summaries or target mask")
    selected = np.flatnonzero(history)
    selected = selected[np.argsort(sample_ids[selected])]
    if not valid[selected].any():
        raise ValueError("Normal fit contains no supported service/modality targets")
    config = GPConfig()
    gp, linear = _fit_pair(
        hidden[selected].astype(float),
        targets[selected],
        valid[selected],
        services[selected],
        sample_ids[selected],
        config,
    )
    return _Transformer(
        gp, linear, config, rows, tuple(sample_ids[selected].tolist()), tuple(sorted(set(cases)))
    )
