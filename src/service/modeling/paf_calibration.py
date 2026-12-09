"""Calibration diagnostics: continuous PIT and binary reliability (spec 11)."""

from __future__ import annotations

import logging
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.stats import kstest

from .paf import _PafBase
from .temporal import TemporalPredictor, _model_forward

LOGGER = logging.getLogger(__name__)

PIT_BINS = 20
RELIABILITY_BINS = 10
COVERAGE_LEVELS = (0.5, 0.8, 0.9, 0.95)
AVAILABILITY_NAMES = ["resource", "execution", "log"]
_TENSOR_KEYS = ("context", "values", "observed", "availability", "prior_logits")


def _batches(inputs: dict, ids: Iterable[str], batch_size: int = 512):
    lookup = {sample_id: index for index, sample_id in enumerate(inputs["ids"])}
    rows = np.asarray([lookup[sample_id] for sample_id in sorted(ids)], dtype=int)
    for start in range(0, len(rows), batch_size):
        selected = rows[start : start + batch_size]
        yield selected, {name: torch.as_tensor(inputs[name][selected]) for name in _TENSOR_KEYS}


def _condition_and_b(model: _PafBase, tensors: dict):
    c = model.condition(tensors["context"], tensors["prior_logits"])
    mask = tensors["observed"].to(torch.float32)
    a = tensors["availability"].to(torch.float32)
    return c, torch.cat([a, mask], dim=1), mask


def pit_latents(model, inputs: dict, ids: Iterable[str]) -> Tuple[np.ndarray, np.ndarray]:
    """u = Phi(z) with z the flow's base latent; rows follow sorted(ids), like score_temporal.

    Unobserved dimensions get u=0.5 as a finite placeholder; callers must use the mask.
    """
    if not isinstance(model, _PafBase):
        raise ValueError("PIT requires a PAF model with a continuous density")
    model.eval()
    parts_u, parts_m = [], []
    with torch.no_grad():
        for _, tensors in _batches(inputs, ids):
            c, b, mask = _condition_and_b(model, tensors)
            x = torch.where(tensors["observed"].bool(), tensors["values"], torch.zeros(()))
            z, _ = model.density.flow_forward(x, mask, c, b)
            u = 0.5 * (1.0 + torch.erf(z.double() / np.sqrt(2.0)))
            u = torch.where(mask.bool(), u, torch.full_like(u, 0.5))
            parts_u.append(u.numpy())
            parts_m.append(mask.bool().numpy())
    if not parts_u:
        return np.zeros((0, 12)), np.zeros((0, 12), dtype=bool)
    u, mask = np.concatenate(parts_u), np.concatenate(parts_m)
    if not np.isfinite(u).all():
        raise ValueError("Nonfinite PIT values")
    return u, mask


def _histogram(values: np.ndarray) -> Dict[str, object]:
    counts, edges = np.histogram(values, bins=PIT_BINS, range=(0.0, 1.0))
    total = int(counts.sum())
    density = counts / (total / PIT_BINS) if total else None
    return dict(
        counts=counts.tolist(),
        edges=edges.tolist(),
        density=density.tolist() if density is not None else None,
        max_abs_deviation=float(np.abs(density - 1.0).max()) if density is not None else None,
    )


def pit_summary(u: np.ndarray, mask: np.ndarray) -> Dict[str, object]:
    per_dim: List[Dict[str, object]] = []
    for dim in range(u.shape[1]):
        observed = u[mask[:, dim], dim]
        if not len(observed):
            per_dim.append(dict(dim=dim, count=0, ks_statistic=None, max_hist_deviation=None))
            continue
        per_dim.append(
            dict(
                dim=dim,
                count=int(len(observed)),
                ks_statistic=float(kstest(observed, "uniform").statistic),
                max_hist_deviation=_histogram(observed)["max_abs_deviation"],
            )
        )
    pooled = u[mask]
    coverage = {}
    for level in COVERAGE_LEVELS:
        low, high = (1 - level) / 2, (1 + level) / 2
        coverage[str(level)] = dict(
            nominal=level,
            empirical=float(((pooled >= low) & (pooled <= high)).mean()) if len(pooled) else None,
        )
    ks_values = [row["ks_statistic"] for row in per_dim if row["ks_statistic"] is not None]
    return dict(
        observed_count=int(len(pooled)),
        per_dim=per_dim,
        max_ks_statistic=max(ks_values) if ks_values else None,
        pooled_histogram=_histogram(pooled),
        coverage=coverage,
    )


def binary_probabilities(
    model, inputs: dict, ids: Iterable[str], names: Optional[Sequence[str]] = None
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Bit probabilities and targets. A0 gives 3 availability bits; PAF/PAF-G give 15 (a, then m)."""
    model.eval()
    mask_names = list(names) if names is not None else None
    probabilities, targets = [], []
    with torch.no_grad():
        for selected, tensors in _batches(inputs, ids):
            if isinstance(model, _PafBase):
                c, b, _ = _condition_and_b(model, tensors)
                logits = model.density.binary_logits(c, b)
                target = b
            elif type(model) is TemporalPredictor:
                _, logits = _model_forward(model, inputs, tensors, selected)
                target = tensors["availability"].to(torch.float32)
            else:
                raise ValueError("Binary calibration supports A0 and PAF models only")
            probabilities.append(torch.sigmoid(logits).double().numpy())
            targets.append(target.double().numpy())
    width = 15 if isinstance(model, _PafBase) else 3
    probs = np.concatenate(probabilities) if probabilities else np.zeros((0, width))
    truth = np.concatenate(targets) if targets else np.zeros((0, width))
    if mask_names is None:
        order = inputs.get("feature_order") or [f"dim{i}" for i in range(12)]
        mask_names = [f"m_{name}" for name in order[:12]]
    bit_names = AVAILABILITY_NAMES + (mask_names if width == 15 else [])
    return probs, truth, bit_names


def brier_score(probabilities: np.ndarray, targets: np.ndarray) -> float:
    return float(np.mean((np.asarray(probabilities) - np.asarray(targets)) ** 2))


def _bin_index(probabilities: np.ndarray, bins: int) -> np.ndarray:
    # p == 1.0 belongs to the last bin; floor(p * bins) alone would open an extra bin.
    return np.minimum((np.asarray(probabilities) * bins).astype(int), bins - 1)


def reliability_curve(
    probabilities: np.ndarray, targets: np.ndarray, bins: int = RELIABILITY_BINS
) -> Dict[str, object]:
    probabilities, targets = np.asarray(probabilities, float), np.asarray(targets, float)
    index = _bin_index(probabilities, bins)
    count, confidence, frequency = [], [], []
    for b in range(bins):
        selected = index == b
        count.append(int(selected.sum()))
        confidence.append(float(probabilities[selected].mean()) if selected.any() else None)
        frequency.append(float(targets[selected].mean()) if selected.any() else None)
    return dict(
        edges=np.linspace(0, 1, bins + 1).tolist(),
        count=count,
        mean_confidence=confidence,
        observed_frequency=frequency,
    )


def expected_calibration_error(
    probabilities: np.ndarray, targets: np.ndarray, bins: int = RELIABILITY_BINS
) -> float:
    curve = reliability_curve(probabilities, targets, bins)
    total = sum(curve["count"])
    return float(
        sum(
            n / total * abs(freq - conf)
            for n, conf, freq in zip(
                curve["count"], curve["mean_confidence"], curve["observed_frequency"]
            )
            if n
        )
    )


def _bit_report(probabilities: np.ndarray, targets: np.ndarray) -> Dict[str, object]:
    return dict(
        count=int(probabilities.size),
        brier=brier_score(probabilities, targets),
        ece=expected_calibration_error(probabilities, targets),
        reliability=reliability_curve(probabilities, targets),
    )


def binary_calibration(
    probabilities: np.ndarray, targets: np.ndarray, names: Sequence[str]
) -> Dict[str, object]:
    names = list(names)
    if probabilities.shape != targets.shape or probabilities.shape[1] != len(names):
        raise ValueError("Probabilities, targets and names disagree in width")
    per_bit = {
        name: _bit_report(probabilities[:, i], targets[:, i]) for i, name in enumerate(names)
    }

    def pooled(columns: slice, bit_names: List[str]):
        if not bit_names:
            return None
        return dict(
            bits=bit_names,
            **_bit_report(probabilities[:, columns].ravel(), targets[:, columns].ravel()),
        )

    return dict(
        per_bit=per_bit,
        availability_pooled=pooled(slice(0, 3), names[:3]),
        mask_pooled=pooled(slice(3, None), names[3:]),
    )
