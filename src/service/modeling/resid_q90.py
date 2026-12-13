"""Per-service x field empirical q90 reference and exceedance scores for A0 residuals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

N_FIELDS = 12
QUANTILE = 0.9
SHRINKAGE_COUNT = 32
RELATIVE_FLOOR = 0.1
ABSOLUTE_FLOOR = 1e-4


@dataclass(frozen=True)
class Q90Reference:
    services: tuple[str, ...]
    q90: dict[str, np.ndarray]
    counts: dict[str, np.ndarray]
    global_q90: np.ndarray
    floor: np.ndarray


def _validate_residuals(errors, observed):
    errors = np.asarray(errors, dtype=float)
    observed = np.asarray(observed)
    if (
        errors.ndim != 2
        or errors.shape[1] != N_FIELDS
        or observed.shape != errors.shape
        or observed.dtype != bool
    ):
        raise ValueError("Residual shape or boolean observed mask is invalid")
    if np.isnan(errors).any():
        raise ValueError("Residuals must not contain NaN, even at unobserved positions")
    if not np.isfinite(errors[observed]).all():
        raise ValueError("Observed residuals must be finite")
    if (errors[observed] < 0).any():
        raise ValueError("Observed squared residuals must be nonnegative")
    # 观测位外的值可能是任意填充（含极端值），统一清零，后续任何运算都不得读到原值。
    return np.where(observed, errors, 0.0), observed


def _validate(errors, observed, services):
    errors, observed = _validate_residuals(errors, observed)
    services = np.asarray(services)
    if services.shape != (len(errors),):
        raise ValueError("Residual q90 services shape is invalid")
    if any(not isinstance(name, str) or not name for name in services.tolist()):
        raise ValueError("Residual q90 requires nonempty string service IDs")
    return errors, observed, services


def fit_q90_reference(errors, observed, services, fit_ids_mask) -> Q90Reference:
    errors, observed, services = _validate(errors, observed, services)
    fit_mask = np.asarray(fit_ids_mask)
    if fit_mask.shape != (len(errors),) or fit_mask.dtype != bool or not fit_mask.any():
        raise ValueError("fit mask must be a nonempty boolean vector, one entry per window")
    errors, observed, services = errors[fit_mask], observed[fit_mask], services[fit_mask]

    if (observed.sum(0) == 0).any():
        raise ValueError("Every field requires global fit coverage")
    global_q90 = np.array(
        [np.quantile(errors[observed[:, k], k], QUANTILE) for k in range(N_FIELDS)]
    )
    # 下限按字段全局 q90 缩放，恒定字段才不会让上界趋零而放大偶发偏离。
    floor = np.maximum(RELATIVE_FLOOR * global_q90, ABSOLUTE_FLOOR)

    q90, counts = {}, {}
    for name in sorted(set(services.tolist())):
        rows = services == name
        n = observed[rows].sum(0)
        estimate = global_q90.copy()
        for k in range(N_FIELDS):
            if n[k] == 0:
                continue
            own = np.quantile(errors[rows, k][observed[rows, k]], QUANTILE)
            if n[k] < SHRINKAGE_COUNT:
                own = (n[k] * own + SHRINKAGE_COUNT * global_q90[k]) / (n[k] + SHRINKAGE_COUNT)
            estimate[k] = own
        q90[name] = np.maximum(estimate, floor)
        counts[name] = n.astype(int)
    return Q90Reference(
        services=tuple(sorted(q90)),
        q90=q90,
        counts=counts,
        global_q90=global_q90,
        floor=floor,
    )


def _excess_matrix(errors, observed, bounds):
    # B 的服务级参照与 C/D 的逐窗网络输出共用这一处计算，两者的评分差异只能来自 bounds。
    errors, observed = _validate_residuals(errors, observed)
    bounds = np.asarray(bounds, dtype=float)
    if bounds.shape != errors.shape:
        raise ValueError("Bounds shape must match the residual shape")
    if not np.isfinite(bounds).all():
        raise ValueError("Bounds must be finite")
    return observed, np.where(observed, np.maximum(errors - bounds, 0.0), 0.0)


def excess_from_bounds(errors, observed, bounds) -> np.ndarray:
    observed, excess = _excess_matrix(errors, observed, bounds)
    return excess.sum(1) / np.maximum(observed.sum(1), 1)


def max_excess_from_bounds(errors, observed, bounds) -> np.ndarray:
    # M1 与 B1 读同一个超出量矩阵，只有聚合不同：未观测位与未超出位都是 0，所以没有观测位的窗得 0，
    # 观测位外的任意值也不可能成为最大值。
    _, excess = _excess_matrix(errors, observed, bounds)
    return excess.max(1)


def excess_loss(errors, observed, services, reference: Q90Reference) -> np.ndarray:
    errors, observed, services = _validate(errors, observed, services)
    unknown = sorted(set(services.tolist()) - set(reference.q90))
    if unknown:
        raise ValueError(f"unknown service(s) not in q90 reference: {unknown}")
    bounds = (
        np.stack([reference.q90[name] for name in services.tolist()]) if len(errors) else errors
    )
    return excess_from_bounds(errors, observed, bounds)


def _score_pair(first, second):
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    if first.ndim != 1 or first.shape != second.shape:
        raise ValueError("Score components must be 1-D arrays with the same shape")
    if not (np.isfinite(first).all() and np.isfinite(second).all()):
        raise ValueError("Score components must be finite")
    return first, second


def score_b1(excess, availability_loss) -> np.ndarray:
    excess, availability_loss = _score_pair(excess, availability_loss)
    return excess + availability_loss


def score_b2(a0_score, excess) -> np.ndarray:
    a0_score, excess = _score_pair(a0_score, excess)
    return a0_score + excess


def score_m1(max_excess, availability_loss) -> np.ndarray:
    max_excess, availability_loss = _score_pair(max_excess, availability_loss)
    return max_excess + availability_loss
