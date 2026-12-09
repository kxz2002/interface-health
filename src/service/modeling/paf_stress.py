"""Deterministic missing-data stress for temporal models (spec 10).

Masking is applied to the already-built temporal inputs, so labels, membership and splits
are untouched by construction. Every window draws from its own sha256-derived RNG, which
makes the result independent of row order and of which other windows are scored.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Callable, Dict, Iterable, Optional

import numpy as np
import pandas as pd

from .evaluation import QUANTILES, annotate_calibration, calibrate, evaluate_run

LOGGER = logging.getLogger(__name__)

MODES = ("modality", "dimension", "history")
MODALITY_SLICES = (slice(0, 3), slice(3, 8), slice(8, 12))
PRIMARY_QUANTILE = "0.99"
_ARRAY_KEYS = ("context", "values", "observed", "availability", "features", "prior_logits")


def mask_seed(
    case_id: str, service_id: str, window_start_ms: int, fraction: float, mode: str, seed: int
) -> int:
    key = f"{case_id}|{service_id}|{int(window_start_ms)}|{fraction!r}|{mode}|{int(seed)}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")


def _row_uniforms(inputs: dict, fraction: float, mode: str, seed: int, shape: tuple) -> np.ndarray:
    identity = inputs["identity"]
    draws = np.empty((len(identity), *shape))
    for row, (case, service, start) in enumerate(
        zip(identity.case_id, identity.canonical_service_id, identity.window_start_ms)
    ):
        draws[row] = np.random.default_rng(
            mask_seed(case, service, start, fraction, mode, seed)
        ).random(shape)
    return draws


def _modality_any(observed: np.ndarray) -> np.ndarray:
    return np.stack([observed[..., dims].any(axis=-1) for dims in MODALITY_SLICES], axis=-1)


def _drop_dimensions(observed: np.ndarray, dropped: np.ndarray, availability: np.ndarray):
    """Remove dimensions and clear a_j only for modalities that lost every observed dimension.

    The log modality is special: a_log is the log-presence flag and the four statistic
    masks are stat_mask & log_mask, so a_log=1 does not imply any observed statistic. Clearing
    a_j only when the modality had observed dimensions and now has none keeps those windows
    unchanged at f=0, and still gives a_log=0 whenever the log statistics are all masked.
    """
    kept = observed & ~dropped
    emptied = _modality_any(observed) & ~_modality_any(kept)
    return kept, np.where(emptied, 0.0, availability).astype(availability.dtype)


def apply_masking(inputs: dict, fraction: float, mode: str, seed: int = 0) -> tuple[dict, dict]:
    if mode not in MODES:
        raise ValueError(f"Unsupported masking mode {mode!r}; expected one of {MODES}")
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("Masking fraction must lie in [0, 1]")
    if list(inputs["identity"].sample_id) != list(inputs["ids"]):
        raise ValueError("Masking requires identity rows aligned with ids")
    masked = dict(inputs)
    for name in _ARRAY_KEYS:
        if name in inputs:
            masked[name] = np.array(inputs[name], copy=True)

    if mode == "history":
        context = masked["context"]
        history_observed = context[..., 12:24] > 0
        draws = _row_uniforms(inputs, fraction, mode, seed, history_observed.shape[1:])
        dropped = history_observed & (draws < fraction)
        kept, availability = _drop_dimensions(history_observed, dropped, context[..., 24:27])
        context[..., 12:24] = kept
        context[..., 24:27] = availability
        context[..., :12] = np.where(kept, context[..., :12], 0.0)
        eligible, hit = int(history_observed.sum()), int(dropped.sum())
    else:
        observed, availability = masked["observed"], masked["availability"]
        if mode == "modality":
            present = availability > 0
            draws = _row_uniforms(inputs, fraction, mode, seed, (3,))
            drop_modality = present & (draws < fraction)
            dropped = np.zeros_like(observed)
            for j, dims in enumerate(MODALITY_SLICES):
                dropped[:, dims] = drop_modality[:, [j]]
            masked["availability"] = np.where(drop_modality, 0.0, availability).astype(
                availability.dtype
            )
            masked["observed"] = observed & ~dropped
            eligible, hit = int(present.sum()), int(drop_modality.sum())
        else:
            draws = _row_uniforms(inputs, fraction, mode, seed, (12,))
            dropped = observed & (draws < fraction)
            masked["observed"], masked["availability"] = _drop_dimensions(
                observed, dropped, availability
            )
            eligible, hit = int(observed.sum()), int(dropped.sum())
        masked["values"] = np.where(masked["observed"], masked["values"], 0.0).astype(
            inputs["values"].dtype
        )
        if "features" in masked:
            masked["features"] = np.concatenate(
                [masked["values"], masked["observed"].astype(np.float32), masked["availability"]],
                axis=1,
            ).astype(inputs["features"].dtype)

    report = dict(
        mode=mode,
        requested_fraction=fraction,
        eligible=eligible,
        masked=hit,
        actual_fraction=(hit / eligible) if eligible else None,
    )
    return masked, report


def subset_inputs(inputs: dict, ids: Iterable[str]) -> dict:
    lookup = {sample_id: index for index, sample_id in enumerate(inputs["ids"])}
    ids = sorted(ids)
    missing = [sample_id for sample_id in ids if sample_id not in lookup]
    if missing:
        raise ValueError(f"Unknown sample IDs requested for stress: {missing[:3]}")
    rows = np.asarray([lookup[sample_id] for sample_id in ids])
    subset = dict(inputs)
    for name in _ARRAY_KEYS:
        if name in inputs:
            subset[name] = inputs[name][rows]
    subset["ids"] = ids
    subset["identity"] = inputs["identity"].iloc[rows].reset_index(drop=True)
    return subset


Scorer = Callable[[dict, Iterable[str]], pd.DataFrame]
Evaluator = Callable[[pd.DataFrame, pd.DataFrame], Dict[str, object]]


def run_missing_stress(
    scorer: Scorer,
    inputs: dict,
    calibration_ids: set,
    test_ids: set,
    evaluator: Evaluator,
    fractions: list,
    mode: str,
    seed: int,
) -> dict:
    if set(calibration_ids) & set(test_ids):
        raise ValueError("Calibration and test IDs overlap")
    subset = subset_inputs(inputs, set(calibration_ids) | set(test_ids))
    results = []
    for fraction in fractions:
        masked, masking = apply_masking(subset, fraction, mode, seed)
        calibration = scorer(masked, calibration_ids)
        test = scorer(masked, test_ids)
        LOGGER.info("stress mode=%s f=%s actual=%s", mode, fraction, masking["actual_fraction"])
        results.append(
            dict(fraction=fraction, masking=masking, evaluation=evaluator(calibration, test))
        )
    return dict(mode=mode, seed=seed, fractions=list(fractions), results=results)


def v3_evaluator(tables, prepared, lists) -> Evaluator:
    """Existing v3 protocol: q99 from the (re-scored) calibration Normal, strict-greater alerts."""

    def evaluate(calibration: pd.DataFrame, test: pd.DataFrame) -> Dict[str, object]:
        annotated = annotate_calibration(calibration, prepared, set(lists.calibration))
        thresholds = calibrate(annotated, set(lists.calibration), list(QUANTILES))
        scored = test.copy()
        scored["lists_hash"] = lists.lists_hash
        for name, version in prepared.versions.items():
            scored[name] = version
        report = evaluate_run(tables, lists, scored, thresholds, score_scope="test")
        main = report["main"]
        overall = main["classification"][PRIMARY_QUANTILE]
        by_case: Dict[str, Optional[float]] = {
            case: part["classification"][PRIMARY_QUANTILE]["recall"]
            for case, part in main["by_case"].items()
            if part["classification"][PRIMARY_QUANTILE]["positive_count"]
        }
        return dict(
            threshold=thresholds["thresholds"][PRIMARY_QUANTILE],
            recall=overall["recall"],
            fp=overall["fp"],
            tp=overall["tp"],
            positive_count=overall["positive_count"],
            negative_count=overall["negative_count"],
            ap=main["ap"],
            auroc=main["auroc"],
            by_case_recall=by_case,
        )

    return evaluate
