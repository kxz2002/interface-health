"""Neighbor modality-availability inputs for the graph-prior gate (GPG)."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import numpy as np

LOGGER = logging.getLogger(__name__)

WINDOW_MS = 15000
NEIGHBOR_COUNT = 3
MODES = ("history", "same_window")


def load_neighbors(path: str | Path) -> dict[str, list[str]]:
    try:
        payload = json.loads(Path(path).read_text())
    except json.JSONDecodeError as error:
        raise ValueError(f"Neighbor file is not valid JSON: {path}") from error
    neighbors = payload.get("neighbors") if isinstance(payload, dict) else None
    if not isinstance(neighbors, dict) or not neighbors:
        raise ValueError(f"Neighbor file needs a nonempty 'neighbors' mapping: {path}")
    for target, listed in neighbors.items():
        if (
            not isinstance(listed, list)
            or len(listed) != NEIGHBOR_COUNT
            or not all(isinstance(item, str) for item in listed)
        ):
            raise ValueError(f"Target {target} must list exactly {NEIGHBOR_COUNT} neighbors")
        if target in listed:
            raise ValueError(f"Target {target} lists itself as a neighbor")
        if len(set(listed)) != len(listed):
            raise ValueError(f"Target {target} has duplicate neighbors")
    return {target: list(listed) for target, listed in neighbors.items()}


def neighbors_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def neighbor_inputs(prepared, inputs, neighbors: dict[str, list[str]], mode: str) -> np.ndarray:
    if mode not in MODES:
        raise ValueError(f"Unsupported neighbor mode {mode!r}; expected one of {MODES}")
    ids = list(inputs["ids"])
    identity = inputs["identity"]
    availability = np.asarray(inputs["availability"], dtype=np.float32)
    if len(identity) != len(ids) or availability.shape != (len(ids), 3):
        raise ValueError("Neighbor inputs require identity and availability aligned with ids")
    partitions = prepared.splits.set_index("sample_id").split.loc[ids].tolist()
    services = identity.canonical_service_id.tolist()
    cases = identity.case_id.tolist()
    starts = [int(value) for value in identity.window_start_ms]

    present = set(services)
    for target in sorted(present & set(neighbors)):
        absent = [name for name in neighbors[target] if name not in present]
        if absent:
            raise ValueError(f"Neighbors of {target} absent from the data: {absent}")
    uncovered = sorted(present - set(neighbors))
    if uncovered:
        raise ValueError(f"Services missing from the neighbor file: {uncovered}")

    fit_ids = set(prepared.lists.fit)
    lookup: dict[tuple, int] = {}
    for index, key in enumerate(zip(cases, services, partitions, starts)):
        if key in lookup:
            raise ValueError(f"Duplicate case/service/partition/window key: {key}")
        # Same eligibility rule as temporal_inputs history: fit-partition rows
        # outside the fit list must never feed another sample.
        if key[2] == "fit" and ids[index] not in fit_ids:
            lookup[key] = -1
        else:
            lookup[key] = index

    offset = WINDOW_MS if mode == "history" else 0
    out = np.zeros((len(ids), 3 * NEIGHBOR_COUNT + NEIGHBOR_COUNT), dtype=np.float32)
    for row, (case, service, partition, start) in enumerate(
        zip(cases, services, partitions, starts)
    ):
        for slot, neighbor in enumerate(neighbors[service]):
            found = lookup.get((case, neighbor, partition, start - offset), -1)
            if found < 0:
                continue
            out[row, 3 * slot : 3 * slot + 3] = availability[found]
            out[row, 3 * NEIGHBOR_COUNT + slot] = 1.0
    LOGGER.info(
        "Neighbor inputs built: mode=%s rows=%s neighbor_present_rate=%.4f",
        mode,
        len(ids),
        float(out[:, 3 * NEIGHBOR_COUNT :].mean()) if len(ids) else 0.0,
    )
    return out
