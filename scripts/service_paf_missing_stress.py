"""Missing-data stress of a trained temporal model with per-fraction recalibration (spec 10)."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.service_model import read_prepared, score_ids
from src.service.modeling.paf_stress import MODES, run_missing_stress, v3_evaluator
from src.service.modeling.temporal import restore_temporal_model, score_temporal, temporal_inputs

LOGGER = logging.getLogger("service_paf_missing_stress")
CSV_COLUMNS = ["fraction", "actual_fraction", "threshold", "recall", "ap", "auroc", "fp", "tp"]


def load_model_and_inputs(checkpoint_path: Path, prepared_path: Path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    tables, prepared, _ = read_prepared(prepared_path)
    config = checkpoint["config"]
    inputs = temporal_inputs(
        prepared,
        config["context_windows"],
        availability_prior=checkpoint.get("availability_prior"),
    )
    return restore_temporal_model(checkpoint, inputs), inputs, tables, prepared


def parse_fractions(text: str) -> list[float]:
    fractions = [float(part) for part in text.split(",")]
    if not fractions or any(not 0.0 <= value <= 1.0 for value in fractions):
        raise ValueError("--fractions must be comma-separated values in [0, 1]")
    return fractions


def write_outputs(output: Path, curve: dict) -> None:
    (output / "stress.json").write_text(
        json.dumps(curve, indent=2, sort_keys=True, allow_nan=False)
    )
    with (output / "stress.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in curve["results"]:
            evaluation = row["evaluation"]
            writer.writerow(
                dict(
                    fraction=row["fraction"],
                    actual_fraction=row["masking"]["actual_fraction"],
                    **{name: evaluation[name] for name in CSV_COLUMNS[2:]},
                )
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fractions", default="0,0.25,0.5,0.75")
    parser.add_argument("--mode", choices=MODES, default="modality")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.output.exists():
        raise FileExistsError(args.output)
    fractions = parse_fractions(args.fractions)
    model, inputs, tables, prepared = load_model_and_inputs(args.checkpoint, args.prepared)
    lists = prepared.lists
    curve = run_missing_stress(
        lambda masked, ids: score_temporal(model, masked, ids),
        inputs,
        set(lists.calibration),
        score_ids(lists, "test"),
        v3_evaluator(tables, prepared, lists),
        fractions,
        args.mode,
        args.seed,
    )
    curve.update(checkpoint=str(args.checkpoint), prepared=str(args.prepared))
    args.output.mkdir(parents=True)
    write_outputs(args.output, curve)
    LOGGER.info("wrote %s", args.output)


if __name__ == "__main__":
    main()
