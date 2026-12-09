"""PIT and binary-reliability calibration diagnostics on calibration Normal (spec 11)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.service_paf_missing_stress import load_model_and_inputs  # noqa: E402
from src.service.modeling.paf import _PafBase  # noqa: E402
from src.service.modeling.paf_calibration import (  # noqa: E402
    binary_calibration,
    binary_probabilities,
    pit_latents,
    pit_summary,
)

LOGGER = logging.getLogger("service_paf_calibration")
FONT = 14
NOTE = (
    "A0 has no continuous predictive density, so PIT exists only for PAF/PAF-G; "
    "the asymmetry is structural and is not evidence that PAF is better calibrated."
)


def build_report(model, inputs, ids) -> dict:
    probs, targets, names = binary_probabilities(
        model, inputs, ids, names=[f"m_{name}" for name in inputs["feature_order"]]
    )
    has_density = isinstance(model, _PafBase)
    return dict(
        architecture=getattr(model, "architecture", "shared_gru"),
        windows=len(ids),
        binary=binary_calibration(probs, targets, names),
        pit=pit_summary(*pit_latents(model, inputs, ids)) if has_density else None,
        pit_available=has_density,
        asymmetry_note=NOTE,
        threshold_source_note="Same calibration Normal as the q99 threshold; PIT and reliability do not use the threshold.",
    )


def plot(report: dict, path: Path) -> None:
    plt.rcParams.update({"font.size": FONT, "axes.labelsize": FONT, "legend.fontsize": FONT})
    panels = 2 if report["pit"] else 1
    fig, axes = plt.subplots(1, panels, figsize=(7 * panels, 6), squeeze=False)
    ax = axes[0, 0]
    ax.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=2, label="ideal")
    for label, key in [("availability", "availability_pooled"), ("mask", "mask_pooled")]:
        pooled = report["binary"][key]
        if pooled is None:
            continue
        curve = pooled["reliability"]
        points = [
            (c, f)
            for c, f in zip(curve["mean_confidence"], curve["observed_frequency"])
            if c is not None
        ]
        ax.plot(*zip(*points), marker="o", linewidth=2, label=f"{label} (ECE {pooled['ece']:.3f})")
    ax.set_xlabel("predicted probability")
    ax.set_ylabel("observed frequency")
    ax.legend()
    if report["pit"]:
        density = report["pit"]["pooled_histogram"]["density"]
        ax = axes[0, 1]
        if density is not None:
            ax.bar(np.arange(20) / 20 + 0.025, density, width=0.045, color="tab:blue")
        ax.axhline(1.0, color="black", linestyle="--", linewidth=2)
        ax.set_xlabel("PIT u")
        ax.set_ylabel("density")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.output.exists():
        raise FileExistsError(args.output)
    model, inputs, _, prepared = load_model_and_inputs(args.checkpoint, args.prepared)
    report = build_report(model, inputs, sorted(prepared.lists.calibration))
    report.update(checkpoint=str(args.checkpoint), prepared=str(args.prepared))
    args.output.mkdir(parents=True)
    (args.output / "calibration.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    )
    plot(report, args.output / "calibration.png")
    LOGGER.info("wrote %s", args.output)


if __name__ == "__main__":
    main()
