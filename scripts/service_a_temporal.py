"""Run the isolated A-Temporal M0/M1 gates without formal training."""

from __future__ import annotations

import argparse
import itertools
import json
import platform
import sys
from pathlib import Path

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.service_model import read_prepared
from src.service.modeling.a_temporal import SUMMARY_MODES, ATemporalPredictor, temporal_summary
from src.service.modeling.temporal import temporal_inputs

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs/service/a_temporal"


def _write_json(path: Path, payload: dict) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing audit: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _synthetic_context() -> torch.Tensor:
    context = torch.zeros((2, 4, 28), dtype=torch.float32)
    context[0, :, :3] = torch.tensor([[1, 2, 4], [2, 3, 8], [4, 5, 16], [8, 9, 32]])
    context[0, :, 12:15] = 1
    context[0, :, 24:27] = 1
    context[0, :, 27] = 1
    context[1, 2:, :3] = torch.tensor([[3, 5, 7], [4, 8, 12]])
    context[1, 2:, 12:15] = 1
    context[1, 2:, 24:27] = 1
    context[1, 2:, 27] = 1
    return context


def run_synthetic_gate() -> dict:
    context = _synthetic_context()
    temporal = temporal_summary(context, "temporal")
    unordered = temporal_summary(context, "unordered")
    no_delta = temporal_summary(context, "no_delta")
    permutation_outputs = []
    for permutation in itertools.permutations(range(4)):
        permutation_outputs.append(temporal_summary(context[:, permutation], "unordered"))
    unordered_invariant = all(
        torch.allclose(unordered, output, atol=1e-6, rtol=0) for output in permutation_outputs
    )
    reversed_temporal = temporal_summary(context.flip(1), "temporal")
    temporal_sensitive = bool(not torch.allclose(temporal, reversed_temporal, atol=1e-6, rtol=0))
    no_delta_zero = bool(torch.count_nonzero(no_delta[:, 12:24]).item() == 0)
    model = ATemporalPredictor("temporal")
    prior = torch.full((2, 3), 0.25)
    full = model(context, prior, "full")
    off = model(context, prior, "off")
    zero_initialized_equal = all(torch.equal(left, right) for left, right in zip(full, off))
    history_zero = torch.zeros((1, 4, 28))
    empty_correction = model.correction(history_zero)
    empty_history_zero = bool(torch.count_nonzero(empty_correction).item() == 0)
    passed = all(
        (
            unordered_invariant,
            temporal_sensitive,
            no_delta_zero,
            zero_initialized_equal,
            empty_history_zero,
        )
    )
    return {
        "status": "pass" if passed else "fail",
        "device": "cpu",
        "checks": {
            "unordered_permutation_invariant": unordered_invariant,
            "temporal_reverse_sensitive": temporal_sensitive,
            "no_delta_slots_zero": no_delta_zero,
            "zero_initialized_full_equals_off": zero_initialized_equal,
            "empty_history_correction_zero": empty_history_zero,
        },
        "model_metadata": model.metadata(),
    }


def _summary_delta_validity(context: torch.Tensor) -> torch.Tensor:
    """Return per-field validity for the latest-minus-previous summary."""
    valid = context[..., 12:24].bool() & context[..., 27:28].bool()
    return valid.sum(dim=1) >= 2


def _masked_prediction_error(values, observed, summary):
    prediction = summary[:, :12] + summary[:, 12:24]
    mask = torch.as_tensor(observed, dtype=torch.bool)
    error = (prediction - torch.as_tensor(values, dtype=torch.float32)) ** 2
    valid = mask & torch.isfinite(error)
    if not valid.any():
        return None
    return float(error[valid].mean())


def _normal_fit_gate(prepared_path: Path) -> dict:
    _, prepared, _ = read_prepared(prepared_path)
    fit_ids = set(prepared.lists.fit)
    inputs = temporal_inputs(prepared, 4, sample_ids=sorted(fit_ids))
    identity = inputs["identity"].set_index("sample_id")
    cases = sorted(identity.loc[sorted(fit_ids), "case_id"].unique())
    folds = []
    isolation_failures = []
    for sample_id, history in inputs["history_ids"].items():
        case = str(identity.loc[sample_id, "case_id"])
        if any(str(identity.loc[item, "case_id"]) != case for item in history):
            isolation_failures.append(sample_id)
    for held_out in cases:
        held_out_ids = sorted(
            identity.index[identity.case_id.eq(held_out) & identity.index.isin(fit_ids)]
        )
        if not held_out_ids:
            continue
        indices = [inputs["ids"].index(sample_id) for sample_id in held_out_ids]
        context = torch.as_tensor(inputs["context"][indices], dtype=torch.float32)
        values = inputs["values"][indices]
        observed = inputs["observed"][indices]
        recent = temporal_summary(context, "temporal")
        reverse_diagnostic = temporal_summary(context.flip(1), "temporal")
        recent_error = _masked_prediction_error(values, observed, recent)
        reverse_error = _masked_prediction_error(values, observed, reverse_diagnostic)
        delta_validity = _summary_delta_validity(context)
        coverage = delta_validity.any(dim=1).sum().item() / len(held_out_ids)
        ratio = (
            recent_error / reverse_error
            if recent_error is not None and reverse_error not in (None, 0.0)
            else None
        )
        folds.append(
            {
                "held_out_case": held_out,
                "held_out_ids": len(held_out_ids),
                "summary_coverage": coverage,
                "recent_mse": recent_error,
                "reverse_order_diagnostic_mse": reverse_error,
                "recent_over_reverse_order_diagnostic": ratio,
                "status": (
                    "eligible" if len(held_out_ids) >= 100 and coverage >= 0.8 else "insufficient"
                ),
            }
        )
    usable = [
        fold
        for fold in folds
        if fold["status"] == "eligible" and fold["recent_over_reverse_order_diagnostic"] is not None
    ]
    ratios = [fold["recent_over_reverse_order_diagnostic"] for fold in usable]
    signal_passes = sum(ratio <= 0.95 for ratio in ratios)
    pooled_recent = sum(fold["recent_mse"] for fold in usable) if usable else None
    pooled_reverse = (
        sum(fold["reverse_order_diagnostic_mse"] for fold in usable) if usable else None
    )
    pooled_ratio = (
        pooled_recent / pooled_reverse
        if pooled_recent is not None and pooled_reverse not in (None, 0.0)
        else None
    )
    status = "not_run"
    reasons = []
    if len(cases) < 3:
        reasons.append("fewer_than_three_normal_fit_cases")
    if isolation_failures:
        status = "fail"
        reasons.append("history_crosses_case_boundary")
    if sum(fold["status"] == "eligible" for fold in folds) < 3:
        reasons.append("insufficient_fold_coverage")
    elif len(usable) < 3:
        reasons.append("insufficient_reverse_order_diagnostic_ratios")
    elif signal_passes < 2 or pooled_ratio is None or pooled_ratio > 1.0:
        status = "fail"
        reasons.append("reverse_order_diagnostic_failed")
    reasons.append("true_unordered_control_not_run")
    return {
        "status": status,
        "device": "cpu",
        "prepared": str(prepared_path),
        "fit_case_count": len(cases),
        "fit_cases": cases,
        "folds": folds,
        "reverse_order_diagnostic_signal_folds": signal_passes,
        "pooled_recent_over_reverse_order_diagnostic": pooled_ratio,
        "case_isolation_failures": isolation_failures[:20],
        "unordered_control": {
            "status": "not_run",
            "reason": "requires a separately trained same-capacity control; this gate does not select parameters",
        },
        "normal_alarm_gate": {"status": "not_run", "reason": "no_trained_candidate_in_M1"},
        "reasons": reasons,
    }


def validate_configs() -> dict:
    configs = {}
    for path in sorted(CONFIG_DIR.glob("A-Temporal*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["summary_mode"] not in SUMMARY_MODES:
            raise ValueError(f"Invalid summary mode in {path}")
        configs[path.stem] = payload
    return {"status": "pass", "configs": configs}


def _overall_status(synthetic: dict, normal_fit: dict) -> str:
    """Aggregate the gate without allowing an absent or failed real gate to pass."""
    statuses = (
        synthetic.get("status"),
        normal_fit.get("status"),
        normal_fit.get("unordered_control", {}).get("status"),
    )
    if "fail" in statuses:
        return "fail"
    return "pass" if all(status == "pass" for status in statuses) else "not_run"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("validate-config")
    subparsers.add_parser("gate-synthetic")
    normal = subparsers.add_parser("gate-normal-fit")
    normal.add_argument("--prepared", type=Path, required=True)
    gate = subparsers.add_parser("gate")
    gate.add_argument("--output", type=Path, required=True)
    gate.add_argument("--prepared", type=Path)
    args = parser.parse_args(argv)
    if args.command == "validate-config":
        print(json.dumps(validate_configs(), indent=2, sort_keys=True))
        return 0
    if args.command == "gate-synthetic":
        report = run_synthetic_gate()
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["status"] == "pass" else 2
    if args.command == "gate-normal-fit":
        report = _normal_fit_gate(args.prepared)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0 if report["status"] == "pass" else 2
    report = {
        "schema": "service-a-temporal-gate-v2",
        "runtime": {"python": platform.python_version(), "torch": torch.__version__},
        "m0": json.loads((CONFIG_DIR / "m0_protocol.json").read_text(encoding="utf-8")),
        "config": validate_configs(),
        "synthetic": run_synthetic_gate(),
    }
    if args.prepared is not None:
        report["normal_fit"] = _normal_fit_gate(args.prepared)
    else:
        report["normal_fit"] = {"status": "not_run", "reason": "--prepared not supplied"}
    report["formal_gpu_training"] = "not_started"
    report["shared_core_modified"] = False
    report["status"] = _overall_status(report["synthetic"], report["normal_fit"])
    _write_json(args.output, report)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "pass" else 2


if __name__ == "__main__":
    raise SystemExit(main())
