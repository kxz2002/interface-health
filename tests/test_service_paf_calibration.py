import json

import numpy as np
import pytest
import torch
from scipy.special import ndtr

from src.service.modeling.paf import PafGFlowPredictor
from src.service.modeling.paf_calibration import (
    binary_calibration,
    binary_probabilities,
    brier_score,
    expected_calibration_error,
    pit_latents,
    pit_summary,
    reliability_curve,
)
from src.service.modeling.temporal import TemporalPredictor
from tests.test_service_paf_stress import make_inputs


def zero_flow_model():
    # all-zero parameters give mu=0, log sigma=0, so z=x: a standard-normal x is exactly PIT-uniform
    torch.manual_seed(0)
    model = PafGFlowPredictor().eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    return model


def gaussian_inputs(n=6000, observed_rate=0.8, seed=1):
    inputs = make_inputs(n=n, seed=seed)
    rng = np.random.default_rng(seed)
    inputs["observed"] = rng.random((n, 12)) < observed_rate
    inputs["values"] = np.where(inputs["observed"], rng.normal(size=(n, 12)), 0.0).astype(
        np.float32
    )
    inputs["availability"] = np.stack(
        [
            inputs["observed"][:, 0:3].any(1),
            inputs["observed"][:, 3:8].any(1),
            inputs["observed"][:, 8:12].any(1),
        ],
        axis=1,
    ).astype(np.float32)
    return inputs


def test_pit_is_uniform_for_correct_gaussian_model():
    inputs = gaussian_inputs()
    u, mask = pit_latents(zero_flow_model(), inputs, inputs["ids"])
    assert u.shape == mask.shape == (6000, 12)
    np.testing.assert_array_equal(mask, inputs["observed"])
    summary = pit_summary(u, mask)
    assert max(d["ks_statistic"] for d in summary["per_dim"]) < 0.04
    hist = np.asarray(summary["pooled_histogram"]["density"])
    assert len(hist) == 20 and hist == pytest.approx(np.ones(20), abs=0.12)
    for level, row in summary["coverage"].items():
        assert row["empirical"] == pytest.approx(float(level), abs=0.02)
    assert summary["max_ks_statistic"] == max(d["ks_statistic"] for d in summary["per_dim"])


def test_pit_detects_overconfident_model():
    inputs = gaussian_inputs()
    inputs["values"] = (inputs["values"] * 2.0).astype(np.float32)
    u, mask = pit_latents(zero_flow_model(), inputs, inputs["ids"])
    summary = pit_summary(u, mask)
    assert summary["max_ks_statistic"] > 0.15
    assert summary["coverage"]["0.5"]["empirical"] < 0.4
    assert summary["pooled_histogram"]["max_abs_deviation"] > 0.3


def test_pit_matches_ndtr_of_latent_on_observed_dims_only():
    inputs = gaussian_inputs(n=50)
    u, mask = pit_latents(zero_flow_model(), inputs, inputs["ids"])
    np.testing.assert_allclose(u[mask], ndtr(inputs["values"][mask]), rtol=1e-5)


def test_pit_with_all_dimensions_missing_has_no_nan():
    inputs = gaussian_inputs(n=40)
    inputs["observed"][:] = False
    inputs["values"][:] = 0
    inputs["availability"][:] = 0
    u, mask = pit_latents(zero_flow_model(), inputs, inputs["ids"])
    assert not mask.any() and np.isfinite(u).all()
    summary = pit_summary(u, mask)
    assert summary["observed_count"] == 0
    assert all(d["ks_statistic"] is None for d in summary["per_dim"])
    assert summary["max_ks_statistic"] is None
    assert np.isfinite(summary["pooled_histogram"]["counts"]).all()
    assert sum(summary["pooled_histogram"]["counts"]) == 0
    assert all(row["empirical"] is None for row in summary["coverage"].values())
    json.dumps(summary, allow_nan=False)


def test_pit_ids_subset_and_order_follow_requested_ids():
    inputs = gaussian_inputs(n=30)
    ids = [inputs["ids"][5], inputs["ids"][2]]
    u, mask = pit_latents(zero_flow_model(), inputs, ids)
    np.testing.assert_array_equal(mask, inputs["observed"][[2, 5]])


def test_brier_and_ece_known_values():
    p = np.array([0.0, 0.5, 1.0, 0.5])
    y = np.array([0.0, 1.0, 1.0, 0.0])
    assert brier_score(p, y) == pytest.approx((0 + 0.25 + 0 + 0.25) / 4)
    # bins: [0.0] -> bin0 acc 0 conf 0; 0.5s -> bin5 acc .5 conf .5; [1.0] -> last bin acc 1 conf 1
    assert expected_calibration_error(p, y) == pytest.approx(0.0)
    p = np.array([0.9] * 10)
    y = np.array([1.0] * 5 + [0.0] * 5)
    assert expected_calibration_error(p, y) == pytest.approx(0.4)
    assert brier_score(p, y) == pytest.approx(0.5 * 0.01 + 0.5 * 0.81)


def test_reliability_curve_bins_are_equal_width_and_include_one_in_last_bin():
    p = np.array([0.05, 0.05, 0.95, 1.0, 0.5])
    y = np.array([0, 1, 1, 1, 0])
    curve = reliability_curve(p, y, bins=10)
    assert curve["count"] == [2, 0, 0, 0, 0, 1, 0, 0, 0, 2]
    assert curve["mean_confidence"][0] == pytest.approx(0.05)
    assert curve["observed_frequency"][0] == pytest.approx(0.5)
    assert curve["observed_frequency"][1] is None
    assert curve["observed_frequency"][9] == 1.0


def test_binary_calibration_groups_and_a0_asymmetry():
    rng = np.random.default_rng(0)
    probs = rng.random((5000, 15))
    targets = (rng.random((5000, 15)) < probs).astype(float)
    names = ["resource", "execution", "log"] + [f"d{i}" for i in range(12)]
    result = binary_calibration(probs, targets, names)
    assert set(result["per_bit"]) == set(names)
    assert result["availability_pooled"]["bits"] == names[:3]
    assert result["mask_pooled"]["bits"] == names[3:]
    assert result["mask_pooled"]["ece"] < 0.03  # perfectly calibrated simulation
    assert all(len(v["reliability"]["count"]) == 10 for v in result["per_bit"].values())
    a0 = binary_calibration(probs[:, :3], targets[:, :3], names[:3])
    assert a0["mask_pooled"] is None and set(a0["per_bit"]) == set(names[:3])


def test_binary_probabilities_for_a0_and_paf():
    inputs = gaussian_inputs(n=20)
    a0 = TemporalPredictor().eval()
    probs, targets, names = binary_probabilities(a0, inputs, inputs["ids"])
    assert probs.shape == targets.shape == (20, 3) and names == ["resource", "execution", "log"]
    np.testing.assert_array_equal(targets, inputs["availability"])
    assert ((probs > 0) & (probs < 1)).all()
    paf = zero_flow_model()
    probs, targets, names = binary_probabilities(paf, inputs, inputs["ids"])
    assert probs.shape == targets.shape == (20, 15) and len(names) == 15
    np.testing.assert_allclose(probs, 0.5)  # zero parameters -> sigmoid(0)
    np.testing.assert_array_equal(targets[:, 3:], inputs["observed"].astype(float))


def test_pit_rejects_models_without_density():
    inputs = gaussian_inputs(n=5)
    with pytest.raises(ValueError, match="density"):
        pit_latents(TemporalPredictor().eval(), inputs, inputs["ids"])


def test_calibration_script_report_and_plot_on_synthetic_fixture(tmp_path):
    from scripts.service_paf_calibration import NOTE, build_report, plot

    inputs = gaussian_inputs(n=300)
    inputs["feature_order"] = [f"f{i}" for i in range(12)]
    report = build_report(zero_flow_model(), inputs, inputs["ids"])
    assert report["pit_available"] and report["asymmetry_note"] == NOTE
    json.dumps(report, allow_nan=False)
    plot(report, tmp_path / "c.png")
    assert (tmp_path / "c.png").stat().st_size > 0
    a0 = build_report(TemporalPredictor().eval(), inputs, inputs["ids"])
    assert a0["pit"] is None and a0["binary"]["mask_pooled"] is None
    plot(a0, tmp_path / "a0.png")


def test_scripts_expose_cli_and_refuse_existing_output(tmp_path):
    import subprocess
    import sys

    for script in ["service_paf_calibration.py", "service_paf_missing_stress.py"]:
        help_run = subprocess.run(
            [sys.executable, f"scripts/{script}", "--help"], capture_output=True, text=True
        )
        assert help_run.returncode == 0 and "--checkpoint" in help_run.stdout
        refused = subprocess.run(
            [
                sys.executable,
                f"scripts/{script}",
                "--checkpoint",
                "x",
                "--prepared",
                "y",
                "--output",
                str(tmp_path),
            ],
            capture_output=True,
            text=True,
        )
        assert refused.returncode != 0 and "FileExistsError" in refused.stderr
