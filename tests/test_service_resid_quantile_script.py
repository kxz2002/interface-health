import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts import service_resid_q90 as b_script
from scripts import service_resid_quantile as script
from src.service.modeling import resid_q90, resid_quantile
from tests.test_service_resid_q90_script import synthetic_cache

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/service/tt_gru_resid_quantile_gpu_b_v1.json"


def informative_cache(seed=0, fit=200):
    # r 的尺度随隐状态变化，D 才有 C 学不到的信号；C 的打乱会切断这层对应关系。
    cache, label, case = synthetic_cache(seed, fit=fit)
    scale = 1.0 + 4.0 / (1.0 + np.exp(-3.0 * cache["hidden"][:, 0]))
    r = np.where(cache["observed"], cache["r"] * scale[:, None], 0.0)
    cache["r"] = r
    cache["value_loss"] = r.sum(1) / np.maximum(cache["observed"].sum(1), 1)
    cache["a0_score"] = cache["value_loss"] + cache["availability_loss"]
    cache["hidden"] = cache["hidden"].astype(np.float32)
    cache["r"] = cache["r"].astype(np.float32)
    return cache, label, case


def fit_mask(cache):
    return np.asarray(cache["split"]) == "fit"


def test_config_file_passes_and_fixed_values():
    config = json.loads(CONFIG_PATH.read_text())
    assert script.validate_config(config) == config
    assert config["schema_version"] == "service-gru-resid-quantile-v1"
    assert config["variants"] == ["C1", "D1"]
    assert (config["learning_rate"], config["batch_size"], config["epochs"]) == (1e-3, 256, 50)
    assert CONFIG_PATH.name.startswith("tt_gru_")


@pytest.mark.parametrize(
    "key,value",
    [
        ("schema_version", "service-gru-resid-quantile-v2"),
        ("variants", ["C1", "D1", "C2"]),
        ("variants", ["D1", "C1"]),
        ("learning_rate", 3e-3),
        ("batch_size", 128),
        ("epochs", 51),
        ("tau", 0.95),
        ("embedding_dim", 8),
        ("mlp_hidden", 128),
        ("relative_floor", 0.2),
        ("absolute_floor", 1e-3),
        ("shrinkage_count", 16),
        ("quantile", 0.95),
    ],
)
def test_config_mismatch_rejected(key, value):
    config = json.loads(CONFIG_PATH.read_text())
    config[key] = value
    with pytest.raises(ValueError, match="config"):
        script.validate_config(config)


def test_config_extra_or_missing_key_rejected():
    config = json.loads(CONFIG_PATH.read_text())
    with pytest.raises(ValueError, match="config"):
        script.validate_config({**config, "device": "cuda"})
    del config["tau"]
    with pytest.raises(ValueError, match="config"):
        script.validate_config(config)


def test_config_agrees_with_module_constants():
    config = json.loads(CONFIG_PATH.read_text())
    assert config["embedding_dim"] == resid_quantile.EMBEDDING_DIM
    assert config["mlp_hidden"] == resid_quantile.MLP_HIDDEN
    assert config["tau"] == resid_quantile.TAU
    assert config["relative_floor"] == resid_q90.RELATIVE_FLOOR
    assert config["absolute_floor"] == resid_q90.ABSOLUTE_FLOOR
    assert config["shrinkage_count"] == resid_q90.SHRINKAGE_COUNT
    assert config["quantile"] == resid_q90.QUANTILE


def _argv(tmp_path, config, out_c, out_d, seed="1"):
    return [
        *[f"--{name}={tmp_path / name}" for name in ("prepared", "preparation", "label-bundle")],
        f"--b-run={tmp_path / 'b-run'}",
        f"--config={config}",
        f"--output-c={out_c}",
        f"--output-d={out_d}",
        f"--seed={seed}",
        f"--tracking-uri=sqlite:///{tmp_path}/mlflow.db",
    ]


@pytest.mark.parametrize("which", ["c", "d"])
def test_existing_output_directory_raises_before_any_input_is_read(tmp_path, which):
    out = {"c": tmp_path / "c", "d": tmp_path / "d"}
    out[which].mkdir()
    with pytest.raises(FileExistsError):
        script.main(_argv(tmp_path, CONFIG_PATH, out["c"], out["d"]))


def test_mismatched_config_raises_before_any_input_is_read(tmp_path):
    config = json.loads(CONFIG_PATH.read_text())
    config["epochs"] = 10
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="config"):
        script.main(_argv(tmp_path, bad, tmp_path / "c", tmp_path / "d"))
    assert not (tmp_path / "c").exists() and not (tmp_path / "d").exists()


def test_seed_outside_frozen_set_rejected(tmp_path):
    with pytest.raises(SystemExit):
        script.main(_argv(tmp_path, CONFIG_PATH, tmp_path / "c", tmp_path / "d", seed="3"))


def test_epoch_override_is_only_allowed_in_smoke_mode(tmp_path):
    with pytest.raises(SystemExit):
        script.main([*_argv(tmp_path, CONFIG_PATH, tmp_path / "c", tmp_path / "d"), "--epochs=3"])


def test_full_mode_requires_every_input(tmp_path):
    with pytest.raises(SystemExit):
        script.main([f"--config={CONFIG_PATH}", "--seed=1"])


def test_help_is_available():
    result = subprocess.run(
        [sys.executable, "scripts/service_resid_quantile.py", "--help"],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    for flag in [
        "--prepared",
        "--preparation",
        "--label-bundle",
        "--b-run",
        "--config",
        "--output-c",
        "--output-d",
        "--seed",
        "--tracking-uri",
        "--smoke-cache-dir",
        "--smoke-output",
        "--epochs",
    ]:
        assert flag in result.stdout


def test_evaluation_scope_checks_are_the_b_arm_functions():
    # 评价口径不得与 B 分叉：同一函数对象，而不是复制的副本。
    assert script.check_evaluation_counts is b_script.check_evaluation_counts
    assert script.per_case_table is b_script.per_case_table
    assert script.fit_normal_mask is b_script.fit_normal_mask
    assert script.calibration_mask is b_script.calibration_mask
    assert script.EXPECTED_COUNTS == (3141, 289, 2852)


def test_arm_hidden_c_is_a_fixed_point_free_within_service_permutation_per_split():
    cache, _, _ = informative_cache()
    hidden = script.arm_hidden(cache, seed=1)
    np.testing.assert_array_equal(hidden["D"], cache["hidden"])
    again = script.arm_hidden(cache, seed=1)
    np.testing.assert_array_equal(hidden["C"], again["C"])
    split, service = np.asarray(cache["split"]), np.asarray(cache["service"])
    for part in ("fit", "calibration", "test"):
        for name in sorted(set(service.tolist())):
            rows = np.flatnonzero((split == part) & (service == name))
            original, shuffled = cache["hidden"][rows], hidden["C"][rows]
            assert not np.any(np.all(original == shuffled, axis=1))
            assert sorted(map(tuple, original.tolist())) == sorted(map(tuple, shuffled.tolist()))


def test_training_is_deterministic_and_c_d_start_from_identical_weights():
    cache, _, _ = informative_cache()
    first = script.train_arms(cache, fit_mask(cache), seed=1, epochs=3)
    second = script.train_arms(cache, fit_mask(cache), seed=1, epochs=3)
    for arm in ("C", "D"):
        assert first["history"][arm] == second["history"][arm]
        for name, value in first["nets"][arm].state_dict().items():
            assert torch.equal(value, second["nets"][arm].state_dict()[name])
    initial = script.train_arms(cache, fit_mask(cache), seed=1, epochs=0)
    for name, value in initial["nets"]["C"].state_dict().items():
        assert torch.equal(value, initial["nets"]["D"].state_dict()[name])


def test_training_reads_fit_rows_only():
    cache, _, _ = informative_cache()
    base = script.train_arms(cache, fit_mask(cache), seed=1, epochs=3)
    tampered = copy.deepcopy(cache)
    other = ~fit_mask(cache)
    tampered["r"][other] = 1e6 * tampered["observed"][other]
    tampered["hidden"][other] = 1e3
    again = script.train_arms(tampered, fit_mask(tampered), seed=1, epochs=3)
    for arm in ("C", "D"):
        for name, value in base["nets"][arm].state_dict().items():
            assert torch.equal(value, again["nets"][arm].state_dict()[name])


def test_training_freezes_inputs_and_logs_one_loss_per_epoch():
    cache, _, _ = informative_cache()
    before = copy.deepcopy(cache)
    result = script.train_arms(cache, fit_mask(cache), seed=1, epochs=4)
    for name in before:
        np.testing.assert_array_equal(before[name], cache[name])
    assert set(result["history"]) == {"C", "D"}
    assert all(len(values) == 4 for values in result["history"].values())
    assert result["vocabulary"] == sorted(set(cache["service"][fit_mask(cache)].tolist()))


def test_training_loss_decreases_and_current_window_hidden_helps_on_informative_data():
    cache, _, _ = informative_cache()
    result = script.train_arms(cache, fit_mask(cache), seed=1, epochs=300)
    for arm in ("C", "D"):
        assert result["history"][arm][-1] < result["history"][arm][0]
    assert result["history"]["D"][-1] < result["history"]["C"][-1]


def test_training_rejects_unknown_service_outside_fit_vocabulary():
    cache, _, _ = informative_cache()
    cache = copy.deepcopy(cache)
    cache["service"] = cache["service"].astype("<U8")
    last_test = np.flatnonzero(cache["split"] == "test")[-1]
    cache["service"][last_test] = "svc-new"
    result = script.train_arms(cache, fit_mask(cache), seed=1, epochs=1)
    floor = np.full(12, 1e-4)
    with pytest.raises(ValueError, match="unknown service"):
        script.score_arms(result["nets"], cache, floor, seed=1)


def good_history(epochs=5):
    return {arm: [1.0 - 0.1 * i for i in range(epochs)] for arm in ("C", "D")}


def test_check_training_accepts_decreasing_finite_history():
    script.check_training(good_history(), epochs=5)


@pytest.mark.parametrize(
    "mutate,message",
    [
        (lambda h: h["C"].__setitem__(2, float("nan")), "finite"),
        (lambda h: h["D"].__setitem__(1, float("inf")), "finite"),
        (lambda h: h["D"].__setitem__(-1, 2.0), "decrease"),
        (lambda h: h["C"].pop(), "epoch"),
    ],
)
def test_check_training_rejects_bad_history(mutate, message):
    history = good_history()
    mutate(history)
    with pytest.raises(ValueError, match=message):
        script.check_training(history, epochs=5)


def test_check_training_failure_is_logged(caplog):
    history = good_history()
    history["C"][0] = float("nan")
    with caplog.at_level("ERROR"):
        with pytest.raises(ValueError):
            script.check_training(history, epochs=5)
    assert any("training check failed" in record.message for record in caplog.records)


def test_score_arms_thresholds_are_calibration_q99_and_follow_b1_formula():
    cache, _, _ = informative_cache()
    result = script.train_arms(cache, fit_mask(cache), seed=1, epochs=3)
    floor = np.full(12, 1e-3)
    scored = script.score_arms(result["nets"], cache, floor, seed=1)
    calibration = np.asarray(cache["split"]) == "calibration"
    assert set(scored["scores"]) == {"C1", "D1"}
    for name, values in scored["scores"].items():
        assert values.shape == (len(cache["split"]),) and np.isfinite(values).all()
        expected = float(np.quantile(values[calibration], 0.99, method="linear"))
        assert scored["thresholds"][name] == expected
    qhat = resid_quantile.predict_q90(result["nets"]["D"], cache["hidden"], cache["service"])
    expected_d1 = resid_quantile.score_quantile_b1(
        result["nets"]["D"],
        cache["hidden"],
        cache["service"],
        cache["r"],
        cache["observed"],
        cache["availability_loss"],
        floor,
    )
    np.testing.assert_allclose(scored["scores"]["D1"], expected_d1)
    np.testing.assert_allclose(scored["qhat"]["D"], qhat)


def test_score_arms_c_uses_shuffled_hidden_and_d_the_original():
    cache, _, _ = informative_cache()
    result = script.train_arms(cache, fit_mask(cache), seed=1, epochs=3)
    floor = np.full(12, 1e-3)
    scored = script.score_arms(result["nets"], cache, floor, seed=1)
    shuffled = script.arm_hidden(cache, seed=1)["C"]
    direct = resid_quantile.predict_q90(result["nets"]["C"], shuffled, cache["service"])
    np.testing.assert_allclose(scored["qhat"]["C"], direct)


def test_run_core_is_label_independent_for_scores_and_thresholds():
    cache, label, case = informative_cache()
    base = script.run_core(cache, label, case, seed=1, epochs=3)
    changed = label.copy()
    test = np.asarray(cache["split"]) == "test"
    changed[test] = 1.0 - changed[test]
    other = script.run_core(cache, changed, case, seed=1, epochs=3)
    for name in ("A0", "B1", "C1", "D1"):
        np.testing.assert_array_equal(base["scores"][name], other["scores"][name])
        assert base["thresholds"][name] == other["thresholds"][name]


def test_run_core_pairs_a0_and_b1_with_the_b_arm_core():
    cache, label, case = informative_cache()
    core = script.run_core(cache, label, case, seed=1, epochs=2)
    b_core = b_script.run_core(cache, label, case)
    np.testing.assert_array_equal(core["scores"]["A0"], cache["a0_score"])
    np.testing.assert_array_equal(core["scores"]["B1"], b_core["scores"]["B1"])
    assert core["thresholds"]["B1"] == b_core["thresholds"]["B1"]
    assert core["thresholds"]["A0"] == float(
        np.quantile(cache["a0_score"][core["calibration_mask"]], 0.99, method="linear")
    )


def test_run_core_rejects_fit_label_contamination():
    cache, label, case = informative_cache()
    label = label.copy()
    label[np.flatnonzero(fit_mask(cache))[0]] = 1.0
    with pytest.raises(ValueError, match="fit"):
        script.run_core(cache, label, case, seed=1, epochs=2)


def test_run_core_diagnostics_cover_spec_section_6_for_both_arms():
    cache, label, case = informative_cache()
    core = script.run_core(cache, label, case, seed=1, epochs=2)
    diagnostics = core["diagnostics"]
    assert "d1_fit_over_calibration_q90" in diagnostics
    for arm in ("C", "D"):
        entry = diagnostics[arm]
        assert set(entry) == {
            "d2_constant_field_share",
            "d3_preserve_positive_exceedance",
            "d4_value_loss_stability",
            "d5_calibration_coverage",
        }
        coverage = entry["d5_calibration_coverage"]
        assert 0.0 <= coverage["overall_coverage"] <= 1.0
        assert set(coverage["per_field"]) == set(script.FIELDS)
        assert set(coverage["corr_with_b_reference"]) == set(script.FIELDS)
    json.dumps(diagnostics, allow_nan=False)


def test_d5_coverage_is_fraction_of_observed_calibration_positions_below_qhat():
    cache, _, _ = informative_cache()
    calibration = np.asarray(cache["split"]) == "calibration"
    size = len(calibration)
    qhat = np.full((size, 12), 0.5)
    reference = b_script.fit_q90_reference(
        cache["r"], cache["observed"], cache["service"], fit_mask(cache)
    )
    result = script.d5_calibration_coverage(qhat, cache, calibration, reference)
    observed = cache["observed"][calibration]
    covered = (cache["r"][calibration] <= 0.5) & observed
    assert result["overall_coverage"] == pytest.approx(covered.sum() / observed.sum())
    # q̂ 恒定时相关系数没有定义，必须写 None，不能写 NaN。
    assert all(value is None for value in result["corr_with_b_reference"].values())


def test_d5_correlation_is_one_when_qhat_equals_the_b_reference():
    cache, _, _ = informative_cache()
    calibration = np.asarray(cache["split"]) == "calibration"
    reference = b_script.fit_q90_reference(
        cache["r"], cache["observed"], cache["service"], fit_mask(cache)
    )
    qhat = np.stack([reference.q90[name] for name in cache["service"].tolist()])
    qhat = qhat * np.where(np.arange(len(qhat)) % 2, 1.0, 1.0)[:, None]
    result = script.d5_calibration_coverage(qhat, cache, calibration, reference)
    values = [v for v in result["corr_with_b_reference"].values() if v is not None]
    assert values and all(v == pytest.approx(1.0) for v in values)


def test_arm_d3_marks_missing_case_instead_of_guessing():
    cache, label, case = informative_cache()
    case = np.array([name.replace("DISKIO_preserve", "other") for name in case])
    size = len(case)
    bounds = np.full((size, 12), 1.0)
    evaluation = np.asarray(cache["split"]) == "test"
    result = script.arm_d3(cache, label, case, bounds, evaluation)
    assert result["DISKIO_preserve"]["status"] == "case_not_found"
    assert result["CPU_preserve"]["status"] == "ok"


def test_arm_d2_share_counts_constant_field_excess():
    cache, label, _ = informative_cache()
    calibration = np.asarray(cache["split"]) == "calibration"
    evaluation = np.asarray(cache["split"]) == "test"
    cache = copy.deepcopy(cache)
    cache["r"][:, 2] = np.where(cache["observed"][:, 2], 5.0, 0.0)
    bounds = np.full((len(label), 12), 1e9)
    bounds[:, 2] = 1.0
    result = script.arm_d2(cache, label, bounds, calibration, evaluation)
    group = result["groups"]["calibration_normal"]
    assert group["share"] == pytest.approx(1.0)
    assert group["per_field"]["process_count"] == pytest.approx(1.0)


def test_arm_d4_matches_manual_mean_and_std():
    cache, label, _ = informative_cache()
    calibration = np.asarray(cache["split"]) == "calibration"
    evaluation = np.asarray(cache["split"]) == "test"
    excess = np.linspace(0.0, 1.0, len(label))
    result = script.arm_d4(cache, label, excess, calibration, evaluation)
    stats = result["excess"]["calibration_normal"]
    assert stats["mean"] == pytest.approx(excess[calibration].mean())
    assert stats["std"] == pytest.approx(excess[calibration].std())


def _write_smoke_cache(directory, cache, seed=1):
    directory.mkdir()
    b_script.save_cache(directory / "cache.npz", cache)
    (directory / "config.json").write_text(
        json.dumps(
            {
                **json.loads(
                    Path(b_script.__file__)
                    .parent.parent.joinpath("configs/service/tt_gru_resid_q90_gpu_b_v1.json")
                    .read_text()
                ),
                "seed": seed,
            }
        )
    )
    (directory / "provenance.json").write_text("{}")


def test_smoke_trains_checks_scores_and_never_reports_label_metrics(tmp_path):
    cache, _, _ = informative_cache()
    source = tmp_path / "cache"
    _write_smoke_cache(source, cache)
    out = tmp_path / "smoke"
    script.main([f"--smoke-cache-dir={source}", f"--smoke-output={out}", "--epochs=3"])
    report = json.loads((out / "smoke_report.json").read_text())
    assert report["smoke"] is True and report["epochs"] == 3 and report["seed"] == 1
    assert report["rows"] == {
        part: int((cache["split"] == part).sum()) for part in ("fit", "calibration", "test")
    }
    assert set(report["thresholds"]) == {"A0", "B1", "C1", "D1"}
    assert all(len(values) == 3 for values in report["train_pinball"].values())
    assert report["checks"]["finite_scores"] and report["checks"]["loss_decreased"]
    assert not any(key in report for key in ("headline_metrics", "ap", "auroc", "per_case"))
    assert not (out / "headline_metrics.json").exists()


def test_smoke_refuses_to_overwrite_and_to_write_outside_tmp_or_into_outputs(tmp_path):
    cache, _, _ = informative_cache()
    source = tmp_path / "cache"
    _write_smoke_cache(source, cache)
    existing = tmp_path / "exists"
    existing.mkdir()
    with pytest.raises(FileExistsError):
        script.main([f"--smoke-cache-dir={source}", f"--smoke-output={existing}", "--epochs=1"])
    with pytest.raises(ValueError, match="smoke"):
        script.main([f"--smoke-cache-dir={source}", "--smoke-output=outputs/service/x"])
    with pytest.raises(ValueError, match="smoke"):
        script.main([f"--smoke-cache-dir={source}", f"--smoke-output={ROOT / 'smoke-out'}"])


def test_smoke_rejects_cache_with_a_seed_outside_the_frozen_set(tmp_path):
    cache, _, _ = informative_cache()
    source = tmp_path / "cache"
    _write_smoke_cache(source, cache, seed=7)
    with pytest.raises(ValueError, match="seed"):
        script.main(
            [f"--smoke-cache-dir={source}", f"--smoke-output={tmp_path / 'o'}", "--epochs=1"]
        )


def test_smoke_rejects_tampered_cache(tmp_path):
    cache, _, _ = informative_cache()
    cache = copy.deepcopy(cache)
    cache["hidden"][3, 0] = np.nan
    source = tmp_path / "cache"
    _write_smoke_cache(source, cache)
    with pytest.raises(ValueError, match="hidden|finite"):
        script.main(
            [f"--smoke-cache-dir={source}", f"--smoke-output={tmp_path / 'o'}", "--epochs=1"]
        )
