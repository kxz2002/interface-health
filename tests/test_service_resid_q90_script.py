import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts import service_resid_q90 as script
from src.service.modeling.resid_q90 import excess_loss, fit_q90_reference, score_b1, score_b2

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/service/tt_gru_resid_q90_gpu_b_v1.json"
CONSTANT_INDEX = [2, 7, 9, 11]


def synthetic_cache(seed=0, fit=60, cal=40, test=30):
    rng = np.random.default_rng(seed)
    sample_id, service, split, case, label = [], [], [], [], []
    for name, scale in ("svc-a", 1.0), ("svc-b", 3.0):
        for part, count in (("fit", fit), ("calibration", cal), ("test", test)):
            for i in range(count):
                sample_id.append(f"{name}-{part}-{i:03}")
                service.append(name)
                split.append(part)
                if part != "test":
                    case.append("normal_run")
                    label.append(0.0)
                elif i % 3 == 0:
                    case.append("tt_CPU_preserve" if name == "svc-a" else "tt_DISKIO_preserve")
                    label.append(1.0)
                else:
                    case.append("normal_test")
                    label.append(0.0)
    size = len(sample_id)
    r = rng.chisquare(1.0, size=(size, 12)) * np.array(service_scale(service))[:, None]
    r[:, CONSTANT_INDEX] = 0.0
    split = np.array(split)
    label = np.array(label)
    positive = (split == "test") & (label == 1.0)
    r[np.ix_(positive, [0, 1])] *= 40.0
    observed = rng.random((size, 12)) > 0.05
    observed[:, CONSTANT_INDEX] = True
    r = np.where(observed, r, 0.0)
    value_loss = r.sum(1) / np.maximum(observed.sum(1), 1)
    availability = rng.uniform(0.05, 0.2, size)
    cache = dict(
        sample_id=np.array(sample_id),
        service=np.array(service),
        split=split,
        r=r,
        observed=observed,
        availability_loss=availability,
        a0_score=value_loss + availability,
        hidden=rng.normal(size=(size, 32)),
        value_loss=value_loss,
    )
    return cache, label, np.array(case)


def service_scale(service):
    return [1.0 if name == "svc-a" else 3.0 for name in service]


def run(cache, label, case):
    return script.run_core(cache, label, case)


def test_config_file_passes_and_fixed_values():
    config = json.loads(CONFIG_PATH.read_text())
    assert script.validate_config(config) == config
    assert config["schema_version"] == "service-gru-resid-q90-v1"
    assert CONFIG_PATH.name.startswith("tt_gru_")


@pytest.mark.parametrize(
    "key,value",
    [
        ("schema_version", "service-gru-resid-q90-v2"),
        ("shrinkage_count", 16),
        ("relative_floor", 0.1000001),
        ("absolute_floor", 1e-3),
        ("quantile", 0.95),
        ("variants", ["B2", "B1"]),
        ("variants", ["B1"]),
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
    del config["quantile"]
    with pytest.raises(ValueError, match="config"):
        script.validate_config(config)


def _argv(tmp_path, config, output, seed="1"):
    return [
        *[f"--{name}={tmp_path / name}" for name in ("prepared", "preparation", "label-bundle")],
        f"--baseline-run={tmp_path / 'baseline'}",
        f"--config={config}",
        f"--output={output}",
        f"--seed={seed}",
        f"--tracking-uri=sqlite:///{tmp_path}/mlflow.db",
    ]


def test_existing_output_directory_raises_before_any_input_is_read(tmp_path):
    output = tmp_path / "run"
    output.mkdir()
    with pytest.raises(FileExistsError):
        script.main(_argv(tmp_path, CONFIG_PATH, output))


def test_mismatched_config_raises_before_any_input_is_read(tmp_path):
    config = json.loads(CONFIG_PATH.read_text())
    config["quantile"] = 0.95
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="config"):
        script.main(_argv(tmp_path, bad, tmp_path / "run"))
    assert not (tmp_path / "run").exists()


def test_seed_outside_frozen_set_rejected(tmp_path):
    with pytest.raises(SystemExit):
        script.main(_argv(tmp_path, CONFIG_PATH, tmp_path / "run", seed="3"))


def test_help_is_available():
    result = subprocess.run(
        [sys.executable, "scripts/service_resid_q90.py", "--help"],
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    for flag in [
        "--prepared",
        "--preparation",
        "--label-bundle",
        "--baseline-run",
        "--config",
        "--output",
        "--seed",
        "--tracking-uri",
    ]:
        assert flag in result.stdout


def test_fit_normal_mask_is_exactly_fit_rows_and_requires_normal_labels():
    cache, label, _ = synthetic_cache()
    mask = script.fit_normal_mask(cache["split"], label)
    assert mask.dtype == bool
    np.testing.assert_array_equal(mask, cache["split"] == "fit")
    for bad in (1.0, np.nan):
        broken = label.copy()
        broken[np.flatnonzero(mask)[0]] = bad
        with pytest.raises(ValueError, match="fit"):
            script.fit_normal_mask(cache["split"], broken)
    with pytest.raises(ValueError, match="fit"):
        script.fit_normal_mask(np.array(["test", "calibration"]), np.zeros(2))


def test_calibration_mask_requires_normal_labels():
    cache, label, _ = synthetic_cache()
    mask = script.calibration_mask(cache["split"], label)
    np.testing.assert_array_equal(mask, cache["split"] == "calibration")
    broken = label.copy()
    broken[np.flatnonzero(mask)[0]] = 1.0
    with pytest.raises(ValueError, match="calibration"):
        script.calibration_mask(cache["split"], broken)


def test_reference_is_fit_only_and_scores_follow_t2_functions():
    cache, label, case = synthetic_cache()
    out = run(cache, label, case)
    fit = cache["split"] == "fit"
    expected = fit_q90_reference(cache["r"], cache["observed"], cache["service"], fit)
    for name in expected.services:
        np.testing.assert_array_equal(out["reference"].q90[name], expected.q90[name])
    excess = excess_loss(cache["r"], cache["observed"], cache["service"], expected)
    np.testing.assert_array_equal(out["excess"], excess)
    np.testing.assert_array_equal(out["scores"]["B1"], score_b1(excess, cache["availability_loss"]))
    np.testing.assert_array_equal(out["scores"]["B2"], score_b2(cache["a0_score"], excess))


def test_threshold_is_calibration_normal_q99_of_each_variant():
    cache, label, case = synthetic_cache()
    out = run(cache, label, case)
    calibration = cache["split"] == "calibration"
    assert set(out["thresholds"]) == {"B1", "B2"}
    for variant, values in out["scores"].items():
        assert out["thresholds"][variant] == pytest.approx(
            np.quantile(values[calibration], 0.99, method="linear"), rel=0, abs=1e-12
        )


def test_thresholds_and_reference_ignore_test_windows():
    cache, label, case = synthetic_cache()
    base = run(cache, label, case)
    changed = copy.deepcopy(cache)
    test = changed["split"] == "test"
    changed["r"][test] *= 1000.0
    changed["a0_score"][test] += 5.0
    other = run(changed, label, case)
    assert other["thresholds"] == base["thresholds"]
    for name in base["reference"].services:
        np.testing.assert_array_equal(other["reference"].q90[name], base["reference"].q90[name])
    assert not np.array_equal(other["scores"]["B1"][test], base["scores"]["B1"][test])


def test_thresholds_do_move_with_calibration_scores():
    cache, label, case = synthetic_cache()
    base = run(cache, label, case)
    changed = copy.deepcopy(cache)
    calibration = changed["split"] == "calibration"
    changed["r"][calibration] *= 3.0
    other = run(changed, label, case)
    assert other["thresholds"]["B1"] != base["thresholds"]["B1"]


def test_labels_never_change_reference_scores_or_thresholds():
    cache, label, case = synthetic_cache()
    base = run(cache, label, case)
    flipped = label.copy()
    test = cache["split"] == "test"
    flipped[test] = 1.0 - flipped[test]
    other = run(cache, flipped, case)
    assert other["thresholds"] == base["thresholds"]
    for variant in ("B1", "B2"):
        np.testing.assert_array_equal(other["scores"][variant], base["scores"][variant])
    for name in base["reference"].services:
        np.testing.assert_array_equal(other["reference"].q90[name], base["reference"].q90[name])
    assert other["diagnostics"] != base["diagnostics"]


def test_fit_label_contamination_aborts_core():
    cache, label, case = synthetic_cache()
    label[np.flatnonzero(cache["split"] == "fit")[0]] = 1.0
    with pytest.raises(ValueError, match="fit"):
        run(cache, label, case)


def test_diagnostics_have_every_preregistered_field_and_no_d_arm_field():
    cache, label, case = synthetic_cache()
    diagnostics = run(cache, label, case)["diagnostics"]
    assert set(diagnostics) == {
        "d1_fit_over_calibration_q90",
        "d2_constant_field_share",
        "d3_preserve_positive_exceedance",
        "d4_value_loss_stability",
    }
    json.dumps(diagnostics, allow_nan=False)
    d1 = diagnostics["d1_fit_over_calibration_q90"]
    assert set(d1["by_service"]) == {"svc-a", "svc-b"}
    assert set(d1["by_service"]["svc-a"]) == {"fit_q90", "calibration_q90", "ratio"}
    assert set(d1["by_field"]) == set(script.FIELDS)
    d2 = diagnostics["d2_constant_field_share"]
    assert d2["fields"] == [
        "process_count",
        "error_rate",
        "unmatched_count",
        "matched_template_count",
    ]
    assert set(d2["groups"]) == {
        "calibration_normal",
        "calibration_normal_top1pct",
        "test_normal",
        "test_positive",
    }
    d3 = diagnostics["d3_preserve_positive_exceedance"]
    assert set(d3) == {"CPU_preserve", "DISKIO_preserve"}
    assert set(diagnostics["d4_value_loss_stability"]) == {
        "b_excess",
        "a0_value_loss",
    }
    for part in diagnostics["d4_value_loss_stability"].values():
        assert set(part) == {"calibration_normal", "test_normal", "test_positive"}
        assert set(part["calibration_normal"]) == {"count", "mean", "std"}


def test_d1_ratio_is_reference_over_calibration_q90():
    cache, label, case = synthetic_cache()
    out = run(cache, label, case)
    rows = (cache["split"] == "calibration") & (cache["service"] == "svc-a")
    observed = cache["observed"][rows, 0]
    held_out = np.quantile(cache["r"][rows, 0][observed], 0.9)
    entry = out["diagnostics"]["d1_fit_over_calibration_q90"]["by_service"]["svc-a"]
    assert entry["calibration_q90"][0] == pytest.approx(held_out)
    assert entry["fit_q90"][0] == pytest.approx(out["reference"].q90["svc-a"][0])
    assert entry["ratio"][0] == pytest.approx(out["reference"].q90["svc-a"][0] / held_out)


def test_d1_ratio_is_null_when_calibration_q90_is_zero():
    cache, label, case = synthetic_cache()
    out = run(cache, label, case)
    entry = out["diagnostics"]["d1_fit_over_calibration_q90"]["by_service"]["svc-a"]
    for index in CONSTANT_INDEX:
        assert entry["calibration_q90"][index] == 0.0
        assert entry["ratio"][index] is None


def test_d2_constant_fields_have_zero_share_when_they_never_exceed():
    cache, label, case = synthetic_cache()
    d2 = run(cache, label, case)["diagnostics"]["d2_constant_field_share"]
    assert d2["groups"]["calibration_normal"]["share"] == 0.0
    assert d2["groups"]["test_positive"]["share"] == 0.0


def test_d2_share_counts_constant_field_excess_when_they_do_exceed():
    cache, label, case = synthetic_cache()
    test = np.flatnonzero((cache["split"] == "test") & (label == 0.0))
    cache["r"][test, 7] = 50.0
    out = run(cache, label, case)
    d2 = out["diagnostics"]["d2_constant_field_share"]["groups"]["test_normal"]
    assert d2["share"] > 0.0
    rows = (cache["split"] == "test") & (label == 0.0)
    bounds = np.stack([out["reference"].q90[name] for name in cache["service"][rows]])
    per_field = np.maximum(cache["r"][rows] - bounds, 0.0) * cache["observed"][rows]
    divisor = np.maximum(cache["observed"][rows].sum(1), 1)[:, None]
    parts = (per_field / divisor).sum(0)
    expected = parts[CONSTANT_INDEX].sum() / parts.sum()
    assert d2["share"] == pytest.approx(expected)
    assert d2["per_field"]["error_rate"] == pytest.approx(parts[7] / parts.sum())


def test_d3_reports_exceeding_fields_for_preserve_positives_by_substring_match():
    cache, label, case = synthetic_cache()
    out = run(cache, label, case)
    d3 = out["diagnostics"]["d3_preserve_positive_exceedance"]
    cpu = d3["CPU_preserve"]
    assert cpu["matched_case_ids"] == ["tt_CPU_preserve"]
    rows = (case == "tt_CPU_preserve") & (label == 1.0)
    assert cpu["positive_windows"] == int(rows.sum())
    bound = out["reference"].q90["svc-a"][0]
    exceeded = (cache["r"][rows, 0] > bound) & cache["observed"][rows, 0]
    assert cpu["field_exceed_rate"]["cpu_cores"] == pytest.approx(
        exceeded.sum() / cache["observed"][rows, 0].sum()
    )
    assert cpu["field_exceed_rate"]["cpu_cores"] > 0.5
    assert set(cpu["field_exceed_rate"]) == set(script.FIELDS)
    assert set(cpu["field_mean_excess"]) == set(script.FIELDS)
    assert 0.0 <= cpu["any_field_exceed_rate"] <= 1.0


def test_d3_marks_missing_case_instead_of_guessing():
    cache, label, case = synthetic_cache()
    case = np.array(["other" if "DISKIO" in name else name for name in case])
    d3 = run(cache, label, case)["diagnostics"]["d3_preserve_positive_exceedance"]
    assert d3["DISKIO_preserve"] == {
        "status": "case_not_found",
        "matched_case_ids": [],
        "positive_windows": 0,
    }


def test_d4_matches_manual_mean_and_std():
    cache, label, case = synthetic_cache()
    out = run(cache, label, case)
    d4 = out["diagnostics"]["d4_value_loss_stability"]
    rows = (cache["split"] == "test") & (label == 0.0)
    assert d4["a0_value_loss"]["test_normal"]["count"] == int(rows.sum())
    assert d4["a0_value_loss"]["test_normal"]["mean"] == pytest.approx(
        cache["value_loss"][rows].mean()
    )
    assert d4["b_excess"]["test_normal"]["std"] == pytest.approx(out["excess"][rows].std())


def test_per_case_table_counts_recall_and_false_alarms():
    scores = np.array([5.0, 1.0, 5.0, 5.0, 1.0, 5.0])
    label = np.array([1.0, 1.0, 0.0, 0.0, 0.0, 1.0])
    case = np.array(["p", "p", "n", "n", "n", "q"])
    mask = np.array([True, True, True, True, True, False])
    table = script.per_case_table(scores, label, case, mask, threshold=2.0)
    assert table["p"] == dict(positives=2, negatives=0, alerts=1, recall=0.5, false_alarms=0)
    assert table["n"] == dict(positives=0, negatives=3, alerts=2, recall=None, false_alarms=2)
    assert "q" not in table
    scores_equal = np.array([2.0])
    equal = script.per_case_table(
        scores_equal, np.array([0.0]), np.array(["n"]), np.ones(1, bool), 2.0
    )
    assert equal["n"]["false_alarms"] == 0


def _real_model_cache():
    from src.service.modeling.temporal import TemporalPredictor, temporal_inputs
    from tests.test_service_model_temporal import fixture

    prepared, _ = fixture()
    inputs = temporal_inputs(prepared)
    torch.manual_seed(0)
    model = TemporalPredictor()
    ids = {
        "fit": sorted(prepared.lists.fit),
        "calibration": ["calibration"],
        "test": ["test"],
    }
    return model, inputs, ids


def test_build_cache_reproduces_a0_forward_and_leaves_model_untouched():
    from src.service.modeling.temporal import score_temporal

    model, inputs, ids = _real_model_cache()
    before = {name: value.clone() for name, value in model.state_dict().items()}
    cache = script.build_cache(model, inputs, ids)
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name])
    assert not model.training
    flat = [sample for part in ("fit", "calibration", "test") for sample in ids[part]]
    np.testing.assert_array_equal(cache["sample_id"], np.array(flat))
    np.testing.assert_array_equal(
        cache["split"],
        np.array([part for part in ("fit", "calibration", "test") for _ in ids[part]]),
    )
    assert cache["r"].shape == (len(flat), 12) and cache["hidden"].shape == (len(flat), 32)
    assert cache["observed"].dtype == bool
    original = score_temporal(model, inputs, flat).set_index("sample_id").loc[flat]
    for name in ("value_loss", "availability_loss"):
        np.testing.assert_allclose(cache[name], original[name].to_numpy(), atol=1e-6)
    np.testing.assert_allclose(cache["a0_score"], original["score"].to_numpy(), atol=1e-6)
    np.testing.assert_allclose(
        cache["r"].sum(1) / np.maximum(cache["observed"].sum(1), 1),
        cache["value_loss"],
        atol=1e-5,
    )
    services = inputs["identity"].set_index("sample_id").loc[flat, "canonical_service_id"]
    np.testing.assert_array_equal(cache["service"], services.to_numpy())


def test_build_cache_hidden_state_is_the_input_of_the_output_head():
    model, inputs, ids = _real_model_cache()
    cache = script.build_cache(model, inputs, ids)
    lookup = {name: index for index, name in enumerate(inputs["ids"])}
    rows = [lookup[name] for name in cache["sample_id"]]
    with torch.no_grad():
        _, hidden = model.recurrent(torch.as_tensor(inputs["context"][rows]))
        head = model.output(torch.as_tensor(cache["hidden"]))[:, :12].numpy()
        prediction, _ = model(
            torch.as_tensor(inputs["context"][rows]),
            torch.as_tensor(inputs["prior_logits"][rows]),
        )
    np.testing.assert_allclose(cache["hidden"], hidden[-1].numpy(), atol=1e-6)
    np.testing.assert_allclose(head, prediction.numpy(), atol=1e-5)


def test_verify_cache_rejects_inconsistent_residuals_and_nonfinite_values():
    cache, _, _ = synthetic_cache()
    script.verify_cache(cache)
    tampered = copy.deepcopy(cache)
    tampered["r"][0, 0] += 1.0
    with pytest.raises(ValueError, match="value_loss"):
        script.verify_cache(tampered)
    broken = copy.deepcopy(cache)
    broken["hidden"][0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        script.verify_cache(broken)


def test_cache_npz_roundtrip_without_pickle(tmp_path):
    cache, _, _ = synthetic_cache()
    path = tmp_path / "cache.npz"
    script.save_cache(path, cache)
    loaded = script.load_cache(path)
    assert set(loaded) == set(cache)
    for name in cache:
        np.testing.assert_array_equal(loaded[name], cache[name])


def _scope(rows, pos):
    split = np.array(["fit"] * 5 + ["calibration"] * 5 + ["test"] * rows)
    label = np.zeros(len(split))
    label[10 : 10 + pos] = 1.0
    return split, label


def test_evaluation_counts_accept_frozen_v3_scope():
    split, label = _scope(3141, 289)
    assert script.check_evaluation_counts(split, label) == (3141, 289, 2852)


@pytest.mark.parametrize("rows,pos", [(3140, 289), (3141, 288), (3298, 323)])
def test_evaluation_counts_reject_drifted_scope(rows, pos):
    split, label = _scope(rows, pos)
    with pytest.raises(ValueError, match="Unexpected evaluation scope"):
        script.check_evaluation_counts(split, label)


def test_fields_follow_model_target_order():
    from src.service.modeling.logs import LOG_STAT_FIELDS
    from src.service.modeling.training import EXECUTION, RESOURCE

    assert list(script.FIELDS) == RESOURCE + EXECUTION + list(LOG_STAT_FIELDS)
    assert [script.FIELDS[k] for k in script.CONSTANT_INDEX] == list(script.CONSTANT_FIELDS)


def _wide_test_scope():
    split = np.array(["test"] * 10135 + ["calibration"] * 5)
    label = np.zeros(len(split))
    label[:289] = 1.0
    main = np.zeros(len(split), dtype=bool)
    main[:289] = True
    main[289:3141] = True
    return split, label, main


def test_evaluation_counts_use_main_list_not_whole_test_split():
    split, label, main = _wide_test_scope()

    assert script.check_evaluation_counts(split, label, main) == (3141, 289, 2852)
    with pytest.raises(ValueError, match="Unexpected evaluation scope"):
        script.check_evaluation_counts(split, label)


def test_evaluation_mask_must_select_test_windows_only():
    split, label, main = _wide_test_scope()
    main[-1] = True

    with pytest.raises(ValueError, match="must be test windows"):
        script.check_evaluation_counts(split, label, main)
