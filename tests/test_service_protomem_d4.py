import numpy as np
import pandas as pd
import pytest

from scripts import service_protomem_d4 as d4

STEP = 15_000


def _windows(case, service, starts):
    return pd.DataFrame(
        dict(case_id=case, canonical_service_id=service, window_start_ms=list(starts))
    )


def _c_by_start(frame, bounds, context_windows=4):
    counts = d4.injection_context_counts(frame, bounds, context_windows, STEP)
    return dict(zip(frame.window_start_ms, counts))


def test_context_count_uses_window_start_and_half_open_interval():
    # 注入区间 [60000, 120000)：起点恰为 inject_start 的窗计入，起点恰为 inject_end 的窗不计入。
    frame = _windows("A", "svc", range(0, 12 * STEP, STEP))
    c = _c_by_start(frame, {"A": (4 * STEP, 8 * STEP)})
    assert c[0] == 0
    assert c[4 * STEP] == 0  # 历史窗 0..3 起点均 < inject_start
    assert c[5 * STEP] == 1  # 历史窗 1..4，仅 4 号起点 == inject_start
    assert c[6 * STEP] == 2
    assert c[7 * STEP] == 3
    assert c[8 * STEP] == 4  # 历史窗 4..7 全在注入期
    assert c[9 * STEP] == 3  # 历史窗 5..8：8 号起点 == inject_end 不计入
    assert c[10 * STEP] == 2
    assert c[11 * STEP] == 1


def test_context_stops_at_first_missing_window():
    # 与 temporal_inputs 相同：遇到第一个缺失的滞后位即停止，更早的历史窗不再计入。
    starts = [s * STEP for s in (0, 1, 3, 4, 5, 6)]
    frame = _windows("A", "svc", starts)
    c = _c_by_start(frame, {"A": (0, 100 * STEP)})
    assert c[6 * STEP] == 3  # 滞后 1..3 存在（5,4,3），滞后 4（2 号）缺失
    assert c[4 * STEP] == 1  # 滞后 1（3 号）存在，滞后 2（2 号）缺失即停止，0/1 号不计
    assert c[3 * STEP] == 0  # 滞后 1（2 号）缺失


def test_context_isolated_by_case_and_service():
    frame = pd.concat(
        [
            _windows("A", "s1", range(0, 6 * STEP, STEP)),
            _windows("A", "s2", range(3 * STEP, 6 * STEP, STEP)),
            _windows("B", "s1", range(0, 6 * STEP, STEP)),
        ],
        ignore_index=True,
    )
    counts = d4.injection_context_counts(frame, {"A": (0, 100 * STEP), "B": (0, 0)}, 4, STEP)
    by_key = {
        (row.case_id, row.canonical_service_id, row.window_start_ms): value
        for row, value in zip(frame.itertuples(), counts)
    }
    assert by_key[("A", "s1", 5 * STEP)] == 4
    assert by_key[("A", "s2", 5 * STEP)] == 2  # s2 只有 3、4 号历史窗，不借用 s1
    assert by_key[("B", "s1", 5 * STEP)] == 0  # 另一 Case 的注入区间为空


def test_context_requires_bounds_for_every_case():
    frame = _windows("A", "svc", range(0, 3 * STEP, STEP))
    with pytest.raises(KeyError):
        d4.injection_context_counts(frame, {}, 4, STEP)


def test_context_rejects_duplicate_keys():
    frame = _windows("A", "svc", [0, 0, STEP])
    with pytest.raises(ValueError, match="duplicate"):
        d4.injection_context_counts(frame, {"A": (0, STEP)}, 4, STEP)


def test_miss_uses_strict_greater_threshold():
    scores = pd.Series([0.5, 1.0, 1.5])
    assert d4.missed(scores, 1.0).tolist() == [True, True, False]


def _tensor():
    # (seed, case, [n_hi, miss_hi, n_lo, miss_lo])
    return np.array(
        [
            [[10, 8, 10, 2], [4, 3, 6, 1], [0, 0, 5, 0], [6, 5, 4, 1]],
            [[10, 7, 10, 3], [4, 4, 6, 2], [0, 0, 5, 1], [6, 4, 4, 0]],
            [[10, 9, 10, 1], [4, 2, 6, 1], [0, 0, 5, 0], [6, 6, 4, 2]],
        ],
        dtype=float,
    )


def test_point_difference_is_mean_of_seed_rates():
    tensor = _tensor()
    hi = tensor[:, :, 1].sum(1) / tensor[:, :, 0].sum(1)
    lo = tensor[:, :, 3].sum(1) / tensor[:, :, 2].sum(1)
    result = d4.bootstrap_difference(tensor, n_boot=50, seed=0)
    assert result["rate_hi_mean"] == pytest.approx(hi.mean())
    assert result["rate_lo_mean"] == pytest.approx(lo.mean())
    assert result["difference"] == pytest.approx(hi.mean() - lo.mean())


def test_bootstrap_is_reproducible_and_seed_sensitive():
    first = d4.bootstrap_difference(_tensor(), n_boot=2000, seed=0)
    second = d4.bootstrap_difference(_tensor(), n_boot=2000, seed=0)
    assert first == second
    # 只有 4 个 Case 时百分位区间可能碰巧相同，所以比较完整抽样序列而不是 CI 端点。
    draws_a = d4.bootstrap_difference(_tensor(), n_boot=2000, seed=0, return_draws=True)["draws"]
    draws_b = d4.bootstrap_difference(_tensor(), n_boot=2000, seed=0, return_draws=True)["draws"]
    draws_c = d4.bootstrap_difference(_tensor(), n_boot=2000, seed=1, return_draws=True)["draws"]
    assert np.array_equal(draws_a, draws_b)
    assert not np.array_equal(draws_a, draws_c)
    assert first["ci_low"] <= first["ci_high"]


def test_bootstrap_resamples_whole_cases():
    # 两个 Case 的高组漏报率分别为 1 和 0、低组恒为 0.5：只有整 Case 抽样才会出现的取值是
    # 差值 ∈ {0.5, 0, -0.5} 的混合；若按窗抽样会出现中间值。
    tensor = np.array([[[10, 10, 10, 5], [10, 0, 10, 5]]], dtype=float)
    result = d4.bootstrap_difference(tensor, n_boot=500, seed=0, return_draws=True)
    assert set(np.round(result["draws"], 9)) <= {-0.5, 0.0, 0.5}


def test_bootstrap_discards_draws_with_empty_group_and_counts_them():
    # 只有 Case 0 含高组窗；抽不到 Case 0 的重抽样高组为空，必须剔除并计数而非填 0。
    tensor = np.array([[[5, 5, 5, 0], [0, 0, 5, 0]]], dtype=float)
    result = d4.bootstrap_difference(tensor, n_boot=400, seed=0)
    assert 0 < result["n_discarded"] < 400
    assert result["n_valid"] + result["n_discarded"] == 400
    assert result["difference"] == pytest.approx(1.0)


def test_point_estimate_rejects_empty_group():
    tensor = np.array([[[0, 0, 5, 1], [0, 0, 5, 1]]], dtype=float)
    with pytest.raises(ValueError, match="empty"):
        d4.bootstrap_difference(tensor, n_boot=10, seed=0)


@pytest.mark.parametrize(
    "difference,ci_low,expected",
    [
        (0.1, 0.01, True),
        (0.1, 0.0, False),
        (0.1, -0.05, False),
        (0.0, -0.1, False),
        (-0.1, -0.2, False),
    ],
)
def test_h0_decision_is_frozen_rule(difference, ci_low, expected):
    assert d4.h0_holds(difference, ci_low) is expected


def test_case_tensor_aggregates_per_case_groups():
    frame = pd.DataFrame(
        dict(
            case_id=["A", "A", "A", "B", "B"],
            high=[True, True, False, False, False],
            miss=[True, False, True, False, True],
        )
    )
    tensor = d4.case_tensor([frame], ["A", "B"])
    assert tensor.shape == (1, 2, 4)
    assert tensor[0, 0].tolist() == [2, 1, 1, 1]
    assert tensor[0, 1].tolist() == [0, 0, 2, 1]


def _keys(case, service, indices):
    return {(case, service, i * STEP) for i in indices}


def test_context_uses_external_keys_for_existence():
    # 模型取上下文查的是 prepared 全部 test 窗，而 scores 只含评价名单内的窗；
    # 上下文窗存在性必须按前者判断，否则链长被低估。
    frame = _windows("A", "svc", [6 * STEP])
    counts = d4.injection_context_counts(
        frame, {"A": (0, 100 * STEP)}, 4, STEP, context_keys=_keys("A", "svc", range(0, 7))
    )
    assert counts[0] == 4


def test_context_external_keys_still_stop_at_first_gap():
    frame = _windows("A", "svc", [6 * STEP])
    counts = d4.injection_context_counts(
        frame, {"A": (0, 100 * STEP)}, 4, STEP, context_keys=_keys("A", "svc", [0, 1, 3, 4, 5, 6])
    )
    assert counts[0] == 3  # 滞后 1..3 存在（5,4,3），滞后 4（2 号）缺失


def test_context_external_keys_must_cover_frame_windows():
    frame = _windows("A", "svc", [6 * STEP])
    with pytest.raises(ValueError, match="not in context_keys"):
        d4.injection_context_counts(
            frame, {"A": (0, 100 * STEP)}, 4, STEP, context_keys=_keys("A", "svc", [4, 5])
        )


def _splits_file(tmp_path, rows):
    import pandas as pd

    path = tmp_path / "splits.parquet"
    pd.DataFrame(
        rows, columns=["case_id", "canonical_service_id", "window_start_ms", "split"]
    ).to_parquet(path)
    return path


def test_load_context_keys_keeps_only_test_windows(tmp_path):
    path = _splits_file(
        tmp_path,
        [
            ("A", "svc", 0, "fit"),
            ("A", "svc", STEP, "test"),
            ("A", "svc", 2 * STEP, "calibration"),
            ("B", "svc", 0, "test"),
        ],
    )
    keys = d4.load_context_keys(path, d4.sha256_file(path))
    assert keys == {("A", "svc", STEP), ("B", "svc", 0)}


def test_load_context_keys_rejects_sha_mismatch(tmp_path):
    path = _splits_file(tmp_path, [("A", "svc", 0, "test")])
    with pytest.raises(ValueError, match="SHA256"):
        d4.load_context_keys(path, "0" * 64)


def test_load_context_keys_rejects_duplicate_keys(tmp_path):
    path = _splits_file(tmp_path, [("A", "svc", 0, "test"), ("A", "svc", 0, "test")])
    with pytest.raises(ValueError, match="duplicate"):
        d4.load_context_keys(path, d4.sha256_file(path))


def _fake_run(score):
    import pandas as pd

    scores = pd.DataFrame(
        dict(
            sample_id=["s1"],
            case_id=["A"],
            canonical_service_id=["svc"],
            window_start_ms=[6 * STEP],
            score=[score],
        )
    )
    classification = {"0.99": dict(positive_count=1, negative_count=0, fn=1)}
    report = dict(
        main=dict(
            by_case={"A": dict(classification=classification, sample_ids=["s1"])},
            classification=classification,
        )
    )
    return dict(scores=scores, report=report, threshold=1.0)


def test_positives_frame_passes_context_keys_to_context_counts():
    # scores 里只有被评价的窗；链长必须来自 context_keys，否则 c 会被低估为 0。
    frame = d4.positives_frame(
        _fake_run(0.5), {"A": (0, 100 * STEP)}, _keys("A", "svc", range(0, 7))
    )
    assert frame.c.tolist() == [4]
    assert frame.miss.tolist() == [True]
    assert frame.high.tolist() == [True]


def test_positives_frame_rejects_context_keys_missing_scored_windows():
    with pytest.raises(ValueError, match="not in context_keys"):
        d4.positives_frame(_fake_run(0.5), {"A": (0, 100 * STEP)}, _keys("A", "svc", [4, 5]))


def test_positives_frame_ignores_scored_cases_outside_report_main_set():
    import pandas as pd

    run = _fake_run(0.5)
    extra = pd.DataFrame(
        dict(
            sample_id=["s2"],
            case_id=["B"],
            canonical_service_id=["svc"],
            window_start_ms=[6 * STEP],
            score=[0.5],
        )
    )
    run["scores"] = pd.concat([run["scores"], extra], ignore_index=True)
    keys = set(_keys("A", "svc", range(0, 7))) | set(_keys("B", "svc", [6]))
    frame = d4.positives_frame(run, {"A": (0, 100 * STEP)}, keys)
    assert frame.case_id.tolist() == ["A"]
    assert frame.c.tolist() == [4]
