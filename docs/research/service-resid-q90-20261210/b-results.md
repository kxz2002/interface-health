# B 臂结果与门 G_B 判定

来源：`resid_q90_summary.json`（由 `scripts/service_resid_q90_summary.py` 从三个 seed 的 headline / per_case / diagnostics 生成）。判据与阈值见 spec §4，运行前已冻结。括号内为同 seed A0。

## B1

| seed | ΔAP | ΔAUROC | q99 召回 | q99 误报 | CPU_preserve 召回 | DISKIO_preserve 召回 |
|---|---|---|---|---|---|---|
| 1 | +0.0066 | +0.0009 | 0.8616 (0.8685) | 29 (30) | 0.7179 (0.7436) | 0.2368 (0.2895) |
| 2 | +0.0128 | +0.0020 | 0.7993 (0.7820) | 32 (34) | 0.4615 (0.3590) | 0.0526 (0.0263) |
| 42 | +0.0116 | +0.0018 | 0.7682 (0.7612) | 42 (42) | 0.2308 (0.1795) | 0.0263 (0.0263) |

- 均值 ΔAP = +0.01033；均值 ΔAUROC = +0.00159。
- 路径 P：**通过**（ΔAP 三 seed 均 > 0 且均值 ≥ 0.01；ΔAUROC 均 ≥ −0.003 且均值 ≥ 0；误报均 ≤ 1.25 × A0）。
- 路径 Q：**不通过**（preserve 召回未在三个 seed 都高于 A0：seed1 的 CPU 与 DISKIO 更低，seed42 的 DISKIO 持平）。

## B2

| seed | ΔAP | ΔAUROC | q99 召回 | q99 误报 | CPU_preserve 召回 | DISKIO_preserve 召回 |
|---|---|---|---|---|---|---|
| 1 | −0.0265 | −0.0027 | 0.5986 (0.8685) | 31 (30) | 0.8718 (0.7436) | 0.3947 (0.2895) |
| 2 | −0.0261 | −0.0030 | 0.5398 (0.7820) | 29 (34) | 0.7179 (0.3590) | 0.1053 (0.0263) |
| 42 | −0.0332 | −0.0029 | 0.4740 (0.7612) | 36 (42) | 0.3333 (0.1795) | 0.1316 (0.0263) |

- 均值 ΔAP = −0.02857；均值 ΔAUROC = −0.00288。
- 路径 P：**不通过**（ΔAP 为负；ΔAUROC 均值 −0.0029 < 0，也不满足）。
- 路径 Q：**不通过**（preserve 召回与误报条件满足，但红线不过：均值 AP 降幅 0.0286 > 0.01，且 seed42 的 AP 降幅 0.0332 > 0.02）。

## 门 G_B

- G_B：**通过**，仅由 B1 的路径 P 通过。
- 进入 C、D 的变体（spec §4 末的选择规则）：**仅 B1**，即只做 D1 与 C1。

## 须如实记录的点

- B1 的均值 ΔAP 只比 +0.01 的门槛高 0.0003，余量很薄。
- B1 的增益主要在整体 AP。preserve 召回上，seed1 低于 A0，seed42 的 DISKIO 与 A0 持平，所以 B1 不过路径 Q。
- B2 的 preserve 召回三个 seed 都高于 A0，但整体 q99 召回和 AP 下降明显，触发 Q 的红线。
- 诊断 2：四个恒定字段在 calibration Normal 超出量中占比约 6.5%（最高 1% 的窗约 12.8%），三个 seed 一致。Normal 的 q99 不由它们决定，没有重蹈 σ 塌缩。
- 诊断 1：比值 = fit q90 / calibration q90。`process_count`、`error_rate`、`unmatched_count` 的 calibration q90 是浮点噪声（约 1e-14、1e-38、1e-21），fit q90 落在下限 1e-4 上，比值跨 seed 在 1e2 到 1e33 之间乱跳，没有含义；这三个字段的参照实际由下限决定。其余字段的比值中位数在三个 seed 上稳定：`cpu_cores` 1.04–1.08，`duration_*` 0.77–1.03，`max_matched_fraction` 0.95–1.09，`matched_template_count` 0.88–1.20，`memory_usage_ratio` 1.48–2.00（服务间离散，最大 36），`event_count` 0.46–0.48，`observation_count` 0.46–0.47。逐字段表见 d-results.md 诊断 1；后两者偏低的来源（A0 训练内残差偏小）和覆盖率见事后补充诊断 `postdiag-results.md`。
- 诊断 3：preserve 正窗上 `cpu_cores`、`process_count`、`memory_usage_ratio` 的超出率基本为 100%，`matched_template_count` 为 97%–100%。
- 诊断 4：A0 value_loss 在 calibration Normal 上均值约 0.264、标准差约 0.371；B 的超出量在 calibration Normal 窗上均值 0.103–0.105、标准差 0.303–0.307；三个 seed 几乎一致。
- 所有结论均为“在本协议下、探索性”。
