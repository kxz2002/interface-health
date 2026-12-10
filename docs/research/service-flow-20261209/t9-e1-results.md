# T9 E1：PAF / PAF-G 的 v3 检测评价（探索性、描述性）

- **日期**：2026-12-10
- **分支**：`exp/service-paf-20261209`，代码 commit `7419d1e`（远端 worktree `~/Code/Repos/interface-health-runs/paf-7419d1e`）
- **spec / plan**：同目录 `spec.md`（冻结 v1.1）、`plan.md` T9
- **配套数字**：[t9_summary.json](./t9_summary.json)；原始 JSON：[raw/t9/](./raw/t9/)
- **前置**：T7 内部 Normal 验证判定 PAF、PAF-G 的 G1 三 seed 全失败（[t7-normal-validation.md](./t7-normal-validation.md)）。按 spec §9，两臂本不应进入 E1；本次 E1 由用户于 2026-12-10 明确授权，**仅作描述性对比**，结论按 spec §9 仍为**负结果**。
- **措辞**：以下全部数字均为探索性、描述性，G1 未过，不构成任何支持证据。不写"有效""显著""泛化"。

## 0. 运行核对（评价前）

9 个 run 全部核对一致，无不一致项。

| 项 | 核对结果 |
|---|---|
| run 数 | 9（3 臂 × seed 1/2/42），全部 `status.json: status=success` |
| manifest 产物 | 每个 manifest `artifacts` 13 项（与 T6 冒烟口径一致） |
| 训练轮数 | `training_history.json` 50 条；`run/epoch-*.json` 51 个文件 |
| prepared | 全部为 `/home/u2024110110/Code/Repos/interface-health/outputs/service/model-task9-prepared-20261208-v3-refilter`；`parents.prepared.manifest_sha256 = cbcfd4b7...32bc74`（与 run-log.md 一致） |
| lists_hash | 9 个 run 全部 `3583b1fb59271b680720db383f3e4b5645ea77a5f728da1b03260454931413bb`（与 identity.json 一致） |
| evaluation_version | 9 个 run 全部 `tt_normal_test_and_controlled_positive_v3_pool_dns_excluded` |
| 架构 | A0 `shared_gru` / `score=masked_value_mse_plus_modality_bce`；PAF `paf_flow`、PAF-G `paf_g_flow` / `score=joint_conditional_nll` |
| seed | 逐 run `run/config.json: training.seed` 与目录名一致（1 / 2 / 42） |
| 配置文件 SHA256 | 远端三份配置与本机 `configs/service/tt_temporal_prior_{,paf_,paf_g_}gpu_b_v1.json` 逐字节一致 |
| 参数量 | A0 6447；PAF-G 149295（`cond_dim=35`）；PAF 213391（`cond_dim=64`） |

未重训、未改配置、未改判据、未追加臂、未挑 seed。

## 1. A0 重跑与旧值偏差（spec §3）

A0 在新代码路径上以同一 prepared 重跑三 seed，与旧值（`docs/research/service-prior-module-20261207/t9_summary.json`，commit `a868974`）逐 seed 比较：

| seed | AP 新 / 旧 | ΔAP | AUROC 新 / 旧 | ΔAUROC | q99 召回 新 / 旧 | q99 误报 新 / 旧 |
|---|---|---|---|---|---|---|
| 1 | 0.9245231925 / 0.9245231925 | 0.0 | 0.9915363225 / 0.9915363225 | 0.0 | 0.8685121107 / 0.8685121107 | 30 / 30 |
| 2 | 0.9113685357 / 0.9113685357 | 0.0 | 0.9899554492 / 0.9899554492 | 0.0 | 0.7820069204 / 0.7820069204 | 34 / 34 |
| 42 | 0.8909269018 / 0.8909269018 | 0.0 | 0.9874245961 / 0.9874245961 | 0.0 | 0.7612456747 / 0.7612456747 | 42 / 42 |

**最大绝对偏差 0.0（远小于 0.005 门槛）**，无需报告原因，不修改基线，判定用重跑值。

补充证据：三 seed 的 `provenance.model_sha256` 在两个 commit（`a868974` 与 `7419d1e`）下**完全相同**（`6e64eefd186e` / `145acc1d56fa` / `06acbdb62ff3`），即 A0 权重逐字节一致；差异只在 `config_sha256`（config 序列化字段顺序）。本轮没有出现 GPU 非确定性偏差。

## 2. v3 主表

评价集 3141 窗，**正类 289、负类 2852，正类比例 9.20%**。阈值来自各 run 自己的独立 Normal calibration q99（2853 窗），严格大于判定。pooled AP 必须在该正类比例下读。

### 逐 seed

| 臂 | seed | AP | AUROC | q99 召回 | q99 误报数 | q99 TP |
|---|---|---|---|---|---|---|
| A0 | 1 | 0.9245 | 0.9915 | 0.8685 | 30 | 251 |
| A0 | 2 | 0.9114 | 0.9900 | 0.7820 | 34 | 226 |
| A0 | 42 | 0.8909 | 0.9874 | 0.7612 | 42 | 220 |
| PAF-G | 1 | 0.6862 | 0.9481 | 0.3737 | 56 | 108 |
| PAF-G | 2 | 0.6755 | 0.9634 | 0.3772 | 60 | 109 |
| PAF-G | 42 | 0.6923 | 0.9587 | 0.3529 | 55 | 102 |
| PAF | 1 | 0.7813 | 0.9690 | 0.4671 | 30 | 135 |
| PAF | 2 | 0.7083 | 0.9542 | 0.4083 | 59 | 118 |
| PAF | 42 | 0.6778 | 0.9530 | 0.5260 | 58 | 152 |

### 三 seed 均值 ± 样本标准差（ddof=1）

| 臂 | 参数量 | AP | AUROC | q99 召回 | q99 误报数 |
|---|---|---|---|---|---|
| A0 | 6447 | 0.9089 ± 0.0169 | 0.9896 ± 0.0021 | 0.8039 ± 0.0569 | 35.3 ± 6.1 |
| PAF-G | 149295 | 0.6847 ± 0.0085 | 0.9567 ± 0.0078 | 0.3679 ± 0.0131 | 57.0 ± 2.6 |
| PAF | 213391 | 0.7225 ± 0.0532 | 0.9587 ± 0.0089 | 0.4671 ± 0.0588 | 49.0 ± 16.5 |

图：[figures/t9-main-metrics.png](./figures/t9-main-metrics.png)

数字来源：各 run 的 `evaluation/report.json`（`main.ap` / `main.auroc` / `main.classification["0.99"]`）。我另用 `run/scores.parquet` + prepared 标签独立重算 AP / AUROC，与 report 逐 run 一致（`t9_main.json: runs.*.ap_recomputed`）。

## 3. 同 seed 配对差与 G2（spec §9）

```text
ΔAP_seed = AP_arm(seed) − AP_A0(seed)
通过 = mean_seed(ΔAP) ≥ −0.01  且  min_seed(ΔAP) ≥ −0.02
```

| 臂 | ΔAP seed 1 / 2 / 42 | mean ΔAP | min ΔAP | 门槛余量（mean+0.01 / min+0.02） | 描述性判定 |
|---|---|---|---|---|---|
| PAF-G | −0.2383 / −0.2359 / −0.1986 | −0.2243 | −0.2383 | −0.2143 / −0.2183 | **不通过** |
| PAF | −0.1432 / −0.2030 / −0.2132 | −0.1865 | −0.2132 | −0.1765 / −0.1932 | **不通过** |

ΔAUROC（同 seed）：PAF-G −0.0434 / −0.0266 / −0.0288（均值 −0.0329）；PAF −0.0225 / −0.0358 / −0.0344（均值 −0.0309）。

**描述性结论**：两臂的 ΔAP 在三个 seed 上全为负，量级为 A0 seed 间标准差（0.0169）的 9–14 倍。G2 两臂均不通过。按 spec §9 的结论表，G1 或 G2 不过 → **负结果**（G1 已不过，本项为附加证据）。本表数字不作支持证据。

## 4. 配对 bootstrap（case 分层、窗内重采样、2000 次、seed 0）

同 seed 配对，同一组重采样索引同时用于 arm 与 A0。95% 百分位 CI。

| 臂 | seed | ΔAP 观测 | ΔAP 95% CI | ΔAP sd | ΔAUROC 观测 | ΔAUROC 95% CI | CI 含 0 |
|---|---|---|---|---|---|---|---|
| PAF-G | 1 | −0.2383 | [−0.2720, −0.2037] | 0.0177 | −0.0434 | [−0.0507, −0.0361] | 否 |
| PAF-G | 2 | −0.2359 | [−0.2794, −0.1940] | 0.0216 | −0.0266 | [−0.0338, −0.0203] | 否 |
| PAF-G | 42 | −0.1986 | [−0.2384, −0.1606] | 0.0202 | −0.0288 | [−0.0365, −0.0219] | 否 |
| PAF | 1 | −0.1432 | [−0.1746, −0.1136] | 0.0160 | −0.0225 | [−0.0280, −0.0174] | 否 |
| PAF | 2 | −0.2030 | [−0.2386, −0.1667] | 0.0187 | −0.0358 | [−0.0444, −0.0281] | 否 |
| PAF | 42 | −0.2132 | [−0.2546, −0.1728] | 0.0211 | −0.0344 | [−0.0413, −0.0278] | 否 |

2000 次抽样全部有效（无单类重采样被丢弃）。图：[figures/t9-bootstrap-dap.png](./figures/t9-bootstrap-dap.png)

**这个 CI 只是方差下界**：负例全部来自同一个 Normal Case（2852 窗），窗内重采样无法计入 case 层面的不确定性，容易过度"显著"。按 spec §9，它只作描述，不作门槛。

## 5. 逐 case 表（v3 口径，q99 召回）

8 个有正窗的故障 Case；3 个 KILLPOD 的正窗数分别标注，无统计意义。

| Case | 正窗 | A0 s1 / s2 / s42 | PAF-G s1 / s2 / s42 | PAF s1 / s2 / s42 |
|---|---|---|---|---|
| TRANSACTION_timeout | 138 | 0.993 / 0.993 / 1.000 | 0.268 / 0.275 / 0.275 | 0.232 / 0.283 / 0.333 |
| CPU_preserve | 39 | 0.744 / 0.359 / 0.179 | 0.872 / 0.872 / 0.692 | 0.872 / 0.872 / 0.872 |
| DISKIO_preserve | 38 | 0.289 / 0.026 / 0.026 | 0.921 / 0.921 / 0.921 | 0.921 / 0.921 / 0.921 |
| NETLOSS_preserve | 34 | 1.000 / 1.000 / 1.000 | 0.059 / 0.059 / 0.059 | 0.941 / 0.235 / 0.941 |
| HTTPABORT_preserve | 34 | 1.000 / 1.000 / 1.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 |
| KILLPOD_gateway（1 窗，无统计意义） | 1 | 1.000 / 1.000 / 1.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 |
| KILLPOD_order（3 窗，无统计意义） | 3 | 1.000 / 1.000 / 1.000 | 0.000 / 0.000 / 0.000 | 0.667 / 0.667 / 1.000 |
| KILLPOD_preserve（2 窗，无统计意义） | 2 | 1.000 / 1.000 / 1.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 1.000 |
| Normal（2852 负窗，误报数） | 0 | 30 / 34 / 42 | 56 / 60 / 55 | 30 / 59 / 58 |

图：[figures/t9-per-case-recall.png](./figures/t9-per-case-recall.png)

现象（只描述）：

- 两臂在 CPU、DISKIO 两个资源压力 case 上的 q99 召回高于 A0（0.87–0.92 vs A0 的 0.18–0.74），在 TRANSACTION、NETLOSS、HTTPABORT 上低于 A0。这与"求和分数的尺度主要由数值项支配"一致（见 §7），不是检测能力的证据。
- PAF-G 在 HTTPABORT 与三个 KILLPOD 上 q99 召回为 0.000。

### seed 排序诊断（CPU / DISKIO，只描述不判定）

| Case | A0 seed 1 / 2 / 42 | PAF-G seed 1 / 2 / 42 | PAF seed 1 / 2 / 42 |
|---|---|---|---|
| CPU_preserve | 0.744 / 0.359 / 0.179（1>2>42） | 0.872 / 0.872 / 0.692 | 0.872 / 0.872 / 0.872 |
| DISKIO_preserve | 0.289 / 0.026 / 0.026（1>2=42） | 0.921 / 0.921 / 0.921 | 0.921 / 0.921 / 0.921 |

P0 记录的"两个 hard case 上六臂同步 1>2>42"在本次 A0 重跑中复现（CPU 严格 1>2>42，DISKIO 为 1>2=42）；PAF-G / PAF 的这两个 case 上没有出现同一排序（两臂三 seed 几乎相同）。这只作描述，不据此选 seed，也不作判定。

## 6. 留一 Case（pooled AP 与 ΔAP）

剔除一个有正窗的故障 Case 后重算 pooled AP；表中为 `LOO AP − 全量 AP`（三 seed 逐值与均值），以及两臂相对 A0 的 LOO ΔAP 之差（PAF-G、PAF × 3 seed 共 6 个值均值）。

| 剔除的 Case | A0 ΔAP 均值 | PAF-G ΔAP 均值 | PAF ΔAP 均值 | (PAF-G,PAF) − A0 的 LOO ΔAP 差 |
|---|---|---|---|---|
| TRANSACTION_timeout | −0.1499 | −0.0463 | −0.0139 | +0.1198 |
| CPU_preserve | +0.0143 | −0.0398 | −0.0446 | −0.0565 |
| DISKIO_preserve | +0.0216 | −0.1023 | −0.0609 | −0.1032 |
| NETLOSS_preserve | −0.0274 | −0.0218 | −0.0515 | −0.0092 |
| HTTPABORT_preserve | −0.0101 | +0.0139 | +0.0231 | +0.0287 |
| KILLPOD_gateway（1 窗） | −0.0003 | +0.0002 | +0.0003 | +0.0006 |
| KILLPOD_order（3 窗） | −0.0021 | −0.0012 | −0.0040 | −0.0005 |
| KILLPOD_preserve（2 窗） | −0.0014 | −0.0009 | −0.0016 | +0.0001 |

现象（只描述）：A0 的 pooled AP 几乎由 TRANSACTION 支配（剔除后掉 0.150），剔除 CPU / DISKIO 后反而略升，与 `p0-error-analysis.md` 一致。两臂对 TRANSACTION 的依赖远小于 A0（剔除后只掉 0.046 / 0.014），对 DISKIO / CPU 的依赖更大（剔除后掉 0.06–0.10）。这是"分数尺度由谁支配"的描述，不是"更稳健"的证据。

## 7. NLL 分解（spec §12）

`score == nll_binary + nll_numeric` 在全部 6 个 PAF/PAF-G run 上逐样本成立（`t9_main.json: nll.*.score_equals_sum`）。A0 的对应两项为 `availability_loss` / `value_loss`。

| run | 观测项均值 Normal / 异常 | 数值项均值 Normal / 异常 | 观测项 AUROC | 数值项 AUROC | 两项 Spearman |
|---|---|---|---|---|---|
| A0 s1 | 0.151 / 1.888 | 0.316 / 3.159 | 0.8440 | 0.6909 | +0.2313 |
| A0 s2 | 0.149 / 1.897 | 0.332 / 3.204 | 0.8057 | 0.6978 | +0.2141 |
| A0 s42 | 0.150 / 1.789 | 0.336 / 2.974 | 0.8247 | 0.6821 | +0.2213 |
| PAF-G s1 | 0.542 / 12.99 | 1.06e+03 / 3.98e+10 | 0.9141 | 0.9105 | +0.0612 |
| PAF-G s2 | 0.563 / 14.17 | 6.37e+02 / 1.19e+06 | 0.8555 | 0.9438 | +0.1129 |
| PAF-G s42 | 0.568 / 17.38 | 5.95e+02 / 1.70e+07 | 0.8782 | 0.8871 | +0.0001 |
| PAF s1 | 0.630 / 35.71 | 3.37e+04 / 2.23e+10 | 0.9110 | 0.8820 | −0.0252 |
| PAF s2 | 0.633 / 27.67 | 1.13e+06 / 2.16e+11 | 0.8987 | 0.7693 | −0.2587 |
| PAF s42 | 0.632 / 34.81 | 8.35e+03 / 1.76e+13 | 0.9010 | 0.8698 | −0.0327 |

图：[figures/t9-nll-components.png](./figures/t9-nll-components.png)

与 A0 旧分解（`p0-analysis.json`：`value_loss` 单项 AUROC 0.6903、`availability_loss` 0.8248）对照：

- A0 三 seed 重跑：`value_loss` 0.6821–0.6978（均值 0.6903，与旧值一致），`availability_loss` 0.8057–0.8440（均值 0.8248，与旧值一致）。
- PAF / PAF-G 两项单项 AUROC 都在 0.77–0.94 区间，观测项与数值项**不再互补**：两项 Spearman 在 −0.26 到 +0.11 之间（A0 为 +0.21 到 +0.23 的弱正相关）。因此相加后的 score AUROC（0.948–0.969）低于 A0（0.987–0.992）。
- 数值项的量级在 Normal 窗上已达 1e2–1e6、异常窗上达 1e6–1e13，远大于观测项（< 40），**分数尺度由数值项支配**。

### nll_numeric 的逐维分解（重点核对 `unmatched_count`）

用同一 checkpoint 的密度头 `numeric_terms` 逐维重算（`raw/t9/nll_dim.json`；与 `nll_numeric` 求和一致）。各维占 `Σ|term|` 的份额：

| run | 主导维度（份额） | 第二维度（份额） | `unmatched_count` 份额 |
|---|---|---|---|
| PAF-G s1 | observation_count 0.309 | duration_p95_ms 0.229 | < 0.0001 |
| PAF-G s2 | observation_count 0.976 | process_count 0.012 | 0.0058 |
| PAF-G s42 | event_count 0.954 | max_matched_fraction 0.044 | 0.0006 |
| PAF s1 | **unmatched_count 0.994** | error_rate 0.0035 | **0.994** |
| PAF s2 | duration_max_ms 0.693 | event_count 0.306 | < 0.0001 |
| PAF s42 | **unmatched_count 1.000** | memory_usage_ratio < 0.0001 | **1.000** |

**结论（描述性）**：`nll_numeric` **不是**"几乎全部来自 `unmatched_count`"。6 个 run 中只有 2 个（PAF seed 1、PAF seed 42）由 `unmatched_count` 支配（份额 0.994 / 1.000），其余 4 个由 `observation_count`（PAF-G s1/s2）、`event_count`（PAF-G s42）、`duration_max_ms` + `event_count`（PAF s2）支配。主导维度随 seed 变化，说明发散不是单一维度的固定现象。

补充观察：`unmatched_count` 在 Normal 窗上的均值本身就很高（PAF-G 449–1070、PAF 1642–5373），即该维在训练 Normal Case 上被模型拟合为极窄分布，留出 Normal / 异常窗上一旦取值变化即产生巨大项——与背景里"该维在训练 Normal Case 恒定、留出 Normal Case 有 55 个取值"的方向一致（本次未做该维取值分布的独立复核，诊断任务负责）。

## 8. 辅表：per-case 平衡 profile `tt_per_case_balanced_v2_pool_dns_excluded`

**单独成表，不与 v3 主表混。** 成员与标签取自已验收 bundle `tt-labels-a-v5-per-case-expanded-normal-20261028-c`（`evaluation_eligible` 1488 窗：167 正 / 1321 负，prevalence 11.22%）；阈值仍用各 run 自己的 calibration q99（该 profile 不改 calibration membership）。实际评分 1421 窗（67 窗因时序历史不足按既有规则未评分），已评分正类 151、负类 1270，prevalence 10.63%。

### pooled（辅表口径）

| 臂 | pooled AP | pooled AUROC |
|---|---|---|
| A0 | 0.8136 ± 0.0261 | 0.9786 ± 0.0039 |
| PAF-G | 0.7645 ± 0.0244 | 0.9587 ± 0.0045 |
| PAF | 0.8126 ± 0.0590 | 0.9649 ± 0.0071 |

A0 的 0.8136 / 0.9786 与该 profile 的历史记录（`docs/research/service-20261019/per-case-evaluation-v5-results-20261028.md`：先验 GRU pooled AP 0.8136、AUROC 0.9786）一致。

### 逐 case q99 召回（辅表口径）

| Case | eligible 正窗 | 已评分正窗 | A0 s1/s2/s42 | PAF-G s1/s2/s42 | PAF s1/s2/s42 |
|---|---|---|---|---|---|
| CPU_preserve | 39 | 39 | 0.744 / 0.359 / 0.179 | 0.872 / 0.872 / 0.692 | 0.872 / 0.872 / 0.872 |
| DISKIO_preserve | 38 | 38 | 0.289 / 0.026 / 0.026 | 0.921 / 0.921 / 0.921 | 0.921 / 0.921 / 0.921 |
| NETLOSS_preserve | 39 | 34 | 1.000 / 1.000 / 1.000 | 0.059 / 0.059 / 0.059 | 0.941 / 0.235 / 0.941 |
| HTTPABORT_preserve | 39 | 34 | 1.000 / 1.000 / 1.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 |
| KILLPOD_gateway（已评分 1 窗，无统计意义） | 3 | 1 | 1.000 / 1.000 / 1.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 |
| KILLPOD_order（已评分 3 窗，无统计意义） | 5 | 3 | 1.000 / 1.000 / 1.000 | 0.000 / 0.000 / 0.000 | 0.667 / 0.667 / 1.000 |
| KILLPOD_preserve（已评分 2 窗，无统计意义） | 4 | 2 | 1.000 / 1.000 / 1.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 1.000 |

辅表口径下 TRANSACTION 的 2975 个 test 行全部 `evaluation_eligible=False`（156 个正窗的 `evaluation_reason=excluded_fault_reference`，2819 个 Unknown），因此辅表与 v3 主表的逐 case 集合不同，不能逐行对比。

## 9. 与 spec / plan 的偏差

1. **G1 未过仍跑 E1**：spec §9 与 plan T8 写"只训练通过 G1 的臂"。本次按用户 2026-12-10 授权执行，结论按 spec §9 仍记为负结果；E1 数字不作支持证据。
2. **辅表 per-case v2 用 `service_reevaluate_temporal.py` 之外的路径**：该脚本的 `rebind()` 会用派生 bundle 覆盖 tables 并重算 lists，而 v5-c bundle 的 `derivation.base_source_manifest_sha256`（`a07faa56...`）与 prepared 的 `label_manifest_sha256`（`ad6a1d07...`）不同源，会被 `rebind()` 拒。因此辅表改为直接读已验收 v5-c bundle 的 `evaluation.parquet` + `labels.parquet` 作成员/标签，阈值沿用各 run 的 calibration q99。**这不是协议改动**（成员、标签、阈值口径都按 profile 定义），但复评路径与前序 T9 不同，如实记录。
3. **nll_numeric 逐维分解**为 spec §12 之外新增的诊断（只描述，不参与任何判定），用同一 checkpoint 的 `PafDensityHead.numeric_terms` 重算。
4. 未改 spec 判据、超参、配置、阈值、标签、划分；未追加臂；未挑 seed；未重训。

## 10. 限制

- E1 不是盲测；三个 seed 共用同一批窗口，独立单位只有 8 个有正窗的故障 Case + 1 个 Normal Case。
- 负例全部来自同一个 Normal Case，配对 bootstrap CI 只是方差下界。
- 参数量不匹配（A0 6447 / PAF-G 149295 / PAF 213391），按 spec §14 只作限制说明，未做参数匹配控制。
- 两臂 G1 未过（T7），本轮数字不进入任何"支持"判定。

## 11. 产物与可追溯路径

| 内容 | 路径 | 入仓库 |
|---|---|---|
| 逐 run 指标 / bootstrap / LOO / NLL 分解 | `raw/t9/t9_main.json` | 是 |
| 辅表 per-case v2 | `raw/t9/percase_v2.json` | 是 |
| nll_numeric 逐维分解 | `raw/t9/nll_dim.json` | 是 |
| 汇总 | `t9_summary.json` | 是 |
| 图 | `figures/t9-*.png` | 是 |
| checkpoint、逐样本 Parquet、MLflow | gpu-b `~/Code/Repos/interface-health-runs/paf-7419d1e/outputs/service/paf-*-20261209-a/` | 否 |

## 12. 复现命令

```bash
# 远端 worktree ~/Code/Repos/interface-health-runs/paf-7419d1e（commit 7419d1e）
S=/home/u2024110110/Code/Repos/interface-health/outputs/service
R=$PWD/outputs/service

# v3 主表 / 逐 case / bootstrap / LOO / NLL 分解（只读 run 产物）
conda run -n interface python ~/paf-e1-scratch/eval_main.py /tmp/paf-e1-out/t9-b
# 辅表 per-case v2（只读已验收 v5-c bundle + run 产物）
conda run -n interface python ~/paf-e1-scratch/eval_percase_v2.py /tmp/paf-e1-out/percase-a
# nll_numeric 逐维分解
conda run -n interface python ~/paf-e1-scratch/nll_dim.py /tmp/paf-e1-out/nlldim-a
```

三个脚本由本机 `/tmp/paf-e1/` 同步到远端 `~/paf-e1-scratch/`，均只读 run 产物与 prepared，不训练、不改配置。
