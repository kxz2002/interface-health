# T9 审计记录

独立 subagent 执行，本机与 gpu-b 的仓库和 outputs 全程只读。2026-12-11。审计开始时 HEAD 为 ae39767，结束时为 08da023（其间只新增 `run-log.md` 和诊断段落，两份 summary、四个脚本、核心模块未变）。远端只在 `/tmp` 新建 `audit-residq90-20261211-84212/`（空）与 `audit-residq90-20261211-g1/`（两个 json）。

## 结论

| 项 | 核对内容 | 结果 |
|---|---|---|
| A | 从逐窗分数独立重算主指标（9 个 run 目录、27 组） | 通过，最大绝对偏差 0.0 |
| B | A0 对照与上一轮 `t9_summary.json` 一致 | 通过，偏差 0.0 |
| C | 随机抽 5 个数字回溯到产物 | 通过，偏差 0.0 |
| D | 判据算术与 spec 门槛 | 通过 |
| E | 标签卫生 | 通过 |
| F | 产物来源 | 通过 |
| G | 汇总可复现 | 通过，除文件末尾一个换行外逐字节一致 |

## A. 主指标独立重算

方法：读各 run 的 `run/window_scores.parquet`；评估名单取 prepared run 的 `lists.main_test`（3141 窗）；AP / AUROC 调用 `evaluation.py` 用的同一实现（底层 sklearn `average_precision_score` / `roc_auc_score`），没有调用 `evaluate_run`；阈值 = `np.quantile(score[split == "calibration"], 0.99, method="linear")`；判定 = `score > threshold`。

| 变体（来源） | AP seed1/2/42 | AUROC seed1/2/42 | q99 召回 seed1/2/42 | q99 误报 | 与 `headline_metrics.json` 最大偏差 |
|---|---|---|---|---|---|
| A0（B run） | 0.924523 / 0.911369 / 0.890927 | 0.991536 / 0.989955 / 0.987425 | 0.868512 / 0.782007 / 0.761246 | 30 / 34 / 42 | 0.0 |
| B1（B run） | 0.931129 / 0.924141 / 0.902532 | 0.992486 / 0.991932 / 0.989270 | 0.861592 / 0.799308 / 0.768166 | 29 / 32 / 42 | 0.0 |
| B2（B run） | 0.898045 / 0.885317 / 0.857735 | 0.988821 / 0.986961 / 0.984491 | 0.598616 / 0.539792 / 0.474048 | 31 / 29 / 36 | 0.0 |
| A0、B1（C/D run） | 同 B run | 同 B run | 同 B run | 同 B run | 0.0 |
| C1（C/D run） | 0.931125 / 0.924321 / 0.902516 | 0.992393 / 0.991889 / 0.989265 | 0.854671 / 0.792388 / 0.764706 | 27 / 31 / 42 | 0.0 |
| D1（C/D run） | 0.931519 / 0.926971 / 0.900881 | 0.992560 / 0.992319 / 0.988694 | 0.844291 / 0.778547 / 0.768166 | 29 / 32 / 43 | 0.0 |

- 每次重算都是 3141 窗、289 正、2852 负。
- 重算阈值与 `thresholds.json` 的 q99 偏差 0.0。
- 评估窗集合等于 `lists.main_test`，calibration 窗集合等于 `lists.calibration`（2853 窗），parquet 的 `label` 与 prepared 逐窗一致。
- 逐 Case q99 表与 `per_case_q99.json` 一致（9 个 run × 变体，9 个 Case）。
- 审计报告写"27 组"，但括号里的构成（B run 3×3，C、D run 各 3×4）按算术是 33 组。报告没有解释这个差异，这里照录。

## B. A0 与上一轮一致

- B run 与 C/D run 的 A0 指标与 `docs/research/service-flow-20261209/t9_summary.json` 的 `main_v3.per_run["a0-{1,2,42}"]` 逐项相同；q99 阈值 2.2452 / 2.2280 / 2.2261、tp 251 / 226 / 220 也相同。
- prepared 的 `lists_hash`（`3583b1fb…313bb`）与 `evaluation_version`（`tt_normal_test_and_controlled_positive_v3_pool_dns_excluded`）与 t9_summary 记录相同。

## C. 随机抽 5 个数字

抽样规则：按文档顺序遍历两个已提交 summary 的全部数值叶子（9922 个），`random.Random(20261211).sample(population, 5)`。

| # | summary 路径与值 | 产物（gpu-b） | 偏差 |
|---|---|---|---|
| 1 | `resid_quantile_summary.json` `/diagnostics/42/D/b_reference/d4_value_loss_stability/a0_value_loss/calibration_normal/std` = 0.3747504090894317 | `resid-quantile-d-seed42-20261210-a/run/diagnostics.json` 同键；另用 `cache.npz` 的 `value_loss[split == "calibration"].std()` 复算 | 0.0 |
| 2 | `resid_q90_summary.json` `/diagnostics/42/d1_fit_over_calibration_q90/by_service/ts-order-service/calibration_q90/[4]` = 1.3917582035064704 | `resid-q90-seed42-20261210-a/run/diagnostics.json` 同键（duration_mean_ms）；另用 `cache.npz` 复算 | 0.0 |
| 3 | `resid_q90_summary.json` `/diagnostics/2/.../ts-security-service/fit_q90/[7]` = 0.0001 | `resid-q90-seed2-20261210-a/run/diagnostics.json` 同键（error_rate）；另对 `reference_state.json` 的 `q90` 复算 | 0.0 |
| 4 | `resid_quantile_summary.json` `/diagnostics/1/C/shared/by_service/ts-contacts-service/calibration_q90/[3]` = 1.3338968992233278 | `resid-quantile-c-seed1-20261210-a/run/diagnostics.json` 同键（observation_count）；另用 `cache.npz` 复算 | 0.0 |
| 5 | `resid_quantile_summary.json` `/diagnostics/1/C/shared/by_service/ts-execute-service/fit_q90/[0]` = 0.36604418754577633 | 同上目录，`shared.by_service["ts-execute-service"].fit_q90[0]`（cpu_cores）；另对 `reference_state.json` 复算 | 0.0 |

## D. 判据算术

门槛只取自 spec §4 与 §5.4，用自写代码从 summary 的逐 seed 行重算，没有调用 summary 脚本里的判定函数。

| 核对项 | 结果 | 关键数字 |
|---|---|---|
| B1 路径 P | 通过 | ΔAP 0.006606 / 0.012772 / 0.011605，均值 0.010328 ≥ 0.01；ΔAUROC 均 ≥ −0.003，均值 0.001591 ≥ 0；误报 29/32/42 ≤ 37.5/42.5/52.5 |
| B1 路径 Q | 不通过 | seed1 CPU 0.7179 < 0.7436、DISKIO 0.2368 < 0.2895；seed42 DISKIO 0.0263 = 0.0263 |
| B2 路径 P | 不通过 | ΔAP −0.026479 / −0.026052 / −0.033192，均值 −0.028574；ΔAUROC 均值 −0.002881 < 0 |
| B2 路径 Q | 不通过 | preserve 召回与误报条件满足；红线：均值 AP 降幅 0.028574 > 0.01，seed42 降幅 0.033192 > 0.02 |
| 门 G_B | 通过 | 通过的变体只有 B1 |
| 判据 1（D1 相对 A0） | 通过（仅路径 P） | ΔAP 0.006996 / 0.015602 / 0.009954，均值 0.010851 ≥ 0.01；ΔAUROC 0.001024 / 0.002363 / 0.001269；误报 29/32/43 ≤ 37.5/42.5/52.5；路径 Q 不过 |
| 判据 2（D1−B1） | 不通过 | ΔAP 0.000390 / 0.002830 / −0.001651，均值 0.000523 < 0.005 |
| 判据 3（D1−C1） | 不通过 | ΔAP 0.000394 / 0.002649 / −0.001634，seed42 为负 |
| 结局 | 过 1、不过 2（也不过 3） | 与 `d-results.md` 的"静态残差参照可用，分位数网络无额外贡献"一致 |
| 门槛常量 | 通过 | 两个 summary 脚本里的 1.25、0.01、−0.003、0.0、0.01、0.003、0.02、0.005 与 spec 逐条对应 |

## E. 标签卫生

- `thresholds.json` 的 q99 等于 calibration 窗分数的 q99；calibration 窗的 `label` 全为 0。
- `reference_state.json` 的 `counts` 等于 `cache.npz` 中 fit 窗的观测数（3 个 B run，25 服务 × 12 字段）。用 fit 行重算的 `q90` / `global_q90` / `floor` 与 `reference_state.json` 完全一致；改用 calibration 行重算，q90 最大偏差为 1.504 / 1.546 / 1.681（seed 1/2/42）。
- 代码通读：`scripts/service_resid_q90.py` 与 `scripts/service_resid_quantile.py` 里 `label` / `case` 只用于评估与诊断；训练输入只有隐状态、服务下标、目标残差和观测掩码；评估掩码是 `main_test` 名单，不依赖 label。

## F. 产物来源

- B run 的 `provenance.device` 是 `cuda`（3 个）；C/D run 是 `cpu`（6 个）。
- C/D 的 parents 指向同 seed 的 B run，父 manifest 摘要一致；seed 与目录名一致（9/9）。
- C/D 的 `run/config.json` 去掉 `seed`、`arm` 后与冻结配置完全相等；epochs 为 50（6/6）。
- `training_loss_curve.json` 的 50 个值全部有限，末值小于首值（例如 D seed1 0.120737 → 0.083568）。
- C 与 D 目录的四个臂指标、逐窗分数、阈值、逐 Case 表逐项相等；B run 与 C/D run 的 A0、B1 也逐项相等。
- 9 个 run 的 `check_run` 全部通过。

## G. 汇总可复现

- `resid-683908b` 里没有 `scripts/service_resid_q90_summary.py`（它在 beea3dd 才入库），改从 `resid-a7cca24` 运行，脚本 sha256 与本机已提交版本相同。
- 两份输出与已提交 json 相比只多一个文件末尾换行（0x0A）。

## 未核对

- `thresholds.json` 里 0.95 / 0.975 / 0.995 三个分位数。
- C/D 的训练过程没有重跑：50 epoch 的可复现性、q̂ 数值、pinball 曲线本身没有独立复算。
- `report/evaluation_report_*.json` 的完整内容。
- A0 run 自身产物没有重算，只核对了 B/C/D run 里的 A0 分数与 t9_summary 一致。
- `run-log.md`（审计期间新增）。

## 发现的不一致与处理

| # | 内容 | 处理 |
|---|---|---|
| 1 | `b-results.md` 里 B1 seed1 的 ΔAUROC 写作 +0.0010；summary 原值 0.00094998 按四位小数是 +0.0009 | 已改 |
| 2 | `b-results.md` 写 B2 路径 P 不过的理由只提 ΔAP 为负，漏了 ΔAUROC 均值 −0.0029 < 0 | 已改 |
| 3 | `b-results.md` 诊断 4 把 B 超出量的均值、标准差写成 0.10–0.15、0.30–0.34，实际是 0.103–0.105、0.303–0.307 | 已改（这一条是主会话复核时发现的，不在审计报告里） |
| 4 | spec §5.2 与 plan T6 对 C 臂打乱范围的措辞不同；实现按 plan，每个 split 各自在服务内打乱 | 记入 `d-results.md`；结局由判据 1、2 决定，不涉及 C |
| 5 | C/D 的 `provenance.device` 是脚本里写死的 `"cpu"`，不是运行时探测 | 记入 `run-log.md` |
| 6 | 两份已提交 summary json 都比脚本输出多一个末尾换行 | 记录，不改 |
| 7 | 远端 `/tmp` 留有审计产生的两个目录 | 记录，不删 |
