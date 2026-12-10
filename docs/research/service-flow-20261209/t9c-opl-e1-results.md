# T9c A0+OPL（`opl_gru`）：spec-v2 §7 第 4–6 步（训练、v3 评价、判定）

- **日期**：2026-12-10
- **分支**：`exp/service-paf-20261209`，远端 worktree `~/Code/Repos/interface-health-runs/opl-72f8fda`，HEAD `72f8fda2913cb50ee3cb5bff8154854dfbb62044`（本机已推送 `9e61e9e`，本次无代码改动，未更新 worktree）
- **spec**：[spec-v2.md](./spec-v2.md)（v2.1）。本文件覆盖 §7 第 4–6 步。第 3 步与 §9 G1 见 [t9b-opl-results.md](./t9b-opl-results.md)，**G1 未重跑**。
- **配套数字**：[t9c_summary.json](./t9c_summary.json)；原始 JSON/CSV：[raw/t9c/](./raw/t9c/)；图：[figures/t9c-*.png](./figures/)
- **性质声明**：v2 的设计提出于 v1 的 E1 结果之后，全部内容为**在本协议下、探索性**。测试集已多轮查看，6 个 Normal Case 已全部用于 fit / 校准 / 评价。
- **措辞**：不写"有效""显著""泛化""更鲁棒"。

## 0. 结论（先写）

**按 spec-v2 §9 的结论表：负结果。**

- **G1（原判据，v2 冻结版）**：**不过**。`opl_gru` 的 seed 1、seed 2 未过第 (3) 条（末轮/min = 1.1600 / 1.0684）。同批 A0 自身在原第 (3) 条下三个 seed 全部不过（1.1675 / 1.0674 / 1.1919）。见 `t9b-opl-results.md` §3。
- **G1（v2.1 判据，事后改判据，用户 2026-12-10 授权）**：**通过**。OPL ÷ A0 = 0.9936 / 1.0009 / 0.8612，均 ≤ 1.05。见 `t9b-opl-results.md` §8。**两条结论并列保留，不得只报其一。**
- **G2 不劣化**：**不过**。mean ΔAP = −0.0623（门槛 ≥ −0.01），min ΔAP = −0.0814（门槛 ≥ −0.02）。
- **探索性提升**：**不过**。三个 seed 的 ΔAP 全部为负（不满足"都 > 0"），mean ΔAP −0.0623 < +0.01；仅"q99 误报均值 ≤ 44.2"一条满足（43.33）。
- **结论**：G2 不过 → 按 §9 结论表记**负结果**。按 §12，**不命名模块**（不写"OPL 头 / OPL-PGRU"作为结论用语），按无提升归档。本文件正文中的 `A0+OPL` / `opl_gru` 仅指配置与架构标识符，不构成命名。

## 1. 部署核对（训练前）

| 项 | 核对结果 | 来源 |
|---|---|---|
| worktree | `~/Code/Repos/interface-health-runs/opl-72f8fda` | gpu-b |
| HEAD | `72f8fda2913cb50ee3cb5bff8154854dfbb62044` | `git rev-parse HEAD` |
| `git status --porcelain` | 仅 `?? data/tt_service_20261017_004546`（指向主仓库快照的软链，无 tracked 修改） | worktree 内 |
| 远端主仓库 | 未触碰 | — |
| prepared | `/home/u2024110110/Code/Repos/interface-health/outputs/service/model-task9-prepared-20261208-v3-refilter` | 远端 |
| prepared manifest sha256 | `cbcfd4b7556d0972b791c19193fe4e11fef32888051d6e7b1c5f96f48232bc74`（与 T6 run-log 一致） | `sha256sum` |
| `lists_hash` | `3583b1fb59271b680720db383f3e4b5645ea77a5f728da1b03260454931413bb`（与 T6、v1 T9 全部 run 一致） | `data/sample_lists.json` |
| OPL 配置 sha256 | `508b7d571c340e5a7d9e95094e7cd9f6af3d080b5ef840a9b6bfb547e56d2044`（与本机逐字节一致） | 两端 `sha256sum` |
| 环境 | python 3.12.15、torch 2.7.1+cu126、cuda True、RTX 4090 D（GPU0） | `conda run -n interface` |
| GPU 空闲 | 训练前 `nvidia-smi`：已用 1 MiB、利用率 0%、无 compute 进程 | gpu-b |
| 目标输出目录 | 训练前 `opl-opl-seed{1,2,42}-20261210-a` 均不存在（脚本另有"已存在则拒绝覆盖"） | 远端 |

## 2. 训练（§7 第 4 步）

```bash
# 远端 worktree ~/Code/Repos/interface-health-runs/opl-72f8fda（commit 72f8fda）
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$W \
$PY scripts/service_temporal_model.py \
  --config configs/service/tt_temporal_prior_opl_gpu_b_v1.json \
  --prepared $PREP --output $W/outputs/service/opl-opl-seed<seed>-20261210-a \
  --tracking-uri sqlite:///$W/outputs/service/opl-launch-20261210/mlflow-opl.db \
  --method gru --seed <seed>
```

参数写法沿用 v1 T9 的 `/tmp/t8-launch.sh`（同一 `--config` / `--prepared` / `--output` / `--tracking-uri` / `--method` / `--seed`），未自拟。脚本副本：gpu-b `/tmp/opl-e1-launch.sh`。

| run ID | seed | status | manifest 产物 | epoch 文件 | `training_history` | `lists_hash` | `architecture_metadata` | 参数量 |
|---|---|---|---|---|---|---|---|---|
| `opl-opl-seed1-20261210-a` | 1 | success | 13 | 51 | 50 | `3583b1fb…13bb` | `{"architecture":"opl_gru","mask_head":true}` | 6843 |
| `opl-opl-seed2-20261210-a` | 2 | success | 13 | 51 | 50 | `3583b1fb…13bb` | 同上 | 6843 |
| `opl-opl-seed42-20261210-a` | 42 | success | 13 | 51 | 50 | `3583b1fb…13bb` | 同上 | 6843 |

- 三个 run 的 `evaluation_version` 全部为 `tt_normal_test_and_controlled_positive_v3_pool_dns_excluded`；`run/config.json` 的 `score` 为 `masked_value_mse_plus_modality_bce_plus_mask_bce`，`training.architecture` 为 `opl_gru`，`training.seed` 与目录名一致。
- 参数量 6843（A0 为 6447，增量 +396，+6%），与 spec §5.5 一致；未做参数匹配控制。
- 训练耗时：墙钟 10:10:51 → 10:15:00 UTC（约 4 分 9 秒，三 seed 串行，单 seed 约 84 秒）。
- 本步**未读取任何检测指标**，指标在第 3 步统一计算。
- 失败：无。基础设施无异常，未触发 a→b 换目录重跑。

## 3. v3 主表（§8）

评价集 3141 窗，**正类 289、负类 2852，正类比例 9.20%**。阈值来自各 run 自己的独立 Normal calibration q99（2853 窗），严格大于判定。**pooled AP 必须在该正类比例下读。**

### 逐 seed

| 臂 | seed | AP | AUROC | q99 阈值 | q99 召回 | q99 误报数 | q99 TP / FN |
|---|---|---|---|---|---|---|---|
| A0 | 1 | 0.9245 | 0.9915 | 2.245197 | 0.8685 | 30 | 251 / 38 |
| A0 | 2 | 0.9114 | 0.9900 | 2.227993 | 0.7820 | 34 | 226 / 63 |
| A0 | 42 | 0.8909 | 0.9874 | 2.226117 | 0.7612 | 42 | 220 / 69 |
| A0+OPL | 1 | 0.8431 | 0.9834 | 3.094350 | 0.7163 | 43 | 207 / 82 |
| A0+OPL | 2 | 0.8760 | 0.9894 | 3.076966 | 0.7993 | 42 | 231 / 58 |
| A0+OPL | 42 | 0.8206 | 0.9839 | 3.073280 | 0.6436 | 45 | 186 / 103 |

A0 三个 run 未重跑，数字取自 `t9_summary.json` 的 `main_v3.per_run`（来源 gpu-b `…/paf-7419d1e/outputs/service/paf-a0-seed{1,2,42}-20261209-a/`）。本次评价脚本重新读取这三个 run 的 `evaluation/report.json`，与 `t9_summary.json` 的 AP / AUROC / q99 召回 / q99 误报**逐值一致（差 0.0）**。

### 三 seed 均值 ± 样本标准差（ddof=1）

| 臂 | AP | AUROC | q99 召回 | q99 误报数 |
|---|---|---|---|---|
| A0 | 0.9089 ± 0.0169 | 0.9896 ± 0.0021 | 0.8039 ± 0.0569 | 35.3 ± 6.1 |
| A0+OPL | 0.8466 ± 0.0279 | 0.9856 ± 0.0033 | 0.7197 ± 0.0779 | 43.3 ± 1.5 |

图：[figures/t9c-main-metrics.png](./figures/t9c-main-metrics.png)。逐 seed 数值：[raw/t9c/main_v3_per_seed.csv](./raw/t9c/main_v3_per_seed.csv)。

## 4. 同 seed 配对差、G2 与提升判据（§9）

```text
ΔAP_seed = AP_arm(seed) − AP_A0(seed)
G2 通过 = mean_seed(ΔAP) ≥ −0.01  且  min_seed(ΔAP) ≥ −0.02
```

| seed | ΔAP | ΔAUROC | Δq99 召回 | Δq99 误报数 |
|---|---|---|---|---|
| 1 | −0.0814 | −0.0082 | −0.1522 | +13 |
| 2 | −0.0354 | −0.0005 | +0.0173 | +8 |
| 42 | −0.0703 | −0.0035 | −0.1176 | +3 |
| **均值** | **−0.0623** | **−0.0041** | **−0.0842** | **+8.0** |
| **最小值** | **−0.0814** | — | — | — |

### G2 不劣化

| 条件 | 门槛 | 实际 | 判定 |
|---|---|---|---|
| mean ΔAP | ≥ −0.01 | −0.0623（余量 −0.0523） | **不过** |
| min ΔAP | ≥ −0.02 | −0.0814（余量 −0.0614） | **不过** |

**G2 不通过。** ΔAP 在三个 seed 上全为负，量级为 A0 seed 间标准差（0.0169）的 2.1–4.8 倍。

### 探索性提升

| 条件 | 门槛 | 实际 | 判定 |
|---|---|---|---|
| 三个 seed 的 ΔAP 都 > 0 | 全部 > 0 | −0.0814 / −0.0354 / −0.0703 | **不过** |
| mean ΔAP | ≥ +0.01 | −0.0623 | **不过** |
| q99 误报数均值 | ≤ 1.25 × 35.33 = 44.17 | 43.33 | 满足 |

**提升不通过**（三条中只满足一条）。按 §9 结论表：G1（v2.1）过、G2 不过 → **负结果**。

## 5. 配对 bootstrap（case 分层、窗内重采样、2000 次、seed 0）

同 seed 配对，同一组重采样索引同时用于 arm 与 A0；95% 百分位 CI。

| seed | ΔAP 观测 | ΔAP 95% CI | ΔAP sd | ΔAUROC 观测 | ΔAUROC 95% CI | CI 含 0 |
|---|---|---|---|---|---|---|
| 1 | −0.0814 | [−0.1000, −0.0630] | 0.0095 | −0.0082 | [−0.0108, −0.0056] | 否 |
| 2 | −0.0354 | [−0.0541, −0.0162] | 0.0098 | −0.0005 | [−0.0027, +0.0017] | 否 |
| 42 | −0.0703 | [−0.0969, −0.0446] | 0.0135 | −0.0035 | [−0.0057, −0.0013] | 否 |

2000 次抽样全部可用（无单类重采样被丢弃）。图：[figures/t9c-bootstrap-dap.png](./figures/t9c-bootstrap-dap.png)（红点线为 −0.01 与 −0.02 门槛）。

**这个 CI 只是方差下界**：负例全部来自同一个 Normal Case（2852 窗），窗内重采样无法计入 case 层面的不确定性。按 spec §9，它只作描述，不作门槛。

## 6. 逐 case 表（v3 口径，q99 召回）

8 个有正窗的故障 Case；3 个 KILLPOD 的正窗数分别标注，无统计意义。

| Case | 正窗 | A0 s1 / s2 / s42 | A0+OPL s1 / s2 / s42 |
|---|---|---|---|
| TRANSACTION_timeout | 138 | 0.993 / 0.993 / 1.000 | 0.971 / 0.949 / 0.812 |
| CPU_preserve | 39 | 0.744 / 0.359 / 0.179 | 0.000 / 0.641 / 0.051 |
| DISKIO_preserve | 38 | 0.289 / 0.026 / 0.026 | 0.000 / 0.026 / 0.000 |
| NETLOSS_preserve | 34 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| HTTPABORT_preserve | 34 | 1.000 / 1.000 / 1.000 | 0.971 / 1.000 / 0.941 |
| KILLPOD_gateway（1 窗，无统计意义） | 1 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| KILLPOD_order（3 窗，无统计意义） | 3 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| KILLPOD_preserve（2 窗，无统计意义） | 2 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| Normal（2852 负窗，误报数） | 0 | 30 / 34 / 42 | 43 / 42 / 45 |

图：[figures/t9c-per-case-recall.png](./figures/t9c-per-case-recall.png)。逐 case 数值：[raw/t9c/per_case_q99_recall_v3.csv](./raw/t9c/per_case_q99_recall_v3.csv)。

现象（只描述）：

- **CPU_preserve**：A0 为 0.744 / 0.359 / 0.179，A0+OPL 为 0.000 / 0.641 / 0.051。seed 2 上 A0+OPL 高于 A0（0.641 vs 0.359），seed 1 与 seed 42 上低于 A0（seed 1 掉到 0.000）。A0 的 seed 排序 1>2>42 在 A0+OPL 上不成立（0.000 < 0.641 > 0.051）。
- **DISKIO_preserve**：A0 为 0.289 / 0.026 / 0.026，A0+OPL 为 0.000 / 0.026 / 0.000。三个 seed 上都不高于 A0，seed 1 与 seed 42 为 0.000。
- **TRANSACTION_timeout**：A0 为 0.993 / 0.993 / 1.000，A0+OPL 为 0.971 / 0.949 / 0.812。三个 seed 都低于 A0，seed 42 差 0.188。
- **NETLOSS_preserve**：两者三 seed 全为 1.000，无差别。
- **HTTPABORT_preserve**：A0 三 seed 全 1.000；A0+OPL 为 0.971 / 1.000 / 0.941，seed 1 与 seed 42 略低。
- **KILLPOD 三个 Case**：两者三 seed 全为 1.000；正窗 1 / 3 / 2，无统计意义。
- 全部误报都落在同一个 Normal Case 上（43 / 42 / 45 vs A0 的 30 / 34 / 42）；故障 Case 上的误报数全为 0。

### seed 排序诊断（CPU / DISKIO，只描述不判定）

| Case | A0 seed 1 / 2 / 42 | A0+OPL seed 1 / 2 / 42 |
|---|---|---|
| CPU_preserve | 0.744 / 0.359 / 0.179（1>2>42） | 0.000 / 0.641 / 0.051（2>42>1） |
| DISKIO_preserve | 0.289 / 0.026 / 0.026（1>2=42） | 0.000 / 0.026 / 0.000（2>1=42） |

v1 T9 记录的"A0 两个 hard case 上 1>2>42"在 A0+OPL 上不成立。只作描述，不据此选 seed，也不作判定。

## 7. 留一 Case（pooled AP 与 ΔAP）

剔除一个有正窗的故障 Case 后重算 pooled AP；表中为 `LOO AP − 全量 AP` 的三 seed 均值，以及 A0+OPL 相对 A0 的 LOO ΔAP 之差。

| 剔除的 Case | A0 ΔAP 均值 | A0+OPL ΔAP 均值 | (A0+OPL) − A0 的 LOO ΔAP 差 |
|---|---|---|---|
| TRANSACTION_timeout | −0.1499 | −0.1879 | −0.0380 |
| CPU_preserve | +0.0143 | +0.0065 | −0.0079 |
| DISKIO_preserve | +0.0216 | +0.0237 | +0.0021 |
| NETLOSS_preserve | −0.0274 | −0.0444 | −0.0169 |
| HTTPABORT_preserve | −0.0101 | −0.0083 | +0.0018 |
| KILLPOD_gateway（1 窗） | −0.0003 | −0.0007 | −0.0004 |
| KILLPOD_order（3 窗） | −0.0021 | −0.0035 | −0.0015 |
| KILLPOD_preserve（2 窗） | −0.0014 | −0.0029 | −0.0015 |

现象（只描述）：两臂的 pooled AP 都主要由 TRANSACTION 支配（剔除后分别掉 0.150 / 0.188），A0+OPL 对 TRANSACTION 的依赖比 A0 更大（差 −0.038）。8 个 Case 里 6 个的 LOO ΔAP 差为负，2 个为正且量级 ≤ 0.002。逐值：[raw/t9c/leave_one_case_out.csv](./raw/t9c/leave_one_case_out.csv)。

## 8. 损失分解（§8 分解项）

`score == value_loss + availability_loss + mask_loss` 在全部 3 个 A0+OPL run 上逐样本成立（`raw/t9c/t9c_main.json: nll.opl-*.score_equals_sum`）；A0 的 `score == value_loss + availability_loss` 同样成立。

### 单项均值与单项 AUROC（test Normal / 异常窗）

| run | `value_loss` 均值 N / A | `availability_loss` 均值 N / A | `mask_loss` 均值 N / A | `value_loss` AUROC | `availability_loss` AUROC | `mask_loss` AUROC |
|---|---|---|---|---|---|---|
| A0 s1 | 0.3155 / 3.1590 | 0.1510 / 1.8878 | — | 0.6909 | 0.8440 | — |
| A0 s2 | 0.3322 / 3.2040 | 0.1489 / 1.8970 | — | 0.6978 | 0.8057 | — |
| A0 s42 | 0.3364 / 2.9742 | 0.1502 / 1.7886 | — | 0.6821 | 0.8247 | — |
| A0+OPL s1 | 0.3368 / 3.0379 | 0.1509 / 1.9610 | 0.1409 / 0.7840 | 0.7098 | 0.8131 | **0.6697** |
| A0+OPL s2 | 0.3501 / 3.1548 | 0.1506 / 2.0073 | 0.1397 / 0.8658 | 0.7002 | 0.8404 | **0.6980** |
| A0+OPL s42 | 0.3678 / 2.8567 | 0.1508 / 1.9108 | 0.1397 / 0.5754 | 0.6905 | 0.8221 | **0.6111** |

`mask_loss` 单项 AUROC 为 0.6111–0.6980（三 seed 均值 0.6596），低于同 run 的 `availability_loss`（0.8131–0.8404）和 `value_loss`（0.6905–0.7098）。A0 的 `value_loss` / `availability_loss` 单项 AUROC 与 v1 T9 记录逐值一致。

### 三项 Spearman 相关（对照 A0 两项的 +0.21 到 +0.23）

| run | `value_loss` vs `availability_loss` | `value_loss` vs `mask_loss` | `availability_loss` vs `mask_loss` |
|---|---|---|---|
| A0 s1 | +0.2313（Normal +0.2705） | — | — |
| A0 s2 | +0.2141（Normal +0.2644） | — | — |
| A0 s42 | +0.2213（Normal +0.2736） | — | — |
| A0+OPL s1 | +0.2150（Normal +0.2537） | +0.4370（Normal +0.3221） | **+0.7690**（Normal **+0.9031**） |
| A0+OPL s2 | +0.1900（Normal +0.2151） | +0.4113（Normal +0.2746） | **+0.7844**（Normal **+0.9262**） |
| A0+OPL s42 | +0.2093（Normal +0.2552） | +0.4120（Normal +0.3114） | **+0.8061**（Normal **+0.9434**） |

现象（只描述）：`mask_loss` 与 `availability_loss` 高度正相关（全窗 +0.77 到 +0.81，Normal 窗上 +0.90 到 +0.94），即新增项与 A0 已有的可用性项携带的排序信息高度重合；与 `value_loss` 的相关（+0.41 到 +0.44）高于 A0 两项之间的相关（+0.21 到 +0.23）。A0 两项之间的相关在加入 `mask_loss` 后基本不变（+0.19 到 +0.22）。逐值：[raw/t9c/spearman.csv](./raw/t9c/spearman.csv)。

### 三项各自对 score 的贡献量级（校准 Normal 2853 窗上的标准差）

| run | `value_loss` std | `availability_loss` std | `mask_loss` std | `score` std |
|---|---|---|---|---|
| A0 s1 | 0.3708 | 0.2222 | — | 0.4620 |
| A0 s2 | 0.3709 | 0.2382 | — | 0.4687 |
| A0 s42 | 0.3748 | 0.2381 | — | 0.4733 |
| A0+OPL s1 | 0.3677 | 0.2209 | 0.2543 | 0.6352 |
| A0+OPL s2 | 0.3699 | 0.2382 | 0.2576 | 0.6519 |
| A0+OPL s42 | 0.3803 | 0.2363 | 0.2636 | 0.6620 |

`mask_loss` 在校准 Normal 上的标准差（0.254–0.264）与 `availability_loss`（0.221–0.238）同量级、约为 `value_loss`（0.368–0.380）的 0.69 倍。加入后 `score` 的标准差从 0.462–0.473 升到 0.635–0.662，q99 阈值从 2.226–2.245 升到 3.073–3.094。

图：[figures/t9c-loss-components.png](./figures/t9c-loss-components.png)。逐值：[raw/t9c/loss_decomposition.csv](./raw/t9c/loss_decomposition.csv)。

## 9. 辅表：per-case 平衡 profile `tt_per_case_balanced_v2_pool_dns_excluded`

**单独成表，不与 v3 主表混。** 成员与标签取自已验收 bundle `tt-labels-a-v5-per-case-expanded-normal-20261028-c`（`evaluation_eligible` 1488 窗：167 正 / 1321 负，prevalence 11.22%）；阈值仍用各 run 自己的 calibration q99。实际评分 1421 窗（67 窗因时序历史不足按既有规则未评分），已评分正类 151、负类 1270，prevalence 10.63%。复评路径与 v1 T9 相同（直接读已验收 bundle 的 `evaluation.parquet` + `labels.parquet`）。

### pooled（辅表口径）

| 臂 | pooled AP | pooled AUROC |
|---|---|---|
| A0 | 0.8136 ± 0.0261 | 0.9786 ± 0.0039 |
| A0+OPL | 0.7552 ± 0.0376 | 0.9743 ± 0.0064 |

A0 的 0.8136 / 0.9786 与 v1 T9 的记录逐值一致。

### 逐 case q99 召回（辅表口径）

| Case | eligible 正窗 | 已评分正窗 | A0 s1/s2/s42 | A0+OPL s1/s2/s42 |
|---|---|---|---|---|
| CPU_preserve | 39 | 39 | 0.744 / 0.359 / 0.179 | 0.000 / 0.641 / 0.051 |
| DISKIO_preserve | 38 | 38 | 0.289 / 0.026 / 0.026 | 0.000 / 0.026 / 0.000 |
| NETLOSS_preserve | 39 | 34 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| HTTPABORT_preserve | 39 | 34 | 1.000 / 1.000 / 1.000 | 0.971 / 1.000 / 0.941 |
| KILLPOD_gateway（已评分 1 窗，无统计意义） | 3 | 1 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| KILLPOD_order（已评分 3 窗，无统计意义） | 5 | 3 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |
| KILLPOD_preserve（已评分 2 窗，无统计意义） | 4 | 2 | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 |

辅表口径下 TRANSACTION 的 2975 个 test 行全部 `evaluation_eligible=False`，因此辅表与 v3 主表的逐 case 集合不同，不能逐行对比。

## 10. 与 spec / plan 的偏差

1. **G1 原判据不过仍执行第 4–6 步**：依据是用户 2026-12-10 授权的 v2.1 判据（G1 通过）。原判据下的 FAIL 与 v2.1 下的 PASS 在 §0 与 [t9b-opl-results.md](./t9b-opl-results.md) §3/§8 并列保留。
2. **worktree 与 spec §7 第 3 步写的 `paf-7419d1e` 不同**：按任务指令使用 `opl-72f8fda`（HEAD `72f8fda`），与 `t9b-opl-results.md` §5 一致。本次未更新 worktree（远端 `git fetch origin` TLS 超时），本次不涉及代码改动。
3. **seed 排序诊断表**（§6）沿用 v1 T9 §5 的写法，spec §8 未列出；只描述，不参与判定。
4. 未改 spec 判据、超参、配置、阈值、标签、划分；未追加臂；未挑 seed；未重跑 A0；未在看到结果后改判据。

## 11. 限制

- 本轮不是盲测；三个 seed 共用同一批窗口，独立单位只有 8 个有正窗的故障 Case + 1 个 Normal Case。
- 负例全部来自同一个 Normal Case，配对 bootstrap CI 只是方差下界。
- 参数量不匹配（A0 6447 / A0+OPL 6843，+6%），未做参数匹配控制。
- G1 在原判据（v2 冻结版）下不过；v2.1 判据属事后修改。按 §9 结论表，本轮为负结果。
- §8 的分解只能说明"新增项与已有项的排序信息重合度"，不构成任何关于检测能力的陈述。

## 12. 与 v1 负结果并列

v1（`spec.md` v1.3）的 PAF / PAF-G 两臂在 `t9-e1-results.md` 中判为**负结果，原样保留、不改判**：PAF-G ΔAP −0.2383 / −0.2359 / −0.1986（均值 −0.2243），PAF ΔAP −0.1432 / −0.2030 / −0.2132（均值 −0.1865），两臂 G2 均不通过。

v2（A0+OPL 一臂）：ΔAP −0.0814 / −0.0354 / −0.0703（均值 −0.0623），G2 不通过，同为**负结果**。两轮并列，不合并、不互相替代。v2 的设计提出于 v1 的 E1 结果之后。

## 13. 产物与可追溯路径

| 内容 | 本机路径 | 远端来源 |
|---|---|---|
| 逐 run 指标 / bootstrap / LOO / 分解 | `raw/t9c/t9c_main.json` | gpu-b `/tmp/opl-t9c-out/main-a/t9c_main.json` |
| 辅表 per-case v2 | `raw/t9c/percase_v2.json` | gpu-b `/tmp/opl-t9c-out/percase-a/percase_v2.json` |
| 逐 seed 主表 CSV | `raw/t9c/main_v3_per_seed.csv` | 由 `t9c_main.json` 派生 |
| 配对差与 bootstrap CSV | `raw/t9c/paired_deltas.csv` | 同上 |
| 逐 case q99 召回 CSV | `raw/t9c/per_case_q99_recall_v3.csv` | 同上 |
| 留一 Case CSV | `raw/t9c/leave_one_case_out.csv` | 同上 |
| 分解 CSV | `raw/t9c/loss_decomposition.csv`、`raw/t9c/spearman.csv` | 同上 |
| 汇总 | `t9c_summary.json` | — |
| 图 | `figures/t9c-main-metrics.png`、`t9c-per-case-recall.png`、`t9c-bootstrap-dap.png`、`t9c-loss-components.png` | 由 `t9c_main.json` 派生 |
| 评价脚本 | — | gpu-b `~/opl-t9c-scratch/t9c_eval_main.py`、`t9c_eval_percase_v2.py`（本机副本 `/tmp/opl-e1/`） |
| 训练启动脚本 | — | gpu-b `/tmp/opl-e1-launch.sh` |
| 训练日志 | — | gpu-b `…/opl-72f8fda/outputs/service/opl-launch-20261210/opl-seed{1,2,42}.log`、`progress-opl.log` |
| checkpoint / 逐样本 Parquet / MLflow | — | gpu-b `…/opl-72f8fda/outputs/service/opl-opl-seed{1,2,42}-20261210-a/`、`…/opl-launch-20261210/mlflow-opl.db` |
| A0 参考数字（未重跑） | `t9_summary.json` | gpu-b `…/paf-7419d1e/outputs/service/paf-a0-seed{1,2,42}-20261209-a/` |
| G1 判定（未重跑） | `raw/t9b/g1_opl_judge.json` | gpu-b `…/opl-72f8fda/outputs/service/opl-opl-normal-72f8fda-20261210-a/run/normal_validation_results.json` |

## 14. 复现命令

```bash
# 远端 worktree ~/Code/Repos/interface-health-runs/opl-72f8fda（commit 72f8fda）
# 训练（三个 seed，目录已存在则脚本跳过；service_temporal_model.py 自身拒绝覆盖）
bash /tmp/opl-e1-launch.sh
# v3 主表 / 逐 case / bootstrap / LOO / 分解（只读 run 产物）
cd ~/Code/Repos/interface-health-runs/opl-72f8fda && PYTHONPATH=$PWD \
  /home/u2024110110/miniconda3/envs/interface/bin/python ~/opl-t9c-scratch/t9c_eval_main.py /tmp/opl-t9c-out/main-a
# 辅表 per-case v2（只读已验收 v5-c bundle + run 产物）
cd ~/Code/Repos/interface-health-runs/opl-72f8fda && PYTHONPATH=$PWD \
  /home/u2024110110/miniconda3/envs/interface/bin/python ~/opl-t9c-scratch/t9c_eval_percase_v2.py /tmp/opl-t9c-out/percase-a
```

两个评价脚本由本机 `/tmp/opl-e1/` 同步到远端 `~/opl-t9c-scratch/`，均只读 run 产物与 prepared，不训练、不改配置。指标代码复用 v1 T9 的 `eval_main.py` / `eval_percase_v2.py`，只改臂映射（A0 指向 `paf-7419d1e` 的既有 run，A0+OPL 指向本次 run）与新增 `mask_loss` 列的分解分支。
