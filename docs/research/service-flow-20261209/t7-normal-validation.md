# T7 内部 Normal 验证 → G1（2026-12-09）

## 运行
- 代码 commit 7419d1e（gpu-b worktree `~/Code/Repos/interface-health-runs/paf-7419d1e`），脚本 `scripts/service_gru_normal_validation.py`，`--architecture paf_flow` / `paf_g_flow`，两进程并行于 GPU0，各自带 A0（baseline）。
- 输出：`outputs/service/paf-paf-normal-7419d1e-20261209-a`、`outputs/service/paf-paf_g-normal-7419d1e-20261209-a`（均 status=success，rc=0，manifest.json 存在）。日志 gpu-b:/tmp/t7logs/。
- 沿用参数：`--prepared` model-task9-prepared-20261208-v3-refilter；`--preparation` preparation-exploratory-20261020-task4；`--label-bundle` tt-labels-a-v3-pool-dns-excluded-20261027-worktree（其 manifest sha256 与 prepared provenance 的 label_manifest_sha256 一致；preparation artifact_manifest sha256 与 preparation_manifest_sha256 一致）；`--tracking-uri` sqlite:////tmp/t7logs/mlflow-<arm>.db。脚本内部输入哈希核对通过。
- 墙钟 16:24:32 → 16:37:48 UTC（约 13 分钟）。
- 原始 JSON：`raw/normal_validation_results_paf.json`、`raw/normal_validation_results_paf_g.json`。未读取任何 AUROC/AP 字段。

## G1 判定（A0 仅描述）
| run/seed | val NLL 首5均值 | 末5均值 | 末轮/最小值 | 有限/末5<首5/末≤1.05min | G1 | nll_binary(末轮验证) | nll_numeric(末轮验证) |
|---|---|---|---|---|---|---|---|
| paf/baseline/seed1 | 0.7565 | 0.8231 | 1.17 (min@ep6) | True / False / False | FAIL | 0.1496 | None |
| paf/baseline/seed2 | 0.7583 | 0.7457 | 1.07 (min@ep7) | True / True / False | FAIL | 0.1476 | None |
| paf/baseline/seed42 | 0.7665 | 0.8147 | 1.19 (min@ep7) | True / False / False | FAIL | 0.1498 | None |
| paf/paf_flow/seed1 | 1.817e+04 | 1.481e+04 | 7.93 (min@ep29) | True / True / False | FAIL | 0.9812 | 8393.2292 |
| paf/paf_flow/seed2 | 6677 | 8.471e+04 | 134 (min@ep15) | True / False / False | FAIL | 0.773 | 177997.9225 |
| paf/paf_flow/seed42 | 986 | 4.19e+04 | 46.4 (min@ep1) | True / False / False | FAIL | 0.8115 | 15748.2392 |
| paf_g/baseline/seed1 | 0.7565 | 0.8231 | 1.17 (min@ep6) | True / False / False | FAIL | 0.1496 | None |
| paf_g/baseline/seed2 | 0.7583 | 0.7457 | 1.07 (min@ep7) | True / True / False | FAIL | 0.1476 | None |
| paf_g/baseline/seed42 | 0.7665 | 0.8147 | 1.19 (min@ep7) | True / False / False | FAIL | 0.1498 | None |
| paf_g/paf_g_flow/seed1 | 3092 | 2.243e+04 | 30.8 (min@ep7) | True / False / False | FAIL | 0.5554 | 31065.8263 |
| paf_g/paf_g_flow/seed2 | 3539 | 4.146e+04 | 91.3 (min@ep4) | True / False / False | FAIL | 0.596 | 65548.1676 |
| paf_g/paf_g_flow/seed42 | 3240 | 1.958e+04 | 108 (min@ep1) | True / False / False | FAIL | 0.5622 | 22505.9794 |

## 结论
- PAF：三 seed 均失败。PAF-G：三 seed 均失败。两臂 G1 不通过，按 spec §9 不调参重试、不进入 E1，曲线原样归档（见 t7_summary.json）。
- 现象：训练 mean_loss 持续下降并变负（约 -5 至 -8.5），验证 NLL 达 1e3–1e5 量级且后期发散，验证总 NLL 几乎全由 nll_numeric 构成（nll_binary < 1）；训练/验证 gap 极大，数值维密度在留出 Normal Case 上过拟合/方差坍缩的特征，但本任务不做因果诊断。
- A0 两份（paf 与 paf_g 目录）validation_nll 逐值一致（最大绝对差 0.0）。A0 描述性：seed1/42 验证 NLL 先降后升，末5均值高于首5均值，不判。
- 本任务未改任何配置、超参、spec，未追加臂或挑 seed。
