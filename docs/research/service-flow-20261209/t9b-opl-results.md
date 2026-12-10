# T9b A0+OPL（`opl_gru`）：部署、冒烟与 G1 内部 Normal 验证

- **日期**：2026-12-10
- **分支**：`exp/service-paf-20261209`，代码 commit `72f8fda2913cb50ee3cb5bff8154854dfbb62044`
- **spec**：[spec-v2.md](./spec-v2.md)（v2.1）。本文件覆盖 §7 第 3–4 步（部署与冒烟）与 §9 G1；§3–§7 是**原判据**下的判定（G1 不过），§8 是 **v2.1 判据**下的重新判定（G1 通过，事后改判据，用户 2026-12-10 授权）。两节并列保留。第 4–6 步（训练 / 评价 / 判定）在 §8 之后另行执行，结果不在本文件。
- **配套数字**：[t9b_summary.json](./t9b_summary.json)；原始 JSON/CSV：[raw/t9b/](./raw/t9b/)；图：[figures/t9b-g1-validation-nll.png](./figures/t9b-g1-validation-nll.png)
- **性质声明**：v2 的设计提出于 v1 的 E1 结果之后，全部内容为**在本协议下、探索性**。测试集已多轮查看，6 个 Normal Case 已全部用于 fit / 校准 / 评价。
- **措辞**：不写"有效""显著""泛化""更鲁棒"。

## 0. 结论（先写）

**原判据（v2 冻结版）下**：G1 不过。`opl_gru` 的三个 seed 中，seed 1 与 seed 2 未过第 (3) 条（`validation_nll[49] ≤ 1.05 × min`），只有 seed 42 三条全过。§9 要求三 seed 全过才算通过。按原判据，该臂停止、不调参重试、模块不命名。

**v2.1 判据下**（2026-12-10，用户授权，详见 §8）：G1 通过，三个 seed 全部满足。原因是同批重跑的 A0 自身在原第 (3) 条下三个 seed 全部不过，原判据对基线不成立。v2.1 把第 (3) 条的参考点换成同 seed A0，常数 1.05 不变。

**两条结论并列保留，不得只报其一。** v2.1 是看到 G1 结果之后改的判据，属事后修改。本文件不含任何 v3 检测指标（AP / AUROC / q99 召回 / q99 误报）、配对 ΔAP、逐 case、bootstrap、留一 Case 或 `mask_loss` 分解数字——这些属于第 4–6 步，结果不在本文件。

## 1. 部署核对（§7 第 3 步）

| 项 | 核对结果 | 来源 |
|---|---|---|
| 部署方式 | git bundle（gpu-b `git fetch origin` 仍 GnuTLS 超时，同 T6） | 本机 `/tmp/opl-exp-72f8fda.bundle` |
| bundle sha256（本机 / 远端） | `f2b76e2f…91abdef` / `f2b76e2f…91abdef`，一致 | `sha256sum` 两端 |
| 远端 ref | `refs/remotes/bundle/opl-20261210` | `git for-each-ref` |
| worktree | `~/Code/Repos/interface-health-runs/opl-72f8fda`（detached，未复用 `paf-7419d1e`） | `git worktree list` |
| HEAD | `72f8fda2913cb50ee3cb5bff8154854dfbb62044` | `git rev-parse HEAD` |
| `git status --porcelain` | 仅 `?? data/tt_service_20261017_004546`（指向主仓库快照的软链，无 tracked 修改） | worktree 内 |
| 远端主仓库 | 未触碰（`feature/service-model-infrastructure`，HEAD `21fdc3e6`，其未提交修改保持原样） | `git status` 只读 |
| prepared 存在 | `/home/u2024110110/Code/Repos/interface-health/outputs/service/model-task9-prepared-20261208-v3-refilter` | 远端 |
| prepared manifest sha256 | `cbcfd4b7556d0972b791c19193fe4e11fef32888051d6e7b1c5f96f48232bc74`（与 T6 run-log 一致） | `sha256sum manifest.json` |
| `data/sample_lists.json` sha256 | `45d78d9008605cf75141988c6da002f6dc0fb5f259f201c159a7e3bea35d2b66`（与 T6 一致） | `sha256sum` |
| `lists_hash` | `3583b1fb59271b680720db383f3e4b5645ea77a5f728da1b03260454931413bb`（与 T6 run-log、v1 T9 全部 run 一致） | `data/sample_lists.json` |
| selected17 allowlist | `data/tt_service_20261017_004546/batch_control/final_acceptance/selected_cases.json` 存在 | 远端 |
| `_handoff/path_map.json` | 存在 | 远端 |
| 环境 | python 3.12.15、torch 2.7.1+cu126、cuda True、RTX 4090 D（GPU0） | `conda run -n interface` |
| OPL 代码 | `src/service/modeling/temporal.py` 含 `OplPredictor`；`tests/test_service_opl.py` 存在 | worktree |
| OPL 配置 | `configs/service/tt_temporal_prior_opl_gpu_b_v1.json` sha256 `508b7d571c340e5a7d9e95094e7cd9f6af3d080b5ef840a9b6bfb547e56d2044`，与本机逐字节一致 | 两端 `sha256sum` |

### 全量回归

```bash
PYTHONPATH="$PWD" conda run -n interface python -m pytest tests/ -q
```

`1345 passed, 5 skipped, 14 warnings in 715.96s`，rc=0。日志 gpu-b:`/tmp/opl-pytest-72f8fda.log`。回归后 worktree 状态不变。

## 2. 冒烟（2 epoch、seed 1；结果不进结论，未读取任何检测指标）

| 项 | 结果 | 来源 |
|---|---|---|
| 输出目录 | `outputs/service/opl-smoke-72f8fda/`（worktree 内，新目录） | 远端 |
| 配置 | `outputs/service/opl-launch-20261210/cfg/opl-smoke.json`（`tt_temporal_prior_opl_gpu_b_v1.json` 的副本，仅 `epochs=2`、`seed=1`；仓库配置未改） | 远端 |
| 运行 | rc=0，`status=success`，`artifacts_checked=13` | `smoke.log` |
| MLflow | sqlite `…/opl-launch-20261210/mlflow-smoke.db` 有记录，run `b9595c5473f94a54bca806fe3ac21383`，FINISHED | MLflow client |
| `lists_hash` | `3583b1fb59271b680720db383f3e4b5645ea77a5f728da1b03260454931413bb` | `manifest.json` provenance |
| `architecture_metadata` | `{"architecture": "opl_gru", "mask_head": true, "parameter_count": 6843}`（A0 为 6447，增量 +396，与 §5.5 一致） | `run/model.pt` |
| checkpoint 恢复 | `restore_temporal_model` 恢复为 `OplPredictor`（未回落 `shared_gru`） | `/tmp/smoke_rescore.py` |
| 同设备重评分 | cuda:0，10135 窗，`score` / `value_loss` / `availability_loss` / `mask_loss` 最大绝对差 **0.0** | 同上 |
| 评分列 | `score == value_loss + availability_loss + mask_loss` 逐样本成立；含 `mask_loss` 列 | `run/scores.parquet` |

冒烟耗时约 20 秒（09:27:04 → 09:27:23 UTC）。

## 3. G1 内部 Normal 验证（§7 第 4 步前置、§9 G1）

```bash
conda run -n interface python scripts/service_gru_normal_validation.py \
  --architecture opl_gru \
  --prepared /home/u2024110110/Code/Repos/interface-health/outputs/service/model-task9-prepared-20261208-v3-refilter \
  --preparation /home/u2024110110/Code/Repos/interface-health/outputs/service/preparation-exploratory-20261020-task4 \
  --label-bundle /home/u2024110110/Code/Repos/interface-health/outputs/service/tt-labels-a-v3-pool-dns-excluded-20261027-worktree \
  --output outputs/service/opl-opl-normal-72f8fda-20261210-a \
  --tracking-uri sqlite:////tmp/opllogs/mlflow-opl.db
```

参数沿用 v1 T7（`t7-normal-validation.md`）的 `--prepared` / `--preparation` / `--label-bundle` / `--tracking-uri` 写法，未自拟。输出 `status=success`，manifest 16 项，MLflow run `281a010ec158489b8af1d4c7fcf2a946`。验证集 2857 窗，50 轮。墙钟 09:30:38 → 09:35:20 UTC（约 5 分钟）。

### 3.1 逐 seed 判定（`raw/t9b/g1_opl_judge.json`）

判据（spec-v2 §9 G1）：(1) 训练与验证 NLL 全程有限；(2) `mean(validation_nll[45:50]) < mean(validation_nll[0:5])`；(3) `validation_nll[49] ≤ 1.05 × min(validation_nll)`。

| run / seed | 参数量 | 首 5 均值 | 末 5 均值 | 末轮 | 最小值（epoch） | 末轮/min | (1) 有限 | (2) 末5<首5 | (3) 末≤1.05min | **G1** |
|---|---|---|---|---|---|---|---|---|---|---|
| opl_gru / 1 | 6843 | 1.0372 | 0.9669 | 0.9794 | 0.8443（ep11） | 1.1600 | True | True | **False** | **FAIL** |
| opl_gru / 2 | 6843 | 1.0729 | 0.8631 | 0.8638 | 0.8086（ep16） | 1.0684 | True | True | **False** | **FAIL** |
| opl_gru / 42 | 6843 | 1.0922 | 0.8870 | 0.8918 | 0.8688（ep16） | 1.0265 | True | True | True | PASS |

**三 seed 全过才算通过 → `opl_gru` G1 不通过。**

末轮验证三项均值（`validation_loss` / `value_loss` / `availability_loss`）：seed 1 = 0.9794 / 0.6842 / 0.1433；seed 2 = 0.8638 / 0.5770 / 0.1439；seed 42 = 0.8918 / 0.6150 / 0.1434。

### 3.2 baseline（A0）同批重跑，仅描述、不重判

按任务要求，baseline 在这一步只是同批重跑，不重新判定。

| run / seed | 参数量 | 首 5 均值 | 末 5 均值 | 末轮 | 最小值（epoch） | 末轮/min | (1) | (2) | (3) |
|---|---|---|---|---|---|---|---|---|---|
| baseline / 1 | 6447 | 0.7565 | 0.8231 | 0.8289 | 0.7100（ep6） | 1.1675 | True | False | False |
| baseline / 2 | 6447 | 0.7583 | 0.7457 | 0.7417 | 0.6949（ep7） | 1.0674 | True | True | False |
| baseline / 42 | 6447 | 0.7665 | 0.8147 | 0.8222 | 0.6898（ep7） | 1.1919 | True | False | False |

本次 baseline 三 seed 的首 5 均值 / 末 5 均值 / 末轮 / 最小值与 v1 T7（`t7-normal-validation.md`）中 `paf/baseline` 与 `paf_g/baseline` 的记录逐值一致（0.7565 / 0.8231 / 0.8289 等），说明本轮 G1 协议与 v1 T7 同口径。

### 3.3 现象（只描述）

- `opl_gru` 的验证 NLL 在三个 seed 上都先降后升，最小值出现在第 11–16 轮，之后单调上升；训练 `mean_loss` 持续下降（seed 1：1.0396 → 0.5236）。训练/验证曲线形态与同批 baseline 相同，差别在于 `opl_gru` 的验证曲线整体上移约 0.15–0.20（三项之和多了 `mask_loss`）。
- 第 (2) 条 `opl_gru` 三 seed 全过；第 (3) 条只有 seed 42 过（末轮/min = 1.0265），seed 1（1.1600）与 seed 2（1.0684）超出门槛。
- 图：[figures/t9b-g1-validation-nll.png](./figures/t9b-g1-validation-nll.png)（虚线为各 seed 的 `1.05 × min` 门槛）。逐 epoch 数值：[raw/t9b/g1_curves.csv](./raw/t9b/g1_curves.csv)。

## 4. 按 §9 停止后的处置

- **未执行**第 4 步训练（`scripts/service_temporal_model.py`，config `configs/service/tt_temporal_prior_opl_gpu_b_v1.json`，seed 1/2/42，输出 `outputs/service/opl-opl-seed<seed>-20261210-a`）。该目录未被创建。
- **未执行**第 5 步 v3 评价（主表、逐 case、配对 bootstrap、留一 Case、`mask_loss` 分解）。因此本轮无 AP / AUROC / q99 数字，也无同 seed ΔAP。
- **未执行**第 6 步三档判定中的 G2 与提升判据；按 §9 结论表，G1 不过即记**负结果**。
- 未调参、未改配置、未改判据、未改标签或阈值、未追加臂、未挑 seed、未重跑 A0。

## 5. 与 spec 的偏差

1. 无协议偏差。任务要求的"部署到新 worktree `opl-72f8fda`"与 spec-v2 §7 第 3 步写的"worktree `paf-7419d1e`"不同；按任务指令（不复用旧提交 worktree）执行，代码内容以 commit `72f8fda` 为准，两者为同一分支上的不同提交。
2. §7 第 3 步只写"2 epoch 冒烟"；本次另跑了全量 pytest 回归（任务要求），不改变任何协议。
3. G1 未过即停，因此 §7 第 4–6 步与 §8 的指标表在本轮无对应产物。

## 6. 限制

- 本轮只有 G1 的验证 NLL 曲线，没有检测指标；不能据此对检测能力作任何陈述。
- 验证集为单一留出 Normal Case（2857 窗），与 v1 T7 同口径。
- 参数量 6843 vs A0 6447（+396，+6%），未做参数匹配控制。
- v2 设计提出于 v1 的 E1 结果之后；本轮为探索性。

## 7. 产物与可追溯路径

| 内容 | 本机路径 | 远端来源 |
|---|---|---|
| G1 逐 seed 判定 | `raw/t9b/g1_opl_judge.json` | gpu-b `/tmp/opllogs/g1-opl-judge.json` |
| 验证结果（含逐 epoch `validation_nll`） | `raw/t9b/normal_validation_results_opl.json` | `…/opl-72f8fda/outputs/service/opl-opl-normal-72f8fda-20261210-a/run/normal_validation_results.json` |
| 逐 epoch 曲线 CSV | `raw/t9b/g1_curves.csv` | 同上派生 |
| 图 | `figures/t9b-g1-validation-nll.png` | 同上派生 |
| 汇总 | `t9b_summary.json` | — |
| 回归日志 | — | gpu-b `/tmp/opl-pytest-72f8fda.log` |
| 冒烟 checkpoint / Parquet / MLflow | — | gpu-b `…/opl-72f8fda/outputs/service/opl-smoke-72f8fda/` |
| G1 checkpoint / Parquet / MLflow | — | gpu-b `…/opl-72f8fda/outputs/service/opl-opl-normal-72f8fda-20261210-a/`、`/tmp/opllogs/mlflow-opl.db` |
| A0 参考数字（未重跑） | `t9_summary.json` | gpu-b `…/paf-7419d1e/outputs/service/paf-a0-seed{1,2,42}-20261209-a/` |

## 8. v2.1 判据下的重新判定（2026-12-10，用户授权）

**背景**：按原判据（同臂末轮 ≤ 1.05 × 本臂最小值），A0 自身三个 seed 全部不过（1.168 / 1.067 / 1.192），OPL 两个 seed 不过。原判据对基线不成立。

**v2.1 判据**（`spec-v2.md` §9）：第 3 条改为相对同 seed A0，常数 1.05 不变。

```text
validation_nll_arm[49] / min(validation_nll_arm)
  ≤ 1.05 × (validation_nll_A0[49] / min(validation_nll_A0))
```

| seed | OPL 末轮/最小值 | A0 末轮/最小值 | OPL ÷ A0 | ≤ 1.05 | 第 1 条 | 第 2 条 | v2.1 判定 |
|---|---|---|---|---|---|---|---|
| 1 | 1.1600 | 1.1675 | 0.9936 | 是 | 是 | 是 | PASS |
| 2 | 1.0684 | 1.0674 | 1.0009 | 是 | 是 | 是 | PASS |
| 42 | 1.0265 | 1.1919 | 0.8612 | 是 | 是 | 是 | PASS |

**结论**：v2.1 下三个 seed 全部通过，**G1 通过**，进入 §7 第 4–6 步（训练与评价）。

**性质说明**：
- 本次判定不重跑 G1，只用同一次运行的逐 epoch 曲线重新判定。
- **这是看到 G1 结果之后改的判据，属事后修改。** 本节与 §3.1（原判据下的 FAIL）并列保留，不得只报本节。
- 常数 1.05 未放宽；A0 在 v2.1 下是参考，不是被判定对象。
- v2.1 只说明"OPL 的回升幅度不超过 A0 同口径的 1.05 倍"，不说明检测效果；检测结论由 E1 主表与 §9 的 G2 / 提升判据决定。

来源：`raw/t9b/normal_validation_results_opl.json` 的 `validation_nll`。
