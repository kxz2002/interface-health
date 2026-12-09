# T9 E1：GAF / GPG 的 v3 检测评估结果

- **日期**：2026-12-09
- **状态**：完成 18/18 次训练评估；主表全部为负
- **spec / plan**：[spec.md](./spec.md)（冻结 v1.1）、[plan.md](./plan.md) T8–T9
- **配套数字**：[t9_summary.json](./t9_summary.json)（逐 run 指标、配对差、T8 诊断）

## 结论

在 v3 主评价口径下，**没有任何新臂超过原 prior GRU（A0）**。

- AP 相对 A0 的同 seed 配对差全为负，AUROC 差值在 ±0.002 以内。
- 全部差值都小于 A0 自身三个 seed 之间的标准差（AP 0.0169、AUROC 0.0021）。
- 因此结论应写成「**没有可检出的差异**」，不是「显著更差」；但也没有任何一侧支持「有增益」。
- C1（严格历史邻居）比 C3（随机邻居）AP 低 0.0068，三个 seed 全负。**「选对邻居」没有被支持**，与 T2 S4 一致。
- B1（GAF）比 B2（常数条件对照）AP 高 0.0017，三个 seed 中 1 正 2 负，无法区分。

## 协议

| 项 | 值 |
|---|---|
| prepared | `outputs/service/model-task9-prepared-20261208-v3-refilter` |
| 标签 | `tt-labels-a-v3-pool-dns-excluded-20261027-worktree`（v3，排除 POOL/DNS） |
| 阈值 | 独立 Normal 校准，q99 为主 |
| seed | 1 / 2 / 42（spec 冻结集合，未按结果挑选） |
| 训练协议 | 仅 fit 划分的 Normal 训练；异常 case 只用于测试 |
| 评价集 | 3141 窗，正类 289、负类 2852（**正类比例 9.20%**） |
| 代码 | worktree `interface-health-runs/prior-module-a868974`，commit `a868974` |
| 运行目录 | `prior-module-a868974/outputs/service/t9-{arm}-seed{seed}-20261208-a` |

## 主表（v3，三 seed 均值 ± 样本标准差）

| 臂 | 说明 | 参数量 | AP | AUROC | q99 召回 | q99 误报 |
|---|---|---|---|---|---|---|
| A0 | 原 prior GRU | 6447 | **0.9089 ± 0.0169** | **0.9896 ± 0.0021** | 0.804 | 35.3 |
| B1 | GAF 主臂 | 6959 | 0.9042 ± 0.0188 | 0.9892 ± 0.0022 | 0.796 | 35.7 |
| B2 | GAF 常数条件对照 | 6959 | 0.9025 ± 0.0153 | 0.9887 ± 0.0018 | 0.777 | 36.0 |
| C1 | GPG-h（严格历史邻居） | 6853 | 0.8999 ± 0.0103 | 0.9892 ± 0.0016 | 0.792 | 38.0 |
| C2 | GPG-c（同窗邻居，协议扩展） | 6853 | 0.9019 ± 0.0104 | 0.9892 ± 0.0013 | 0.769 | 34.3 |
| C3 | GPG 随机邻居对照 | 6853 | 0.9067 ± 0.0144 | 0.9895 ± 0.0020 | 0.799 | 36.7 |

C2 破坏严格历史协议，只作协议扩展报告，**不与 C1 比大小**（spec §3.2）。

## 同 seed 配对差

| 臂 | dAP（seed 1 / 2 / 42） | dAP 均值 | AP 优于 A0 的 seed | dAUROC 均值 |
|---|---|---|---|---|
| B1 | −0.0037 / −0.0034 / −0.0071 | −0.0047 | 0/3 | −0.0004 |
| B2 | −0.0105 / −0.0029 / −0.0058 | −0.0064 | 0/3 | −0.0009 |
| C1 | −0.0164 / −0.0082 / −0.0026 | −0.0091 | 0/3 | −0.0005 |
| C2 | −0.0160 / −0.0042 / −0.0010 | −0.0071 | 0/3 | −0.0004 |
| C3 | −0.0052 / −0.0017 / +0.0001 | −0.0022 | 1/3 | −0.0001 |

对照内部的差（同样三个 seed 全负或全无分辨力）：

- **C1 − C3**（严格历史 vs 随机邻居）：−0.0112 / −0.0065 / −0.0028，均值 −0.0068。收益不来自「选对邻居」。
- **B1 − B2**（GAF vs 常数条件）：+0.0069 / −0.0004 / −0.0013，均值 +0.0017。条件化没有可检出的作用。

## 门槛 G（T8 内部 Normal 验证，三 seed 均值）

门槛：相对 A0 上升不超过 25%（spec §7.2）。全部通过。

| 臂 | Normal 验证总损失 | 相对 A0 |
|---|---|---|
| A0 | 0.7976 | — |
| B1 | 0.8023 | +0.6% |
| B2 | 0.8030 | +0.7% |
| C1 | 0.7867 | −1.4% |
| C2 | 0.7854 | −1.5% |
| C3 | 0.7922 | −0.7% |

门控诊断（训练末段）：

| 臂 | 门均值 | 门开启率峰值 |
|---|---|---|
| C1 | 0.2607 | 0.280 |
| C2 | 0.2658 | 0.313 |
| C3 | 0.2025 | 0.440 |

门没有坍缩到 0，但随机邻居（C3）的门反而开得更大、开启率更高。这与「门在利用邻居信息」的解释不符。

## 补充：seed 3–9 的 Normal 验证损失

`outputs/service/seed10-extension-20261208/` 另跑了 seed 3–9（不属于 spec 冻结集合，只作描述）。它用 refilter prepared、只算 Normal 验证损失，**不做 E1 评价**。

| 候选 | 均值 | 相对 baseline | 逐 seed 更低 |
|---|---|---|---|
| baseline | 0.7891 | — | — |
| context8 | 0.8063 | +0.0171 | 2/7 |
| gpg_h | 0.7912 | +0.0020 | 4/7 |
| gpg_random | 0.7911 | +0.0019 | 3/7 |
| gpg_c | 0.7857 | −0.0035 | 6/7 |

gpg_c 在这里「更好」，但 T9 的测试指标没有任何对应。**Normal 验证损失不能代替检测指标**。

## 限制

- **不是盲测。** v3 测试集已被多轮探索；三个 seed 共用同一批 case 和窗口，独立单位只有 10 个异常 case。
- **差值量级小于噪声。** 所有 |dAP| ≤ 0.016 < A0 的 seed 间标准差；不应把它读成「模型变差了」。
- **未产出的 T9 交付项**：per-case v2 辅表、POOL/DNSFAIL 描述性分组、留一 Case 稳定性表。
  - per-case v2 与 POOL/DNSFAIL 需要按 profile 重新复评；主表已全负，未追加计算。
  - 留一 Case 稳定性已由后续的 [P0 误差分析](./p0-error-analysis.md) 覆盖；逐 case 与留一 case 数字见该文档。
- **C2 的协议扩展性质**意味着它的任何「看起来更好」都不能用来支持主臂。

## 产物

| 内容 | 位置 | 是否入仓库 |
|---|---|---|
| 逐 run 评估报告（report.json，约 21MB/个） | gpu-b `t9-{arm}-seed{seed}-20261208-a/evaluation/` | 否 |
| checkpoint 与逐样本分数 | gpu-b 同 run 目录 `run/` | 否 |
| 紧凑备份（config、fit_summary、report main、summary） | gpu-b `t9-backup-20261209/`、本机 `outputs/service/t9-backup-20261209/` | 否（`outputs/` 被 ignore） |
| 汇总数字 | 本文件同目录 `t9_summary.json` | 是 |
| 本文件 | 本文件 | 是 |

## 复现

```bash
# 工作目录：gpu-b worktree ~/Code/Repos/interface-health-runs/prior-module-a868974
S=~/Code/Repos/interface-health/outputs/service
conda run -n interface python scripts/service_temporal_model.py \
  --config configs/service/tt_temporal_prior_gru_gpg_h_gpu_b_v1.json \
  --prepared $S/model-task9-prepared-20261208-v3-refilter \
  --output <out> --tracking-uri sqlite:///<out>/mlflow.db --method gru --seed 1
```

A0 用 `configs/service/tt_temporal_prior_gpu_b_v1.json`；B1/B2/C2/C3 分别替换为 `..._gaf_gpu_b_v1`、`..._gaf_const_gpu_b_v1`、`..._gpg_c_gpu_b_v1`、`..._gpg_random_gpu_b_v1`。启动脚本见 gpu-b `t9-launch-20261208/run_t9.sh`。

> 注意：`--prepared` 必须是 `20261208-v3-refilter`。用 `20261027-pool-dns-excluded` 会在评价阶段报 `Missing required scores in fixed scope`（T9 第一次启动的实际失败）。
