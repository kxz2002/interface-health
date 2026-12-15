# T/G/H：M1 未通过后的下游探索

逐 seed 和局部评价的机器可读摘要见 [result-summary.json](result-summary.json)，归档口径见 [研究索引](README.md)。

## 评价范围

M1 测的是 Normal-fit 内的短期顺序、后验支持或转移假设，不是 Service 异常检测的 AUROC/AP。本轮按用户要求，在保留 M1 原判定的前提下，另跑冻结配置的下游对照；不得据此改写闸门或直接替换 A0。

- 固定 seed `7, 13, 23, 37, 73`；A0/A-Off 的主表与局部指标来自已校验的锁定 M3 产物，不重训、不覆盖。
- 候选只在 Normal fit 训练或拟合，独立 Normal calibration 各算 q99；Fault 只参与最终评分。复用 M3 的主表、局部评价、scored/eligible ID 和评价函数。
- A-Temporal 三个训练臂分别为顺序、无序、NoDelta。各臂的 Full/Off 共用其训练 checkpoint，每个评分路径独立校准。GP/HMM 只拟合冻结 A0 的数值支持层，可用性分数沿用 A0。
- M1 的目标摘要只统计观察到的列。GP/HMM 在下游推理不能使用当前观测或掩码，故用各模态所有 A0 预测列的均值作为参考融合锚点，给同模态字段等量平移。当前掩码只在最后计算原 A0 分数时使用，不能反向影响支持器决策。
- 只解释同批次受控评价；五 seed 不等于五次独立故障采集，无新增跨批次或完整 Service×Window 金标证据。

## 已验证结果

取五 seed 主评价 pooled 均值 ± seed 间样本标准差。`A0` 与 `A-Off` 为锁定基线。

| 路径 | AUROC | AP |
|---|---:|---:|
| A0 | 0.989327 ± 0.002430 | 0.907435 ± 0.010461 |
| A-Off | 0.992457 ± 0.001681 | 0.937711 ± 0.005713 |
| A-Temporal-Full | 0.988425 ± 0.002524 | 0.901670 ± 0.013533 |
| A-Temporal-Off | 0.988349 ± 0.003376 | 0.919069 ± 0.006848 |
| A-Temporal-Unordered-Full | 0.980022 ± 0.006811 | 0.863240 ± 0.024405 |
| A-Temporal-Unordered-Off | 0.990241 ± 0.002598 | 0.925158 ± 0.006735 |
| A-Temporal-NoDelta-Full | 0.988829 ± 0.002128 | 0.901464 ± 0.011979 |
| A-Temporal-NoDelta-Off | 0.989997 ± 0.002203 | 0.922526 ± 0.008399 |
| B-GP | 0.991405 ± 0.001733 | 0.925247 ± 0.005613 |
| B-ConstGate | 0.991384 ± 0.001581 | 0.922504 ± 0.005204 |
| B-Linear | 0.991854 ± 0.001682 | 0.929572 ± 0.004287 |
| C-HMM | 0.990767 ± 0.001735 | 0.918709 ± 0.005609 |
| C-NoTransition | 0.991220 ± 0.001570 | 0.921468 ± 0.005092 |
| C-SingleState | 0.991309 ± 0.001595 | 0.922053 ± 0.005149 |

A-Temporal-Off 对 A0 为 `−0.000978` AUROC / `+0.011634` AP；对 A-Off 为 `−0.004108 / −0.018642`。它的 AP 高于共用 checkpoint 的 A-Temporal-Full，但双指标均低于无序 Off 和 NoDelta-Off，不支持辅助支路的顺序或差分特征带来主评增量。Unordered 只去掉支路对顺序的依赖，不打乱 GRU 输入；NoDelta 去掉支路的差值和差值有效率，仍保留同形支路。局部对 A-Off，CPU 为 `+0.002294 / +0.008064`，DISKIO 为 `−0.001023 / +0.008670`；无序 Off 在这两个局部 Case 的两项指标均高于有序 Off。

B-GP 对 A0 为 `+0.002078` AUROC / `+0.017812` AP；对 A-Off 为 `−0.001052 / −0.012464`。它略胜常数门，但输给 `B-Linear`（`−0.000449 / −0.004325`）。`B-Linear` 在这版下游评分中未使用线性预测均值，对有支持的模态使用 `w=1` 回缩至 Normal 参考，因此这不是 GP 与条件线性预测器的比较；结果不支持为 GP 门增加复杂度。局部 CPU 对 A-Off 提升 `+0.013765 / +0.043932`；DISKIO 为 `−0.003509 / +0.015710`。`B-Linear` 对照在这两个局部 Case 的两项指标也都高于 GP。

C-HMM 对 A0 为 `+0.001440 / +0.011274`，对 A-Off 为 `−0.001690 / −0.019003`。CPU 和 DISKIO 局部的两项指标也均低于 A-Off。主评双指标均低于无转移和单状态对照，未显示转移提供额外收益。

保护条件仅对 A0 复算，不能替代消融或更改原 M1 的结论。差值单位为百分点。

| 路径 | Normal 报警率差 | TRANSACTION 召回差 | HTTPABORT 召回差 | 同向 | 保护条件 |
|---|---:|---:|---:|---:|---|
| A-Temporal-Off | +0.210 | +0.435 | 0.000 | 0/5 | 不通过 |
| A-Temporal-Unordered-Off | +0.330 | +0.725 | −0.588 | 4/5 | 不通过 |
| A-Temporal-NoDelta-Off | +0.028 | +0.580 | 0.000 | 4/5 | 通过 |
| B-GP | +0.189 | −0.290 | −0.588 | 5/5 | 通过 |
| C-HMM | +0.007 | −0.145 | 0.000 | 5/5 | 通过 |

**结论：**三条路线均存在局部或单指标信号，但未显示核心新增模块相对其消融带来主评双指标增益。`B-Linear` 是本轮探索矩阵成绩最高的对照（AUROC/AP 均最高），仍不是 A-Off 的替代；不改变原 M1 决策，不改动 A0/A-Off。

## 产物核验

远端根目录：`~/Code/Repos/interface-health-runs/prior-off-20261214-bb810a5/exploration-downstream-20261214-r1/`。三条路线均退出 0。GP、HMM 各 55 个产物逐文件核验 SHA256，确认五个 seed 完整、各臂均使用锁定 A0 checkpoint，并复核 10 个基线 checkpoint 与 M3 锁一致。A-Temporal 的 15 个训练产物清单及 98 个评测产物逐文件核验 SHA256；每个训练臂逐 seed 与 A0 初始骨架和跨 epoch shuffle 哈希一致，Full/Off 引用同一训练 checkpoint。

| 远端结果 Manifest | SHA256 |
|---|---|
| `temporal-r2/evaluation/manifest.json` | `e167d5263171a1eb300b99021f52a5560c9f58abc17b8959a5477c5f61541c4c` |
| `gp-r1/manifest.json` | `be5e5dc1fa20293c6bf11d2cec13b2059213e662e2857ba0f658983e17e43ece` |
| `hmm-r1/manifest.json` | `ce97efc35a7a4774fd8ed7e66f4d02038673d2fce36412f12ab8800d4dda4ed0` |
