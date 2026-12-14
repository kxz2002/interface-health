# 057 · 先验 GRU 四方向均未达标；A 组关闭旁路的事后线索

- **日期**: 2026-12-14
- **PR**: #52（`exp/prior-gru-four-20261213` → `master`，基点 `4d30fe8`） · **Commit**: `75443da`（审查后实现）、`6cb8167`（结果与复盘）
- **类型**: Experiment / Test / Docs
- **影响域**: `src/service/modeling/temporal.py`、`prior_four*.py`、`scripts/service_temporal_model.py`、`scripts/service_prior_four.py`、`configs/service/prior_four/`、`tests/test_service_prior_four*.py`、`docs/research/service-prior-four-20261213/`

## 做了什么

承接 [056](056-resid-max-agg-negative.md) TODO 2，完成跨模态预测及另外三条架构实验。gpu-b 九臂 × seed 1/2/42 × 50 轮，27 个 checkpoint 统一评测。同批 A0 主表 AUROC/AP 为 0.989668/0.908580。A-CS、B-RKF、C-CA、D-DLN 均未通过冻结判据，保留 A0。新会话先读[复盘](../../docs/research/service-prior-four-20261213/review.md)、[正式数表](../../docs/research/service-prior-four-20261213/results.md)和[规格 §4](../../docs/research/service-prior-four-20261213/spec.md#4-结果判定关键评审项)。

## 关键决策（不在 commit 里）

- **只比较同批配对 A0。** 独立随机流保证同 seed 主干初值和每轮样本顺序一致。v3 主表 3,141 窗、局部表 1,421 窗，负例来源不同。CPU、DISKIO 占主表 AUROC 缺口 80.8%、AP 缺口 64.6%，但改善局部表不能替代全局排名。四候选训练损失都下降，独立 Normal 校准均分均未改善。
- **C 的对照不能转为候选胜利。** C-CA ΔAUROC −0.000072、ΔAP +0.002447，未双升且未双持平；C-all 的均值双升依赖 seed 42 的 AP +0.022152，其中 +0.022086 来自 CPU/DISKIO，另两 seed 的 AP 下降。B 只在 3.35% 更新限幅，D 的单调关系在 Normal 中不稳定。
- **A 仅作事后线索。** 同权重 CPU 关旁路，A-CS、A-split 的 AP 升至 0.939565、0.941398，均三个 seed 胜过 CPU A0（0.908578），但 Normal 校准均分分别恶化至 0.442143、0.446596。无交换对照也改善，不能归因于交换；关闭旁路保留联合训练权重，不能替代移除模块重训，亦未重校准阈值。

## 坑 / 已知问题

- 首次矩阵退出 1 是 cuDNN eval 反传诊断错误。沿用原 27 个 checkpoint 的 `evaluated-v2` 退出 0，CUDA 回放分差为 0。审查修复局部机制归因容差和异常掩盖，澄清 B 阶跃后下一窗；均不改变正式判定。独立重算 54 表与原指标差 ≤1e−12。复现使用[版本清单与归档说明](../../docs/research/service-prior-four-20261213/run-log.md)。
- 主表负例只有一个 Normal Case；三个 seed 重复同一批窗口，171/173 次漏报集中在 CPU、DISKIO。已见测试集上的关闭旁路结果可能来自特定偏差，无法证明泛化。

## 遗留 TODO

1. 优先查新并讨论“训练期辅助分支、推理期仅保留主干”。按 AGENTS §12 先判断是否满足架构创新，特别是部署端只剩 GRU 的命名与归因问题；若只是推理开关，不作为主线。尚未批准新一轮训练。
2. 若通过立项，冻结 A0、完整推理、仅主干推理、无交换对照和更多配对 seed。各路径独立 Normal 校准，换用新 Normal、重复 CPU/DISKIO 与 TRANSACTION/HTTPABORT 保护案例，分辨训练分工和移除旁路引入的偏差。
3. 次查 C 组 seed 反转。B、D 暂缓；保留 056 的历史边界，不用本次测试标签挑选新配置。
