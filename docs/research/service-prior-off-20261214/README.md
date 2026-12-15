# Service 先验 GRU：A-Off 与三条后续探索

**下一轮从 [A-Off 的方法定位与等参数消融设计](a-off-positioning.md) 开始。** 保留 A0 和已验证的 A-Off。先检验收益是否依赖两条支路的分工，再决定是否值得引入其他基础模块。

- [可编辑架构图（draw.io，中英文两页）](../../midterm/figures/service-prior-gru-a-off.drawio) · [中文预览](../../midterm/figures/service-prior-gru-a-off.png)。隐藏「A-split · 仅训练」图层即可查看推理主干。
- [A-Off / A-Stop 机制报告](mechanism.md)：首轮 A-split 配对训练、关闭旁路推理、三项保护和 Stop 梯度消融。A0 不变；A-Off 为候选，不自动替换。
- [三路线预登记](exploration-appendix.md)与 M1： [时间支路](m1-temporal.md)、[GP 前提](m0-gp.md)、[HMM 前提](m0-hmm.md)及 [HMM 判据](hmm-m1-prereg.md)。三条路线均未通过探索前提；M1 不等同异常检测结果。
- [三路线下游对照](exploration-downstream.md)：在 M1 判定不变的前提下另做探索性异常检测对照。没有一条路线达到 A-Off 的整体指标。
- [机器可读汇总](result-summary.json)：同一 `7/13/23/37/73` 矩阵的 M3、M4、T/G/H 下游结果，以及 GP/HMM 的 M1 诊断。时间支路 M1 的折级结果见 [时间支路报告](m1-temporal.md)。

## 归档口径

`result-summary.json` 从 `gpu-b` 已完成的产物提取，`relative_path` 相对于 `~/Code/Repos/interface-health-runs/prior-off-20261214-bb810a5/`；SHA256 对应远端原文件，不是本地裁剪版。同步时用各评测 manifest 核对源 summary；M3/M4 同时核对 comparisons 及各路径指标文件，再从五 seed 的 pooled 指标计算均值、样本标准差。T/G/H 沿用已核验的五 seed 汇总。M1 的 HMM manifest 另对照其原 SHA256 留档。

归档保留聚合指标、seed 差值、保护条件、决策及源哈希。保护门剔除逐样本报警和漏报 ID；原始数据、正常校准样本、模型权重、逐窗预测、详细审计清单和运行日志均留在远端。为匹配仓库 CI，探索源码在提交前只做格式和 import 排序整理；远端 manifest 记录实验当时的代码哈希。
