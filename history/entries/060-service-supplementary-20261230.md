# 060 · 第三章 Service 补充实验：主对照、消融与 SN 复核

- **日期**: 2026-12-31
- **PR 分支**: `exp/supplementary-experiments`（基点 `a31679b9`）
- **类型**: Experiment / Test / Docs
- **影响域**: `scripts/service_patchad_model.py`、`scripts/service_reconstruction_model.py`、`src/service/modeling/temporal.py`、`tests/test_service_*.py`、`docs/research/service-supplementary-20261230/`

## 做了什么

在 059 的冻结先验 GRU 与 L3-Off 证据上补充 TT 神经基线、短窗敏感性、SN 同域配对，以及等参数与场景诊断。执行、复算和失败记录见[实验归档](../../docs/research/service-supplementary-20261230/README.md)。

## 关键决策

- **TT 主表不随敏感性结果改配置**：长窗按历史配置冻结，短窗单列。共同校准和评价 ID 不代表模型实际 fit ID 或输入完全相同。
- **SN 同域配对不是冻结迁移**：沿用受控暴露代理范围，不把该评价当作服务状态真值；保留 SN 和等参数 MLP 的负结果，不把 TT 配对收益解释为 LISTA 特异贡献。
- **正式训练和诊断分开**：场景全段推理只补诊断，不改变评价资格；历史训练计时和显存缺口不靠不对称补跑填充。

## 坑 / 已知问题

- 短训练外部显存采样可能漏记进程峰值；正式跑次使用进程内 PyTorch 峰值记录。烟测失败和只读审计重试不计入正式训练。
- SN 标签不直接携带完整服务身份；审计必须按稳定样本 ID 关联身份表，不按行号补键。

## 遗留 TODO

- 按[论文交接](../../docs/research/service-supplementary-20261230/HANDOFF.md)更新正文；是否纳入等参数表由作者决定。独立重采批次仍是后续验证，不在本轮。
