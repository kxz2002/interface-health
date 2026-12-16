# 059 · 三架构配对收尾：保留 PG-LISTA-Off 作为后续研究候选

- **日期**: 2026-12-15（实验批次）
- **PR**: 待创建 · **源码 Commit**: `59680e9`（基点 `15a70c40`，PR #53）
- **类型**: Experiment / Test / Docs
- **影响域**: `src/service/modeling/`、`configs/service/prior_trio/`、`scripts/service_prior_trio*.py`、`tests/test_service_*.py`、`docs/research/service-prior-trio-20261215/`

## 做了什么

冻结同一协议对 PG-LISTA、PG-LBP、PG-NODE 及等参数单 MLP 对照做配对实验，复用 #53 锚点，统一复评 Full/Off 和家族消融。完成 60 次新训练及两套数值审计。完整指标、协议、源码身份与远端证据索引见[实验归档](../../docs/research/service-prior-trio-20261215/README.md)。

## 关键决策

- **不追溯修改预登记**：三条 Full 是结构主检验，Off 是预先安排的次级机制检验。Off 的正结果不使 Full 或稀疏机制自动通过。
- **后续优先 PG-LISTA-Off，但不改软件默认值**：相对 A0 稳定提升且保护通过，保留 A0 为基础对照。A-Off、A-Single-Off 属性能与训练机制参照而非 LISTA 直接消融；更强结果和结构负消融一并留档。
- **同步可核查轻量证据，不复制原始评分或权重**：保存精确结果 JSON 和哈希；全数值复算依赖 gpu-b 原件，不把同步包等同于完整可重放运行目录。

## 坑 / 已知问题

- Full 与 Off 只有在同一 checkpoint、同一独立 Normal 校准样本分别校准时才构成这次比较；Off 部署没有字典分支，不能描述成推理使用 LISTA。
- 主表只有一个独立测试 Normal Case，故障批次反复用于研究观察；不能把五 seed 方向一致当作跨批次泛化。

## 遗留 TODO

- 用独立重采批次验证 Off 收益；仍需证明 LISTA 特异成分相对无阈值和普通 MLP 有独立价值，才能主张架构贡献。
