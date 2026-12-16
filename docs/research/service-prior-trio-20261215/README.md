# Service 先验 GRU 三架构配对实验归档

## 结论与后续选型

**后续优先以 PG-LISTA-Off 作为研究主候选，A0 保留为必报基础对照。** 这是对实验路线的选择，不是对原实验成功标准的重判，也不是本 PR 切换软件默认值。L3-Off 相对 A0 达到五个 seed 双升并通过替换保护门，推理结构仍为原先验 GRU；它未胜过 A-Off 和等新增参数量的 A-Single-Off，LISTA 的独立结构贡献尚不成立。

论文正文的直接消融可围绕 A0 和 L1 / Dense / Linear 展开。A-Off 和 A-Single-Off 不是 LISTA 结构消融，但属于已实际运行的同协议参照，应在方法选择说明或附录保留。不能将 PG-LISTA-Off 写作总体最优，也不能把 Off 的收益直接归因于稀疏编码。

## 协议与执行

- [冻结 Spec](evidence/locked/spec.md)、[冻结 Plan](evidence/locked/plan.md)、[冻结矩阵](evidence/locked/matrix.json) 为运行副本；Plan 内关于旧版和立项查新的链接是原讨论目录引用，不属于远端冻结清单，保留原文不补造。原预登记以 Full 为三条架构主路径，Off 为预先定义的次级训练机制评估。
- Normal-only 拟合、独立 Normal 校准、Fault 只用于评价，Unknown 排除。五个配对 seed：`7/13/23/37/73`；复用 #53 的十份锚点，完成 60 次新训练。13 个修正臂的 Full/Off 共享 checkpoint，各自按同一校准样本重校 `q99`，严格 `score > q99` 报警。A0 无 Off 路径。
- 主表使用排除 POOL/DNS 的 v3 口径：3,298 个合格窗口，27 路共同有分 3,141 个窗口（289 正、2,852 负）。局部表另有 1,421 个有分样本，含注入前代理负类，不与主表混算。主表负类仅来自一个独立测试 Normal Case；五 seed 不是五次独立采集，已观察 Fault 上的选型不能证明跨批次泛化。

## 结果

下表为便于阅读的摘录；[原始评测表](evidence/evaluation/report.md)保留预登记主表及全部 27 路（含标准差、保护项、覆盖率和成本）。

| 配置 | Full AUROC / AP | Off AUROC / AP | Off 相对 A0 同 seed 双升 |
|---|---:|---:|---:|
| A0 | 0.989327 / 0.907435 | — | — |
| A-split | 0.988161 / 0.896634 | 0.992457 / 0.937711 | 5/5 |
| A-Single | 0.988484 / 0.900103 | 0.992603 / 0.939908 | 5/5 |
| PG-LISTA（L3） | 0.989197 / 0.903244 | 0.991398 / 0.922913 | 5/5 |
| PG-LBP | 0.987613 / 0.894459 | 0.989896 / 0.909430 | 3/5 |
| PG-NODE | 0.989567 / 0.907980 | 0.989835 / 0.911315 | 4/5 |

- **PG-LISTA**：L3-Full 未过整体指标和核心消融；`DISKIO_preserve` 的局部正差只有 3/5，属观察。L3-Off 对同权 Full 提高 `+0.002202 AUROC / +0.019669 AP`，对 A0 提高 `+0.002072 / +0.015479`，两者都是 5/5。对 A0 的 Normal 报警率增加约 0.035 个百分点，TRANSACTION 召回增加约 0.580 个百分点，HTTPABORT 召回不变。部署参数 `7,758→6,447`；固定 GPU、batch 256 的中位延迟跨 seed 均值约 `0.722→0.129 ms/批`，不代表线上 SLA。
- **LISTA 消融**：L3-Off 对 L1-Off 为 `+0.001011 / +0.007441`，5/5 双升；对 Dense-Off 为 `+0.000017 / −0.000039`，2/5；对 Linear-Off 为 `−0.000050 / −0.000758`，0/5。三步优于一步不能解释成精确稀疏必要。L3-Off 对 A-Off、A-Single-Off 均为 0/5 双升。查新的独立上下文评审给出 `5/10 · PROCEED WITH CAUTION`，为初步判断；CRATE-α 已用 ISTA 展开加残差，Luo 等（ICCV 2017）已用时序稀疏展开做异常检测，项目 #53 已有同损失的 Off 训练流程。未找到完整同构的领域先例，不等于首创。
- **PG-LBP**：LBP-Full 未过整体指标；相对 Shift 为 `+0.000892 / +0.005592`、4/5，支持本实现的时间对齐，但未胜 Add、Mask，不能归因于双线性交互。LBP-Off 对同权 Full 5/5，未过相对 A0 的保护票数。
- **PG-NODE**：NODE-Full 对 A0 两项均值略升，符合预登记的指标成功定义，但仅 2/5 双升，对 Fixed、Stump 也各只有 2/5，结构证据不足。NODE-Off 对同权 Full、对 A0 均 4/5 双升，且对 A0 通过保护门；整体低于 A-Off。
- **共享机制**：13 组同权 Full/Off 中，10 组 Off 达到双均差为正且至少 4/5 同向。A-Single-Off 对 A-Off 双均值略升但仅 1/5 双升。现有结果支持训练／推理不对称值得研究，未证明双支路是必要条件，也未证明额外容量是唯一解释。

## 可复核证据

| 文件 | 用途 |
|---|---|
| [summary.json](evidence/evaluation/summary.json)、[comparisons.json](evidence/evaluation/comparisons.json) | 逐 seed、逐 Case、q99 混淆计数、保护判定，以及 94 组配对统计 |
| [protocol.json](evidence/evaluation/protocol.json)、[provenance.json](evidence/evaluation/provenance.json) | 数据版本、共同样本身份、输入哈希、运行环境和 70 份 checkpoint 的绑定 |
| [manifest.json](evidence/evaluation/manifest.json)、[remote.sha256](evidence/remote.sha256) | 完整远端评测树的文件哈希，以及本次同步文件的远端 SHA-256 |
| [batch-status.json](evidence/batch-status.json)、[fit-summary.json](evidence/report/fit-summary.json) | 60 次新训练完成状态；Normal-fit 机制诊断 |
| [audit.json](evidence/report/audit.json)、[external-audit.json](evidence/report/external-audit.json)、[独立复算脚本](evidence/report/external_audit.py) | 已执行的 gpu-b 复算：135 次校准、270 张评分表、65 对同权路径和 94 个对比；评分数据不在本归档内 |

完整运行目录：`gpu-b:/home/u2024110110/Code/Repos/interface-health-runs/prior-trio-20261215.8IkFfd/`。逐样本 Parquet、权重、运行日志、数据和 MLflow 不进 Git。**在 Git 内能复核汇总与绑定关系；从逐样本分数完整复算需访问远端原件。** 远端评测 manifest SHA-256 为 `2df77effa333260899371c8129ca981f66c1d6ff60e84d78d00cbe8e4af81839`。

为保留远端哈希，pre-commit 仅对本归档中指定原件豁免文件大小或自动格式化检查；JSON 语法检查仍启用。

远端以 `15a70c40` 的隔离副本叠加冻结的源码、配置和测试文件运行，详见 [code.sha256](evidence/code.sha256) 与 [foundation.sha256](evidence/foundation.sha256)。和后续源码提交 `59680e9` 比较，哈希清单覆盖的 16 个文件中 14 个逐字节一致；`scripts/service_prior_trio.py` 与 `tests/test_service_prior_trio_train.py` 仅有换行/排版差异，已核对 Python AST 一致。保留原远端校验值，不伪称工作树是运行时 checkout。原验证记录为本地 224 通过、4 个 CUDA 测试跳过；远端三族合成烟测通过，邻近 GPU 回归 23 通过、1 个既有梯度测试失败，已在未修改的 #53 基点于同 GPU 复现。本次归档未重跑训练或推理。
