# 053 · GAF / GPG 的 v3 评估：三条新臂全部无增益

- **日期**: 2026-12-09
- **PR**: 待提（分支 `exp/prior-module-ideas`）· **Commit**: `5313a80`…`a868974` + 本文档
- **类型**: Experiment / Docs
- **影响域**: Service 先验 GRU、`docs/research/service-prior-module-20261207/`、`configs/service/tt_temporal_prior_gru_{gaf,gaf_const,gpg_h,gpg_c,gpg_random}_gpu_b_v1.json`

## 做了什么

按 [spec v1.1](../../docs/research/service-prior-module-20261207/spec.md) 与 [plan](../../docs/research/service-prior-module-20261207/plan.md) 跑完 T8 与 T9：A0 原先验 GRU 加 5 个新臂（GAF 主臂 / GAF 常数对照 / GPG-h / GPG-c / GPG 随机邻居对照），T8 门槛 G 全部通过，T9 在 v3 口径跑 3 seed × 6 臂共 18 次训练评估。

结论：**没有任何新臂超过 A0**。AP 配对差全负，全部 |dAP| ≤ 0.016，小于 A0 的 seed 间标准差 0.0169。逐 run 数字见 [t9_summary.json](../../docs/research/service-prior-module-20261207/t9_summary.json)，完整表与限制见 [t9-e1-results.md](../../docs/research/service-prior-module-20261207/t9-e1-results.md)。

另跑了 seed 3–9 的 Normal 验证损失（`outputs/service/seed10-extension-20261208/`），只作描述，不参与判定。

## 关键决策（不在 commit 里）

- **判定写「没有可检出的差异」，不写「更差」。** 所有差值都落在 A0 的 seed 间波动内。写成"退步"会夸大证据，写成"无效"又隐含"本来该有效"。论文里只能主张：这三条机制在本数据上没有可测收益。
- **不按结果追加计算。** spec 的 T9 交付还含 per-case v2 辅表、POOL/DNSFAIL 描述分组、留一 Case 稳定性表。主表已全负且方向一致，没有为"翻案"去补算。这三项留作 TODO，而不是删除——它们是审稿人可能要求的稳健性材料。
- **seed 3–9 不进判定。** 冻结集合是 1/2/42。3–9 那批只算了 Normal 验证损失，若拿它补 E1 就等于按结果挑 seed。反过来，它恰好提供了一个有用的反例：gpg_c 在验证损失上 6/7 更好，测试指标上毫无对应——**Normal 验证损失不能代替检测指标**。
- **C1 与 C3 的对照比 C1 与 A0 的对照更重要。** GPG 的假设是"选对邻居有用"，所以主判据是 C1−C3，不是 C1−A0。结果是 −0.0112/−0.0065/−0.0028，三 seed 全负，与 T2 S4（top 邻居对随机邻居几乎无差）在测试侧一致。这让"邻居选择"这条线的动机问题被独立复现了两次。
- **GAF 用常数条件对照（B2）而非只看 A0。** B1−B2 为 +0.0069/−0.0004/−0.0013，无法区分，说明"让数值头知道观测模式"这个机制没有起作用，不是"整体架构不好"。
- **两套 prepared 的取舍。** T9 第一次用 `model-task9-prepared-20261027-pool-dns-excluded`，评价阶段报 `Missing required scores in fixed scope`；改用 T8 与 v3 主评价一致的 `model-task9-prepared-20261208-v3-refilter`。代价是 A0 与旧 closeout 不是逐位同输入，因此复核了 A0 三 seed 均值（AP 0.9089、AUROC 0.9896），与 v3 复算一致，偏差在 0.005 阈值内，不修改基线。

## 坑 / 已知问题

- **`--prepared` 不匹配时报的是评价错误，不是训练错误。** traceback 落在 `evaluate_run` → `_scores` 的 `Missing required scores in fixed scope`。看到这个错先查 prepared 的 label bundle 与 required IDs，不要怀疑模型代码。
- **`$(date)` 会吞掉 `$?`。** 启动脚本里 `echo "... exit=$?"` 前面有命令替换时，`$?` 是 `date` 的退出码，永远为 0。必须先 `RC=$?` 再写日志，否则失败会被记成成功（本次第一次启动就这样掩盖了 3 个失败）。
- **`pkill -f run_t9.sh` 会杀掉自己的 ssh shell。** 远端命令行里包含该字符串，所以 pkill 命中当前 shell，返回 255。要停后台脚本，先查 pid 再 kill，或用不会匹配自身的模式。
- **官方 prepared 与 refilter prepared 混用会静默改变评价集。** 两者 manifest 的 `parents` 都是 null，无法从 manifest 自查来源；只能靠 `lists_hash` 与 required IDs 报错来发现。
- **`evaluation/report.json` 每个约 21MB，18 个 run 共 665MB。** `outputs/` 被 gitignore，仓库只能放 `t9_summary.json`（12KB）与结果文档。全量留在 gpu-b，紧凑备份（config / fit_summary / report main）在两端各一份。
- **`service_temporal_model.py` 的 epoch json 只记 `metrics`，不记门控诊断。** GPG 的门均值与开启率只在 `service_gru_normal_validation.py` 的 `normal_validation_results.json` 里（`training_history[].diagnostics`）。要做门控分析必须回到 T8 产物，不能指望 T9 的输出。
- **随机邻居的门反而开得更大**（C3 门开启率峰值 0.44 vs C1 的 0.28）。单看门值会把 C3 误读成"更充分利用了邻居"，必须和 C1−C3 的 AP 一起看。

## 遗留 TODO

### 后续可探索方向（本次讨论记录的 4–5 个）

1. **邻居残差分支（独立编码拼接）。** 用邻居历史预测目标服务当前值，把预测残差与自身重构误差分别编码后联合训练。
   - 现状：**从未尝试**。
   - 约束：`idea-stage/IDEA_REPORT.md` §1 明确排除"训练后拼接分数"；043/044 的同类"机制组合"已失败（v3 AP 0.7264 / 0.8713 vs A0 0.9089）。
   - 入口条件：必须联合训练，并在看结果前冻结假设与反证条件。
2. **交叉注意力替代门控。** 目标隐状态作 query，邻居历史作 key/value。
   - 现状：**从未尝试**（仓库无实现、无配置、无设计文档）。
   - 不利证据：T2 S4 与本 entry 的 C1−C3 都显示邻居选择层面无信号。换更重的聚合结构缺少先验支持。
3. **GNN + GRU（GNN 接在先验 GRU 之上）。** 图上聚合后再进时序编码。
   - 现状：**部分相似**。047 的 MSTGAD / AnoFusion / Triple 风格基线 v3 AP 0.6764 / 0.5799 / 0.5671，远低于 A0；但它们是独立图模型，不是"接在先验 GRU 上"。
   - 缺口：缺少 Normal-only caller→callee 边的可用性证据（047 确认 Trace 调用图结构完整，但未做过边级 Normal-only 建模）。
4. **日志表示分支（独立编码拼接）。** Drain3 模板 + 编码器，与指标分支各自编码后拼接。
   - 现状：**部分相似且已验证无增益**。039/042/043 的 Drain + 冻结 BERT 分支 v3 AP 0.8942 vs A0 0.9089；反转与置零两个对照与本体的差异小于 0.001，说明增益不可归因于语义。
   - 入口条件：必须换机制假设（例如跨服务日志关联），不能只是"再拼一次"。
5. **预训练时序基础模型作冻结特征提取器**（Chronos / Moirai / TimesFM 等）。
   - 现状：**完全空白**，仓库里只有 TimesNet / PatchAD / KAN-AD 通用神经基线（046）与 044 的遮蔽预训练。
   - 风险：本数据上下文只有 4×15s，短窗口收益存疑；算力与复现成本高；会引入一整套需要单独解释的对照。
   - 入口条件：先冻结假设与反证条件，并优先用未参与选型的新 Case 验证（051 的要求）。

### 其他

0. **P0 误差分析已完成**（[p0-error-analysis.md](../../docs/research/service-prior-module-20261207/p0-error-analysis.md)）：任务实际由 3 个 case 决定——1 个 Normal（全部负例）、CPU 与 DISKIO 两个资源压力 case（占几乎全部漏报，A0 seed1 的 38 个漏报中 37 个来自这两个）。DISKIO 召回 0.11，而 prepared 的 8 个数值特征里**没有磁盘 I/O 字段**；pooled AP 的留一 case 显示去掉 TRANSACTION 后 AP 掉 0.158。结论是瓶颈在特征覆盖与测试集构成，不在架构。后续 P1：查磁盘特征可得性、Normal 轮换（R 阶段）、seed 排序诊断（六臂在两个 hard case 上同步出现 seed 1>2>42）。
1. **T9 未产出的交付**：per-case v2 辅表、POOL/DNSFAIL 描述性分组。可从各 run 的 `evaluation/report.json` 与 `run/scores.parquet` 补算。
2. **邻居线在论文中的定位**：本 entry 与 T2 构成"动机检查 → 对照消融 → 测试指标"的完整证据链，适合作为**负结果**章节，而不是方法贡献。若继续做邻居相关模块，需要先解释为什么 T2（+0.0091 nats，95% CI [+0.0037, +0.0158]）的弱信号值得投入。
3. **门控为什么没起作用**仍未有机制解释。目前只知道"门开了（0.26）但收益为零"。如果要救这条线，需要先做门值与邻居信号强度、服务对之间的关联分析，而不是直接换结构。
4. **后续架构方向已单独规划**：[architecture-plan.md](../../docs/research/service-flow-20261209/architecture-plan.md)——PAF（Prior–Autoregressive–Flow）、PAF-G（先验 GRU + 密度头）、SAC（Service-Aware Cascade），含预登记判据与开放问题；新分支按同目录 [launch-prompt.md](../../docs/research/service-flow-20261209/launch-prompt.md) 启动（先 brainstorming，再 spec/plan，再 subagent-driven）。
