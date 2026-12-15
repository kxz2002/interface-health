# A-Temporal / B-GP / C-HMM 探索附录 v0.1

- **日期**：2026-12-14
- **状态**：归档原始提案，不构成新的 GPU 训练授权；实际执行与结果见 [下游评估](exploration-downstream.md)。
- **上游**：`/tmp/ih-prior-off-review-20261214-yS1Wod/spec.md`、`plan.md`
- **共同对照**：已冻结的 A0、A-Off；不修改 A0 历史结果，不把旧 AR/RBF/GPG 运行结果写入本轮新结论。

## 1. 目的与边界

本附录把原 Spec 中的三个“条件探索”收敛为可以实现、审查和停止的最小矩阵。它不把三个方向预先写成有效架构，也不改变原有 Service×15 秒窗、Normal-only fit、独立 Normal calibration、Unknown 排除和受控正例评价协议。

三条路线必须分别运行，禁止先串联 A-Temporal+GP、GP+HMM 或三者堆叠。每条路线先完成 CPU/合成前提检查，只有通过自己的闸门才进入正式 GPU 或正式 fit/evaluation。任何路线没有通过闸门，都保留失败或不可判记录，不改名为成功。

## 2. 共同协议

### 2.1 数据、划分和评价

- 使用 selected17 Service 数据、当前 v3/v5 evaluation bundle；不读取 `data/new_merge`、failed27 或旧 Endpoint 资产。
- 输入、特征顺序、四个 15 秒历史窗、服务先验、mask、质量位和时间边界沿用 A0/A-Off。phase、target、注入时段、Case 名和 probe 结果不得进入模型输入。
- fit 只用独立 Normal fit；所有阈值只用独立 Normal calibration；Fault 和受控正例只在最终评价使用。
- 主评价继续使用 `tt_normal_test_and_controlled_positive_v3_pool_dns_excluded`，局部评价继续使用 `tt_per_case_balanced_v2_pool_dns_excluded`。AUROC/AP 使用连续分数，q99 只用于报警和保护项。
- 每个推理路径在同一批独立 Normal calibration 上独立计算 q99；不得共享阈值或以测试结果调参。
- 新实验沿用 seed `7, 13, 23, 37, 73`。seed 是优化稳定性重复，不是五次独立故障采集。每个 seed 必须完整运行，不按中途表现停臂或补 seed。

### 2.2 共同裁决

所有候选同时与冻结 A0、A-Off 做配对比较，并报告逐 seed、均值、seed 标准差、主表、局部 Case 和保护项。沿用原 Spec 的候选成功规则：主表 AUROC 与 AP 均严格提升优先判成功；主表持平时才检查预指定局部 Case。替换保护仍为：Normal 报警率相对 A0 增量不超过 `0.002`，TRANSACTION/HTTPABORT 各自召回差不低于 `-0.01`，同一获胜路径至少 `4/5` seed 同向。

保护门通过只表示当前协议下的候选资格，不代表无误伤、因果机制或跨批泛化。A0 继续保留为默认参考；任何替换建议仍需用户决定。

### 2.3 共同产物

每个方向至少保存：resolved config、代码/数据/环境 hash、seed、稳定 fit/cal/eval ID、输入和历史 ID hash、模型或 fit 参数、训练/拟合历史、checkpoint 或支持模型摘要、q99、逐样本 `value_loss`/`availability_loss`/`score`、逐 Case 指标、保护项逐 seed 转移表、失败原因和运行日志。已有大 checkpoint、Parquet 和完整日志只留 gpu-b 研究输出目录，本地提交配置、代码、测试和小型摘要。

## 3. T 轨：A-Temporal

### 3.1 候选定义

`A-Temporal` 保留 A-split 的联合训练和推理关闭协议，但把辅助修正限制为**显式因果短期延续算子**，不允许普通 MLP 通过任意 hidden-to-output 映射承担同一职责。

- 主干完全沿用 A0 的四窗 GRU、15 维输出、服务先验和损失；GRU 输入形状、随机流、优化器和训练顺序不变。
- 辅助支路从 `[4, 28]` 历史上下文构造固定 32 维摘要：12 维每字段最近有效值、12 维最近两个有效观测差值、3 维最近历史模态可用性、1 维历史存在位、4 维有效性比例。缺失不补健康值，不跨 Case 或 split 建历史。
- 支路固定为 `32 → Linear(16) → GELU → value head(12)` 与 `32 → Linear(16) → GELU → availability head(3)`；两个输出头零初始化，历史不存在时修正为零。支路只表达短期延续，不新增标签或额外损失。
- 训练目标仍是 `L(z+d)`；推理路径分别为 `Full=z+d` 和 `Off=z`，两条路径共享候选 checkpoint，各自独立 Normal 校准。

该结构是待查新和实现审查的候选，不自动获得“架构创新”资格。若查新显示同类结构已在相同微服务任务中使用，则只按性能参照报告。

### 3.2 必要对照

1. `A0`：共同冻结基线。
2. `A-Temporal-Full` / `A-Temporal-Off`：同一候选 checkpoint 的两条推理路径。
3. `A-Temporal-Unordered`：与 T 轨完全相同的 32→16→双头支路、参数量、初始化、训练损失和随机流，但摘要改为逐字段历史均值/方差及对称有效性统计，不读取位置、lag 或相邻关系；用于检验收益是否来自时间顺序，而不是额外容量。其 Off 路径是主对照，Full 路径只在需要解释推理开关时保留。
4. `A-Temporal-NoDelta`：保留 T 轨全部参数和训练协议，但将 12 维差值摘要固定为零；用于区分短期变化信号和最近值/支路容量收益。
5. `A-Off`：共同交付参照，不与 T 轨混用 checkpoint。

正式矩阵默认每个 seed 训练 `A-Temporal`、`A-Temporal-Unordered`、`A-Temporal-NoDelta` 各一次，共 15 次；每个候选的 Full/Off 不重复训练。若前提检查失败，不启动这 15 次正式训练。

### 3.3 前提检查与停止条件

- 在 Normal fit 内按 Case 留出，确认最近值/最近差值相对置换 lag 的 masked MSE 在至少 `2/3` 折不劣且 pooled 方向一致，且不是由单一服务或缺失率分层造成。
- 用合成序列测试：反转历史顺序应改变 T 轨输出；相同多重集合的无序对照应保持不变；mask、Case 边界和缺失历史不得产生跨边界信息。
- 每折至少保留 `100` 个共同有效 Service×Window ID，且至少 `80%` 可计算最近值和差值摘要；不足时前提不可判，不缩小分母。
- 复核旧 AR/RBF 的关闭路径只作先验风险检查。旧结果不能充当 T 轨成功结果，也不能事后选择能赢的结构。
- 若无序对照与 T 轨同样成功、时间顺序反转不改变输出、留出检验无法稳定区分顺序，或候选在留出 Normal 上平均报警率相对 A0 超过 `0.002`（任一折超过 `0.01`），则停止 T 轨正式训练，保留前提负结果。

### 3.4 机制边界

即使 T-Off 优于 T-Unordered，也只能支持“本协议下的显式短期顺序分工与结果相容”；不能证明异常历史去跟随的因果机制。若 T-Off 仅优于 A0 而无序对照也优于 A0，结论应归因于辅助容量/训练分工，不能归因于时间结构。

## 4. G 轨：B-GP

### 4.1 候选定义

`B-GP` 是 Normal-fit 条件支持约束，不替换 A0 的异常分数，也不把 GP 的负对数似然直接当作第三种分数。它不是已有 `gpg_gru`：后者是邻居服务可用性门控，没有 GP 后验、核不确定性或 HMM 转移语义。

- 使用冻结 A0 GRU 的 hidden state `h`，按 Service 在 Normal fit 内中心化并用 fit-only PCA 降到 2 维；PCA、中心和有效性规则绑定到 prepared manifest，不能由 Fault 或 calibration 决定。
- 对每个 Service 和三类观测模态拟合一个小型 Normal-fit GP 支持器：输入为服务内中心化的 2D `h`，目标为当前窗口该模态的 fit-only 正常摘要；每个 GP 最多使用按 stable ID 固定抽取的 `256` 个 fit 点和 `32` 个确定性 inducing points，不足则全量使用。核冻结为标准化输入上的 RBF 加固定白噪声；长度尺度、信号方差、噪声方差、抽样 ID、inducing points 和后端版本必须写入配置。
- GP 输出预测均值和后验方差。以 fit-only 预测标准差的 q95 得到 `w_m=clip(sqrt(var_gp_m)/q95_m, 0, 1)`，最终数值参考为 `prediction=(1-w_m)·prediction_A0+w_m·mu_normal`，其中高不确定性才更多回到同服务 Normal 参考；方差不直接进入异常分数。
- GP 只修正数值头，不改三模态可用性 logits。缺少历史或 q95 不可定义时回退 A0，并记录不可用原因，不用 Fault 或 calibration 补参数。

该路线默认不反向更新 A0；GP 是在 Normal fit 上独立拟合的条件约束。这样可把“正常支持不确定性”与新的 GRU 表征训练分开，避免把门控和主干优化混成一个不可解释的增益。

### 4.2 必要对照

1. `A0`：冻结 A0 输出，不做支持约束。
2. `B-GP`：RBF GP 不确定性门。
3. `B-ConstGate`：使用同一 `mu_normal`，每模态固定 `w=0.5`，不把 0.5 当作待调超参；检验回到 Normal 参考本身是否已经足够。
4. `B-Linear`：使用同一输入、样本上限和目标，以固定正则线性预测及固定残差方差替代 RBF GP；检验收益是否来自简单无核条件器。

三条路径使用相同 A0 hidden state、相同样本和相同校准。B-GP 若在每个 A0 seed 上独立拟合，则按五个 seed 配对；GP 本身是确定性 fit，不另造随机 seed。

### 4.3 前提检查与停止条件

- 在四个 Normal fit Case 上做四折留一；每折只用其余 Case 拟合中心/PCA、参考、GP 和 B-Linear，在留出 Case 上报告覆盖、区间宽度、数值损失、缺失分层和与 B-ConstGate 的配对差。
- 90% 预测区间不得系统性欠覆盖；不确定性不能只等价于缺失率，完整模态和缺失模态必须分开报告。B-GP 至少在一折优于 B-Linear，且不能在其余折普遍退化。
- 若高不确定性只反映缺失、常数门或线性对照等效、核/后端不可审计，或正常覆盖不足 80%，停止正式 GP fit。任何核、点数、门温度只能在 Normal fit 内预注册，不得看主评价挑选。

### 4.4 机制边界

B-GP 的改善只能表述为“条件正常支持约束在当前协议下的探索性结果”。不能将高 GP 方差直接称作故障概率，也不能把缺失数据、低支持和异常状态混为同一标签。

## 5. H 轨：C-HMM

### 5.1 候选定义

`C-HMM` 在 Normal fit 上学习有限正常工况及转移，用四窗历史的因果过滤后验生成当前窗的条件正常参考。

- 使用与 B-GP 相同的服务内中心化 2D A0 hidden-state 表示，避免把输入和降维差异误当作 HMM 收益；当前默认使用每服务 2 状态、对角 Gaussian emission。
- 每个服务只在 Normal fit 上估计初始分布、发射均值/方差和转移矩阵；使用固定转移平滑 `alpha=0.01`、最多 50 次 Baum–Welch 迭代和固定收敛容差，记录有效状态数和退化状态。状态数 `K=2` 是预注册默认值，不按 Fault 结果改成更有利的 K。
- 对当前窗只使用过去四个历史窗计算 forward filtering posterior，不使用当前窗目标观测、未来窗或 phase。条件参考为各状态 Normal fit 参考的后验加权和。
- HMM 只改变数值正常参考的条件融合；可用性头、A0 score、阈值和数据质量语义不变。无有效历史时回退 A0，不补健康值。

### 5.2 必要对照

1. `A0`：不做工况约束。
2. `C-HMM`：两状态、学习转移、四窗因果过滤，固定数值参考融合权重 `0.5`。
3. `C-NoTransition`：相同 emission 和状态数，但转移矩阵行均匀；检验收益是否来自转移。
4. `C-SingleState`：单状态 Gaussian，使用同样的 `0.5` 参考融合权重；检验收益是否只是正常中心/方差收缩。

对照必须共享同一 fit-only 表示、四窗上下文、参考统计和评测 ID；不能把多状态聚类收益写成 HMM 转移收益。

### 5.3 前提检查与停止条件

- 在 Normal fit 内按 Case 留出，检查状态后验是否具有稳定的持续性和可复现转移，而不是每个窗口随机切换。
- 检查 C-HMM 相对 C-NoTransition 和 C-SingleState 的留出 Normal 误差；若转移矩阵接近均匀、状态占用退化为单状态、或无转移/单状态同样有效，则停止 HMM 正式 fit。
- 过滤后验的四窗边界、缺失处理和状态参数必须有逐样本审计记录；任何状态数和初始化选择都只能由 fit-only 诊断决定。

### 5.4 机制边界

C-HMM 的正面结果最多说明“正常工况转移约束与当前评价相容”。不能把后验状态命名为故障类型、根因或真实业务状态，也不能以 HMM 状态替代 Service 异常标签。

## 6. 实施顺序与预算

1. **M0-T/G/H**：补查新、冻结实现协议、运行单元测试和合成前提检查；不读 Fault 结果，不启动正式训练。
2. **M1-T/G/H**：只用 Normal fit 做 Case 留出。任一方向未通过自己的闸门，交负结果并停止该方向。
3. **M2**：实现通过闸门的方向，加入配置、manifest、逐样本审计和失败测试；保留 A0/A-Off 兼容性测试。
4. **M3**：A-Temporal 通过后运行 15 次训练（T、无序对照、NoDelta 各 5 seed），每个候选的 Full/Off 共享 checkpoint；GP/HMM 按五个冻结 A0 seed 进行确定性 fit/evaluation，不重复训练 A0。
5. **M4**：统一复评、逐 seed 配对、保护门、机制分层和综合表。任何方向不得因主指标好看而跳过对照或补充 seed。

初始资源预算按“单 GPU 约 1 小时预留并先跑一对更新实测”为原则；A-Temporal 的 15 次训练和统一评测是主要 GPU 成本，B-GP/C-HMM 的 Normal-fit 支持模型优先 CPU/小 GPU 完成。若实际运行超过预算、出现依赖缺失或数据覆盖不满足，暂停并报告，不删臂、不改协议。

## 7. 仍需用户确认的唯一事项

请确认是否按本附录的默认冻结值进入下一轮：

- T：四窗 masked causal FIR + 短期差分，配同参数无序对照；
- G：每服务/模态的 fit-only 2D A0 hidden-state 稀疏 RBF GP，最多 256 个固定 fit 点、32 个 inducing points 和不确定性门，配常数门和线性无核门；
- H：每服务 2 状态对角 Gaussian HMM、四窗 causal filtering，配无转移和单状态；
- 先做三条路线各自的查新/Normal-fit 前提闸门，通过后才训练或拟合；沿用五 seed 和现有保护门。

如果接受，下一模型可直接用 `/goal` 启动 subagent-driven 的 M0-T/G/H → M1 → M2 → GPU fit/train → 统一评测流程。若不接受，只需指出要改的路线或默认参数；不需要重做原 A-Off Spec。
