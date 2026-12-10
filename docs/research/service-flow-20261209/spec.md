# Spec：服务层条件密度模型 PAF / PAF-G

- **日期**：2026-12-09
- **分支**：`exp/service-paf-20261209`
- **状态**：**冻结 v1.1（2026-12-09）**。用户于 2026-12-09 确认开始本机开发，视为冻结；v1.1 只增加相关工作与定位、§5.3 设计说明，不改任何超参、判据与协议项。冻结后任何改动必须升版本号并记录原因。
- **来源**：`architecture-plan.md`（同目录）；前序 `docs/research/service-prior-module-20261207/spec.md`、`plan.md`；负结果 `history/entries/053-gaf-gpg-v3-negative.md`；误差分析 `docs/research/service-prior-module-20261207/p0-error-analysis.md`。
- **范围变更**：SAC 暂缓（用户 2026-12-09 决定），本 spec 只覆盖 Service 层。事实依据见附录 B。

## 1. 要回答的问题

现状：主模型 A0 是 4 窗 GRU + 12 维点预测 + 3 维可用性 logits，评分是 `masked MSE + availability BCE` 等权相加。v3 口径下三 seed 均值 AP 0.9089、AUROC 0.9896（`t9_summary.json`；entry 053）。P0 诊断给出两个结构性事实：

1. 评分规则是人工的：`value_loss` 单项 AUROC 0.6903、`availability_loss` 0.8248，等权相加到 0.9896（`p0-analysis.json`）。
2. 测试集由 3 个 case 决定：1 个 Normal 提供全部负例，CPU 与 DISKIO 占几乎全部漏报；A0 seed1 的 38 个漏报中 37 个来自这两个 case（`p0-error-analysis.md`）。

本 spec 检验一个结构假设，不预设成立：

- **H1（PAF-G）**：把点预测 + BCE 换成对当前窗目标的联合条件密度、异常分数取负对数似然，在**相同 GRU 历史编码器**下，检测不劣于 A0，且模态缺失时退化更小。
- **H2（PAF）**：去掉循环、用扁平历史编码器接同一个密度头，若与 PAF-G 可比，说明 4 窗循环不是必要条件。

两个臂共享同一密度头，只换历史编码器，因此构成一组干净消融。P（先验条件化）、A（自回归分解）、F（流）三个组件对应 `architecture-plan.md` §3 的命名。

### 1.1 相关工作与定位

详见 `novelty-check.md`（检索记录；引用均为 `[UNVERIFIED]`，写论文前须核对）。

- **已知部分（不主张新颖）**：条件 MAF / 自回归流做时序异常检测（GANF 等）；Bernoulli 自回归头；把缺失掩码纳入联合似然（LHC 流蒸馏论文，粒子物理、非时序）。
- **本文适配部分**：微服务多源观测中，把模态可用性 a、维度掩码 m、数值 x 放进同一个自回归混合离散-连续似然，异常分数 = NLL，可精确拆成观测项与数值项，并做缺失压力测试与 PIT 校准。
- **措辞约束**：不写“首次”“提出新的流模型”“有效”“显著”；统一写“在本协议下”。

## 2. 范围

**做**：Service 层 PAF/PAF-G；三 seed 训练与 v3 主表；逐 case 表；配对 bootstrap；留一 case；缺失压力测试；校准；NLL 分解。

**不做**：

- SAC 与端点层管线（用户 2026-12-09 决定暂缓；依据见附录 B）。
- KAN 耦合（PAKF）。
- 磁盘 I/O 特征工程（P0 的 P1 建议；本轮至多做只读可得性核查，不进入任何臂或判定）。
- `new_merge`、`data/external/eadro_sn/`。
- 修改标签、划分、阈值协议、Normal-only 训练协议。
- 任何形式的超参搜索、臂追加、seed 挑选。

## 3. 基线

- 模型：原服务先验 GRU，`TemporalPredictor`，4 个历史窗 × 28 维，hidden 32，50 轮。
- 配置：`configs/service/tt_temporal_prior_gpu_b_v1.json`，不修改、不覆盖。
- 评分：`masked MSE + availability BCE`，不改。
- A0 在新代码路径上以同一 prepared 重跑三 seed。旧 v3 数字（AP 0.9089、AUROC 0.9896）只用于偏差核对；若重跑与旧数字偏差 > 0.005，报告原因，不修改基线，判定仍用重跑值。

## 4. 数据与评价集

- 全程 selected17：`data/tt_service_20261017_004546`，6 个 Normal + 11 个故障 Case，整 Case 隔离，Normal-only 拟合，Unknown 排除。**不使用 new_merge。**
- 主评价 v3：`configs/service/tt_labels_a_v3_pool_dns_excluded.json`（`label_version=tt_controlled_association_a_v2`、`split_version=tt_normal_case_4_1_1_v1`、`evaluation_version=tt_normal_test_and_controlled_positive_v3_pool_dns_excluded`）。排除 POOL 与 DNSFAIL；已评分正窗 289，eligible 正窗 323（34 个因无观测未评分），评价 Normal 2852 负窗。
- 辅表：per-case 平衡 profile `tt_per_case_balanced_v2_pool_dns_excluded`。两表不混。
- 划分（seed 1/2/42 相同，由标签协议固定）：fit 4 个 Normal，calibration 1 个，主评价 1 个。seed 1 的 Case ID 与窗口数为：fit `Normal_20261017T020706Z`（1593）、`20261017T110632Z`（2847）、`20261017T115148Z`（2851）、`20261018T030819Z`（2857）；calibration `20261018T035358Z`（2853）；test `20261018T153211Z`（2852）。第一个 fit Normal 只有 1593 窗，因为 1300 窗因 ReadTimeout 标 Unknown、82 窗数值掩码无效（前序 `t1-facts.md` §2）。T1 复核。
- prepared：优先复用 gpu-b 上的 `outputs/service/model-task9-prepared-20261208-v3-refilter`（`t9_summary.json:175`）。T1 核对存在性与 `lists_hash`；若不存在，按 T1 记录的构建命令重建并核对 `lists_hash` 与旧值一致。**不得静默切换 prepared**（entry 053 坑：prepared 不匹配报的是评价错误 `Missing required scores in fixed scope`）。
- E1 已被多轮查看，不是盲测；三个 seed 共用同一批窗口，独立单位只有 10 个异常 Case。所有判定是探索性的。

## 5. 模型

### 5.1 目标与分解

每个样本的输入与 A0 完全相同：历史 `H ∈ R^{4×28}`（`temporal_inputs` 的 `context`）、服务可用性先验 `π ∈ R^3`（`prior_logits`）。目标：

- `a ∈ {0,1}^3`：三类模态可用性（resource / execution / log）。
- `m ∈ {0,1}^{12}`：12 个数值维度的观测掩码。顺序固定为 `RESOURCE(3) + EXECUTION(5) + LOG_STATS(4)`，与 `temporal_inputs` 的 `values` 列顺序一致。
- `x ∈ R^{12}`：对应的变换后数值；未观测处置 0。变换与 A0 相同（`asinh_prepared_normal_fit_z`）。

联合条件密度按生成因果分解：

```text
p(x, m, a | H, π) = p(a | c) · p(m | a, c) · p(x_obs | m, a, c)
c = E(H, π)
```

自回归顺序固定为 `a1,a2,a3 → m1..m12 → x1..x12`，块内按上述维度顺序。**不做模态交错。** 理由：a 是采集端可用性，m 是维度观测，x 只在 m=1 时存在；该顺序让 NLL 的观测项与数值项分别对应 A0 的 `availability_loss` / `value_loss`。

### 5.2 二值头（Bernoulli）

令 `b = [a, m] ∈ {0,1}^{15}`。对第 i 位（1..15）：

```text
logit_i = MLP_i([c, b_{<i}])          # b_{<i} 中 j>=i 的位置固定为 0
NLL_binary = Σ_i BCEWithLogits(logit_i, b_i)
```

- 15 个独立的 2 层 MLP（输入 `cond_dim + 15`，hidden 32，GELU，输出 1）。独立小头保证严格因果，且测试可直接验证「第 i 位不看第 i 位及以后」。
- 不做去量化。27 维中 15 维是二值；去量化的 U[0,1) 噪声会落在 A0 最强的可用性信号上。精确 Bernoulli 使 NLL 可干净拆成观测项与数值项。

### 5.3 连续流（MAF）

对 12 维已观测数值，用 4 层自回归仿射流。每层 l、每一维 i：

```text
(μ_i, σ_i) = MLP_{l,i}([c, b, x^{(l-1)}_{<i} ⊙ m_{<i}, m])
σ_i = clamp(σ_i, -7, 7)
x_i^{(l)} = exp(σ_i) · x_i^{(l-1)} + μ_i
NLL_x += 0.5 · z_i^2 + 0.5 · log(2π) + σ_i,   z_i = (x_i^{(l-1)} - μ_i) / exp(σ_i)
```

- 每层 12 个独立 2 层 MLP（输入 `cond_dim + 15 + 12 + 12`，hidden 32，输出 2）。独立小头保证 `x_i` 只看 `x_{<i}`。
- 求和只覆盖 `m_i=1` 的维度。未观测维度的条件输入恒为 `x ⊙ m`，因此外部改动未观测值不会影响任何已观测维度的 NLL（测试覆盖）。
- 基分布标准正态；`log σ` 裁剪到 `[-7, 7]`；不做 weight norm、dropout、batchnorm。
- 设计说明：未观测维度不填噪声，而是置 0 并以 `x⊙m` 和 `m` 作为条件，NLL 只对 `m_i=1` 的维度累加。这与把缺失处填去量化噪声的做法（如 `novelty-check.md` 中的 LHC 流蒸馏论文）是不同的设计选择。
- 4 层、hidden 32 是冻结值；不做容量搜索。理由：entry 053 已证明 Normal 验证损失不能代替检测指标，按验证损失选深度缺少动机。

### 5.4 历史编码器

两个臂共享 5.2/5.3 的同一密度头，只换 `c`：

- **PAF-G（主臂）**：`nn.GRU(28, 32, batch_first=True)`，取 `hidden[-1]`；`c = [h_gru (32), π (3)]`，`cond_dim=35`。GRU 的层类型与 hidden 与 A0 相同，但权重独立初始化、从零训练。比较的是「同编码器、换头」，不是「同权重」。
- **PAF（架构对照）**：`c = MLP([flatten(H) (112), π (3)])`，`Linear(115→64) → GELU → Linear(64→64) → GELU`，`cond_dim=64`。

P（先验条件化）：`π` 只进入 `c`，**不存在任何把 `prior_logits` 加到 logit 上的路径**。这是与 A0 的结构差异；测试验证该路径存在且没有旁路加法。

### 5.5 打分与分解

```text
score = NLL_binary + NLL_x
```

- 主分数取**求和**，不是按维度平均。联合密度本来就对「哪些模态可用、哪些维度被观测、数值是多少」整体打分；求和与「异常分数 = 负对数似然」的定义一致。
- 兼容旧评价管线：`availability_loss` 列填 `NLL_binary`，`value_loss` 列填 `NLL_x`，`score` 填总和；同时写 `nll_binary`、`nll_numeric` 两列。文档与报告中使用语义名。
- 分解只作机制证据，不参与阈值以外的判定。

### 5.6 冻结超参

| 参数 | 取值 |
|---|---|
| 流层数 / 流 hidden / 条件器 hidden | 4 / 32 / 32（每个条件器 2 层 MLP） |
| 二值头 hidden | 32（15 个独立 2 层 MLP） |
| PAF 编码器 | 115→64→64，GELU |
| PAF-G 编码器 | GRU 28→32，`c=[h,π]` |
| `log σ` 裁剪 | `[-7, 7]` |
| 优化器 / lr / weight decay / 梯度裁剪 / batch / epochs | AdamW / 1e-3 / 1e-4 / 1.0 / 128 / 50 |
| seed | 1 / 2 / 42 |
| checkpoint | last |
| 学习率调度 / early stopping / dropout / weight norm | 无 |

参数量不匹配（按 5.6 的结构估算：PAF-G 约 15 万、PAF 约 21 万、A0 约 6 千）是模型类差异，不是调参结果；运行元数据记录实际参数量，报告里作为限制说明。

### 5.7 架构命名与 checkpoint

- `architecture`：`paf_flow`（PAF）、`paf_g_flow`（PAF-G）。
- `architecture_metadata` 记录：`architecture`、`parameter_count`、`cond_dim`、`flow_layers`、`flow_hidden`、`binary_hidden`、`target_order="a_then_m_then_x"`、`prior_in_condition=True`、`log_sigma_clamp`。
- `restore_temporal_model` 必须能恢复新架构与旧 checkpoint；元数据不一致即报错，不回退。
- A0 的前向行为字节级不变（单测覆盖）。

## 6. 训练臂与 seed

| 臂 | 说明 | 要回答的问题 |
|---|---|---|
| A0 | 原先验 GRU，同一 prepared 重跑 | 基线 |
| PAF-G | GRU 历史编码 + 密度头（主臂） | H1：换头是否不劣化且更抗缺失 |
| PAF | 扁平历史编码 + 同一密度头（对照） | H2：循环是否必要 |

3 臂 × 3 seed = 9 次 E1；T8 内部 Normal 验证同 3 臂 × 3 seed = 9 次。**不追加臂，不组合，不挑 seed。**

## 7. 训练与评价流程

1. **T8 内部 Normal 验证**：outer fit 的前 3 个 Normal Case 拟合，最新完整 Normal Case（`20261018T030819Z`）留出，50 轮，逐 epoch 记录验证 NLL。用于 G1，不用于选超参。
2. **E1**：通过 G1 的臂，以 seed 1/2/42 在完整 fit 集上训练，评价 calibration 与 test。A0 同样重跑。
3. 运行命令沿用 `scripts/service_temporal_model.py`，`--method gru`（管线方法），架构由 config 的 `training.architecture` 决定；`--prepared` 必须是 T1 核对的 `20261208-v3-refilter` 或重建后 `lists_hash` 相同的副本。
4. 输出 `outputs/service/<run_id>`；已存在目录拒绝覆盖。checkpoint、逐样本 Parquet、MLflow 留在 gpu-b，不进 Git。

## 8. 指标

- **主表（v3）**：AP、AUROC、q99 召回、q99 误报数；三 seed 逐 seed + 均值 ± 样本标准差。
- **辅表**：per-case 平衡 profile，单独成表，不与主表混。
- **逐 case**：每个有正窗的故障 Case 的 q99 召回；KILLPOD 只有 1–3 个窗，标注无统计意义。
- **配对 bootstrap**：case 分层（保持 case 构成）、窗内重采样，2000 次，seed 0；同 seed 配对 arm−A0。报告 95% 百分位 CI，并注明它只是方差下界（负例只有一个 Normal Case）。
- **留一 Case**：逐个剔除有正窗的故障 Case 后重算 pooled AP 与 ΔAP，描述稳定性。
- **seed 排序诊断**：CPU 与 DISKIO 的逐 case 召回按 seed 1/2/42 列出，检查 P0 记录的 1>2>42 是否复现；只描述，不判定。
- **机制证据**：NLL 分解、校准、缺失压力测试（§10–§12）。

## 9. 预登记判据（T8 之前冻结）

### G1 收敛门槛（每臂 × 每 seed）

从 `normal_validation_results.json` 的逐 epoch 验证 NLL：

1. 训练与验证 NLL 全程有限（无 NaN/Inf）。
2. `mean(validation_nll[45:50]) < mean(validation_nll[0:5])`。
3. `validation_nll[49] ≤ 1.05 × min(validation_nll)`。

三条同时满足记该 seed 通过。三 seed 全过记该臂通过 G1；任一 seed 失败，该臂记失败，**不调参重试**，不进入 E1，失败曲线原样归档。

说明：`architecture-plan.md` §6 写的是「50 epoch 内单调下降」。逐 epoch 单调在 minibatch 随机训练下不是合理门槛，本 spec 用上述三条替代；这是冻结前的设计选择，不是看到结果后的放宽。G1 是臂内收敛检查，不跨臂比较损失尺度。

### G2 不劣化门槛

同 seed、同 prepared、同划分下：

```text
ΔAP_seed = AP_arm(seed) − AP_A0(seed)
通过 = mean_seed(ΔAP) ≥ −0.01  且  min_seed(ΔAP) ≥ −0.02
```

- 0.01 / 0.02 在 T8 之前冻结。依据：A0 的历史 seed 间标准差 AP 为 0.0169（entry 053），0.01 小于一个 seed 标准差，属于严格的非劣化检验。
- 配对 bootstrap CI 只作描述，不作门槛；它是方差下界，容易过度显著。

### G3 缺失鲁棒门槛

在 f=0.5 的**模态级**遮蔽下，用同样遮蔽的 calibration Normal 重新估计 q99：

```text
通过 = mean_seed(recall_arm(f=0.5) − recall_A0(f=0.5)) ≥ 0.02
       且至少 2/3 个 seed 的差为正
```

召回为 v3 pooled q99 召回（同一批 289 个已评分正窗）。f=0.25 / 0.75 的曲线与逐 case 表只描述，不判定。

### 结论写法

逐臂判定，再写阶段结论：

| 条件 | 该臂结论 |
|---|---|
| G1 + G2 + G3 全过 | **支持** |
| G1 + G2 过、G3 不过 | **可比但无优势** |
| G1 或 G2 不过 | **负结果** |

阶段结论：至少一个臂「支持」→ `支持（臂名）`；否则至少一个臂「可比但无优势」→ `可比但无优势`；否则 `负结果`。

措辞规则：不写「有效」「显著」「泛化」；写「在本协议下」。G3 通过但 G2 不过时，缺失鲁棒只能作为描述性观察，不能翻案。

### 反证与停止

- 看到 E1 结果后，不改超参、阈值、特征、标签、判定规则；不追加臂，不挑 seed。
- 负结果原样归档，只约束本实现与本协议。
- 任一 Task 发现 spec 无法执行 → 停并回报，不自行改协议。

## 10. 缺失压力测试协议

- **主协议：模态级遮蔽。** 对每个窗口，每个当前可用的模态位（`a_j=1`）以概率 `f ∈ {0.25, 0.5, 0.75}` 独立遮蔽；被遮蔽则 `a_j=0`、该模态所有维度 `m_i=0`、`x_i=0`。
- **维度级遮蔽**：对每个当前已观测维度（`m_i=1`）以概率 `f` 独立遮蔽；被遮蔽则 `m_i=0`、`x_i=0`；随后重算 `a_j`：仅当该模态原本有已观测维、遮蔽后一维不剩时才置 `a_j=0`（v1.2 实现说明：保证 f=0 时与未遮蔽恒等，不改变 `a_log=1` 但统计维本就无观测的窗）。
- **只遮蔽当前窗**；4 个历史窗不动。历史窗同时遮蔽作为诊断，单独报告，不进 G3。
- **先验 `prior_logits` 不变**：它是服务的历史可用性分布，不是当前窗观测。
- **确定性 RNG**：对每个窗口 key `(case_id, canonical_service_id, window_start_ms)`、f、mode，用 `sha256` 派生 `numpy.random.default_rng` 种子。遮蔽结果与行顺序无关，可复现。
- **重新校准**：每个 f、每个模式，用同样遮蔽的 calibration Normal 重估 q99；测试集用该阈值。否则比较的是分数尺度，不是检测能力。
- **报告**：f=0/0.25/0.5/0.75 的召回、AP、误报；退化曲线；f=0.5 的逐 case 表；实际遮蔽比例。
- 评价成员、标签、划分不变。

## 11. 校准协议

在 calibration Normal（2853 窗）上：

- **连续维度 PIT**：对每个 `m_i=1` 的维度，反变换得到基 latent `z_i^{(0)}`，`u_i = Φ(z_i^{(0)})`。模型正确时 `u_i ~ U(0,1)`。报告逐维 KS 统计量与最大偏差、20 箱 pooled PIT 直方图、中央 50/80/90/95% 区间的经验覆盖率。
- **二值可靠性**：对 15 个位分别做 10 箱等宽可靠性曲线、Brier、ECE；3 个可用性位单独报告，12 个掩码位聚合报告。
- **A0 的不对称**：A0 只有 3 个可用性概率，没有连续预测分布，因此连续 PIT 只能对 PAF/PAF-G 做（描述性）；二值可靠性可对 A0 与 PAF/PAF-G 同表比较。报告必须写明这一点，不能把「PAF 有校准曲线、A0 没有」写成 PAF 更优。
- **条件不对称（v1.2 补充）**：PAF 的 a2、a3 与所有 m 位以真实前序位为条件（teacher forcing），A0 的 3 个 a 位各自独立预测，因此 a 位的 Brier/ECE 并非同条件比较。报告必须注明；如需同条件对比，另给 PAF 只条件于 c 的边缘 a 概率，仅作描述。
- 阈值与校准诊断同源于 calibration Normal；PIT/可靠性曲线不依赖阈值，因此同源问题有限，但报告需注明。

## 12. NLL 分解证据

- 报告 test Normal 与异常窗上的 `mean(nll_binary)`、`mean(nll_numeric)`，以及两项单独的 AUROC。
- 与 A0 的 `value_loss` 0.6903、`availability_loss` 0.8248（`p0-analysis.json`）对照。
- 报告两项在测试集上的 Spearman 相关；A0 两项高度互补是等权相加到 0.99 的原因，若 PAF 两项也互补，说明联合密度学到了该结构。
- 只作描述，不作门槛，不写因果。

## 13. 测试要求（先写测试）

密度头（`tests/test_service_paf_density.py`）：

1. 随机输入下 NLL 有限；`NLL_binary + NLL_x == score`。
2. 二值因果：第 i 位的 logit 不依赖 `b_j`（`j ≥ i`）。
3. 连续因果：第 i 维的 NLL 不依赖 `x_j`（`j > i`，第 i 维自身的值当然进入它的项）；改动 `m_j=0` 的 `x_j` 不改变任何已观测维的 NLL。（v1.2 勘误：原写 `j ≥ i` 有歧义。）
4. 流可逆：正变换/反变换往返误差在容差内；logdet 与 autograd 的 `log|det J|` 一致。
5. 先验路径：改动 `π` 会改变 NLL；不存在把 `π` 直接加到 logit 的旁路。
6. 全缺失（`a=0,m=0`）时 NLL 有限、无 NaN。

模型与训练接入（`tests/test_service_paf_models.py`）：

7. A0 在固定输入/seed 下前向不变（保存参考张量）。
8. PAF-G 的 GRU 层类型与 hidden 与 A0 相同；PAF 与 PAF-G 共用同一密度头类。
9. checkpoint 元数据写入与恢复；元数据不一致报错。
10. `score_temporal` 的列映射：`score=total`、`availability_loss=binary`、`value_loss=numeric`。

评价脚本（`tests/test_service_paf_stress.py`、`tests/test_service_paf_calibration.py`）：

11. 遮蔽 RNG 与行顺序无关；同 key 同 f 同 mode 结果一致。
12. 遮蔽后 `a/m/x` 一致；先验不变；标签与成员不变。
13. 重新校准只用遮蔽后的 calibration；测试阈值来自校准集。
14. PIT 在已知高斯夹具上近似均匀；全缺失不产生 NaN。
15. Brier/ECE 在已知夹具上数值正确。

## 14. 风险

| 风险 | 说明 | 缓解 |
|---|---|---|
| 架构不是杠杆 | P0 已判定瓶颈在特征覆盖与测试集构成；PAF 可能重复 053 的负结果 | 预登记负结果为可接受结局；不追加臂翻案 |
| 求和分数与观测模式耦合 | 缺失越多，求和项越少，分数尺度会移动 | 缺失压力测试逐 f 重估 q99；校准报告 |
| 混合离散-连续似然实现错误 | 分解、因果、logdet、掩码容易出错 | §13 的测试先写；小容量夹具 |
| 校准比较不对称 | A0 没有连续密度 | 只对二值可比；连续 PIT 仅描述 |
| 参数量不匹配 | PAF-G 约 15 万、PAF 约 21 万 vs A0 约 6 千 | 记录实际参数量；作为限制说明，不做参数匹配控制 |
| 测试集构成 | 负例单 case、正例被 TRANSACTION/CPU/DISKIO 支配 | 逐 case 表 + 配对 bootstrap + 留一 case；不写泛化 |
| seed 排序 | CPU/DISKIO 上六臂曾同步 1>2>42 | 预登记诊断项；只描述，不据此选 seed |
| 收敛 | 4 层流在 10148 窗上可能不收敛 | G1 先跑；失败即归档，不调参重试 |
| prepared 不匹配 | 切换 prepared 会静默改变评价集 | T1 核对 `lists_hash`；不报训练错误而报评价错误 |

## 15. 已冻结决策（2026-12-09，用户确认）

1. 二值维：**Bernoulli 头**，不做去量化消融。
2. 自回归顺序：**a → m → x**，块内 RESOURCE/EXECUTION/LOG，不做模态交错。
3. 历史编码：**PAF-G 主臂、PAF 对照**；逐臂判定，不合并成「PAF 家族」。
4. KAN：**不做**，留后续工作。
5. 缺失压力：**模态级主 + 维度级辅**；只遮蔽当前窗，历史遮蔽仅作诊断。
6. SAC：**暂缓**（用户 2026-12-09 决定）。原因：selected17 的 11 个故障 case 的 `target_endpoint` 全为 `null`，`is_target_endpoint` 全为 NaN，`weak_is_anomaly` 全 0，`label_confidence` 全 `unknown`，没有端点级真值。原 Q6（端点归因）与 Q7（服务→端点传什么）在本阶段不适用；SAC 恢复时再定。
7. 分支：`exp/service-paf-20261209`。
8. GPU：T6 前只读探测空闲卡与显存，报告后等用户确认；确认前不启动训练；M1–M3 用 1 卡串行，估计 < 2 GPU-hours。
9. prepared：`model-task9-prepared-20261208-v3-refilter`，T1 核对；不静默切换。
10. 超参与 seed：§5.6；判据：§9；遮蔽协议：§10；校准协议：§11。
11. 看到 E1 结果后不改超参、阈值、特征、标签、判定规则；不追加臂，不挑 seed；负结果原样归档。

## 16. 版本记录

| 版本 | 日期 | 变更 | 原因 |
|---|---|---|---|
| v1 | 2026-12-09 | 初始草案 | brainstorming 七项确认 + SAC 暂缓；待用户确认冻结 |
| v1.1 | 2026-12-09 | 冻结；新增 §1.1 相关工作与定位、§5.3 设计说明 | 新颖性检索（`novelty-check.md`）；只加文字，不改超参、判据与协议 |
| v1.2 | 2026-12-09 | 实现勘误（T1，`t1-facts.md`）：① G1 的逐 epoch `validation_nll` 现有代码不产生，由 `train_temporal` 新增可选验证参数产生，默认关闭、A0 路径不变；② `validate_temporal_config` 对 `score` 的硬编码改为按架构放行 `joint_conditional_nll`，A0 配置校验结果不变；③ `temporal_model_metadata` 的 isinstance 链对未登记架构回落 `shared_gru`，必须登记 PAF/PAF-G；④ π 取 `prior_logits` 原值（不取 sigmoid），T3 核对取值范围 | 只补实现，不改超参、判据与协议；密度头放新文件 `src/service/modeling/density.py` |

## 附录 A：本文引用的数字与出处

| 数字 | 值 | 出处 |
|---|---|---|
| A0 v3 AP / AUROC（三 seed 均值） | 0.9089 / 0.9896 | `docs/research/service-prior-module-20261207/t9_summary.json`；entry 053 |
| A0 seed 间标准差 AP / AUROC | 0.0169 / 0.0021 | entry 053 |
| A0 `value_loss` / `availability_loss` 单项 AUROC | 0.6903 / 0.8248 | `p0-analysis.json`；`p0-error-analysis.md` §「分数分量分解」 |
| 已评分正窗 / eligible 正窗 / 负窗 | 289 / 323 / 2852 | 前序 spec v1.1 §6；`t1-facts.md` |
| fit / calibration 窗数 | 10148 / 2853 | 前序 `t1-facts.md`；`model-task9-gpu-b.md` |
| fit Normal 首 case 窗数 | 1593（1300 Unknown + 82 掩码无效） | 前序 `t1-facts.md` §2 |
| prepared 路径 | `outputs/service/model-task9-prepared-20261208-v3-refilter` | `t9_summary.json:175` |
| A0 seed1 漏报 38 个，37 个来自 CPU/DISKIO | 38 / 37 | `p0-error-analysis.md` §「A0 seed1 的漏报分解」 |
| DISKIO / CPU q99 召回（三 seed 均值） | 0.11 / 0.43 | `p0-error-analysis.md` §「逐 case 召回」 |

## 附录 B：SAC 后续设想与暂缓的事实依据

**后续设想（保留，本轮不实现）**：若 PAF/PAF-G 通过 G2/G3，再通过重采数据集（在故障注入时记录并保存端点级真值）获得端点级标注，之后另起 spec 尝试 SAC。服务层只需保证输出条件向量 `c` 与服务分数可被下游读取，本轮不为 SAC 增加任何实现、配置或判定。

2026-12-09 brainstorming 的只读核对（未训练、未写数据）：

- 11 个故障 case 的 `trace_data/case_metadata.json` 中 `target_endpoint` 全部为 `null`；只有 `target_service`。
- 每个故障 case 的 `_pipeline_out/tt_traces_red_15s.csv`（2658–3795 行）中 `is_target_endpoint` 全部为 NaN，`weak_is_anomaly` 全部为 0，`label_confidence` 全部为 `unknown`。
- 17 个 case 全部已有 `tt_endpoint_health_15s.csv`、`tt_fused_15s.csv`、`tt_traces_red_15s.csv`。端点 token 的原料存在，但**没有端点级注入真值**，无法计算端点级 top-k 命中率，也无法判定端点模型自身性能。

结论：现有数据无法支撑 SAC，因此本阶段不实现、不进入判定范围；这是数据条件限制，不是对 SAC 方案的否定。恢复前提是重采数据集获得端点级标注（或改用可辩护的服务级归因口径），届时另起 spec 版本。

## 附录 C：范围外与后续工作

- SAC / 端点层：见附录 B。
- KAN/PAKF：等 PAF 跑通且有正结果后另起 spec。
- 磁盘 I/O 特征：P0 的 P1 建议；本轮至多做只读可得性核查，不进入臂或判定。
- `new_merge`、Eadro SN：不碰。
- Normal 轮换（R 阶段）：本 spec 不预先启动；若主臂通过 G2/G3，再向用户汇报额外 GPU 用量决定。
