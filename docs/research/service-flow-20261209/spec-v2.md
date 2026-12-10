# Spec v2：OPL 头（观测模式似然头）

- **日期**：2026-12-10
- **分支**：`exp/service-paf-20261209`
- **状态**：**冻结 v2（2026-12-10）**。用户于 2026-12-10 确认"可以，开始跑实验"，视为冻结。冻结后任何改动必须升版本号并记录原因。
- **来源**：v1（`spec.md` v1.3）的负结果与诊断（`t7-normal-validation.md`、`t9-e1-results.md`、`t10-missing-calibration.md`）；探针（`probe-unmatched-count.md`）；A0 的 V5 对照（`a0-v5-check.md`）。
- **与 v1 的关系**：v1 的 PAF / PAF-G 两臂结论为**负结果，原样保留、不改判**。v2 是一份独立的新实验设计，报告里两轮并列，不合并、不互相替代。
- **性质声明**：v2 的设计是在看过 v1 的 E1 结果之后提出的，**全部结果只能写探索性**，不构成验证性结论。测试集已多轮查看；6 个 Normal Case 已全部用于 fit / 校准 / 评价，没有未看过的数据可做确认性验证。

## 1. 要回答的问题

**H-OPL**：在 A0（服务先验 GRU）上只增加一个模块——12 个维度观测掩码位的 Bernoulli 头及其 BCE 项——v3 检测指标是否提升？

动机（**只是动机，不是证据**）：PAF 两臂的观测项单项 AUROC 为 0.883（PAF-G）/ 0.904（PAF），高于 A0 可用性项的 0.825。PAF 的观测头比 A0 多管 12 个掩码位。**混杂**：PAF 的二值头是 15 位自回归（每位以前面的真实位为条件），且与流联合训练，所以 0.883 对 0.825 不能归因到那 12 个位上。v2 用单因子对照检验这一点。

A0 现状（v1 T9，三 seed 均值 ± 样本标准差）：AP 0.9089 ± 0.0169、AUROC 0.9896 ± 0.0021、q99 召回 0.8039 ± 0.0569、q99 误报数 35.3 ± 6.1。

## 2. 范围

**做**：A0+OPL 一臂 × seed 1/2/42；与已有 A0 同 seed 配对比较；v3 主表、逐 case、配对 bootstrap、留一 Case。

**不做**：

- 流 / MAF、σ 下限、PAF 的任何部分（v1 已判负结果，不回头改）。
- 校准标准化求和（V5）：`a0-v5-check.md` 已表明它对 A0 是轻微负作用（ΔAP −0.007，三 seed 全降），不进入 v2 任何臂。
- 修改标签、划分、阈值协议、Normal-only 训练协议。
- 任何超参搜索、臂追加、seed 挑选。
- 磁盘 I/O 特征、Endpoint 层、`new_merge`、Eadro SN。

## 3. 基线

- A0 的三个 run：`outputs/service/paf-a0-seed{1,2,42}-20261209-a`（v1 T8 产物，配置 `configs/service/tt_temporal_prior_gpu_b_v1.json`）。**不重跑**，直接用其已发布分数。
- 判定一律用这些 run 的数字，不引用更早的 closeout 数字。

## 4. 数据与评价集

与 v1 `spec.md` §4 完全相同，不做任何改动：

- selected17，`data/tt_service_20261017_004546`，整 Case 隔离，Normal-only 拟合，Unknown 排除。
- prepared：`outputs/service/model-task9-prepared-20261208-v3-refilter`，`lists_hash = 3583b1fb…13bb`。训练前核对，不得静默切换。
- 主评价 v3：`configs/service/tt_labels_a_v3_pool_dns_excluded.json`（289 正 / 2852 负，prevalence 9.2%）。
- 辅表：per-case 平衡 profile `tt_per_case_balanced_v2_pool_dns_excluded`，单独成表，不与主表混。
- 划分由标签协议固定，seed 1/2/42 相同：fit 4 个 Normal（10148 窗）、calibration 1 个（2853 窗）、评价 1 个（2852 负窗）。

## 5. 模型

### 5.1 唯一改动

在 `TemporalPredictor` 之外新增子类（暂名 `OplPredictor`，`architecture = "opl_gru"`）：

```text
context(B,4,28) → GRU(28→32) → h(B,32)            # 与 A0 完全相同
数值预测     = output(h)[:, :12]                  # 与 A0 完全相同
可用性 logit = output(h)[:, 12:] + prior_logits   # 与 A0 完全相同
掩码 logit   = mask_head(h)                       # 新增：Linear(32→12)，不加先验
```

- `mask_head` 只吃 GRU 隐状态 `h`，**不吃当前窗的任何观测**，严格历史预测协议不变。
- 先验 `prior_logits`（3 维）只加到 3 个可用性 logit 上，**不进入 `mask_head`**。

### 5.2 损失与打分

```text
value_loss        = masked MSE 均值（与 A0 逐字相同）
availability_loss = BCEWithLogits(可用性 logit, a).mean(-1)          # 与 A0 逐字相同
mask_loss         = BCEWithLogits(掩码 logit, m.float()).mean(-1)    # 新增，12 位取均值
score             = value_loss + availability_loss + mask_loss
```

- `mask_loss` 用 **12 位均值**，与 A0 现有两项的均值约定一致，使"加了一项"成为唯一变化。
- 目标 `m` 就是 `temporal_inputs` 的 `observed`（12 维，顺序 RESOURCE(3) + EXECUTION(5) + LOG_STATS(4)）。
- 评分表列：`score`、`value_loss`、`availability_loss` 沿用旧列名，另加 `mask_loss` 列。`score` 语义变为三项之和，文档与报告里写明。

### 5.3 不变的部分

GRU 结构与 hidden、输入布局（28 维）、`output = Linear(32→15)`、先验加到 logit、数值变换 `asinh_prepared_normal_fit_z`、上下文 4 窗。

### 5.4 超参

与基线配置 `tt_temporal_prior_gpu_b_v1.json` **逐字段一致**，只允许三处不同：

| 键 | 值 |
|---|---|
| `schema_version` | `service-temporal-prior-opl-v1`（新增） |
| `training.architecture` | `opl_gru`（新增） |
| `score` | `masked_value_mse_plus_modality_bce_plus_mask_bce`（新增；旧字符串对三损失语义不准确） |

其余沿用基线：AdamW、lr 1e-3、weight decay 1e-4、梯度裁剪 1.0、batch 128、50 轮、checkpoint last、无学习率调度 / early stopping / dropout / weight norm、seed 1/2/42。**不新增任何超参。**

### 5.5 参数量与 checkpoint

- 参数增量：`32×12 + 12 = 396`。A0 为 6447，A0+OPL 预期 6843。运行元数据记录实际参数量。
- `architecture_metadata` 记录 `architecture`、`parameter_count`、`mask_head=True`。
- `restore_temporal_model` 必须能恢复 `opl_gru` 与全部旧 checkpoint；元数据不一致即报错，不回退。
- `temporal_model_metadata` 的 isinstance 链必须登记新类，不得静默回落 `shared_gru`（v1 T1 发现的坑）。
- A0 的前向行为字节级不变（已有参考夹具 `tests/fixtures/temporal_predictor_reference_head5313a80.npz`）。

## 6. 训练臂与 seed

| 臂 | 说明 | seed |
|---|---|---|
| A0 | 基线，已有 run，不重跑 | 1 / 2 / 42 |
| A0+OPL | `opl_gru`，5.1–5.2 的唯一改动 | 1 / 2 / 42 |

3 次训练。**不追加臂，不挑 seed，不组合 v1 的任何部件。**

## 7. 流程

1. **实现（TDD）**：先写 `tests/test_service_opl.py` 确认失败，再实现 `OplPredictor`、配置、校验器与评分列分支。
2. **配置**：新增 `configs/service/tt_temporal_prior_opl_gpu_b_v1.json`；字段 diff 测试断言只含 5.4 的三处差异；不修改基线配置。
3. **部署与冒烟**：gpu-b worktree `paf-7419d1e`；2 epoch 冒烟，输出到新目录，不进结论。
4. **训练**：seed 1/2/42，输出 `outputs/service/opl-<arm>-seed<seed>-20261210-a`；目录已存在拒绝覆盖；checkpoint / Parquet / MLflow 留远端。
5. **评价**：复用 v1 T9 的评价脚本与口径，不重写指标。
6. **报告**：`t9b-opl-results.md`、`t9b_summary.json`，与 v1 结果并列。

## 8. 指标

- **主表（v3）**：AP、AUROC、q99 召回、q99 误报数；三 seed 逐值 + 均值 ± 样本标准差（ddof=1）；pooled AP 注明正类比例。
- **辅表**：per-case 平衡 profile，单独成表。
- **逐 case**：8 个有正窗的故障 Case 的 q99 召回；3 个 KILLPOD 标注"1/3/2 窗，无统计意义"。
- **配对 bootstrap**：case 分层、窗内重采样 2000 次、seed 0；同 seed 配对 arm − A0；95% 百分位 CI，注明只是方差下界。
- **留一 Case**：逐个剔除有正窗的故障 Case 后重算 pooled AP 与 ΔAP。
- **分解**：`mask_loss` 单项的均值与单项 AUROC；三项的 Spearman 相关；与 A0 两项的 +0.21 到 +0.23 对照。

## 9. 判据（训练前冻结）

### G1 收敛（每 seed）

**原判据（v2 冻结版，保留并照原样判定）**

沿用 v1 §9 的三条，逐 epoch `validation_nll`（对 A0+OPL 为验证集 mean score）：

1. 训练与验证 NLL 全程有限；
2. `mean(validation_nll[45:50]) < mean(validation_nll[0:5])`；
3. `validation_nll[49] ≤ 1.05 × min(validation_nll)`。

**v2.1 判据（第 3 条改为相对同 seed A0；第 1、2 条不变）**

3'. `validation_nll_arm[49] / min(validation_nll_arm) ≤ 1.05 × (validation_nll_A0[49] / min(validation_nll_A0))`，A0 取同 seed、同批训练的值。

**改判据的理由与性质**

- 2026-12-10 的 T9b 运行（`t9b-opl-results.md`）中，A0 自身在原第 3 条下三个 seed 全部不过（末轮/最小值 1.168 / 1.067 / 1.192），OPL 两个 seed 不过（1.160 / 1.068 / 1.027）。原判据对基线不成立，按它判 OPL 没有意义。
- v2.1 **不放宽 1.05 这个常数**，只把参考点从"本臂最小值"换成"同 seed A0 的同口径回升幅度"。
- **这是看到 G1 结果之后改的判据，属于事后修改。** 报告必须同时给出原判据下的判定和 v2.1 判据下的判定，不得只报后者。
- A0 在 v2.1 下是参考，不是被判定对象。

三 seed 全过才算通过；任一 seed 失败该臂记失败，**不调参重试**，失败曲线原样归档。

### G2 不劣化

```text
ΔAP_seed = AP_arm(seed) − AP_A0(seed)
不劣化 = mean_seed(ΔAP) ≥ −0.01  且  min_seed(ΔAP) ≥ −0.02
```

阈值与 v1 §9 相同，依据同为 A0 的 seed 间标准差 0.0169。

### 提升（探索性）

```text
提升 = 三个 seed 的 ΔAP 都 > 0
     且 mean_seed(ΔAP) ≥ +0.01
     且 q99 误报数均值 ≤ 1.25 × A0 三 seed 均值（35.3 → 上限 44.2）
```

三条同时满足才记为"探索性提升"。

### 结论写法

| 条件 | 结论 |
|---|---|
| G1 + G2 + 提升 | **探索性提升**（可据此命名模块并进入下一轮） |
| G1 + G2 过、提升不过 | **不劣化、无提升** |
| G1 或 G2 不过 | **负结果** |

措辞规则：不写"有效""显著""泛化""更鲁棒"；一律写"在本协议下、探索性"。提升判据不过时，不得把单项 AUROC 或逐 case 的局部优势写成提升。

### 反证与停止

- 看到结果后不改超参、阈值、特征、标签、判定规则；不追加臂，不挑 seed。
- 负结果原样归档。
- 任一 Task 发现 spec 无法执行 → 停并回报，不自行改协议。

## 10. 测试要求（先写测试）

`tests/test_service_opl.py`：

1. A0 在固定输入 / seed 下前向逐元素不变（复用现有参考夹具）。
2. `OplPredictor` 的 GRU 层类型与 hidden 与 A0 相同；`output` 形状仍为 (B,15)；`mask_head` 输出 (B,12)。
3. 损失分解：`score == value_loss + availability_loss + mask_loss`（逐样本）；`value_loss`、`availability_loss` 与父类逐元素相等。
4. 因果性：扰动当前窗的数值、掩码、可用性，`mask_logits` 与数值预测、可用性 logit 都不变（`mask_head` 只吃 `h`）。
5. 先验只进可用性 logit：改 `prior_logits` 不改变 `mask_logits`。
6. `mask_loss` 在 `m` 全 1 且 logit 足够大时接近 0；全 0 时为有限正数。
7. checkpoint：写入与恢复 `architecture_metadata`；元数据不一致报错；旧 checkpoint 仍可恢复。
8. `temporal_model_metadata` 对 `OplPredictor` 返回 `opl_gru`，不回落 `shared_gru`。
9. 评分表列：`score` 为三项之和，含 `mask_loss` 列；A0 的评分表不含该列。
10. 配置：字段 diff 只含 §5.4 的三处；新配置通过 `validate_temporal_config`；基线配置校验结果不变；A0 架构配新 `score` 字符串报错。

## 11. 风险

| 风险 | 说明 | 缓解 |
|---|---|---|
| 12 位掩码在 Normal 上高度可预测 | 多数服务多数窗 12 维全为 1，新增项可能近似常数，不带判别力 | 判据会显示无提升；`mask_loss` 单项 AUROC 与三项相关作为机制证据 |
| q99 阈值上升 | 分数多了一项，尺度变化，误报数可能上升 | 提升判据含误报上限；阈值仍只来自 calibration Normal |
| 看过 E1 之后的设计 | 只能写探索性 | §0 性质声明；报告里 v1 与 v2 并列 |
| 参数量变化 | +396（+6%） | 记录实际参数量；不宣称参数匹配 |
| 单 Normal 负例 | 负例只来自 1 个 Case | 逐 case 表 + bootstrap + 留一 Case；不写泛化 |
| 动机证据有混杂 | PAF 的 0.883 来自自回归头 + 联合训练 | v2 是单因子对照，不引用 PAF 数字作为预期 |

## 12. 报告要求

- v1 负结果与 v2 结果**并列成节**，不只报 v2。
- 明确写"v2 设计提出于 v1 的 E1 结果之后"。
- 每个数字标注产物路径。
- 命名（OPL 头 / OPL-PGRU）只在结论为"探索性提升"时使用；否则不命名，按无提升归档。

## 13. 版本记录

| 版本 | 日期 | 变更 | 原因 |
|---|---|---|---|
| v2 草案 | 2026-12-10 | 初始草案 | v1 负结果后的新设计 |
| v2 冻结 | 2026-12-10 | 用户确认冻结，进入实现与训练 | 用户 2026-12-10 授权 |
| v2.1 | 2026-12-10 | G1 第 3 条改为相对同 seed A0；常数 1.05 不变；保留原判据并列报告 | T9b 中 A0 自身在原第 3 条下三 seed 全不过，原判据对基线不成立；用户 2026-12-10 授权；属事后改判据 |
