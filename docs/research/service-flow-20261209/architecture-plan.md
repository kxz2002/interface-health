# 后续架构方向：PAF / PAF-G / SAC（规划，非结果）

- **日期**：2026-12-09
- **状态**：规划稿。本文不含任何实验结果，不得当作结论引用。
- **前序**：[053 GAF/GPG 负结果](../../../history/entries/053-gaf-gpg-v3-negative.md)、[T9 结果](../service-prior-module-20261207/t9-e1-results.md)、[P0 误差分析](../service-prior-module-20261207/p0-error-analysis.md)
- **用途**：新分支开工前的背景材料。下一步是先写 spec 与 plan，再开发与训练。

## 1. 为什么需要换一层，而不是再加模块

过去九个方向（GAF、GPG-h/c/random、AR、RBF、原型记忆、BERT 日志分支、误差校准）全部未过保留门槛。它们的共同点是：**都在同一个模型类里加东西**——4 窗 GRU + 点预测 + `value_loss + availability_loss` 等权相加。

P0 诊断给出了两个结构性证据：

1. **评分规则是人工的**：两项单独 AUROC 0.69 / 0.82，等权相加却到 0.99。二者高度互补，但这个互补关系是碰巧被权重 1 利用的。
2. **测试集能被极少数 case 支配**：1 个 Normal case 提供全部负例；A0 seed1 的 38 个漏报有 37 个来自 CPU 与 DISKIO；去掉 TRANSACTION 后 AP 掉 0.158。

所以下一阶段要动的是**模型类与评分函数**，同时把「Service–Endpoint 双层」从组织方式变成模型结构。

## 2. 论文目标与约束

- 大论文要同时做 Service 层与 Endpoint 层两个模型，且 **Endpoint 模型消费 Service 模型的输出**。
- 中期报告已经汇报了先验 GRU，因此不能把 GRU 全盘否掉；需要在它之上加模块，同时另给一个不依赖 GRU 的架构作为对照。
- 训练协议不变：仅用 fit 划分的 Normal 训练，独立 Normal 校准阈值，整 case 隔离，异常 case 只测试。
- 评价口径不变：v3（`tt_labels_a_v3_pool_dns_excluded`），主表 + 逐 case + 配对 bootstrap。
- 数据 `data/` 只读；训练只在 gpu-b。

## 3. 服务层：PAF（Prior–Autoregressive–Flow）

### 3.1 定义

建模目标窗口的联合条件密度，异常分数取负对数似然：

```
score(w) = -log p(x, m, a | h, π)
```

- `x ∈ R^12`：当前窗的数值特征（8 项资源/执行 + 4 项日志统计）
- `m ∈ {0,1}^12`：数值维度的观测掩码
- `a ∈ {0,1}^3`：三类模态（metric / log / trace）的可用性位
- `h`：4 个历史窗（4×28）
- `π`：服务 availability prior（现有 `prior_logits`）

三个组件对应三个字母：

| 字母 | 模块 | 职责 |
|---|---|---|
| **P** | Prior conditioning | 服务先验与（可选的）服务 embedding 作为整条流的条件，参与决定密度形状，而不是加在 logit 上 |
| **A** | Autoregressive decomposition | 对 27 维目标（12 数值 + 15 二值）做自回归分解，逐维条件依赖前序维度；时序信息体现在分解顺序与历史条件里 |
| **F** | Flow | 堆叠的掩码自回归层（MAF）做可逆变换，基分布为标准正态；逐维对数雅可比可加，因此 NLL 可以精确拆成「数值项」与「观测项」 |

### 3.2 与 A0 的本质差别

| | A0 先验 GRU | PAF |
|---|---|---|
| 输出 | 点预测 + 3 维 logits | 27 维联合密度 |
| 损失 | MSE(值) + BCE(可用性) | 联合负对数似然 |
| 两项权重 | 恒为 1 | 由分布学出来 |
| 缺失 | 独立 BCE 头 | 作为条件维度参与联合建模 |
| 时序 | GRU 隐状态 | 自回归分解 + 历史条件 |

### 3.3 二值维度的处理

观测掩码与可用性位是离散的。两种可选方案，需在 spec 阶段定：

- **A. 均匀去量化**：训练时加 U[0,1)，评价时 +0.5。实现简单，是流模型的常规近似。
- **B. Bernoulli 头**：数值用连续流，二值用条件 Bernoulli，联合似然为两项乘积。更严格，但代码量与数值稳定性要求更高。

规划默认 A，B 作为消融。

## 4. 服务层对照：PAF-G

保留先验 GRU 作为历史编码器，把流头接在它的隐状态上：

```
c = GRU(h)          # 复用现有 28→32 的 GRU
score = -log p(x, m, a | c, π)
```

PAF 与 PAF-G 共用同一个流头，**只换历史编码器**，因此构成一组干净消融：

- PAF-G 回答「在既有 GRU 基础上加密度头是否有效」——保住中期报告的叙事。
- PAF 回答「去掉循环、纯自回归分解是否足够」。
- 两者都不如 A0 时，说明瓶颈不在评分规则，应回到特征与数据。

## 5. 端点层：SAC（Service-Aware Cascade）

框架名 **SPAN**（Service–endoPoint cascaded ANomaly detection）：服务层 PAF/PAF-G，端点层 SAC。

SAC 的三个组件：

| 字母 | 模块 | 职责 |
|---|---|---|
| **S** | Service context | 消费服务模型输出：服务级 NLL 分数与服务上下文向量 |
| **A** | Attention aggregation | 对 endpoint token（trace / api_response 的 endpoint 粒度统计）做注意力聚合 |
| **C** | Conditional one-class | 条件化单类检测：Deep SVDD 的中心由服务上下文调制 `c_e = c₀ + W·s` |

服务→端点的三种耦合方式，按架构化程度排序：

1. **条件输入**：服务分数与上下文向量拼入端点模型输入。
2. **中心调制**：服务状态改变端点正常中心，使「服务已异常时端点阈值随之变化」。
3. **分数后融合**：仅作消融对照，不作为主张。

**前置工程**：两层必须落在同一数据集上。TT 的 `trace_data`（每 case 约 273MB SkyWalking span）与 `api_responses` 有 endpoint 粒度，case metadata 里有 injected target，可做归因评估；但需要先建 endpoint×15s 的聚合管线。

## 6. 评价协议（需在 spec 冻结）

主表只用 v3：AP、AUROC、q99 召回与误报，三 seed，逐 case。另加三项**机制性证据**——它们不依赖「AP 涨 0.01」：

1. **缺失压力测试**：在测试窗人为遮蔽 25% / 50% / 75% 的模态，比较 A0 与 PAF 的召回退化曲线。A0 的 BCE 项预期退化更快；这是 PAF 的核心卖点。
2. **校准**：NLL 分数的可靠性（分箱后的经验覆盖率 / 预测区间）。等权相加没有校准依据。
3. **NLL 分解**：数值项与观测项各自对总分的贡献，与 A0 的 `value_loss` / `availability_loss` 对照。

以及既有的**配对 bootstrap**（case 分层、窗内重采样）：只能作为方差下界，因为负例只有一个 Normal case。

### 预登记判据（建议，spec 阶段确认）

- **收敛门槛**：Normal 内部验证 NLL 在 50 epoch 内单调下降且无 NaN，否则该臂记失败，不调参重试。
- **不劣化门槛**：v3 AP 不低于 A0 的配对差下界（即不显著更差）。
- **能力门槛**：缺失压力测试中，在 50% 遮蔽下召回退化小于 A0。
- 三条全过才写「支持」；只过前两条写「可比但无优势」；否则归档为负结果。

## 7. 已知风险

| 风险 | 说明 | 缓解 |
|---|---|---|
| 样本量 | fit 10148 窗、27 维目标，流模型可能欠拟合或过拟合 | 先做小容量（4 层、hidden 64），用 Normal 内部验证选深度 |
| 去量化近似 | 二值位被连续化，密度不是严格的离散似然 | 默认方案 A，B 作消融 |
| 评价功效 | 负例单 case、异常 case 仅 8 个 | 以机制性证据为主，不做「涨点」主张 |
| seed 排序 | 六臂在两个 hard case 上同步出现 seed 1 > 2 > 42 | 在 spec 里列为首要诊断项，先解释再比较 |
| 端点管线 | TT trace 体量大，聚合成本高 | 先做单 case 原型，确认覆盖率再全量 |
| KAN 耦合 | 单调样条 KAN 可逆但训练不稳 | 仅作为 PAF 跑通后的可选项（PAKF） |

## 8. 里程碑

| 阶段 | 内容 | 产出 |
|---|---|---|
| M0 | brainstorming + spec + plan | `spec.md`（冻结）、`plan.md`（T0–Tn） |
| M1 | PAF 最小闭环 | 模型、测试、smoke run |
| M2 | PAF-G + 与 PAF/A0 的消融 | 三臂三 seed |
| M3 | 缺失压力测试与校准 | 退化曲线、可靠性图 |
| M4 | TT endpoint 管线 | endpoint token 特征 |
| M5 | SAC（条件输入 → 中心调制） | 服务→端点级联结果 |

## 9. 需在 brainstorming 阶段定的开放问题

1. 二值维度用去量化还是 Bernoulli 头？
2. 自回归顺序：先数值后二值，还是按模态交错？
3. 历史编码：扁平 MLP（PAF）是否足够，还是必须保留 GRU（PAF-G）作为主臂？
4. 是否引入 KAN 耦合层（PAKF），还是留作后续工作？
5. 缺失压力测试的遮蔽方式：整模态遮蔽，还是随机维度遮蔽？
6. 端点归因的评价口径：对着 injected target 算 top-k 命中率，还是算注意力质量？
7. 服务分数传给端点时，用 NLL 标量还是上下文向量，还是两者都用？
