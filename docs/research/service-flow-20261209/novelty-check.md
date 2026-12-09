# PAF / PAF-G 新颖性检索记录

- **日期**：2026-12-09
- **对应 spec**：同目录 `spec.md`（v1 草案，待冻结）
- **标准**：硕士论文。只评估相对最近几篇工作的差异与可辩护定位，不做 Go/No-Go，不要求顶会级新颖性。
- **范围说明**：本文是检索记录与定位建议，**不改变 spec / plan 的任何协议项**。

## 1. 检索方式与限制

- 4 组 WebSearch + 3 次 WebFetch。检索词只含方法描述，未上传数据或项目路径。
- Codex 跨模型审查未执行（`codex` MCP 连接失败）。
- 未运行 `verify_papers.py`。下列所有条目的标题、作者、年份、venue 都来自搜索结果摘要，**写进论文前须逐篇核对**，标 `[UNVERIFIED]`。
- 多数条目只读了搜索摘要，未读全文。

## 2. 检索问题与结果

### Q1 条件流 / MAF 用于多变量时序异常检测

| 工作 | 链接 | 与 PAF 的关系 |
|---|---|---|
| GANF（Dai & Chen, ICLR 2022） | https://arxiv.org/abs/2202.07857 | 流 + 贝叶斯网络分解联合概率，低密度即异常。摘要未提缺失数据。已读摘要。 |
| tcNF（Temporal-Conditioned NF） | https://arxiv.org/pdf/2603.09490 | 自回归条件流，找低概率事件。`[UNVERIFIED]` |
| AFNF、PANF（ScienceDirect） | 见搜索结果 | 条件流 + 注意力 / patch。`[UNVERIFIED]` |
| VAN-AD | https://arxiv.org/abs/2603.26842 | MAF + 视觉 MAE。`[UNVERIFIED]` |

结论：这一块已很拥挤。PAF 的流部分不构成新颖性。

### Q2 混合离散-连续、含掩码的联合似然（最接近）

| 工作 | 链接 | 与 PAF 的关系 |
|---|---|---|
| Distilling Normalizing Flows for Real-Time Anomaly Detection at the LHC（Tahseen 等） | https://arxiv.org/html/2608.19912 | **已读 HTML 相关段落。** 流条件于 m，另给 m 一个类别先验，联合 −log p(x′,m) = −log p(x′\|m) − log p(m)。差异：粒子物理、非时序；m 是粒子数的整数多重度而非二值掩码；缺失处填高斯噪声（方差 1e-2）；无历史条件；目的是把似然蒸馏给 BDT / DNN。 |
| C-ADDICT | https://www.tesa.prd.fr/documents/26/icassp20.pdf | 混合时序，稀疏模型，不建模掩码。 |
| MAD、ImDiffusion、DeepFIB、GST-Pro | 见搜索结果 | 掩码是训练手段或补全手段，不是被建模的变量。 |

结论：**"把缺失模式放进联合似然"这一思路 LHC 那篇已有**，PAF 须引用，不能写成首创。

### Q3 把缺失 / 可用性当被建模变量的时序异常检测

- 未找到时序场景下把缺失掩码当随机变量并用于异常打分的工作。
- 搜索系统给出的相邻线索：CINDI（https://arxiv.org/html/2603.11745v1）和 Baumgartner 的 *Flows in Time* 学位论文（https://nva.sikt.no/registration/019fb76dd45f-d3e5955a-fc66-4ff5-8ffb-4fe2010cfeb0），目标是异常检测与补全一体化，缺失模式不是被打分对象。`[UNVERIFIED]`
- 局限：搜索未覆盖 "not missing at random"、"missing indicator" 等词，此结论只能写成"本次检索未发现"。

### Q4 微服务多源缺失模态

| 工作 | 链接 | 与 PAF 的关系 |
|---|---|---|
| AnoFusion（Robust Multimodal Failure Detection） | https://arxiv.org/pdf/2305.18985 | 图 Transformer 融合 metrics/logs/traces。 |
| DiagFusion | https://arxiv.org/pdf/2302.10512 | 故障诊断，对缺失模态鲁棒。 |
| ARMOR（Missing-Aware Multimodal Fusion） | https://arxiv.org/html/2603.25538 | 根因分析；门控融合 + 可学习占位符。缺 metrics 时基线崩溃。 |
| ADmM（Incomplete Metrics） | https://dl.acm.org/doi/10.1145/3801729 | 摘要来自搜索结果；WebFetch 返回 403，细节未读。 |
| AMulSys、TORAI | 见搜索结果 | `[UNVERIFIED]` |

这些方法靠融合 / 占位符 / 补全应对缺失，不是密度模型；缺失模式不参与异常打分。

## 3. 评估

- **评分**：5/10。有清晰近邻，差异点站得住。
- **建议**：PROCEED。未找到已包含本方案的论文。
- **差异点（可验证的一句话）**：在微服务可观测数据里，把模态可用性 a、维度观测掩码 m、数值 x 放进同一个自回归混合离散-连续似然（顺序 a→m→x），异常分数 = NLL，且可精确拆成观测项与数值项；配套缺失压力测试与 PIT 校准。
- **已知（非新颖）部分**：条件 MAF / 自回归流做时序异常检测（GANF、tcNF 等）；Bernoulli 自回归头；掩码入联合似然（LHC 蒸馏论文）。
- **审稿风险**：
  1. "流做异常检测已有大量工作"。
  2. "掩码入联合似然已有先例"。
  3. 若 G2 / G3 不过，贡献只剩分解与校准分析，不是检测增益。

## 4. 建议的定位表述

> 现有微服务多源异常检测通过门控融合或补全来应对缺失模态，缺失模式本身不参与异常打分。本文把模态可用性、维度观测掩码与数值特征放进同一个条件联合似然（借鉴把缺失掩码纳入联合似然的做法），使异常分数可精确分解为观测项与数值项，并在本协议下检验其对模态缺失的鲁棒性。

措辞约束：不写"首次""提出新的流模型""有效""显著"。

## 5. 对 spec / plan 的建议（待用户决定，本轮未改）

| # | 建议 | 是否动协议 | 说明 |
|---|---|---|---|
| 1 | spec §1 / 附录 A 增加"相关工作与定位"小节，引用上表近邻 | 否 | 仅文字，可在冻结前加入。 |
| 2 | 报告结构里明确"已知部分 / 本文适配部分" | 否 | 写进 plan T11 的 report.md 要求即可。 |
| 3 | 把 AnoFusion 等的缺失协议作为 G3 的外部对照 | **是** | 会新增臂和实现，**不建议**本轮做。留作后续工作。 |
| 4 | T11 之前补做 `verify_papers.py` 核对与 ADmM 全文阅读 | 否 | 引用核对，不影响训练。 |
| 5 | LHC 论文的做法（缺失处填噪声 vs 我们置 0 + 条件于 m）可在 spec §5.3 加一句说明 | 否 | 说明我们用 `x⊙m` 条件而非噪声填充，两者是不同的设计选择。 |

结论：1、2、4、5 不触及判据与冻结项，可随 spec 冻结一起加入；3 需要另起版本，默认不做。

## 6. 待办

- [ ] 用户决定是否采纳 §5 的 1、2、5。
- [ ] 逐篇 `verify_papers.py` 核对，补读 ADmM。
- [ ] spec 冻结、GPU 确认后进入 T2。
