# Spec：先验 GRU + Normal 原型记忆瓶颈（Prototype Memory）

日期：2026-12-06
分支：`exp/prototype-memory`（从 master 切出；master 不提交）
状态：草稿，待用户确认后冻结。冻结后任何改动必须另起版本号并记录原因。
来源：`idea-stage/IDEA_REPORT.md` 第 8 节复核结论。

## 1. 要回答的问题

仓库证据（closeout、042、051）显示：让 GRU 在 Normal 上拟合得更好的改动（因果残差、AR、RBF）没有带来检测收益，因果残差在 Normal 总损失降约 23.3% 的同时检测降到 0.802927 / 0.569942。

本 spec 检验一个方向相反的结构假设：**把 GRU 的隐状态限制为少量可学习 Normal 原型的稀疏组合，可以阻止模型顺着已异常的上下文把异常也预测好，从而增大异常窗误差、提高检测。**

这是一个机制假设，不预设成立。

## 2. 基线（固定，不改）

- 模型：原服务先验 GRU，4 个历史窗 × 28 维输入，hidden=32，50 轮，`TemporalPredictor` + 服务可用性先验 logit。
- 配置：`configs/service/tt_temporal_prior_gpu_b_v1.json` 及其 checkpoint，不修改、不覆盖。
- 评分：masked MSE + 可用性 BCE，不改。
- selected17 主评价三 seed（1/2/42）均值：AUROC 0.823970 / AP 0.680061。

## 3. 模型结构

### 3.1 新模块

新增 `PrototypeMemoryPredictor(TemporalPredictor)`，GRU 单元、输入、先验和两个输出头都不改：

```
context(B,4,28) → GRU(hidden=32) → h(B,32)
  q = h / ||h||,  m_k = M_k / ||M_k||           # M ∈ R^{K×32}，可学习
  a = softmax(q mᵀ / τ)                          # 寻址权重 (B,K)
  â = relu(a − λ) · a / (|a − λ| + ε)，再按行归一化  # 硬收缩稀疏化（MemAE）
  ĥ = â M                                         # (B,32)
  ĥ → 原 Linear(32,15) → [12 维数值预测 | 3 维可用性 logit] (+ 先验 logit)
```

- 记忆只替换进入输出头的隐状态，不加并行分支，也不加第二个分数。
- 参数增量为 K×32，K=16 时是 512 个。

### 3.2 训练目标

```
L = temporal_loss(...)（原样） + α · mean_b H(â_b)
```

`H` 是寻址熵，用来鼓励稀疏寻址。它只作训练正则，**不进入评分**。评分公式与基线完全一致。

### 3.3 冻结超参（实验前确定，不按任何 Fault 结果调整）

| 参数 | 主臂取值 | 依据 |
|---|---|---|
| K | 16 | 介于 8 与 32 之间，后两者只作敏感性消融 |
| τ | 0.1 | 余弦相似度在 [-1,1]，需要锐化 |
| λ | 1/K | MemAE 建议区间 [1/K, 3/K] 的下界，约束偏松 |
| α | 2e-4 | MemAE 默认 |
| ε | 1e-12 | 数值稳定 |
| M 初始化 | N(0, 1/32)，seed 控制 | — |
| 其余 | 与基线一致（优化器、学习率、50 轮、batch、seed 1/2/42） | — |

### 3.4 代码约束

- 新增类与新 architecture 名 `prototype_memory_gru`，checkpoint 写入 `architecture_metadata`；`restore_temporal_model` 能同时恢复新旧模型。
- 原 `TemporalPredictor` 的前向行为字节级不变（单测覆盖）。
- 不依赖 `wip/prior-gru-ar-rbf-local` 上的 AR/RBF 代码。

## 4. 消融臂

| 臂 | 说明 | 要回答的问题 |
|---|---|---|
| A0 | 原先验 GRU（复用已有结果或同代码重跑） | 基线 |
| A1 | 原型记忆，K=16（主臂） | 主假设 |
| A2 | 同 A1，但 M 随机初始化后冻结 | 收益来自学到的原型，还是只来自瓶颈 |
| A3 | K=8 | 约束偏紧时是否退化 |
| A4 | K=32 | 约束偏松时是否趋近基线 |

每臂 3 seed，共 12 次新训练（A0 若复用则不计入）。主结论**只看 A1**；A3/A4 只描述趋势，不用来挑最优 K。

## 5. 数据与评价集

### 5.1 训练

沿用 selected17 协议：17 项 allowlist（11 故障 + 6 Normal），整 Case 隔离、Normal-only 拟合、Unknown 排除。内部 Normal 验证用 outer fit 里最新的完整 Normal Case。

### 5.2 E1：selected17 主评价集（探索性）

3297 窗（445 正 / 2852 负）。042–051 已多轮查看，结果**只作探索报告**，不作为是否保留的依据。

### 5.3 E2：new_merge 留出集（主验证）

- 来源：`data/new_merge`（2026-07-28/29 批次，27 case）。
- 纳入：23 个故障 case，即剔除 minimal_v1 已查看过检测结果的 `Lv_P_CPU_preserve_20260728T164711Z_em`、`Lv_S_KILLPOD_order_20260728T203705Z_em`、`Lv_S_KILLPOD_preserve_20260728T200124Z_em`。
- Normal：`Normal_20260728T161044Z`（唯一一个）。按时间对半切分：前半段只用于阈值校准，后半段作为负样本参与评价。
- 负样本还包括故障 case 的 baseline 阶段窗，规则与 selected17 v3 相同。
- 正样本标签：**必须使用与 selected17 v3 相同的标签规则**（受控事件证据 + 目标服务）。new_merge 上能否构造出同口径标签，由 plan 的 Task 1 先核实；构造不出来时停下来报告，不另造规则。
- 模型不在 new_merge 上训练或微调，只用 selected17 训练出的 checkpoint 推理。
- 已知限制：
  - 跨批次漂移（entry 017），预处理参数只用 selected17 fit 拟合，原样迁移。
  - minimal_v1 已用该 Normal 拟合过统计基线；GRU 选型没用过它。
  - 16 个 E 级 HTTP 故障是 selected17 没有的类型，按故障类型分开报告。
  - endpoint 线（023、028）用过 new_merge，与 service 选型无关。

### 5.4 指标

- 主指标：AUROC、AP。它们不依赖阈值，所以阈值口径只影响次要指标。
- 次要指标：q99 召回和误报数。阈值有两种口径：(b) new_merge Normal 前半段（主口径）；(a) selected17 外层 Normal 校准集（对照）。两种口径并列报告，不混表。
- 诊断指标（不作结论）：Normal 内部验证损失；有效原型数 = exp(H(平均寻址分布))；每个原型的使用率。
- 分组：按故障类型、按 E2/E1 分开报告；v3 与 per-case v2 不混表。

## 6. 预注册假设与判定

### 6.1 H0 机制前提（D4 诊断，不训练）

用 A0 现有逐窗分数，在 E1 上按 `inject_start_ms` 对齐，统计 q99 漏报正窗的位置：上下文 4 窗中处于注入期的窗数 c∈{0..4}。

- 成立：c≥2 的正窗漏报率高于 c≤1 的正窗。
- 不成立：反过来，或两者没有差异（差值的 bootstrap 95% CI 跨 0）。此时停止，不实现模块，回报用户。
- E1 已多轮查看，H0 只当动机证据。

### 6.2 门槛 G1：Normal 不坍缩（只用内部 Normal 验证）

A1 三 seed 的内部 Normal 验证总损失均值相对 A0 上升不超过 25%，且有效原型数 ≥ 4。不满足就视为瓶颈过紧或坍缩，记为失败，**不调参重试**，也不进入 E2。

### 6.3 H1 主假设（E2，一次性评估）

保留 A1 的条件，必须同时满足：
1. 三个 seed 的 AP 都高于 A0 的同 seed AP；
2. AUROC 三 seed 均值不低于 A0；
3. A1 的 AP 三 seed 均值高于 A2。

只满足 1、2：可以说"瓶颈有效"，但不能说"学到的 Normal 原型有效"。

### 6.4 H2 机制一致性（E2，描述性）

A1 相对 A0 的分数提升应集中在 c≥2 的正窗。不集中时，即使 H1 成立，也要在报告里写明机制没有得到支持。

### 6.5 反证与停止

- H0 不成立或 G1 不通过：停止。
- E2 每个冻结配置只评估一次；看到 E2 结果后，不改 K、τ、λ、α、阈值、特征或标签。
- 不追加第六臂，不组合 A1 与其他候选，不挑 seed。
- 负结果按原样归档，只约束本实现和本协议。

## 7. 可复现与产物

- 每个运行用独立 config：`configs/service/tt_temporal_prior_gru_prototype_memory_{k16,k16_frozen,k8,k32}_gpu_b_v1.json`。
- 运行名：`gru-protomem-<variant>-<commit7>-seed{1,2,42}-20261207-a`。
- 在 gpu-b 上的独立 clean worktree 运行，运行提交 SHA 写入产物。
- raw、checkpoint、逐样本 Parquet、MLflow 留在 gpu-b 的 `~/Code/Repos/interface-health/outputs/service/`，不进 Git。
- 进 Git 的内容：源码、配置、测试、本 spec、plan、结果摘要 JSON、报告、history entry。
- 每次运行后核对：MLflow 逐 epoch 历史与声明一致；checkpoint 可恢复，重评分数值一致；样本 ID 与 E1/E2 清单一致。

## 8. 测试要求

- 原 `TemporalPredictor` 在固定输入和 seed 下输出不变。
- `PrototypeMemoryPredictor`：形状正确；â 行和为 1 且非负；冻结臂的 M 训练后不变；K/τ/λ 写入并从 checkpoint 恢复。
- 因果性：当前窗信息不进入上下文（复用已有因果测试构造器）。
- E2 适配：剔除的 3 个 case 不出现在评价集；Normal 前后半段不重叠；预处理参数只来自 selected17 fit。

## 9. 风险

- 新颖性中低：MemAE（ICCV 2019）、MNAD（CVPR 2020）、MEMTO（NeurIPS 2023）已有记忆模块。本工作只定位为"给预测式先验 GRU 加 Normal 原型约束，针对持续性故障漏报"。
- 32 维隐状态下记忆可能坍缩，由 G1 拦截。
- 约束过紧可能退化到状态-only 水平（0.676954 / 0.418699）。
- new_merge 只有 1 个 Normal，校准段短，q99 指标方差大，因此主结论只依赖 AUROC/AP。
- new_merge 标签可能构造不出 v3 同口径，Task 1 失败时 E2 不成立。

## 10. 需要用户确认的冻结项

1. 第 3.3 节超参，以及 G1 的 25% 与有效原型数 ≥ 4。
2. E2 的构成：剔除 3 个 case，Normal 对半切分。
3. H1 的三条判定规则。
4. A0 复用已有结果，还是用同一代码路径重跑。建议重跑，避免代码版本差异。
