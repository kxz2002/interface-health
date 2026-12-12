# spec（已冻结 2026-12-10）：A0 + 条件残差 q90 超出量，B→D 完整路线

分支：`exp/service-resid-q90-20261210`，基线 master 0c69909（#47）。
措辞纪律：测试集已多轮查看、负例只有 1 个 Normal Case、三个 seed 共用同一批窗口，所以所有结论写作“在本协议下、探索性”，不写“有效”“显著”“泛化”“更鲁棒”。这只约束措辞，不改变本轮目标。

## 0. 本轮目标与执行规则（先读这一节）

**目标**：验证“在 A0 上加一个条件残差分位数模块”能否带来可命名的架构贡献。架构必须同时含服务先验和 GRU（A0 本身），新增模块相对 A0 须有提升，消融每一行只动一个组件。

**四臂**（A0 的三个 seed 分别作为 A，同 seed 配对）：

| 臂 | 内容 | 相对上一行只动的组件 |
|---|---|---|
| A | 原版 A0（不重跑，用远端已有 checkpoint 与分数） | — |
| B | A + 按服务×字段的 fit 经验残差 q90，评分用超出量；不训练网络 | 加“静态误差参照” |
| C | A + 同容量分位数网络；输入服务标识 + **同服务内随机另一窗的 GRU 隐状态**（见 §5） | 把静态参照换成“有容量的网络、但无当前窗信息” |
| D | A + 完整分位数网络；输入服务标识 + **当前窗的 GRU 隐状态** | 给网络真实的当前窗历史 |

**阶段与停止规则**（后续 agent 必须逐项完成，不得自行早停，也不得越过门）：

| 阶段 | 任务 | 完成标准 | 下一步 |
|---|---|---|---|
| S0 | 冻结 spec/plan，提交 | spec 提交、用户确认 | 进 S1 |
| S1 | 实现 B 的核心统计并写单元测试，再写脚本 | 测试通过 | 进 S2 |
| S2 | 三 seed 运行 B1、B2，出 `resid_q90_summary.json` 与诊断 | §4 判据与 §6 诊断全部算出 | 进门 G_B |
| 门 G_B | 按 §4 判定 | P 或 Q 任一通过 → 进 S3；否则 → 进 S5 | |
| S3 | 实现 C、D（分位数网络、同批训练、测试先行），三 seed 运行 | C、D 的 §5 判据与诊断全部算出 | 进门 G_D |
| 门 G_D | 按 §5.4 判定 | 无论过不过都进 S5，区别在结论写法 | |
| S5 | 收尾：结果报告、history 条目、PR | 见 §8 | 结束 |

- **唯一合法的提前结束点是门 G_B 不通过**。此时也必须完成 S5，写成负结果归档，并在报告里写明“C、D 因 G_B 未通过而未做”。
- 门 G_B 通过后，S3 必须做完，不得因“B 已经够好”或“时间紧”而跳过。B 够好是 §5.4 的一个预登记结局，需要 D 的结果才能下结论。
- 看到任何结果后，不改超参、阈值、特征、标签、判据；不追加臂，不挑 seed。
- 这一行是否可能成为贡献：B 无网络，只算评分规则，不是架构；可命名的贡献只可能来自 D，且须满足 §5.4 全部三条。命名在 §5.4 通过之后再定。

## 1. 与历史的关系

- 复用 A0 三个 seed 的 checkpoint（`paf-a0-seed{1,2,42}-20261209-a`，commit 7419d1e），不重训、不重跑，直接用其分数配对。
- 与 history 043 误差校准的区别：043 用留出 Normal 的平方残差均值做尺度并相除（AUROC 均值 0.8215 对原 GRU 0.8240，seed1 误报 30→53）；本路线用 fit Normal 的经验 q90，只取超出量，不除以尺度。
- 与 history 044 异方差 GRU、PAF 的共同风险：恒定字段上边界趋零，会放大 Normal 窗里偶发的偏离（σ 塌缩）。本路线对恒定字段的处理见 §3 的下限，该处理对 B、C、D 完全一致。

## 2. 数据与已核对的事实（gpu-b 只读统计）

- prepared：`model-task9-prepared-20261208-v3-refilter`；主评估 v3，test 289 正 / 2852 负。
- fit 10148 窗，25 服务（342–424 窗/服务）；calibration Normal 2853 窗，25 服务，全部在 fit 内。
- 字段观测不足 32 的服务数：observation_count 与 duration_* 为 5，event_count 与模板字段为 6，其余 0。
- fit 内取值恒定的服务数：process_count 25/25，error_rate 20，unmatched_count 19，matched_template_count 12，max_matched_fraction 5。
- calibration Normal 里偏离 fit 恒定值的窗数：unmatched_count 28，matched_template_count 8，其余 0。
- A0 主结果（t9_summary.json，v3，seed 1/2/42）：AP 0.9245 / 0.9114 / 0.8909；AUROC 0.9915 / 0.9900 / 0.9874；q99 召回 0.8685 / 0.7820 / 0.7612；q99 误报 30 / 34 / 42。
- A0 在 CPU_preserve 与 DISKIO_preserve 上占几乎全部漏报（q99 召回，seed 1/2/42：CPU 0.744 / 0.359 / 0.179；DISKIO 0.289 / 0.026 / 0.026）。
- 只用 data/tt_service_20261017_004546 的 selected17，不混入旧数据与 failed27。评估标签只用于算指标，不进入校准、阈值选择或训练；阈值统一为 calibration Normal 窗的 q99。

## 3. B 臂方法

残差：r_k = (pred_k − target_k)^2，k 为 12 个字段，只在观测位上取值，空间与 A0 一致（asinh 的 fit z 空间）。

参照 q90_{s,k}：只用 fit Normal，按服务 s×字段 k 取 r_k 的经验 q90。
- 观测数 n < 32：q90 = (n·q90_service + 32·q90_global) / (n + 32)。
- **恒定字段处理（预登记）**：不排除，设下限。q90 不低于该字段全局 q90 的 0.1 倍，且不低于 1e-4（与 residual_scaling.py 的 floor 一致）。这条下限在 C、D 中同样作用于网络输出（评分时取 max(网络输出, 下限)）。
- 不使用 calibration 与 test 估计任何参照量。

评分（两个变体，均预登记，不做其他变体）：
- B1：value_loss_B = Σ_k max(0, r_k − q90_{s,k}) / max(n_obs, 1)；score = value_loss_B + availability_loss。
- B2：score = A0 score + value_loss_B。

阈值：calibration Normal 上该变体分数的 q99。

## 4. B 的判据与门 G_B（运行前冻结）

以同 seed 的 A0 为参照，三个 seed 共用同一批窗口。

**路径 P（整体）**，B1 或 B2 任一变体须全部满足：
1. 三个 seed 的 ΔAP 均 > 0，均值 ≥ +0.01。
2. 三个 seed 的 ΔAUROC 均 ≥ −0.003，均值 ≥ 0。
3. 每个 seed 的 q99 误报 ≤ 同 seed A0 的 1.25 倍。

**路径 Q（CPU / DISKIO）**，同一变体须全部满足：
1. CPU_preserve 与 DISKIO_preserve 的 q99 召回，三个 seed 都高于同 seed 的 A0。
2. 每个 seed 的 q99 误报 ≤ A0 的 1.25 倍。
3. 红线：整体 AP 的均值降幅 ≤ 0.01，AUROC 的均值降幅 ≤ 0.003，且没有任何 seed 的 AP 降幅 > 0.02。

v3 下每个 Case 是单类，per-case AP 没有定义（entry 048），所以 Q 只用召回。

**门 G_B**：P 或 Q 任一通过，进 S3。两者都不过，进 S5，写负结果归档。

**后续变体的选择规则（预登记）**：D 与 C 只使用通过 G_B 的变体。若 B1、B2 都通过，则两个都做，各自对应 D1/D2、C1/C2；若只有一个通过，只做该变体。

## 5. C、D 臂

### 5.1 网络与训练（C、D 完全相同，只有输入不同）

- 冻结同 seed A0 的全部参数（GRU、服务先验、availability prior），只训练新增小 MLP。
- 输入：服务标识（A0 的 service vocabulary 的 embedding，维度 16）与 A0 的 GRU 最终隐状态（stop-gradient）。
- 结构：两层 MLP，隐层 64，ReLU；输出 12 维，经 softplus 保证非负，作为各字段 r_k 的 q90 预测 q̂_k。
- 损失：pinball loss，τ = 0.9，目标为 A0 在该窗该字段的平方残差 r_k，只在观测位上累计。
- 训练集：fit Normal。Adam，lr 1e-3，batch 256，固定 50 epoch，不按任何指标挑 epoch。训练 seed 与 A0 的 seed 相同。
- 评分：与 B 相同，把 q90_{s,k} 换成 max(q̂_k, 恒定字段下限)；变体 D1/D2 对应 B1/B2；C1/C2 同理。
- 阈值：calibration Normal 上该变体分数的 q99。

### 5.2 C 臂的重新定义

外部建议的 C（历史隐状态置常数）会让网络退化成按服务查表，和 B 区分度不足。这里改为：评分与训练时，网络输入的隐状态取自**同服务内随机另一窗**（固定随机种子，在 fit 内按服务打乱）。这样隐状态的边际分布不变，只去掉它与当前窗的对应关系。C 与 D 的差异只剩“隐状态是否对应当前窗”。

若 C ≈ B，说明网络容量本身无贡献，如实报告，不算失败。

### 5.3 同批训练与登记

- C、D 同批、同 seed、同超参训练，不得分开调。
- 新模块若走 `temporal_model_metadata` 登记，必须显式登记，避免 isinstance 链把它静默标成 `shared_gru`。优先做成不改动 A0 架构路径的独立模块与脚本。
- 配置文件名若不带 `gru_` 前缀，要在 `service_gru_normal_validation.py` 加显式映射。

### 5.4 D 的判据与门 G_D

对所选变体（见 §4 末），须同时满足：
1. **相对 A0**：与 §4 路径 P 的三条或路径 Q 的三条之一相同。
2. **相对 B**：三个 seed 的 ΔAP(D−B) 均 > 0，均值 ≥ +0.005，且每个 seed 的 q99 误报 ≤ 同 seed A0 的 1.25 倍。
3. **相对 C**：三个 seed 的 ΔAP(D−C) 均 > 0。

结局与写法（预登记）：
- 三条全过：D 在本协议下、探索性地有增益，才可为该组合命名。
- 过 1 但不过 2：B ≈ D，静态参照已足够。写成“静态残差参照可用，分位数网络无额外贡献”，不命名架构。
- 过 1、2 但不过 3：增益可能来自容量而非当前窗历史，不命名，写明。
- 不过 1：D 对 A0 无增益，写负结果；若此时 B 已通过 G_B，两者并列报告。

## 6. 预登记诊断（不计入判据，B、C、D 都算）

1. fit q90 与 calibration Normal q90 的逐服务×字段比值（A0 在 fit 上是训练内残差，留出残差更大，这个比值衡量参照偏差）。
2. 恒定字段（process_count、error_rate、unmatched_count、matched_template_count）对 Normal 窗与异常窗 value_loss 超出量的贡献占比。若 Normal 窗的 q99 主要由这几个字段决定，视为重蹈 σ 塌缩，在结论里单独说明。
3. CPU_preserve、DISKIO_preserve 正窗的残差是否超出 q90，哪些字段超出。
4. value_loss 在 Normal 窗的稳定性（上一轮参照：均值 0.32、标准差 0.37）。
5. D 臂：calibration Normal 上 q̂ 的实际覆盖率（应接近 0.9），以及 q̂ 与 B 的逐字段相关。

## 7. 复现与产物

- 脚本：B 用 `scripts/service_resid_q90.py`，C、D 用 `scripts/service_resid_quantile.py`；在 gpu-b 的隔离 worktree 运行（新建 `~/Code/Repos/interface-health-runs/resid-<sha>`，用 git bundle 部署，核对 sha256）。
- 输出 `outputs/service/resid-q90-seed{1,2,42}-20261210-a` 与 `resid-quantile-{c,d}-seed{1,2,42}-20261210-a`，目录已存在则拒绝覆盖。
- 先写核心统计（q90 拟合、收缩、超出量、阈值、pinball loss、同服务内打乱）的单元测试，再写脚本。
- 汇总数字写入 `resid_q90_summary.json` 与 `resid_quantile_summary.json`；`raw/` 只入库脚本与说明，沿用上一轮规则。
- gpu-b 只有一张卡，A0 一次训练约 20 秒；禁止用 `pkill -f` / `killall`，只按精确 PID 结束自己启动的进程。
- 提交信息与 PR 标题沿用 `[Experiment]: ...` 或 `[Docs]: ...`。

## 8. 收尾（S5，无论哪个门的结果都必须完成）

- `b-results.md`（以及做了 C、D 时的 `d-results.md`）：主表、逐 Case 召回表、§6 诊断、判据逐条判定。
- 报告里把上一轮负结果（PAF、PAF-G、OPL、043、044）与本轮并列，不只报新的。
- 写 `history/entries/` 新条目，更新 `history/index.md`。
- 开 PR；负结果也归档。

## 9. 未选方向（本轮不做，不因 D 失败自动启动）

- 跨模态预测专家（不看目标模态自身历史，预测当前资源表现）。
- 日志模板构成预测头。
- 两者作为后续候选记录在报告里，是否启动需另行 brainstorming。

## 10. 局限

- 负例来自 1 个 Normal Case，三个 seed 共用同一批窗口，只有 seed 间波动，不代表数据层面的方差。
- 测试集已被多轮查看，不是盲测。
- fit 参照与网络目标都是 A0 的训练内残差，见诊断 1、5；若偏差大，只记录，不在本轮改用 calibration 估计参照。
- 红线容差与 D 的数值门槛（+0.005）由我设定，冻结后不再改。
