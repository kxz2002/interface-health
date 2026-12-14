# 四方向开发与验收计划（执行稿）

2026-12-13 · [实验规格](spec.md) · `exp/prior-gru-four-20261213`，起点 `master@4d30fe8`。规格已批准；开发、预检、正式训练、统一复评和归档均已完成，见 [结果报告](results.md)。全程同一开发分支，各候选独立运行。

## 0. 评审与交接

- [x] 用户确认四个具体版本、持平容差提案、局部 Case、归因规则和预算；批准日期为 2026-12-13。
- [x] 开发前核对 `AGENTS.md`、研究索引、history 相关条目、当前分支、HEAD 与工作区；实现记录见 `development.md`。

| 组 | 完整候选 | 移除核心机制 | 移除整个增量 | 正式训练 |
|---|---|---|---|---:|
| 共同基准 | A0 原服务先验 GRU | — | — | 3 |
| A | A-CS 可学习交换 | A-split 不交换 | 共享 A0 | 6 |
| B | B-RKF 鲁棒更新 | B-KF 普通更新 | 共享 A0 | 6 |
| C | C-CA 隐藏目标历史 | C-all 可见目标历史 | 共享 A0 | 6 |
| D | D-DLN 单调格点 | D-free 无约束格点 | 共享 A0 | 6 |

全通过时共 9 臂 × 3 seeds = **27 次训练，1,350 个 epoch**。每个 checkpoint 分别用于主表和局部表，共 54 个评价记录，禁止为辅表再选模型。先完成全部开发验证，再统一跑正式矩阵。按 A0 首次运行记录估算耗时和磁盘；缺资源时顺序排队，不缩减 seed 或根据某一臂分数提前停止。

## 1. 立项前：逐臂查新并记录差异

- [x] 已增加 `novelty.md`，记录四臂检索范围、检索词、近邻工作、模块连接差异和不可访问项。

| 臂 | 起始检索词及论文线索 | 必须回答 |
|---|---|---|
| A | cross-stitch / soft task sharing / joint observation mask forecasting + GRU；Misra 等 arXiv:1604.03539、Eadro | 是否已有数值与遥测可用性双任务的表征交换？不能只凭任务标签不同判新。 |
| B | robust Kalman / innovation clipping / recurrent state contamination；Hi-RCA 等 | 有无 GRU 与鲁棒滤波状态并行预测？区分对分数滤波、定位与历史状态估计。 |
| C | cross-modal prediction / masked modality / leave-one-modality-out attention；AnoFusion 2305.18985、ARMOR 2603.25538 §4.4、ART | 目标历史在推理期是否仍被隔离，是否并行保留全输入预测器？仅改遮蔽率不算。 |
| D | monotonic lattice / shape-constrained forecasting / workload-resource + GRU；DLN 1709.06680 | 是否已有 GRU 与受负载单调约束的格点资源分支？领域知识本身不是新模块。 |

- [x] 四臂均记录为“检索范围内未见同构”，并保留最终论文前再次查新的限制；未把该结论表述为首次性证明。

## 2. 数据与基准预检

- [x] `gpu-b` 已核对 Git 基点、`interface` 环境和 RTX 4090 D；正式运行使用独立 checkout，批次 `code.sha256` 校验通过。
- [x] 已验收 [T9](../service-prior-module-20261207/t9-e1-results.md) 冻结 prepared、原绑定 v3 worktree 包与独立验收的 v3 reviewed 包，以及 [#41](../service-20261019/per-case-evaluation-v5-results-20261028.md) v5 辅表。双包等价性、原始覆盖报表差异和回执关系见 [运行记录](run-log.md)。
- [x] `preflight-v1.json` 锁定两表评价资格、评分 ID、覆盖、正负计数和上下文哈希。两表复用同一 prepared、历史上下文和 Normal-only 拟合及校准；辅表新增评分留给统一评测用原 checkpoint 补推理。
- [x] 主表 3,141 个评分窗；辅表 1,421 个评分窗、7 个双类 Case，两个预指定 preserve Case 均在其中。九臂、三个 seed、输入和配置哈希已锁定。

## 3. 开发顺序与检查（仅评审后执行）

1. **公共入口**：沿用 `scripts/service_temporal_model.py`、`src/service/modeling/temporal.py` 的构建、fit、评分、元数据、恢复路径；新模块拟集中于 `src/service/modeling/prior_four.py`。在 `configs/service/` 增加严格校验的臂配置及矩阵清单；复用原 A0 配置，不改旧默认值。明确架构与对照标识，拒绝非法组合和错配 checkpoint。为 D 安排仅该臂的 optimizer step 后投影。避免循环导入或复制训练框架。
2. **A→B→C→D**：按 [规格 §3](spec.md) 实现候选与对应对照，每组先过下表再进入正式矩阵。记录与 A0 的参数量差。分支初始化不能改变主干和样本顺序；测试初始等价后，另用已激活的非零修正测试机制，避免零初始化造成假通过。
3. **统一评测**：核对 `scripts/service_revaluate_temporal.py` 对新架构和辅表的支持，必要时补适配；复用标签验收、校准和指标实现。新增矩阵运行与汇总入口，唯一键为协议、臂、seed、run ID。保存每个评分 ID 的 score、两项分量、预测和资格；评分和标签按稳定键一对一关联。汇总入口先校验配对，再算差值。

| 验证对象 | 需要证明的行为 |
|---|---|
| 共用 | 断窗、Case/服务/split 边界不串；当前目标扰动不改变预测；先验只加一次；零修正等价 A0；每臂多步反传无非有限数、模块有有效梯度，重载前后预测一致。 |
| A | 恒等交换不串任务；非对角通道能传递信息；固定矩阵无训练梯度。 |
| B | 手算短序列校验普通/鲁棒增益，极端偏离被限幅，缺测不作零观测；单有效窗无修正，同样本不受批次顺序影响。 |
| C | 改目标历史值、mask 和可用位不改变隔离专家输出；源变化可影响输出；全缺源不出 NaN、不掉样本。C-all 作反向检查。这些约束只针对专家。 |
| D | 多次更新后对固定背景扫计数轴，插值含边界均非减；无约束臂可下降；无同窗配对时回退 A0。 |
| 评价 | 重复 ID、缺行、错 seed、错协议拒绝；单类返回 null；覆盖双升、持平边界、超容差、局部不同 Case、消融仍成功和指标方向冲突。 |

- [x] 已补四方向模块、矩阵校验、checkpoint 复算、主辅表契约、诊断和归因测试；在 `interface` 完成目标测试与 `validate-matrix` 检查。命令与结果见 [运行记录](run-log.md)。

## 4. 正式运行与恢复

- [x] 已完成真实资产预检，`prior-four-formal-20261214-v1` 九臂 × seed 1、2、42 全部完成 50 轮，27 个训练退出码均为 0。
- [x] 已先用 A0 核对主表样本、历史量级和 CUDA 回放。各训练目录保留配置、环境、来源、样本、模型、校准和评分产物；成功复评校验 manifest、`check_run`、共同评分 ID、同 seed 初值与顺序，全部 checkpoint 回放分差为 0。预检与复评协议逐项一致。
- [x] 已保留首次复评的日志和退出码；修复 A 组梯度诊断后，以独立 `evaluated-v2` 复用全部 27 个 checkpoint 完成统一复评。恢复关系和校验依据见 [运行记录](run-log.md)。

## 5. 交付与验收

- [x] 已归档 [结果报告](results.md) 和 [机器可读摘要](summary.json)：九臂逐 seed 配对差、辅表七 Case、两指定 Case 资格、四对机制消融、q99、覆盖、开销和反例。按规格 §4，四个候选均未达标，机制收益均未获支持；结论限于本协议下的探索性证据。
- [x] 已归档 [查新记录](novelty.md)、冻结配置和 [运行记录](run-log.md)。复现入口见结果报告，大产物留在远端批次目录。是否更换主模型由用户决定；后续合并时按项目 history 规则办理。
