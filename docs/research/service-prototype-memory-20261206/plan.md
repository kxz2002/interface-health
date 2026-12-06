# Plan：先验 GRU + Normal 原型记忆瓶颈

日期：2026-12-06
对应 spec：`spec.md`（同目录）。spec 冻结前不进入 Task 3 及以后。
分支：`exp/prototype-memory`。master 不提交；所有提交、推送都在该分支。
执行方式：subagent-driven。主会话只负责派发、审查和门槛判定；每个 Task 由一个新的 subagent 执行，完成后先做 spec 符合性审查，再做代码质量审查，两项都通过才进入下一个 Task。

## 0. 全局规则（所有 subagent 必须遵守）

- 不修改原配置 `configs/service/tt_temporal_prior_gpu_b_v1.json`、原 checkpoint 和原 `TemporalPredictor` 前向行为。
- 不读取或打印 E2（new_merge 留出集）的检测指标，直到 Task 8；Task 8 之前只允许核对样本数量、字段、标签计数。
- 不按任何 Fault 结果调整 K、τ、λ、α、阈值、特征、标签；不追加臂，不挑 seed。
- 失败要显式报告：命令、退出码、日志路径。不允许 `except: pass`，不允许用“看起来正常”代替核对。
- 远端统一在 gpu-b 独立 clean worktree 运行：`~/Code/Repos/interface-health-runs/protomem-<commit7>`；运行前 `git status --porcelain` 必须为空，运行 SHA 写入产物。
- 产物落在 gpu-b `~/Code/Repos/interface-health/outputs/service/`，raw/checkpoint/Parquet/MLflow 不进 Git。
- 环境：`conda run -n interface`；回归测试设置 `PYTHONPATH="$PWD"`、固定线程、离线（closeout 已记录未设置时导入 `src` 失败）。
- 每个 Task 结束时 subagent 交付：改动文件清单、执行过的命令及输出摘要、未完成项、与 spec 的偏差（没有偏差也要写“无”）。

## 1. 依赖与门槛总览

```
T0 分支整理
 └─ T1 new_merge 可行性核实（只读）──┐
 └─ T2 D4 诊断（H0，只读）──────────┤
                                    ├─ 门槛：H0 成立 且 T1 可构造 v3 同口径标签
                                    │   （T1 失败只取消 E2，不取消 E1；但主验证缺失，需回报用户决定）
 T3 模块实现 + 单测（TDD）
 T4 配置、checkpoint 恢复、Normal 验证入口
 T5 gpu-b 部署 + 冒烟
 T6 内部 Normal 验证 → 门槛 G1
 T7 E1 外层训练评估（A0–A4 × 3 seed）
 T8 E2 一次性评估
 T9 审计、报告、history entry、PR
```

停止点：T2 判 H0 不成立 → 停；T6 G1 不通过 → 停（不调参重试）；任何 Task 发现 spec 无法执行 → 停并回报，不自行改协议。

## T0 分支整理（主会话执行，不派 subagent）

1. `git switch -c wip/prior-gru-ar-rbf-local`，只 add 以下 8 个文件并提交，不推送：
   - `scripts/service_gru_normal_validation.py`、`scripts/service_temporal_model.py`、`src/service/modeling/temporal.py`、`tests/test_service_gru_architectures.py`
   - `configs/service/tt_prior_gru_paired_v3_freeze.json`、`configs/service/tt_temporal_prior_gru_{masked_ar,rbf,unordered_history}_gpu_b_v1.json`
2. `git switch master && git switch -c exp/prototype-memory`。
3. 核对：`git diff --stat master` 为空；`temporal.py` 与 master 一致；`idea-stage/`、`docs/research/service-prototype-memory-20261206/` 仍为未跟踪文件。
4. 第一次提交：`[Docs]: 原型记忆瓶颈 spec 与 plan 草稿`（只含 spec.md、plan.md、IDEA_REPORT.md），推送 `origin exp/prototype-memory`。

完成标准：当前分支为 `exp/prototype-memory`，工作区无 AR/RBF 改动，master HEAD 仍为 `9b8c1c1`。

## T1 new_merge 可行性核实（subagent，只读）

对应 spec §5.3。

输入：`data/new_merge/`、`configs/data/new_merge.yaml`、`src/service/preparation.py`、`src/service/labeling/`、selected17 的 v3 标签实现与 `configs/service/tt_prior_gru_paired_v3_freeze.json`（在 wip 分支，用 `git show` 读取）。

要回答：
1. 27 个 case 的 `trace_data/case_metadata.json` 是否都有 `case_id`、`inject_start_ms`、`inject_end_ms`、`target_service`、`chaos_kind`；列出缺失项。
2. v3 标签规则依赖哪些证据（受控事件、目标服务、窗口对齐方式）；new_merge 每个 case 是否具备这些证据。E 级 HTTP 故障（16 个）的目标是 endpoint 还是 service，能否映射到 service 级标签。
3. service 预处理需要的原始输入（metric / trace / log 路径与格式）在 new_merge 是否齐全；与 selected17 目录结构的差异（已知缺 `collection_quality.json`、allowlist、handoff）。
4. 28 维输入（12 值、12 掩码、3 可用性、1 历史有效）能否在 new_merge 上用 selected17 fit 的预处理参数原样构造；哪些服务在 selected17 fit 里不存在（会是未知服务，先验如何回退）。
5. `Normal_20260728T161044Z` 的窗口数，对半切分后前后段各多少窗。

交付：`docs/research/service-prototype-memory-20261206/t1-new-merge-feasibility.md`，逐项结论 + 证据路径。不写任何代码，不跑模型。

判定：
- 可行：五项都有确定答案，且 v3 同口径标签可构造（允许部分 case 因证据缺失被排除，但排除规则必须只依赖证据，不依赖分数）。
- 不可行：报告原因，主会话回报用户。

## T2 D4 诊断：H0（subagent，只读）

对应 spec §6.1。

输入：A0 现有三 seed 逐窗分数（gpu-b `outputs/service/` 下原先验 GRU 运行的逐样本 Parquet）、selected17 各 case 的 `case_metadata.json`、外层 Normal 校准阈值（q99）。

步骤：
1. 定位 A0 三 seed 的运行目录与逐样本分数文件，记录 run ID 和 SHA256。
2. 对每个正窗计算 c = 上下文 4 窗中窗起点 ≥ `inject_start_ms` 且 < `inject_end_ms` 的窗数。
3. 每个 seed 分别统计 c≤1 与 c≥2 两组的 q99 漏报率，再报三 seed 均值。
4. 对差值（c≥2 漏报率 − c≤1 漏报率）做按 case 分块的 bootstrap（2000 次，固定 seed 0），给 95% CI。
5. 附按故障类型拆分的表，只作描述。

交付：`scripts/service_protomem_d4.py`（只读诊断脚本，带最小单测验证 c 的计算）、`docs/research/service-prototype-memory-20261206/t2-d4-diagnosis.md`、`d4_summary.json`。

判定（不可事后改）：差值 > 0 且 CI 下界 > 0 → H0 成立；否则停止整个计划。

注意：E1 已多轮查看，报告中必须写明“动机证据，非验证”。

## T3 模块实现 + 单测（subagent，TDD）

对应 spec §3、§8。前置：spec 已冻结，H0 成立。

先写测试（`tests/test_service_prototype_memory.py`），确认失败，再实现：
1. 原 `TemporalPredictor` 在固定输入、固定 seed 下输出与 master 一致（保存一份参考张量做对比）。
2. `PrototypeMemoryPredictor` 输出形状 `(B,12)` 与 `(B,3)`；先验 logit 叠加行为与父类一致。
3. 寻址权重 â 非负、行和为 1（容差 1e-6）；λ=0 时退化为普通 softmax 寻址。
4. `freeze_memory=True` 时一次优化步后 M 不变，且 M 不在优化器参数里。
5. 寻址熵正则只进入训练损失；评分函数输出与父类同输入下的评分公式一致（评分路径不调用熵）。
6. 记忆坍缩时（所有 h 相同）â 仍合法，不出现 NaN。

实现要点（`src/service/modeling/temporal.py`）：
- `PrototypeMemoryPredictor(TemporalPredictor)`，`architecture = "prototype_memory_gru"`，构造参数 `num_prototypes, temperature, shrink_threshold, freeze_memory`。
- 重写 forward：复用父类 GRU 得到 `hidden[-1]`，经记忆读出后进入 `self.output`；不复制父类的文本投影逻辑，文本上下文在本模型中显式拒绝（spec 只用 28 维）。
- 前向返回 `(prediction, logits)`，寻址权重通过属性 `last_addressing` 暴露给训练循环，供熵正则和诊断使用；复杂处写注释说明为什么用余弦寻址和硬收缩。

交付：代码 + 测试，`pytest tests/test_service_prototype_memory.py tests/test_service_gru_architectures.py -q` 通过，Black/isort 通过。提交：`[Feature]: 新增原型记忆瓶颈 GRU 及单测`。

## T4 配置、训练接入、checkpoint 恢复（subagent）

对应 spec §3.3、§3.4、§7。

1. 训练循环：当 architecture 为 `prototype_memory_gru` 时，总损失加 `α · mean H(â)`；记录 `train/addressing_entropy`、`train/effective_prototypes` 到 MLflow。其他 architecture 的训练行为不变（测试覆盖）。
2. checkpoint 写入 `architecture_metadata`：K、τ、λ、α、freeze_memory；`restore_temporal_model` 能恢复新模型，也能恢复旧 checkpoint（用现有旧 checkpoint 的测试夹具）。
3. 四个配置：`configs/service/tt_temporal_prior_gru_prototype_memory_{k16,k16_frozen,k8,k32}_gpu_b_v1.json`，除记忆参数外逐字段与原配置一致（测试中做字段 diff 断言）。
4. `scripts/service_gru_normal_validation.py` 增加 `--architecture prototype_memory --variant {k16,k16_frozen,k8,k32}`；`scripts/service_temporal_model.py --method gru --config ...` 直接可用。
5. 诊断输出：每次运行在产物中写 `prototype_usage.json`（每个原型的平均权重、有效原型数），只用 Normal 数据计算。

交付：代码、配置、测试；全量回归 `PYTHONPATH="$PWD" python -m pytest tests/ -x -q` 通过。提交：`[Feature]: 原型记忆训练接入、配置与 checkpoint 恢复`，推送。

## T5 gpu-b 部署 + 冒烟（subagent）

1. 在 gpu-b 建 `~/Code/Repos/interface-health-runs/protomem-<commit7>`（`git worktree add` 或 clone + checkout 到推送的 SHA），确认 clean。
2. 核对数据路径：selected17 allowlist、prepared 父引用、`_handoff/path_map.json` 可解析。
3. 冒烟：k16 跑 2 epoch、seed 1，输出到 `outputs/service/protomem-smoke-<commit7>/`，确认 MLflow 记录、checkpoint 可恢复、重评分一致。冒烟结果不进入任何结论。
4. 远端跑一遍全量回归，日志留 `/tmp/protomem-pytest-<commit7>.log`。

交付：部署记录（路径、SHA、GPU 编号、环境、测试结果）追加到 `docs/research/service-prototype-memory-20261206/run-log.md`。

## T6 内部 Normal 验证：门槛 G1（subagent）

对应 spec §6.2。

1. 对 A0、A1、A2、A3、A4 各跑三 seed 的内部 Normal 验证（outer fit 前三 Case 拟合，最新完整 Normal Case 留出），运行名 `gru-protomem-<variant>-normal-<commit7>-20261207-a`。
2. 汇总：每臂三 seed 的内部 Normal 验证总损失、数值损失、可用性损失、有效原型数。
3. 判定 G1（只针对 A1）：总损失三 seed 均值相对 A0 上升 ≤ 25%，且三 seed 有效原型数均 ≥ 4。

交付：`t6-normal-validation.md`、`t6_summary.json`。

G1 不通过：停止计划，不进入 T7，不改超参重试；A2–A4 结果作为描述保留。

## T7 E1 外层训练评估（subagent，可并行派发多个 GPU 任务，但同一 subagent 负责汇总）

对应 spec §4、§5.2。

1. A0（同代码路径重跑，若用户确认复用则跳过）与 A1–A4 各三 seed，外层固定 seed 1/2/42，不根据单 seed 结果决定是否跑剩余 seed。
2. 逐 seed 报 AUROC、AP、q99 召回、q99 误报数；三 seed 均值与样本标准差；v3 与 per-case v2 分表。
3. 核对 A0 重跑与 closeout 基线（0.823970 / 0.680061）的偏差；偏差大于 0.005 时报告原因，不修改基线。
4. 只写探索性结论，不作保留判定。

交付：`t7-e1-results.md`、`t7_summary.json`、每个 run 的 ID、SHA、MLflow 核对结果。

## T8 E2 一次性评估（subagent）

对应 spec §5.3、§5.4、§6.3、§6.4。前置：T1 可行，T6 通过，T7 完成且 checkpoint 全部归档。

1. 实现 new_merge 推理适配（`scripts/service_protomem_e2.py` + 测试）：只读 selected17 fit 预处理参数；剔除 3 个 minimal_v1 case；Normal 按时间对半切分，前后段不重叠；标签用 T1 确认的 v3 同口径规则。测试先行，测试通过并提交后才运行评估。
2. 运行前冻结评价清单：样本 ID 列表、正负计数、SHA256，写入 `e2_manifest.json` 并提交。
3. 用 T7 的 checkpoint 对 A0–A4 × 3 seed 推理，每个配置只评估一次。
4. 报告主指标 AUROC/AP；次要指标 q99 召回/误报，阈值口径 (b) 与 (a) 分表；按故障类型拆分（含 16 个 E 级 HTTP 故障单独一组）。
5. 按 spec §6.3 三条规则判定 H1；按 §6.4 计算 c≥2 正窗的分数提升占比，判定 H2 是否得到支持。

交付：`t8-e2-results.md`、`t8_summary.json`。判定结果原样写出，不论正负。

## T9 审计、报告与收尾（subagent + 主会话审查）

1. 审计：所有 run 的 MLflow 逐 epoch 历史与声明一致；checkpoint 恢复后重评分一致；E1/E2 样本 ID 与清单一致；运行 SHA 与推送提交一致。写 `protomem-audit.json`。
2. 总报告 `report.md`：问题、结构图、G1/H0/H1/H2 判定、表格、限制（E1 非盲测、E2 单 Normal、跨批次漂移、新颖性定位）。
3. history entry：`history/entries/052-prior-gru-prototype-memory.md`，更新 `history/index.md`。
4. 提交并推送 `exp/prototype-memory`，开 PR 到 master（由用户合并）。

## 审查清单（每个 Task 结束后主会话执行）

- spec 符合性：是否改了冻结项；是否提前看了 E2 指标；是否有未声明的超参或数据变动。
- 代码质量：测试是否先写且覆盖 spec §8；错误处理是否显式；原模型行为是否不变；Black/isort。
- 证据：交付文档里的每个数字都有产物路径或命令输出可追溯。

## 待用户确认

1. spec §10 的四个冻结项。
2. T7 的 A0 是否重跑（建议重跑）。
3. gpu-b 可用 GPU 编号与并行度上限。
4. T0 是否由你手动执行（本地 Bash 权限判断服务持续超时）。
