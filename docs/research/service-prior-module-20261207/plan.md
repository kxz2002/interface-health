# Plan：先验 GRU 的 GAF / GPG 模块与 I1 / I2 / I5 对照

日期：2026-12-07
对应 spec：`spec.md`（同目录）。spec 冻结前不进入 T4 及以后。
分支：`exp/prior-module-ideas`。master 不提交；所有提交、推送都在该分支。
执行方式：subagent-driven。主会话只负责派发、审查和门槛判定；每个 Task 由一个新的 subagent 执行，完成后先做 spec 符合性审查，再做代码质量审查，两项都通过才进入下一个 Task。

## 0. 全局规则（所有 subagent 必须遵守）

- 不修改原配置 `configs/service/tt_temporal_prior_gpu_b_v1.json`、原 checkpoint 和原 `TemporalPredictor` 前向行为。
- 数据只用 selected17（`data/tt_service_20261017_004546`），不读取、不使用 new_merge。
- 在 T9 之前不查看任何新臂的 E1 检测指标；T9 之前只允许核对样本数、字段、标签计数。
- 不按任何 Fault 结果调整超参、邻居、阈值、特征、标签；不追加臂，不挑 seed。POOL、DNSFAIL 不参与任何选择。
- 失败要显式报告：命令、退出码、日志路径。不允许 `except: pass`，不允许用「看起来正常」代替核对。
- 远端统一在 gpu-b 独立 clean worktree 运行：`~/Code/Repos/interface-health-runs/prior-module-<commit7>`；运行前 `git status --porcelain` 必须为空，运行 SHA 写入产物。
- raw / checkpoint / Parquet / MLflow 留在 gpu-b `outputs/service/`，不进 Git。
- 环境：`conda run -n interface`；测试设置 `PYTHONPATH="$PWD"`、固定线程、离线。
- 工作区里 `.agents/`、`.codex/`、`C:/`、`docs/midterm/` 等未跟踪文件原样保留，提交只 add 明确列出的路径。
- 每个 Task 结束时 subagent 交付：改动文件清单、执行过的命令及输出摘要、未完成项、与 spec 的偏差（没有偏差也要写「无」）。
- 每个交付文档里的数字都要有产物路径或命令输出可追溯。

## 1. 依赖与门槛总览

```
T0 提交 spec / plan 草稿
 T1 事实核实（只读）
   └─ T2 信号检查 S3 / S4 + 冻结邻居文件（本机，只读 A0 现有 checkpoint）
 T3 数据与输入扩展（邻居特征，TDD）
 T4 GAF 模块（TDD）
 T5 GPG 模块（TDD）
 T6 配置、训练接入、checkpoint 恢复
 T7 gpu-b 部署 + 冒烟
 T8 内部 Normal 验证 → 门槛 G（A0、B1、B2、C1、C2、C3）
 T9 E1 训练评估（6 臂 × 3 seed）
 T10 对照 I1 / I2 / I5 + 可选 R 阶段
 T11 文献核对
 T12 审计、报告、history entry、PR
```

停止点：任一 Task 发现 spec 无法执行 → 停并回报，不自行改协议；某臂 G 不通过 → 该臂停，不调参重试，其余臂继续。

## T0 提交草稿（主会话）

1. 确认当前分支 `exp/prior-module-ideas`，`git status --short` 中本目录只有预期文件。
2. 只 add `docs/research/service-prior-module-20261207/` 下的 `spec.md`、`plan.md`、`IDEA_REPORT_service_prior_20261207.md` 及已复制的只读脚本，提交 `[Docs]: 先验模块 spec 与 plan 草稿`，推送 `origin exp/prior-module-ideas`。

完成标准：提交只含上述路径；`git diff --stat master -- src configs tests` 为空。

## T1 事实核实（subagent，只读）

对应 spec §2、§5、§6。

要回答：
1. `pool-dns-v3-results.md` 的无先验、全局先验重训行（v1 误引为 `:24`，实际是 `:26-27`，T1 已核实，见 spec §13）。已核实：run、checkpoint 是否存在、评价口径是否与 v3 一致。
2. seed 1 / 2 / 42 的 Normal 角色划分是否相同；第一个 fit Normal 为何只有 1593 窗。
3. A0 的实际配置文件、旧 closeout 数字（0.823970 / 0.680061）对应的评价集口径（v3 还是 per-case v2）、v3 的 289 个正窗与 v2 的 445 个正窗的清单位置。
4. 逐服务窗口数（fit / 校准 / 评价）、评价集里有而 fit 里没有的服务（未知服务，先验如何回退）。
5. 现有 I1 本机脚本的位置、输入、输出与可复现命令；现有历史误差校准的实现位置。
6. R 阶段可行性：轮换评价 Normal 与校准 Normal 是否能在现有协议下不改代码完成；若需要改，列出改动点。

交付：`t1-facts.md`，逐项结论 + 证据路径（文件:行号或命令输出）。不写代码，不跑模型。

判定：任一项无法确定时回报主会话，不猜。

## T2 信号检查 S3 / S4 + 冻结邻居（subagent，本机）

对应 spec §3.2、§8。只读 A0 现有 checkpoint 与 fit / 校准 Normal，不读故障窗标签。

步骤：
1. 先写测试再写脚本 `scripts/service_prior_module_signal.py`：
   - 邻居选取：fit Normal 的 8 态可用性模式互信息，m=3，共同窗口 ≥ 200，并列按服务 ID 字典序；测试夹具里混入故障窗，结果不应变。
   - 随机邻居：固定 seed 0，排除自身，写入 `configs/service/gpg_neighbors_random_v1.json`。
2. S3：A0 在校准 Normal 上的逐维残差按当前窗观测模式分组，对比总体，做置换检验（固定 seed 0，2000 次）。
3. S4：校准 Normal 上，目标服务单独 8 态先验与「+邻居」的模式对数损失，报告差值与 bootstrap 95% CI（按时间块）。
4. 写出 `configs/service/gpg_neighbors_top_v1.json`，记录两个邻居文件的 SHA256。

交付：脚本、测试、`t2-signal-check.md`、`t2_summary.json`、两个邻居文件。

说明：无论信号结果如何都继续训练（用户决定），结果只用于报告里的动机标注。邻居文件提交后冻结。

## T3 邻居输入扩展（subagent，TDD）

对应 spec §3.2、§10。

先写测试（`tests/test_service_prior_module_inputs.py`），确认失败，再实现：
1. `temporal_inputs` 保持原行为；新增独立函数 `neighbor_inputs(prepared, inputs, neighbors, mode)`，`mode ∈ {history, same_window}`，返回 (N,12) 的邻居特征。
2. history：取同 Case、同分区、窗起点 − 15000ms；same_window：取同窗起点。邻居窗缺失 → 特征 0、存在位 0。
3. fit 分区的历史窗必须属于 fit ID（与 `temporal_inputs` 同一规则）。
4. 邻居服务不在当前数据里 → 显式报错，不静默补零。

交付：代码 + 测试，Black / isort 通过。提交：`[Feature]: 新增邻居可用性输入`。

## T4 GAF 模块（subagent，TDD）

对应 spec §3.1、§10。

先写测试（`tests/test_service_gaf.py`）：
1. 原 `TemporalPredictor` 固定输入、固定 seed 下输出不变（保存参考张量）。
2. 零初始化时 `GAFPredictor` 与同权重父类逐元素相等。
3. 条件向量 c 的构造：最近有效历史窗、有效窗数、先验概率；没有有效历史窗时为 0。
4. 因果性：扰动当前窗数值、掩码、可用性，预测与 logit 不变。
5. 常量条件模式（B2）：条件与样本无关，参数量与 B1 相同。

实现（`src/service/modeling/temporal.py`）：`GAFPredictor(TemporalPredictor)`，`architecture = "gaf_gru"`，构造参数 `condition_mode ∈ {actual, constant}`；数值头吃 h'，可用性头吃 h；FiLM 为什么只作用于数值头要写注释。

交付：`pytest tests/test_service_gaf.py tests/test_service_gru_architectures.py -q` 通过，Black / isort 通过。提交：`[Feature]: 新增 GAF 模块及单测`。

## T5 GPG 模块（subagent，TDD）

对应 spec §3.2、§10。前置：T2 邻居文件已冻结，T3 完成。

先写测试（`tests/test_service_gpg.py`）：
1. 门值在 (0,1)，初始 bias 使平均门值 < 0.2。
2. 零初始化时 logit 与同权重父类相等。
3. 邻居特征形状 (B,12)；缺失邻居不引入 NaN。
4. 邻居文件 SHA256 写入 `architecture_metadata`，恢复时 SHA256 不一致要报错。
5. 数值头输出与父类相同输入下一致（GPG 不碰数值路径）。

实现：`GPGPredictor(TemporalPredictor)`，`architecture = "gpg_gru"`，构造参数 `neighbor_mode ∈ {history, same_window}`、邻居文件路径；通过属性 `last_gate` 暴露门值给训练循环与诊断。

交付：测试通过，Black / isort 通过。提交：`[Feature]: 新增 GPG 模块及单测`。

## T6 配置、训练接入、checkpoint 恢复（subagent）

对应 spec §3.4、§9。

1. `train_temporal` 与 `score_temporal` 的张量名单加入邻居特征（有则带，无则与原行为一致，测试覆盖）；`_model_forward` 传入邻居输入。
2. `restore_temporal_model` 能恢复 `gaf_gru`、`gpg_gru`，也能恢复旧 checkpoint。
3. 五个配置：`tt_temporal_prior_gru_{gaf,gaf_const,gpg_h,gpg_c,gpg_random}_gpu_b_v1.json`，除新增字段外逐字段与基线一致（字段 diff 断言）。
4. 训练记录写入 MLflow：GAF 的 γ/β 范数、GPG 的门均值与开启率（仅用 Normal 数据）。
5. `scripts/service_gru_normal_validation.py` 与 `scripts/service_temporal_model.py` 支持新 architecture。

交付：全量回归 `PYTHONPATH="$PWD" python -m pytest tests/ -x -q` 通过。提交：`[Feature]: GAF / GPG 训练接入、配置与 checkpoint 恢复`，推送。

## T7 gpu-b 部署 + 冒烟（subagent）

1. 建 `prior-module-<commit7>` clean worktree，核对 selected17 allowlist、prepared 父引用、`_handoff/path_map.json` 可解析。
2. 冒烟：每个新 architecture 跑 2 epoch、seed 1，输出到 `outputs/service/prior-module-smoke-<commit7>/`；确认 MLflow 记录、checkpoint 可恢复、重评分一致。冒烟结果不进入任何结论。
3. 远端跑一遍全量回归，日志留 `/tmp/prior-module-pytest-<commit7>.log`。

交付：部署记录（路径、SHA、GPU 编号、环境、测试结果）追加到 `docs/research/service-prior-module-20261207/run-log.md`。

## T8 内部 Normal 验证：门槛 G（subagent）

对应 spec §7.2。

1. A0、B1、B2、C1、C2、C3 各三 seed 的内部 Normal 验证（outer fit 前三个 Case 拟合，最新完整 Normal Case 留出），运行名 `gru-<arm>-normal-<commit7>-20261207-a`。
2. 汇总：每臂三 seed 的总损失、数值损失、可用性损失；GAF 的 γ/β 范数；GPG 的门均值。
3. 判定 G：每个新臂总损失三 seed 均值相对 A0 上升 ≤ 25%。

交付：`t8-normal-validation.md`、`t8_summary.json`。G 不通过的臂记失败，其余臂继续；不调参重试。

## T9 E1 训练评估（subagent，可并行派发多个 GPU 任务，同一 subagent 汇总）

对应 spec §4、§6、§7。

1. A0 与通过 G 的新臂各三 seed，外层固定 seed 1 / 2 / 42，不根据单 seed 结果决定是否跑剩余 seed。
2. 逐 seed 报 AUROC、AP、q99 召回、q99 误报数；三 seed 均值与样本标准差；v3 主表、per-case v2 辅表分开。
3. 配对差（同 seed）、留一 Case 稳定性表。
4. 核对 A0 重跑与旧 closeout 数字的偏差；偏差大于 0.005 时报告原因，不修改基线。
5. POOL、DNSFAIL 单独分组描述（v2 辅表），不进判定。
6. 只写探索性结论，按 spec §7.3 逐条列出五条规则的通过情况，不写「有效」。

交付：`t9-e1-results.md`、`t9_summary.json`、每个 run 的 ID、SHA、MLflow 核对结果。

## T10 对照 I1 / I2 / I5 + 可选 R 阶段（subagent）

对应 spec §5、§6。前置：T9 的 A0 checkpoint 已归档。

1. 先写测试再写 `scripts/service_prior_module_controls.py`：I1 惊异度评分、I2 带收缩残差校准（n0=100、分母下限 0.25、数值与 BCE 1:1）、I5 四个基线（服务身份对照用留一 Case）。
2. 在 A0 的三 seed checkpoint 上推理，报与 T9 同一套指标，v3 / v2 分表。
3. 与已有历史误差校准结果并列；若 T1 确认无先验 / 全局先验 checkpoint 已存在，一并报告。
4. R 阶段（仅当 T1 判可行且用户确认）：对通过 spec §7.3 的主臂与 A0，轮换评价 Normal 与校准 Normal，每个主臂额外两个轮换 × 三 seed；规则与 T9 相同，轮换方案在跑之前写入 `r_manifest.json` 并提交。

交付：`t10-controls.md`、`t10_summary.json`；有 R 阶段则加 `t10-rotation.md`。

## T11 文献核对（subagent，联网）

对象：FiLM 条件化、可用性 / 缺失模式作为信息（GRU-D 等）、多服务可用性门控融合。只回答：与本工作最接近的 3–5 篇是什么，差异在哪。不扩大创新性表述。

交付：`t11-related-work.md`（每条带链接）。

## T12 审计、报告与收尾（subagent + 主会话审查）

1. 审计：所有 run 的 MLflow 逐 epoch 历史与声明一致；checkpoint 恢复后重评分一致；E1 样本 ID 与清单一致；运行 SHA 与推送提交一致；邻居文件 SHA256 与 checkpoint 元数据一致。写 `prior-module-audit.json`。
2. 总报告 `report.md`：问题、结构图、G 与保留规则判定、表格、限制（E1 非盲测、单评价 Normal、三 seed 共用同一批窗口）、新颖性定位、POOL / DNSFAIL 的描述性观察。
3. history entry：读 `history/index.md` 取下一个未用编号，写 `history/entries/<编号>-prior-gru-gaf-gpg.md` 并更新索引。
4. 提交并推送 `exp/prior-module-ideas`，开 PR 到 master（由用户合并）。

## 审查清单（每个 Task 结束后主会话执行）

- spec 符合性：是否改了冻结项；是否提前看了新臂的 E1 指标；是否有未声明的超参或数据变动；是否碰了 new_merge。
- 代码质量：测试是否先写且覆盖 spec §10；错误处理是否显式；原模型行为是否不变；Black / isort。
- 证据：交付文档里的每个数字都有产物路径或命令输出可追溯。

## 已确认决策（2026-12-07，详见 spec §12）

1. §3.3 超参与邻居选取规则：冻结。
2. §7.2 的 25% 门槛 G 与 §7.3 五条保留规则：保持，不放宽。
3. I2 收缩常数（n0=100、下限 0.25）与 1:1 权重：冻结。
4. C2 作为协议扩展臂：保留，不与 C1 比大小。
5. R 阶段：不预先决定。启动条件是 T1 判可行且至少一个主臂通过 §7.3，满足时先向用户汇报额外 GPU 用量并获确认。
6. T0 的提交与推送：主会话先试，失败再交给用户手动执行。

## 仍待用户确认

1. gpu-b 可用 GPU 编号与并行度上限：T7 开始前由 subagent 只读探测（空闲卡、显存），向用户报告并等待确认。确认前不得启动任何训练，不得占用有其他进程的卡。
2. R 阶段是否启动：满足 spec §6 的启动条件后再问。
