# Plan：服务层条件密度模型 PAF / PAF-G

- **日期**：2026-12-09
- **对应 spec**：同目录 `spec.md`（冻结 v1.1，2026-12-09）。T2–T5 为本机开发，不需要 GPU；T6 起需要 gpu-b，等用户通知恢复后再进行。
- **分支**：`exp/service-paf-20261209`。master 不提交；所有提交、推送都在该分支。
- **执行方式**：subagent-driven。主会话只负责派发、审查、门槛判定和汇报；每个 Task 由一个新的 subagent 执行，完成后先做 spec 符合性审查，再做代码质量审查，两项都通过才进入下一个 Task。
- **范围**：仅 Service 层 PAF/PAF-G。SAC 暂缓，原因见 spec 附录 B。

## 0. 全局规则（所有 subagent 必须遵守）

- 不修改原配置 `configs/service/tt_temporal_prior_gpu_b_v1.json`、原 checkpoint 和原 `TemporalPredictor` 前向行为。
- 数据只用 selected17（`data/tt_service_20261017_004546`），不读取、不使用 `new_merge`；禁止目录 glob，只按 `batch_control/final_acceptance/selected_cases.json` allowlist 加载。
- 在 T9 之前不查看任何新臂的 E1 检测指标；T8 之前只允许核对样本数、字段、标签计数、Normal 验证损失。
- 不按任何 Fault 结果调整超参、阈值、特征、标签；不追加臂，不挑 seed。
- 失败要显式报告：命令、退出码、日志路径。不允许 `except: pass`，不允许用「看起来正常」代替核对。
- 远端统一在 gpu-b 独立 clean worktree 运行：`~/Code/Repos/interface-health-runs/paf-<commit7>`；运行前 `git status --porcelain` 必须为空，运行 SHA 写入产物。
- raw / checkpoint / Parquet / MLflow 留在 gpu-b `outputs/service/`，不进 Git。
- 环境：`conda run -n interface`；测试设置 `PYTHONPATH="$PWD"`、固定线程、离线。
- 工作区里 `.agents/`、`.codex/`、`C:/`、`docs/midterm/` 等未跟踪文件原样保留，提交只 add 明确列出的路径。
- 每个 Task 结束时 subagent 交付：改动文件清单、执行过的命令及输出摘要、未完成项、与 spec 的偏差（没有偏差也要写「无」）。
- 每个交付文档里的数字都要有产物路径或命令输出可追溯。

## 1. 依赖与门槛总览

```text
T0 提交 spec / plan 草案（主会话）
 T1 事实核实（只读）
   └─ [用户确认 spec 冻结]
 T2 密度头（TDD）
 T3 PAF / PAF-G 模型与训练、打分接入（TDD）
 T4 配置与运行元数据
 T5 缺失压力与校准脚本（TDD，不训练）
 T6 gpu-b 部署 + 冒烟 + GPU 探测（等待用户确认）
 T7 内部 Normal 验证 → G1
 T8 E1 训练（通过 G1 的臂 × 3 seed）
 T9 E1 评价 → G2 + 主表 + 逐 case + bootstrap + 分解
 T10 缺失压力 + 校准 → G3 + 机制证据
 T11 审计、报告、history entry、PR（主会话 + subagent）
```

停止点：

- T1 发现 spec 无法执行 → 停并回报，提出 v1.1 勘误；不自行改协议。
- spec 未冻结 → 不进入 T2。
- 某臂 G1 不通过 → 该臂停，不调参重试，其余臂继续。
- GPU 编号与并行度未确认 → 不启动任何训练。
- 看到 E1 结果后 → 不改超参、阈值、特征、标签、判定规则；不追加臂，不挑 seed。

## T0 提交草稿（主会话）

1. 确认当前分支 `exp/service-paf-20261209`；`git status --short` 中本目录只有预期文件。
2. 只 add `docs/research/service-flow-20261209/spec.md`、`plan.md`，提交 `[Docs]: PAF/PAF-G spec 与 plan 草案`，推送 `origin exp/service-paf-20261209`。主会话先试；失败再交给用户手动执行。

完成标准：提交只含上述路径；`git diff --stat master -- src configs tests` 为空。

## T1 事实核实（subagent，只读）

对应 spec §3、§4、§7、附录 B。

要回答：

1. `outputs/service/model-task9-prepared-20261208-v3-refilter` 在 gpu-b 上是否存在；记录 `artifact_manifest.json` SHA256、`lists_hash`、fit / calibration / main_test / extended 的窗数与正负计数。
2. seed 1/2/42 的 Normal 角色划分是否相同；逐个确认 fit 4 个、calibration 1 个、test 1 个的 Case ID 与窗口数；确认内部验证留出的「最新完整 Normal」是 `Normal_20261018T030819Z`。
3. v3 标签：已评分正窗 289、eligible 正窗 323、评价 Normal 2852 负窗是否仍成立；逐 case 正窗计数；确认有正窗的 8 个故障 Case 与 3 个 KILLPOD 的 1/3/2 窗；确认 cachelimit 无正窗、POOL/DNSFAIL 被排除。
4. A0 旧 v3 数字（AP 0.9089、AUROC 0.9896、seed std 0.0169/0.0021）的出处；确认它们来自 `t9_summary.json` 还是重算。
5. 端点数据只读核对（仅为 SAC 暂缓记录，不做管线）：确认 11 个故障 case 的 `target_endpoint` 全为 null、`is_target_endpoint` 全 NaN、`weak_is_anomaly` 全 0、`label_confidence` 全 unknown；确认 17 个 case 都有 `tt_fused_15s.csv` / `tt_endpoint_health_15s.csv` / `tt_traces_red_15s.csv`。
6. 代码接入点：`scripts/service_temporal_model.py` 的 `--method gru` 是否足以走 `training.architecture`；`build_temporal_model` / `restore_temporal_model` / `train_temporal` / `score_temporal` / `_model_forward` 需要新增哪些分支；`scripts/service_gru_normal_validation.py` 如何接入新架构；`score` 字段是否有硬编码校验（`joint_conditional_nll` 是否会被拒）。
7. 可选、只读：检查 `metric_data/*.csv` 是否采集了磁盘 I/O 字段（P0 的 P1 建议）。只报告字段名与可得性，不修改 prepared，不进入任何臂或判定。

交付：`t1-facts.md`，逐项结论 + 证据路径（文件:行号或命令输出）。不写代码，不跑模型。

判定：任一项无法确定时回报主会话，不猜。

## T2 密度头（subagent，TDD）

对应 spec §5.1–§5.3、§13（1–6）。

前置：spec 已冻结。

先写测试 `tests/test_service_paf_density.py`，确认失败，再实现 `src/service/modeling/density.py`：

1. `PafDensityHead(cond_dim, flow_layers=4, flow_hidden=32, binary_hidden=32, log_sigma_clamp=7.0)`：
   - `binary_logits(c, b_prefix)` → (B,15)；15 个独立 2 层 MLP。
   - `flow_forward(x, m, c, b)` → `(x_out, logdet)`；4 层，每层 12 个独立 2 层 MLP。
   - `flow_inverse(x, m, c, b)` → `x_base`；用于 PIT。
   - `components(x, m, a, c)` → `dict(nll_binary, nll_numeric, score)`。
2. 因果、可逆、logdet、全缺失、先验路径测试。
3. 显式错误：形状不符、非有限输入、未观测值泄漏。
4. 不要在这一步改 `temporal.py` 的既有行为。

交付：代码 + 测试；`pytest tests/test_service_paf_density.py -q` 通过；Black / isort 通过。提交 `[Feature]: 新增 PAF 条件密度头与单测`。

## T3 模型与训练、打分接入（subagent，TDD）

对应 spec §5.4–§5.7、§13（7–10）。

前置：T2。

先写/扩展测试 `tests/test_service_paf_models.py`，确认失败，再实现：

1. `PafFlowPredictor`：扁平编码 115→64→64，`architecture="paf_flow"`。
2. `PafGFlowPredictor`：GRU 28→32，`c=[h,π]`，`architecture="paf_g_flow"`。
3. `build_temporal_model` 支持两个新 architecture；`restore_temporal_model` 恢复并校验 `architecture_metadata`。
4. `train_temporal` 对 PAF 使用密度 NLL，其余模型走原 `temporal_loss`；`_model_forward` 分发。
5. `score_temporal` 对 PAF 输出 `score`、`value_loss=nll_numeric`、`availability_loss=nll_binary`，并写 `nll_binary` / `nll_numeric` 两列。
6. `scripts/service_temporal_model.py` 接受 `score="joint_conditional_nll"`；确认 `--method gru` + config 架构可用。
7. `scripts/service_gru_normal_validation.py` 支持新架构，逐 epoch 记录验证 NLL。
8. A0 前向在固定输入/seed 下逐元素不变（保存参考张量）。

交付：全量回归 `PYTHONPATH="$PWD" python -m pytest tests/ -x -q` 通过；Black / isort；提交 `[Feature]: PAF/PAF-G 模型与训练接入`。

## T4 配置与运行元数据（subagent）

对应 spec §5.6、§5.7、§7。

1. 新增 `configs/service/tt_temporal_prior_paf_g_gpu_b_v1.json`、`configs/service/tt_temporal_prior_paf_gpu_b_v1.json`。
2. 除 `training.architecture`、`training.density`、`score` 外，逐字段与基线 `tt_temporal_prior_gpu_b_v1.json` 一致；写字段 diff 测试 `tests/test_service_paf_configs.py`。
3. 运行元数据写入：`architecture`、`parameter_count`、`cond_dim`、`flow_layers`、`flow_hidden`、`binary_hidden`、`target_order`、`prior_in_condition`、`log_sigma_clamp`。
4. 不修改基线配置；不做超参搜索。

交付：配置 + 测试通过；提交 `[Feature]: 新增 PAF/PAF-G 运行配置`。

## T5 缺失压力与校准脚本（subagent，TDD，不训练）

对应 spec §10、§11、§13（11–15）。

先写测试，再实现：

1. `scripts/service_paf_missing_stress.py`：
   - 输入 `--checkpoint`、`--prepared`、`--output`、`--seed`、`--fractions 0,0.25,0.5,0.75`、`--mode {modality,dimension,history}`。
   - 按 spec §10 的确定性 RNG 遮蔽当前窗；历史模式只遮蔽 `context`。
   - 每个 f 用遮蔽后的 calibration Normal 重估 q99；测试集算召回、AP、误报、逐 case。
   - 输出 JSON + CSV；记录实际遮蔽比例。
2. `scripts/service_paf_calibration.py`：
   - 输入 `--checkpoint`、`--prepared`、`--output`。
   - 连续 PIT（逐维 KS、pooled 直方图、覆盖率）；二值可靠性（Brier、ECE、10 箱）。
   - A0 只算二值；PAF 算两类。输出 JSON + PNG。
3. 测试：遮蔽与行顺序无关；先验不变；重新校准只用遮蔽后的 calibration；PIT/Brier 在合成夹具上已知答案。
4. 不在测试集上调阈值；不重训。

交付：脚本 + 测试通过；Black / isort；提交 `[Feature]: 新增 PAF 缺失压力与校准脚本`。

## T6 gpu-b 部署 + 冒烟 + GPU 探测（subagent）

对应 spec §7、§15 决策 8。

1. 建 `~/Code/Repos/interface-health-runs/paf-<commit7>` clean worktree；`git status --porcelain` 为空；记录 SHA。
2. 核对 selected17 allowlist、prepared 存在性与 `lists_hash`、`_handoff/path_map.json` 可解析。
3. `nvidia-smi` 只读探测：列出空闲卡、显存、已有进程；报告给主会话并**等待用户确认 GPU 编号与并行度**。确认前不启动完整训练。
4. 全量回归，日志 `/tmp/paf-pytest-<commit7>.log`。
5. 冒烟：每个新 architecture 跑 2 epoch、seed 1，输出 `outputs/service/paf-smoke-<commit7>/`；确认 MLflow 记录、checkpoint 可恢复、重评分一致。冒烟结果不进入任何结论。

交付：部署记录（路径、SHA、GPU、环境、测试结果）追加到 `docs/research/service-flow-20261209/run-log.md`。

## T7 内部 Normal 验证 → G1（subagent）

对应 spec §7、§9 G1。

1. A0、PAF-G、PAF 各三 seed，外层 fit 前 3 个 Normal 拟合，最新完整 Normal 留出，50 轮；运行名 `paf-<arm>-normal-<commit7>-20261209-a`。
2. 汇总每臂三 seed 的训练 NLL、验证 NLL、逐 epoch 曲线；PAF 额外记录 `log σ` 均值、条件范数、两项 NLL。
3. 按 spec §9 G1 逐 seed 判定；三 seed 全过才算该臂通过。
4. G1 不通过的臂记失败，停止该臂，不调参重试；其余臂继续。

交付：`t7-normal-validation.md`、`t7_summary.json`。

## T8 E1 训练（subagent）

对应 spec §6、§7、§9。

1. 只训练通过 G1 的臂；每臂 seed 1/2/42；不根据单 seed 结果决定是否跑剩余 seed。
2. 运行名 `paf-<arm>-seed<seed>-20261209-a`；`--prepared` 必须与 T1 核对一致。
3. 只训练与落盘：checkpoint、逐样本 scores Parquet、MLflow。**不在本 Task 计算检测指标。**
4. 输出目录已存在 → 拒绝覆盖。

交付：run ID 列表、SHA、MLflow 路径、checkpoint 路径；不写结果表。

## T9 E1 评价 → G2（subagent）

对应 spec §8、§9 G2、§12。

1. 逐 seed 报 AUROC、AP、q99 召回、q99 误报数；三 seed 均值 ± 样本标准差；v3 主表。
2. 逐 case 表（8 个有正窗的故障 Case + Normal 误报）；KILLPOD 标注无统计意义。
3. 配对 bootstrap（case 分层、窗内重采样，2000 次，seed 0）；同 seed 配对 ΔAP/ΔAUROC。
4. 留一 Case 稳定性表。
5. NLL 分解：`nll_binary` / `nll_numeric` 的均值、单项 AUROC、Spearman；与 A0 的 0.6903/0.8248 对照。
6. 按 spec §9 G2 判定；A0 重跑与旧数字偏差 > 0.005 时报告原因，不修改基线。
7. 只写探索性结论；G3 留到 T10。

交付：`t9-e1-results.md`、`t9_summary.json`。

## T10 缺失压力 + 校准 → G3（subagent）

对应 spec §10、§11。

1. 在 T8 的三 seed checkpoint 上推理；不重训。
2. 模态级 f=0/0.25/0.5/0.75；维度级 f=0/0.25/0.5/0.75；历史遮蔽只作诊断。
3. 每个 f 用遮蔽后的 calibration Normal 重估 q99；报召回、AP、误报、退化曲线、f=0.5 逐 case。
4. 校准：PIT、覆盖率、二值可靠性、Brier、ECE；A0 只算二值并注明不对称。
5. 按 spec §9 G3 判定（f=0.5 模态级，三 seed 均值 + 2/3 seed 方向）。
6. 输出曲线图（matplotlib，固定样式，字号 ≥ 14）。

交付：`t10-missing-calibration.md`、`t10_summary.json`、PNG。

## T11 审计、报告与收尾（subagent + 主会话审查）

1. 审计：所有 run 的 MLflow 逐 epoch 历史与声明一致；checkpoint 恢复后重评分一致；E1 样本 ID 与清单一致；运行 SHA 与推送提交一致；无 NaN/Inf；配置 diff 只含预期键。写 `audit.json`。
2. 总报告 `report.md`：相关工作与定位（按 `novelty-check.md`，明确“已知部分 / 本文适配部分”，引用先用 `verify_papers.py` 核对）、问题、结构图、G1/G2/G3 判定、主表、逐 case、bootstrap、缺失曲线、校准、NLL 分解、限制（E1 非盲测、单评价 Normal、三 seed 共用窗口、参数量不匹配、SAC 暂缓）。
3. 结论按 spec §9：逐臂 + 阶段结论，只写 `支持` / `可比但无优势` / `负结果`。
4. history entry：读 `history/index.md` 取下一个未用编号（当前最大 053，预计 054），写 `history/entries/054-paf-flow-v3.md` 并更新索引。
5. 提交并推送 `exp/service-paf-20261209`，开 PR 到 master（由用户合并）。

## 审查清单（每个 Task 结束后主会话执行）

- **spec 符合性**：是否改了冻结项；是否提前看了新臂的 E1 指标；是否有未声明的超参或数据变动；是否碰了 `new_merge`；是否用了目录 glob。
- **代码质量**：测试是否先写且覆盖 spec §13；错误处理是否显式；原模型前向是否不变；Black / isort。
- **证据**：交付文档里的每个数字都有产物路径或命令输出可追溯。

## 已确认决策（2026-12-09，详见 spec §15）

1. 二值维 Bernoulli 头；2. a→m→x 顺序；3. PAF-G 主臂、PAF 对照；4. 不做 KAN；5. 模态级主 + 维度级辅的缺失压力；6. SAC 暂缓；7. 分支 `exp/service-paf-20261209`；8. GPU 探测后 1 卡串行；9. prepared `20261208-v3-refilter`；10. 超参与判据按 spec §5.6/§9；11. 看到 E1 后不改任何冻结项。

## 仍待用户确认

1. **spec 冻结**：请审阅 `spec.md` 并确认；确认前不进入 T2。
2. **GPU 编号与并行度**：T6 探测后报告，启动训练前等待确认。
3. **磁盘特征只读核查**：T1 的第 7 项是可选项。默认只记录字段可得性，不进入任何臂或判定；若不需要可跳过。
