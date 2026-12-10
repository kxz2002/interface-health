# Plan：A0 + 条件残差 q90 超出量（B→D 路线）

- **日期**：2026-12-10
- **对应 spec**：同目录 `spec.md`（已冻结，提交 e506062）。判据、数值门槛、变体选择规则不得改。
- **分支**：`exp/service-resid-q90-20261210`。master 不提交；所有提交都在该分支。
- **执行方式**：subagent-driven。主会话只负责派发、审查、门槛判定和汇报；每个 Task 由一个新的 subagent 执行，完成后先做 spec 符合性审查，再做代码质量审查，两项都通过才进入下一个 Task。
- **范围**：只做 spec 的 A、B、C、D 四臂。跨模态专家、日志模板头不做。

## 0. 全局规则（所有 subagent 必须遵守）

- 不修改 A0 的配置、checkpoint 和 `TemporalPredictor` 前向行为；新代码放新文件，不改 A0 架构路径。
- 数据只用 selected17（`data/tt_service_20261017_004546`），不混入旧数据与 failed27，不用 `configs/service/minimal_v1.yaml`。
- 评估标签只用于算指标，不进入校准、阈值选择或训练。阈值统一为 calibration Normal 窗的 q99。
- 看到结果后不改超参、阈值、特征、标签、判据；不追加臂，不挑 seed。
- 失败要显式报告：命令、退出码、日志路径。不允许裸 `except: pass`，不允许用“看起来正常”代替核对。
- 远端统一在 gpu-b 独立 clean worktree 运行：`~/Code/Repos/interface-health-runs/resid-<commit7>`；运行前 `git status --porcelain` 必须为空，运行 SHA 写入产物。
- gpu-b 的 `git fetch origin` 会 TLS 超时，一律用 git bundle：本机打包，远端核对 sha256。
- gpu-b 只有一张卡；禁止 `pkill -f` / `killall`，只按精确 PID 结束自己启动的进程。
- raw、checkpoint、Parquet 留在 gpu-b `outputs/service/`，不进 Git；入库的只有脚本、测试、说明和汇总 json。
- 输出目录已存在则拒绝覆盖。
- 测试先行：核心统计与损失函数先写失败的测试，再写实现。环境用 `conda run -n interface`，测试设置 `PYTHONPATH="$PWD"`。
- 工作区里无关的未跟踪文件原样保留，提交只 add 明确列出的路径。提交信息沿用 `[Experiment]: ...` 或 `[Docs]: ...`。
- 每个 Task 结束时 subagent 交付：改动文件清单、执行过的命令及输出摘要、未完成项、与 spec 的偏差（没有偏差也写“无”）。交付里的数字都要有产物路径或命令输出可追溯。

## 1. 依赖与门槛总览

```text
T0 提交 plan（主会话）
T1 事实核实（只读）
T2 B 核心统计模块（TDD）
T3 B 脚本 + 本机冒烟
T4 gpu-b 部署 + A0 复现核对
T5 B 三 seed 运行 + 诊断 + 门 G_B
   ├─ G_B 不通过 → 跳到 T9（写负结果归档）
   └─ G_B 通过   ↓
T6 C/D 核心模块（TDD）
T7 C/D 脚本 + 缓存 + 同批训练
T8 C/D 评价 + 诊断 + 门 G_D（过不过都进 T9）
T9 审计、报告、history、PR
```

停止规则（与 spec §0 一致）：
- 唯一合法的提前结束点是 G_B 不通过，此时仍要完成 T9。
- G_B 通过后 T6–T8 必须做完，不因“B 已经够好”而跳过。
- T1 发现 spec 无法执行：停并回报，由主会话与用户商量勘误，不自行改协议。
- 测试、核对失败：先修，不能用跳过测试推进。

## T0 提交 plan（主会话）

只 add 本目录的 `plan.md`，提交 `[Docs]: 残差 q90 B→D 实验 plan`。

## T1 事实核实（subagent，只读，不写代码）

回答下面问题，结果写入 `docs/research/service-resid-q90-20261210/t1-facts.md`，每条附文件路径与行号或命令输出。

1. A0 三个 checkpoint 在 gpu-b 的位置：`~/Code/Repos/interface-health-runs/paf-7419d1e/outputs/service/paf-a0-seed{1,2,42}-20261209-a/run/model.pt`；确认存在、可由 `torch.load(weights_only=True)` 加载，列出 `config`、`settings`、`availability_prior` 的键。
2. 如何用 `restore_temporal_model` 与 `temporal_inputs(outer, 4, availability_prior=...)` 恢复 A0 并复现 A0 的 score，与 `t9_summary.json` 的 A0 数字比较，偏差应为 0。`TemporalPredictor` 的 `forward` 不返回隐状态，核实 `model.recurrent` 与 `hidden[-1]` 取法，给出取 GRU 最终隐状态的最小代码。
3. 评估链路：`score_temporal` 的输出列、`annotate_calibration`、`calibrate`、`evaluate_run` 的输入输出；AP、AUROC、q99 召回、q99 误报、逐 Case 召回分别从哪里取；v3 的 289 正 / 2852 负如何确定。
4. `fit` 与 `calibration` 窗口 id 的来源（`outer.lists.fit`、`outer.lists.calibration`），确认两者都只含 Normal，且 calibration 服务集合为 fit 的子集。
5. 现有 `residual_scaling.py` 的 floor 与收缩实现（relative_floor=0.1、absolute_floor=1e-4、shrinkage 32），说明哪些可复用，哪些不适用（它做的是相除尺度，不是 q90 超出量）。
6. 新增测试文件应放哪个目录、命名与 fixture 约定，以及 `service_fixtures.py` 是否提供可用的合成数据。
7. 能否把 A0 的残差、隐状态一次性缓存成 npz，供 B、C、D 复用，避免重复前向。给出缓存字段设计：每窗的 sample_id、服务、split、12 维 r_k、12 维 observed、availability_loss、A0 score、隐状态。
8. 配置路径与登记坑：`temporal_model_metadata` 的 isinstance 链、`validate_temporal_config` 对 `score` 字符串的硬编码、`service_gru_normal_validation.py` 的配置文件名映射，判断新脚本是否可以完全不碰这些路径。

完成标准：8 条都有证据；与 spec 冲突的写成“勘误建议”，不自行改 spec。

## T2 B 核心统计模块（subagent，TDD）

新文件 `src/service/modeling/resid_q90.py` 与对应测试。先写失败的测试，再实现，全部是纯 numpy 函数：

- `fit_q90_reference(errors, observed, services, fit_ids_mask)`：按服务×字段取 fit Normal 的经验 q90，只在观测位上；同时返回每个服务×字段的观测数与字段全局 q90。
- 收缩：n < 32 时按 `(n*q90_service + 32*q90_global)/(n+32)`；n = 0 时取全局。
- 下限：不低于该字段全局 q90 的 0.1 倍，且不低于 1e-4。
- `excess_loss(errors, observed, services, reference)`：`Σ_k max(0, r_k − q90_{s,k}) / max(n_obs,1)`；服务不在参照里时必须抛错，不静默取全局。
- `score_b1(excess, availability_loss)`、`score_b2(a0_score, excess)`。
- 必须覆盖的测试：恒定字段触发下限；n<32 的收缩数值；观测位外的值不影响 q90；参照只用 fit 窗；未知服务报错；全未观测的窗 `n_obs=0` 不除零；输入含 NaN 时报错。

完成标准：测试全过；spec 符合性审查确认 §3 逐条实现；代码质量审查通过。

## T3 B 脚本与本机冒烟（subagent）

新文件 `scripts/service_resid_q90.py`：

- 参数：`--prepared --preparation --label-bundle --baseline-run --config --output --seed {1,2,42} --tracking-uri`，对齐 `service_gru_error_calibration.py` 的风格；输出目录存在则 `FileExistsError`。
- 流程：加载 A0 → 前向取 12 维 r_k、observed、availability_loss → 缓存 npz → 用 fit 窗拟合参照 → 对 fit/calibration/test 算 B1、B2 → 用 calibration Normal 的 q99 定阈值 → 复用 `evaluate_run` 出指标与逐 Case 表。
- 配置文件（新 json，schema_version 自拟，字段写死并在脚本里校验）：`shrinkage_count=32`、`relative_floor=0.1`、`absolute_floor=1e-4`、`quantile=0.9`、`variants=["B1","B2"]`。配置与预期不符直接报错。
- 写出 §6 的预登记诊断 1–4。
- 本机冒烟：用合成 fixture 跑通核心函数与参数校验，不连 gpu-b。

完成标准：脚本 `--help` 可用；冒烟通过；没有碰 A0 架构路径。

## T4 gpu-b 部署与 A0 复现核对（subagent + 主会话确认）

1. 本机 `git bundle create`，传到 gpu-b，核对 sha256，建 `resid-<commit7>` worktree，`git status --porcelain` 为空。
2. 在 gpu-b 加载 A0 三个 seed，重算分数，与 `t9_summary.json` 对比：AP、AUROC、q99 召回、q99 误报偏差必须为 0。
3. 不通过就停，把差异写进 `t4-reproduce.md` 回报主会话，不继续 T5。

完成标准：三个 seed 的偏差表全为 0；worktree 干净且 SHA 已记录。

## T5 B 三 seed 运行、诊断与门 G_B（subagent 运行，主会话判定）

1. 三个 seed 各跑 B1、B2，输出 `outputs/service/resid-q90-seed{1,2,42}-20261210-a`。
2. 汇总写入 `resid_q90_summary.json`，含：同 seed 配对的 ΔAP、ΔAUROC、q99 召回、q99 误报，CPU_preserve 与 DISKIO_preserve 的 q99 召回，以及 §6 诊断 1–4。
3. **主会话**按 spec §4 逐条判定路径 P 与路径 Q，写入 `b-results.md`。判定表要列出每个 seed 的原始数值，不只写“通过/不通过”。
4. 通过的变体名单写入 `b-results.md`，供 T6 使用（spec §4 末的变体选择规则）。

门 G_B：P 或 Q 任一通过，进 T6；否则跳到 T9，T6–T8 记为“因 G_B 未通过而未做”。

## T6 C/D 核心模块（subagent，TDD；仅在 G_B 通过后）

新文件 `src/service/modeling/resid_quantile.py` 与测试：

- `ResidualQuantileNet`：服务 embedding（16 维）+ 隐状态拼接 → 两层 MLP（隐层 64、ReLU）→ 12 维 → softplus。词表来自 A0 的 `service_vocabulary`，未知服务显式报错。
- `pinball_loss(pred, target, observed, tau=0.9)`：只在观测位累计，按观测数归一。
- `shuffle_hidden_within_service(hidden, services, seed)`：同服务内的固定种子置换，尽量避免固定点；返回置换索引以便复现。fit 内训练时和 calibration/test 评分时各自在**同 split、同服务**内置换。
- 评分函数：`max(net_output, 恒定字段下限)` 之后复用 T2 的超出量与 B1/B2 评分，不另写一套。
- 测试必须覆盖：pinball 对称点与已知值；softplus 输出非负；观测位外不进梯度；打乱后每个服务的隐状态多重集合不变；固定种子可复现；D 与 C 除隐状态来源外代码路径完全一致（用同一函数、不同输入）。

完成标准：测试全过；两项审查通过。

## T7 C/D 脚本、缓存与同批训练（subagent；仅在 G_B 通过后）

新文件 `scripts/service_resid_quantile.py`：

- 读 T5 缓存的隐状态与残差，冻结 A0，不重跑 A0 前向。
- C、D 同进程、同 seed、同超参、同批训练：Adam、lr 1e-3、batch 256、固定 50 epoch，不按任何指标挑 epoch，训练 seed 与 A0 的 seed 相同。
- 训练集只含 fit Normal；记录每个 epoch 的训练 pinball loss（只作诊断）。
- 输出 `outputs/service/resid-quantile-{c,d}-seed{1,2,42}-20261210-a`，目录存在则拒绝覆盖。
- 变体只做 T5 通过的那些，评分与阈值方式与 B 完全一致。
- 写出 §6 诊断 1–5，其中诊断 5 含 calibration Normal 上 q̂ 的覆盖率，以及 q̂ 与 B 参照的逐字段相关。
- 完成训练后，先只检查样本数、字段、非有限值、训练 loss 是否下降，再进评价。

完成标准：六个 run（C、D × 三 seed）都有完整产物与 manifest；没有 NaN；SHA 与 worktree 记录一致。

## T8 C/D 评价与门 G_D（subagent 运行，主会话判定）

1. 汇总写入 `resid_quantile_summary.json`：C、D 与同 seed A0、B 的配对表。
2. 主会话按 spec §5.4 的三条判据逐条判定，并按四种结局写结论，写入 `d-results.md`。
3. 结局只能是 spec §5.4 预登记的四种之一，不新增说法。

无论过不过，进 T9。

## T9 审计、报告、history、PR（subagent + 主会话）

1. 审计：随机抽 5 个数字，从 `summary.json` 回溯到 gpu-b 的 run 产物；核对 A0 偏差为 0；核对所有判定数值与 spec 一致。
2. 报告：`b-results.md`、`d-results.md`（若做了 C、D），上一轮负结果（PAF、PAF-G、OPL、043、044）并列。所有措辞为“在本协议下、探索性”。
3. `history/entries/` 新条目，更新 `history/index.md`。
4. `docs/research/service-resid-q90-20261210/run-log.md`：每步命令、SHA、产物路径。
5. PR：标题沿用 `[Experiment]: ...`；先让用户看过再推送，推送失败则交给用户手动执行。

完成标准：用户确认报告可归档。
