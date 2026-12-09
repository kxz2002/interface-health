你在 `interface-health` 仓库开始一个新阶段。请用中文回答，直接简洁，少废话。

## 你的任务

从零建立「服务层条件密度模型（PAF / PAF-G）与端点层级联模型（SAC）」的研究闭环：先 brainstorming 出 spec 与 plan，再用 subagent-driven 方式实现、训练、评估，最后给出结论。

## 先读（按顺序）

1. `AGENTS.md` 与 `~/.claude/CLAUDE.md`（项目与用户偏好）。
2. `docs/research/service-flow-20261209/architecture-plan.md`：本阶段的方向材料。
3. `docs/research/service-prior-module-20261207/spec.md`、`plan.md`、`launch-prompt.md`：上一阶段的 spec/plan 格式与流程范本。
4. `history/index.md` 与 `history/entries/053-gaf-gpg-v3-negative.md`：负结果、坑、遗留方向。
5. `docs/research/service-prior-module-20261207/p0-error-analysis.md`：为什么必须换模型类。
6. `src/service/modeling/temporal.py`：现有架构、训练与打分接口。

## 阶段 0：brainstorming（不要跳过）

先与用户逐条确认 `architecture-plan.md` §9 的七个开放问题，不要自行假设。每个问题给出你的建议与理由，并记录用户决定。确认后再动笔写 spec。

同时确认：分支名、GPU 并行度、预估 GPU 用量。

## 阶段 1：spec 与 plan

- 写 `docs/research/service-flow-20261209/spec.md`，冻结后不得静默修改；要改必须升版本号并记录原因。
- 写 `plan.md`，任务编号 T0–Tn，每个任务写清输入、验收标准、禁止事项。
- `architecture-plan.md` §6 的预登记判据必须在看任何 E1 结果之前写入 spec。

## 阶段 2：subagent-driven 开发

- 主会话只做调度、审查、汇报；一个 Task 派一个 subagent。
- 先写测试再实现（pytest），测试放 `tests/test_service_*.py`。
- 每个 Task 完成后按 plan 的审查清单核对：spec 符合性、代码质量、证据可追溯。
- 训练只在 gpu-b，输出 `outputs/service/<run_id>`；已存在目录拒绝覆盖。

## 硬约束

1. 看到 E1 结果后，不改超参、阈值、特征、标签、判定规则；不追加臂，不挑 seed。负结果原样归档。
2. 未通过收敛门槛的臂记失败，不调参重试。
3. `data/` 全部只读；禁止目录 glob，只按 allowlist 加载。
4. 不碰 `new_merge`。
5. 所有数字必须可追溯到产物路径或命令输出；文档里的每个数字都要有出处。
6. 提交信息遵守 `[Type]: 描述`；PR merge 前必须写 history entry 并更新 `history/index.md`。
7. 禁止无 target 的根目录 `dvc repro`。

## 交付

- `spec.md`、`plan.md`、模型实现与测试、T9 等价的评估结果、结论文档、history entry。
- 三 seed 结果、逐 case 表、配对 bootstrap、缺失压力测试、校准曲线。
- 结论必须明确写成：支持 / 可比但无优势 / 负结果。

## 汇报方式

- 中文，直接给结论与证据，不要铺垫。
- 每个阶段结束时给：做了什么、关键数字、下一步。
