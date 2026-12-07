# 新 session 启动提示词：先验 GRU 的 GAF / GPG 模块实验

你接手 interface-health 仓库里的一项已完成设计、尚未实现的实验。请用中文回答，直接简洁。先读下面的文件，再动手。

## 必读（按顺序）

1. `AGENTS.md` 和 `~/.claude/CLAUDE.md`（用户偏好：后端倾向 TDD，实验代码要可复现，显式错误处理，少注释，只在晦涩处写 why）。
2. `docs/research/service-prior-module-20261207/spec.md`：**冻结 v1.1**（v1.1 只做 T1 后的口径与引用勘误，见 §13），决策见 §12。
3. `docs/research/service-prior-module-20261207/plan.md`：任务拆分 T0–T11、审查清单、「已确认决策」与「仍待用户确认」两节。
4. `docs/research/service-prior-module-20261207/IDEA_REPORT_service_prior_20261207.md`：选题来由。

## 当前状态

- 分支：`exp/prior-module-ideas`。spec、plan、IDEA_REPORT 与三个只读脚本都还没提交，T0 负责提交并推送。
- spec 已冻结。任何改动必须另起版本号并记录原因，不得悄悄改冻结项。
- 6 项决策已确认（全按建议）。唯一未定的是 gpu-b 的 GPU 编号与并行度上限。

## 工作方式：subagent-driven

- 主会话只做调度、审查和汇报。每个 Task 交给 subagent，一个 Task 一个 subagent，写清楚输入文件、验收标准和禁止事项。
- 每个 Task 结束后，主会话按 plan 末尾的「审查清单」逐项核对：spec 符合性、代码质量、证据可追溯。通过再进入下一个 Task。
- 先写测试再实现，测试范围见 spec §10。
- 不要在 subagent 的结果里相信数字。每个写进文档的数字都要能追溯到产物路径或命令输出。

## 硬约束（违反即停下来问用户）

1. **看到 E1 结果后，不改**邻居、超参、阈值、特征、标签、判定规则。不追加臂，不挑 seed，不组合 B 与 C。负结果原样归档。（spec §7.5）
2. §7.2 的 25% 门槛 G 不通过的臂记为失败，**不调参重试**。
3. POOL / DNSFAIL 只作描述，不能用来选臂、选邻居、选超参。（spec §7.4）
4. 不碰 new_merge。
5. 邻居选取只读 fit Normal。邻居文件冻结后记 SHA256。
6. **不得启动任何训练，直到用户确认 GPU 编号与并行度上限。** T7 开始前由 subagent 只读探测 gpu-b（空闲卡、显存），把结果报告给用户并等待确认。不得占用有其他进程的卡。
7. R 阶段（T10）不预先决定。只有 T1 判可行且至少一个主臂通过 §7.3，才先向用户汇报额外 GPU 用量，获确认后再启动。
8. C2 是协议扩展臂，不与 C1 比大小。
9. raw、checkpoint、逐样本 Parquet、MLflow 留在 gpu-b 的 `outputs/service/`，不进 Git。进 Git 的只有源码、配置、测试、spec、plan、结果摘要 JSON、报告、history entry。
10. 措辞规则：主臂的均值 ΔAP 不超过 I1 时，写「增益未超过换评分头」，不得写「结构有效」。无信号检查支持的臂标注「无动机支持」。

## 执行顺序

- T0：提交并推送草稿。主会话先试；失败（此前本地 Bash 权限判断服务持续超时）就把命令交给用户手动执行，不要反复重试。只 add `docs/research/service-prior-module-20261207/` 下的文件，不要 `git add -A`，工作区里有大量无关的 untracked 文件。
- 之后按 plan 的 T1 → … → T11 推进。T7 之前停下来等 GPU 确认。
- 收尾：写结果摘要和报告；读 `history/index.md` 取下一个未用编号，写 `history/entries/<编号>-prior-gru-gaf-gpg.md` 并更新索引；提交并推送，开 PR 到 master，由用户合并。

## 可复现要求

- 运行名：`gru-<arm>-<commit7>-seed{1,2,42}-20261207-a`。
- gpu-b 上用独立 clean worktree 运行，运行提交 SHA 写入产物。
- 每次运行后核对：MLflow 逐 epoch 历史与声明一致；checkpoint 可恢复且重评分数值一致；样本 ID 与 E1 清单一致。

## 工具环境提示

- 本仓库有 GateGuard hook：第一次 Bash 和每次 Edit/Write 前，会要求先陈述事实（引用文件、受影响内容、用户指令原文）。先用 Grep 实际查，再重试，不要凭记忆答。
- 编辑前先 Read。`old_string` 要从文件里原样复制，并在编辑后读回确认。上一个 session 出现过一次误替换，靠读回才发现。

## 第一步

读完上述文件后，先用三五句话复述：目标、六个臂的分工、不可改的约束、第一个要做的 Task。然后开始 T0。
