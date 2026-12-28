# 论文协作规范

本文件是毕业论文写作协作的唯一规范。任何分支、任何新 session 开工前先读它，用户不必重申。

## 1. 开工与收工流程

开工（按序读，读完再动手）：
1. 本文件。
2. `docs/thesis/state.json`：当前焦点、各章状态、未决问题。
3. `docs/thesis/progress.md` 最近一条记录。
4. `docs/thesis/decisions.tsv` 末尾若干行。

收工（每个 session 结束前必做）：
1. 更新 `state.json`（只改变化的字段，`updated` 写当天日期）。
2. 在 `progress.md` 顶部追加一条：做了什么、没做完什么、下一步。
3. 有新决定则在 `decisions.tsv` 追加一行，不改旧行。
4. 提交 git（遵循 CLAUDE.md 的 Git Commit Convention）。

## 2. 单一归属原则

一个事实只有一个归属处，其他地方只链接，最多附一句说明。

| 内容 | 唯一归属 |
|------|----------|
| 研究目标、评价口径、主模型、成功判据 | `CLAUDE.md` |
| 实验数字、entry 结论 | `docs/research/service-20261019/` 及对应 entry |
| 论文协作规则 | 本文件 |
| 章节进度与未决问题 | `state.json` |
| 进度叙述 | `progress.md` |
| 已做决定及理由 | `decisions.tsv` |
| 范例论文的别名与路径 | `state.json` 的 `reference_papers` |
| 范例阅读要求与产出规范（读范例前必读） | `reading-protocol.md` |

论文正文引用的每个数字，写作时必须能回溯到某个 entry 编号或配置文件；回溯不到的数字不写。

## 3. 写作原则

措辞（承接 CLAUDE.md 的研究目标）：
- 结论一律带「在本协议下、探索性」的限定。
- 不预先承诺增益，不把模型组合写成有效贡献。
- 测试集已多轮探索，不称盲测。
- 评价口径 v2 / v3 / per-case v2 不混表；pooled AP 注明正类比例。
- 被问「模型架构是什么」，主模型只答先验 GRU；评分规则、聚合、阈值不算架构创新。

术语：
- 本文自己的数据、方法、图内标签一律写「多源」，不写「多模态」。
- 相关工作中原文题目明确写 multimodal 的方法（AnoFusion、DiagFusion、UAC-AD、Topo-MFP、MSTGAD 等）保留「多模态」；Eadro 原文为 multi-source。
- 接口级主模型中文名「独立编码拼接」（代码 `independent_concat`），不用「分模态编码后拼接」「分源编码」。
- 发现一概念两词时，在此追加一行规则，不口头约定。

解释方式：
- 报告数字或机制时，先给一句结论，再配一个真实量级的小例子。
- 每个缩写首次出现用一句话说明。

图：
- 架构图不加图底说明行；说明性小字不低于约 14px（2000px 宽画布）；箭头线要可见（SVG marker 用 `markerUnits="userSpaceOnUse"`）；少堆说明框。
- 沿用 `docs/midterm/figures/` 的风格，drawio 源文件改完后重新导出。

范例论文：
- 只学结构与行文，不照搬句子。
- 按别名称呼范例：别名与文件的对应只在 `state.json` 的 `reference_papers`（`alias` 字段）维护，这里不重复。用户说「某别名的文章」，就指那一篇。
- 别名是常用词，语境不明时先问，不猜。
- 范例文件被 .gitignore 忽略，只存在于本地目录 `docs/thesis/reference-theses/`。读不到时（新 worktree、新机器）如实报告，不凭记忆或猜测复述内容，向用户索取文件。

## 4. 分支一致

- 规范、状态、决策日志的修改只在论文分支（当前 `docs/thesis-202612`）进行。
- 其他分支只读这些文件；发现规范需要改，回论文分支改，再同步。
- 本 session 类工作不写代码，只读代码与范例论文，写论文本身。

## 5. 对 agent 的约束

- 更新 `CLAUDE.md` 必须走 `claude-md-management:claude-md-improver`：先给质量报告和拟定 diff，用户确认后再改，不直接 Edit。
- 外部依据未核实的，标注「未复核」，不作硬性规则的依据。
- 用户中断或拒绝某个工具调用后，不原样重试。

## 6. `state.json` 约定

- `chapters[].status` 取值：`not_started` / `outlined` / `drafting` / `drafted` / `reviewed` / `final`。
- 章节确定后补入 `chapters`；未确定前保持空数组，并在 `open_questions` 记录。
- 只记状态与指针，不复制 CLAUDE.md 或 entry 中的内容。
- `reference_papers[]` 每项：`alias`（用户的称呼）、`path`、`degree`、`author`、`title`，均为字符串。

## 7. `decisions.tsv` 约定

- 制表符分隔，append-only，列：`date`、`decision`、`rationale`、`evidence`。
- `evidence` 写文件路径、entry 编号或 URL，不贴正文。

## 8. 外部参考（已核实）

- mattpocock/skills，`perfect-docs`：「A fact lives in exactly one home.」，对应第 2 节。
- mattpocock/skills，`handoff`：「Do not duplicate content already captured in other artifacts」，对应状态文件只留指针。
- denismrvoljak/claude-scholar：`docs/facts.md`（单一事实源）、`.claude/rules/writing.md`（可累积的写作规则）。注意它不是 Galaxy-Dawn/claude-scholar。
- Anthropic「effective harnesses for long-running agents」：JSON 状态清单、会话末提交并更新进度等做法，整页取回失败，未复核。
