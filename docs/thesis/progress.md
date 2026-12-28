# 论文进度

新记录追加在最上方。章节状态以 `state.json` 为准，这里只写叙述。

## 2026-12-28

做了：
- 三篇范例论文移入 `docs/thesis/reference-theses/`，重命名，并按用户称呼定别名：风电、本体、完整性（对应表在 `state.json` 的 `reference_papers`）。
- 该目录加入 `.gitignore`，不入库，文件只存在于本地。
- `AGREEMENT.md` 补充别名解释规则和本地文件说明。

没做：
- 尚未读范例正文，没有结构分析。
- 上一次提交 `25a8a50` 的信息格式不符合 CLAUDE.md 要求的 `[Docs]: ...`，是否修改待用户决定。

下一步：
- 读三篇范例的结构，出结构分析并落盘到 `docs/thesis/`。
- 与用户逐条核对原则，结论写入 `decisions.tsv`。
- 起草章节大纲，填入 `chapters`。

交接：本条之后用户更换模型读范例。以本文件、`state.json`、`AGREEMENT.md` 为准，不依赖之前的对话记忆。

## 2026-12-26

做了：
- 调研 mattpocock/skills、cursor/plugins pstack、claude-scholar 等的协作做法。
- 定下三项：规范放仓库专文件 `docs/thesis/AGREEMENT.md`；状态用 `state.json` + `progress.md`；决策日志用轻量 `decisions.tsv`。
- 创建上述四个文件。
- 在 `CLAUDE.md` 和 `AGENTS.md` 各加一行指向 `AGREEMENT.md` 的指针（用户确认后应用，diff 已核对，只多这一行）。

没做：
- Anthropic 长任务 harness 文章未能整页复核（网关 500，后一次调用被用户中断），未作为规范依据。

下一步：
- 选定范例论文，读其结构。
- 起草章节大纲。
