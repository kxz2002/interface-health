# 052 · 原型记忆瓶颈 D4 前提检验与分支收尾

- **日期**: 2026-12-07
- **PR**: #45 · **Commit**: `468fdc1`
- **类型**: Experiment / Docs / Test
- **影响域**: Service 先验 GRU、`scripts/service_protomem_d4.py`、`tests/test_service_protomem_d4.py`、`docs/research/service-prototype-memory-20261206/`

## 做了什么

为「先验 GRU + Normal 原型记忆瓶颈」假设跑了 spec §6.1 的 D4 前提检验（只读，不训练），并把分支收尾：提交 spec / plan / T1 可行性核实、D4 脚本与测试、D4 摘要与日志、探索性分解脚本和结论文档。不实现记忆模块，不跑 A0–A4。详细数字见[结论文档](../../docs/research/service-prototype-memory-20261206/d4-conclusion.md)。

## 关键决策（不在 commit 里）

- **冻结规则判定与实际决定分开写。** 冻结规则下 H0 成立（差值 +0.129，CI [0.019, 0.360]）；但事后分解显示差值主要来自 3 个 KILLPOD case 的构成，去掉后 +0.036，同 case 内加权 +0.028。因此选择停止，而不是按 §6.5 形式上继续。这个停止是判断，不是自动闸门，文档里如实写成「判断」。
- **不事后改规则去换更干净的判定。** E1 已被反复查看。否定了「把 KILLPOD 排除后重新定义 H0」的做法；要检验机制，必须在看新数据之前预登记按 case 分层的规则。
- **第一次运行失败后修脚本不算调参。** 失败发生在输出任何结果之前，所以先写失败测试、再修，规则和参数都没动，正式结果只跑一次。
- **新方向另拉分支，不在本分支重写 spec。** 新方向（单独的先验处理模块，再与数值输入一起进 GRU）假设不同，混在一起会让负结果和新实验的记录互相污染。本分支的 spec 一直是草稿、未冻结，原样保留。
- **D4 产物放进 `docs/research/`，不放 `outputs/`。** `outputs/` 被 `.gitignore` 忽略，放进去无法随 PR 提交。
- **探索性分解脚本落盘。** 数字进 entry 之前必须有可复现路径，分解脚本放在 spec 同目录，可从 `d4_summary.json` 复现。

## 坑 / 已知问题

- **`scores.parquet` 可能含 report 主集之外的 case。** 触发条件：三个 seed 的 scores 都比 report 主集多 `Lv_D_cachelimit_…`，它没有 bounds。先对全部 scores 算 context 计数会 `KeyError`；放宽 bounds 又会让冻结规则之外的 case 悄悄进入分析。规避：先筛出主集 positives 再算 c。副作用是重复键检查只覆盖 positives 窗，`context_keys` 的重复键检查已在 `load_context_keys` 里做过。
- **KILLPOD 的 c 恒为 0。** 注入窗口只有十几毫秒，只出现在低组，且漏报为 0。任何按 c 分组比漏报率的分析都会被它们拉出虚假差值；分析时必须同时看同 case 内差值。
- **三个 seed 不是独立证据。** 三个 seed 使用同一批 case 和同一批窗口，真正独立的单位只有 10 个异常 case。
- **D4 输入的 run 目录不进仓库。** 运行时放在 `/tmp/d4/runs/`，复核时用 summary 里的 sha256 对输入。

## 遗留 TODO

1. 查清 `scores.parquet` 里为什么多出 `Lv_D_cachelimit_…`。新方向复用同一批数据，需要先弄清它是否属于评价集。
2. 查清 `prepared_frame_007` 与 `_010` 的 sha 和字节数为什么完全相同（`5d4b6be6…`）。D4 没有用到，但这是数据登记问题。
3. 新方向（先验处理模块）另拉分支，先预登记按 case 分层的规则和前提检验：直接拼接时先验特征是否真的被用上。本条消化本分支「动机站不住」的结论，不重启原型记忆瓶颈。
