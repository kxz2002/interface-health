# D4 诊断结论与分支收尾（原型记忆瓶颈）

日期：2026-12-07 · 分支：`exp/prototype-memory` · 关联：[spec §6.1](spec.md)、[history 052](../../../history/entries/052-prototype-memory-d4-gate.md)

## 结论

1. **冻结规则判定：H0 成立。** 高 context 组（c≥2）与低 context 组（c≤1）的漏报率差值为 +0.129，case-block bootstrap 95% CI 为 [0.019, 0.360]，下界大于 0。
2. **差值主要来自 case 构成，不是 context 窗口数。** 看过结果之后做的探索性分解显示：去掉 3 个 KILLPOD case 后差值降到 +0.036；同 case 内加权差值只有 +0.028。H0 只是形式上通过，机制前提没有得到实质支持。
3. **决定：不实现原型记忆模块，不跑 A0–A4 训练，分支收尾。** 这个停止不是 spec §6.5 的自动闸门（H0 形式上成立），而是基于探索性分解和用户决定做出的判断。spec 状态一直是「草稿，待用户确认后冻结」，没有被冻结，所以没有违反冻结后的约束；spec 与 plan 原样保留，不再修改。

## D4 做了什么

D4 是只读诊断，不训练。用基线先验 GRU（A0）三个 seed 的现有逐窗分数，在 E1 上按 `inject_start_ms` 对齐，统计 q99 阈值下漏报的正窗，按「上下文 4 个窗口里处于注入期的窗数 c∈{0..4}」分组，比较漏报率。

| 项目 | 冻结值 |
|---|---|
| 高组 / 低组 | c≥2 / c≤1 |
| 差值 | 高组漏报率 − 低组漏报率，对 seed 取均值 |
| 阈值 | 每个 run 自己的外层 Normal 校准集 q99，严格大于才报警 |
| 置信区间 | 以 case 为单位重采样 2000 次，percentile 2.5 / 97.5，boot_seed=0 |
| H0 成立条件 | 差值 > 0 且 CI 下界 > 0 |
| 窗口 | 15000 ms，上下文 4 窗 |

输入来自 `a7e7794` 提交产出的三个 GRU run（seed 1 / 2 / 42，run ID 与 scores / report / thresholds 的 sha256 见 [d4_summary.json](d4_summary.json)），`splits.parquet` 的 sha256 为 `f85078e90f9ff11d329988b67b819c38c97a7d732b84f5ff8114a9354e0f31ca`。每个 seed 有 445 个 positive 窗，另有 2853 个校准窗。

## 冻结规则的结果

| 指标 | 值 |
|---|---|
| 高组漏报率（seed 均值） | 0.486 |
| 低组漏报率（seed 均值） | 0.356 |
| 差值 | +0.129 |
| 95% CI | [0.019, 0.360] |
| 有效抽样 | 2000 / 2000，丢弃 0 |

| seed | 高组 n / 漏报率 | 低组 n / 漏报率 | 差值 |
|---|---|---|---|
| 1 | 416 / 0.442 | 29 / 0.345 | +0.097 |
| 2 | 416 / 0.498 | 29 / 0.379 | +0.118 |
| 42 | 416 / 0.517 | 29 / 0.345 | +0.172 |

三个 seed 用的是同一批 case，方向一致不等于三次独立重复。c 基本饱和：每个 seed 的 445 个 positive 里 392 个是 c=4。

## 探索性分解（看过结果之后做，无 CI）

由 [d4_decomposition.py](d4_decomposition.py) 从 `d4_summary.json` 计算，不重跑、不写回。

| 口径 | 差值 |
|---|---|
| 冻结规则（全部 case） | +0.129 |
| 去掉 3 个 KILLPOD | +0.036 |
| 同 case 内加权差值（权重 n_high·n_low/(n_high+n_low)） | +0.028 |
| 逐个去掉一个 case | +0.088 ~ +0.212 |

各 case 漏报窗数 / 窗数（三个 seed 求和）：

| case 类型 | 高组 | 低组 |
|---|---|---|
| CONNECTION_POOL | 332 / 333 | 18 / 18 |
| DNSFAIL | 111 / 111 | 6 / 6 |
| DISKIO | 97 / 108 | 4 / 6 |
| CPU | 64 / 111 | 3 / 6 |
| TRANSACTION | 2 / 390 | 0 / 24 |
| NETLOSS | 0 / 96 | 0 / 6 |
| HTTPABORT | 0 / 99 | 0 / 3 |
| KILLPOD（gateway / order / preserve） | 无 | 0 / 3、0 / 9、0 / 6 |

- **漏报由 case 类型决定。** 一个 case 要么几乎全漏，要么几乎全中，同 case 内高低两组差别很小。
- **KILLPOD 是主因。** 三个 KILLPOD case 的注入窗口只有十几毫秒，c 恒为 0，只出现在低组且漏报为 0。它们占低组 87 个窗口里的 18 个（三 seed 求和），把低组漏报率拉低，差值被抬高。
- **DISKIO（+0.231）和 CPU（+0.077）的梯度证据很弱。** 它们的低组三 seed 求和只有 6 个窗口，三个 seed 是同一批窗口，实际只有 2 个独立窗口。
- **逐个去掉一个 case 差值仍为正**，是因为 KILLPOD 有三个，单独去掉一个影响不大。

这些分解是事后检查，只能解释 D4，不能替代冻结规则的判定。E1 已被多轮查看，H0 本来就只当动机证据。

## 执行记录

- 第一次正式运行在输出任何结果之前就报 `KeyError`：三个 seed 的 `scores.parquet` 都比 report 主集多一个 case（`Lv_D_cachelimit_…`），它没有 bounds，`bounds[case]` 失败。
- 修复前先写了一个复现该错误的失败测试（`test_positives_frame_ignores_scored_cases_outside_report_main_set`），再把「筛出主集 positives」挪到计算 c 之前。`tests/test_service_protomem_d4.py` 全部 26 条通过。
- 第一次运行没有产出任何可用结果，所以重跑不算看过结果再改规则；规则、参数、阈值都没动，正式结果只跑了一次。
- 重跑命令：

```
python scripts/service_protomem_d4.py \
  --run 1=/tmp/d4/runs/temporal-multiseed-a7e7794-gru-seed1-20261023-a \
  --run 2=/tmp/d4/runs/temporal-multiseed-a7e7794-gru-seed2-20261023-a \
  --run 42=/tmp/d4/runs/temporal-multiseed-a7e7794-gru-seed42-20261023-a \
  --data-root data/tt_service_20261017_004546 \
  --splits outputs/service/tt-labels-a-v2-20261020-final/labels/splits.parquet \
  --splits-sha256 f85078e90f9ff11d329988b67b819c38c97a7d732b84f5ff8114a9354e0f31ca \
  --output d4_summary.json
```

- 三个 run 目录在运行时放在 `/tmp/d4/runs/`，不进仓库；用 summary 里的 `scores_sha256` / `report_sha256` / `thresholds_sha256` 核对输入。

## 未解决

- `scores.parquet` 里为什么多出 `Lv_D_cachelimit_…` 没有查。现在的修法只是把它排除在分析之外。
- `prepared_frame_007` 与 `_010` 的 sha 和字节数完全相同（`5d4b6be6…`），为什么重复登记没有查。D4 没有用到这两个文件。
- 新方向会复用同一批数据，这两件事最好在新方向的 spec 开始前查清，或至少记成 issue。

## 后续方向（用户提出，本 PR 不做）

从「先验」入手。现在是把先验知识直接作为输入特征拼进输入数据；后续考虑单独加一个模型或模块来处理先验知识，再和传统数值输入一起送进 GRU，看是否比直接拼接有更好的提升。

- 这条方向另拉新分支处理，不在本分支继续。新分支的假设、预登记规则、闸门和对照臂都要重写。
- 建议新 spec 里先做前提检验：看直接拼接时先验特征是否真的被模型用上，再决定要不要做新模块。这是建议，不是已确定的计划。
- 要检验 context 机制，需在看新数据之前预先登记按 case 分层的规则；不能为了得到更干净的判定而事后改本次规则。
