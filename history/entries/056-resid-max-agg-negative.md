# 056 · 固定 max 聚合（M1）：补回 CPU / DISKIO 漏报，但整体与其他 Case 大面积退步，未过门 G_M

- **日期**: 2026-12-13
- **PR**: #50（分支 `exp/service-resid-max-20261212`，自 `exp/service-resid-q90-20261210`，base 暂为该分支，#49 合并后改到 master）· **Commit**: `05be77b`…`d3f4f29` + 本文档
- **类型**: Experiment / Test / Docs
- **影响域**: Service 先验 GRU、`src/service/modeling/resid_q90.py`（`max_excess_from_bounds`、`score_m1`、`_excess_matrix`）、`scripts/service_resid_q90_max.py`、`tests/test_service_resid_q90_max*.py`、`docs/research/service-resid-q90-20261210/`

## 做了什么

接 055 的线索（B1 的 12 字段平均稀释了 preserve 正窗在 `cpu_cores` 上的信号），按外部评估的建议只做一个冻结的小实验：**把 B1 的“观测字段超出量平均”换成“取最大”（k = 1），其余完全不变。** 判据、红线与失败后的分支都在看结果前写进 `max-agg-prereg.md` 并提交（05be77b）。

- 不训练、不重跑 A0，只读 B 臂三个 seed 的缓存重新评分。参照（fit Normal 上服务×字段 q90、n < 32 收缩、恒定字段下限）、可用性项、观测掩码、样本 ID 都与 B1 相同。
- 先测后写：`max_excess_from_bounds` 与 `score_m1` 的 15 个测试，再写脚本与 31 个测试（d3f4f29）。脚本先用同一缓存重算 A0 与 B1 并与已发布产物逐项核对，不一致即失败、不出 M1 结论；三个 seed 都通过。
- 在 gpu-b 的 `resid-d3f4f29` 上一次运行，没有重跑。

结论：**门 G_M 不通过**（失败：相对 A0 红线、相对 B1 红线、其他 Case 守护）。M1 把 CPU / DISKIO preserve 的 q99 召回从 B1 的 0.47 / 0.11 拉到 0.87 / 0.93（三 seed 都严格高于 A0 与 B1），误报也没超限；但整体 AP 0.8072 对 B1 0.9193（降 0.112），AUROC 0.9706 对 0.9912，HTTPABORT 召回从 1.0 掉到 0.0，TRANSACTION 从 0.998 掉到 0.498。三个 seed 方向一致。按预登记：在现有 v3 上失败，结束残差评分路线，转向跨模态预测。

完整判定与诊断见 `max-results.md`，运行记录见 `run-log.md` 末节。

## 关键决策（不在 commit 里）

- **k 固定为 1，结果出来后没有补 top-2、top-3，也没有排除字段或改阈值。** 这些在预登记里明令禁止；做了就是对已看过标签的测试集事后择优。
- **一致性检查先于 M1。** M1 与 B1 共用同一份参照与 bounds，若 B1 复算不一致，M1 的差异就无法归因于聚合方式，所以脚本在不一致时直接失败。
- **“失败”按预登记含全部 Case 的判据下结论，不因 preserve 上升而改判。** 预登记里已写明“只有召回上涨但 AP、AUROC 或误报越线”按不通过处理，这次正是这一情形。
- **失败原因只给机制解读，不当已验证结论。** max 同时放大 `cpu_cores` 的真信号与 Normal 上的偶发大偏离，q99 阈值被抬到 B1 的 3.3 倍，可用性项在最高 1% 窗分数里的占比从约 0.3 掉到约 0.02；HTTPABORT 的丢失是否同因没有单独分析。

## 坑 / 已知问题

- **阈值被偶发大偏离抬高。** calibration Normal 超过 M1 阈值的窗里，`cpu_cores` 占 9 个，计数字段（`observation_count`、`event_count`）与恒定字段（`matched_template_count`）合计占约 0.34–0.41。预登记的“恒定字段可能主导 max”只部分成立：没有主导，但占了近三分之一。
- **max 的报警对观测字段数有新的偏向。** B1 的 Normal 报警集中在字段缺失的窗（n_obs < 12），M1 反过来集中在字段齐全的窗（n_obs = 12），报警率约 1.1%–1.4% 对 0.5%–0.8%。以后任何 max 类聚合都要先看这个分组，而不是只看整体误报数。
- **误报数下降不是优点。** M1 的 test Normal 误报窗 23 / 28 / 25 少于 B1，是阈值被抬高后整体少报，同时 q99 召回降了约 0.20；M1 与 B1 的误报窗交集只有 12–16 个。
- **KILLPOD_gateway 只有 1 个正窗。** 它的 0.667 召回降幅只代表丢了这一个窗，不要拿它当稳定结论；守护判定里它与 NETLOSS（降幅 0.108，刚越线）都按预登记算法计入，但 HTTPABORT 与 TRANSACTION 独立触发守护。
- **这次运行没有独立 subagent 审计。** 只有脚本内置的 B 臂复现检查与单元测试；结果文档的数字由 json 直接读出并复核过，没有第二个读者。
- **本机没有 `fd`**（见 055）；gpu-b 部署仍用 git bundle，不依赖远端 `git fetch`。

## 遗留 TODO

1. **所有结论都是探索性。** 测试集已多轮查看，负例只来自 1 个 Normal Case，三个 seed 共用同一批窗口，校准集是否来自独立 Normal 运行未核实（`max-agg-prereg.md` §5）。
2. **残差评分路线按预登记结束，下一步是跨模态预测的 brainstorming。** 不在 M1 上继续调参，也不据此改 B1 的定位：A0 仍是主模型，B1 仍是评分对照（055）。
3. **选择器（按 Case 或按字段挑权重）不是 M1 的延续。** 能否同时保住 HTTPABORT 与 CPU / DISKIO 是另一个假设；按预登记它需要新的独立批次，建议规模为 2 次新 Normal、2 次独立 CPU 注入、2 次独立 DISKIO 注入，另加一类 A0 擅长的故障做退化检查。
4. **`observation_count` / `event_count` 的参照偏低仍未修**（055 TODO 3），也没有在 M1 上测；它与 max 聚合是两个独立假设，没有合并做。
5. **“增益来自静态 q90 评分规则”的表述已软化，B1 三处改动仍未拆开。** 外部评估指出相减参照、截零、服务级对全局参照没有分离。055、`d-results.md`、`external-review-summary.md` 与 PR #49 正文已改为“分位数网络在静态参照之上没有可测的额外增益”，不再归因到评分规则（16b55f2）；要真正回答增益来自哪一处，仍需分别对照（055 TODO 7）。
