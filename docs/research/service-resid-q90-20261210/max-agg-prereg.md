# 预登记（冻结于运行前）：B1 的字段聚合由 mean 改为 max（H1，k=1）

分支：`exp/service-resid-max-20261212`，自 `exp/service-resid-q90-20261210`（PR #49，503fb87）。
来源：`clue-b-arm.md` 的 H1 与外部评估的下一步建议。
措辞纪律沿用 `spec.md`：测试集已多轮查看、负例只有 1 个 Normal Case、三个 seed 共用同一批窗口，所以结论写作“在本协议下、探索性”，不写“有效”“显著”“泛化”。

## 0. 这个实验是什么，不是什么

- 是：一个只要给出一个结论的小实验。**固定的 max 聚合能否补回 B1 在 CPU / DISKIO preserve 上的漏报，且不越红线。**
- 不是：独立验证。方向来自已经看过的两个故障 Case，现有 v3 只能决定“值不值得继续”。
- 不训练任何模型，不重跑 A0，不改参照。只对 B 臂已存的缓存重新评分。

## 1. 冻结的唯一改动

B1 的分数：score = Σ_k e_k / max(n_obs, 1) + availability_loss，其中 e_k = max(0, r_k − q90_{s,k})，只在观测位上取值。

M1 的分数：score = max_k e_k + availability_loss。

- k 固定为 1，不并跑 top-2、top-3，不做事后择优。
- 没有任何观测位的窗，max 取 0。
- 可用性项、q90 参照（fit Normal 上的服务×字段 q90、n<32 收缩、恒定字段下限）、掩码、空观测处理、sample ID，全部与 B1 完全相同。
- 不排除任何字段，包括恒定字段（`process_count`、`error_rate`、`unmatched_count`、`matched_template_count`）。不修 `observation_count`、`event_count` 的参照偏低，那是另一个假设。

## 2. 臂、数据与阈值

| 臂 | 分数 |
|---|---|
| A0 | 缓存中的 `a0_score` |
| B1 | 沿用，用同一缓存重算，必须与已发布结果逐项一致，否则整轮失败 |
| M1 | 见 §1 |

- 缓存：B 臂 `resid-q90-seed{1,2,42}-20261210-a/run/cache.npz`，A0 checkpoint 与上一轮相同。
- 评估集：v3 `main_test`，3141 窗 = 289 正 / 2852 负，沿用 `check_evaluation_counts`。
- 阈值：每臂用**自己的分数**在 calibration Normal 窗上取 q99，不共用数值阈值。
- 标签只用于算指标，不进入参照、阈值或任何选择。
- 043 误差校准不在本轮重算：没有在同一 A0 checkpoint 上忠实复算它的现成产物。历史表保留，不据此排名。

## 3. 判据（运行前冻结）

**门 G_M** 由三部分同时满足才通过。所有比较都是同 seed 配对。

**(1) 相对 A0**，与 `spec.md` §4 路径 Q 相同：
1. CPU_preserve 与 DISKIO_preserve 的 q99 召回，三个 seed 都严格高于同 seed 的 A0。
2. 每个 seed 的 q99 误报 ≤ 同 seed A0 的 1.25 倍。
3. 红线：整体 AP 均值降幅 ≤ 0.01，AUROC 均值降幅 ≤ 0.003，且没有任何 seed 的 AP 降幅 > 0.02。

**(2) 相对 B1**（补回的是 B1 的漏报，不是 A0 的）：
1. CPU_preserve 与 DISKIO_preserve 的 q99 召回，三个 seed 都严格高于同 seed 的 B1。
2. 红线：整体 AP 均值降幅 ≤ 0.01，AUROC 均值降幅 ≤ 0.003，且没有任何 seed 的 AP 降幅 > 0.02。

**(3) 其他 Case 的守护**：除上述两个 Case 外，任一 Case 的三 seed 平均 q99 召回比 B1 低超过 0.10（绝对值），则不通过。TRANSACTION、HTTPABORT 在报告里单独列出，不另设更严的线。

红线容差与 0.10 的守护线由我设定，冻结后不再改。

**结局与写法（预登记）：**
- 全部满足：在本协议、探索性下，固定 max 聚合补回了 preserve 的漏报且没有越红线。允许起草“字段证据选择器”的预登记，但选择器必须同时赢过固定 mean 和固定 max，并且验证需要新的独立批次。这里不命名任何东西。
- 任一条不满足：在现有 v3 上失败。结束残差评分路线，转向跨模态预测的 brainstorming。报告里写明是哪一条不满足。
- 只有召回上涨但 AP、AUROC 或误报越线：不替换 B1，按“任一条不满足”处理。

不允许：看到结果后改 k、改聚合方式、排除字段、改阈值或红线、挑 seed、追加臂。

## 4. 预登记诊断（不计入判据）

1. **按有效字段数分组的 Normal q99 报警率**：B1 按 n_obs 求平均，M1 的 max 会让观测字段多的窗有更多机会出现大值。冻结分组为 n_obs = 12 与 n_obs < 12 两组，另附按 n_obs 取值的完整表。报告 calibration Normal 与 test Normal 两处。
2. **尾部窗口的最大字段**：calibration Normal 超过 M1 阈值的窗、test Normal 的 M1 误报窗，以及 CPU / DISKIO preserve 正窗，分别统计取到最大值的字段分布。特别关注恒定字段与 `observation_count`、`event_count` 的占比。
3. **逐 Case 的新检出与丢失窗**：M1 相对 B1、M1 相对 A0，每个 Case 列出新检出与丢掉的窗数，窗 ID 写入 json。
4. **可用性项占比**：max 的量级比 mean 大，可用性项在 M1 分数里的相对权重变小。报告 calibration Normal 最高 1% 的窗里可用性项占分数的比例，B1 与 M1 并列。
5. **误报重叠**：M1 与 B1、A0 的 test Normal 误报窗的交集与差集。

## 5. 已知风险（预登记，不改变判据）

- **恒定字段可能主导 max。** calibration Normal 里 `unmatched_count` 偏离 fit 恒定值的窗有 28 个，`matched_template_count` 有 8 个，约占 calibration 的 1%，正好落在 q99 附近；它们的参照只有 1e-4 的下限。mean 把这种偏离稀释到 6.4%–6.9%，max 不会。如果 M1 因此抬高阈值而失败，这是实验的结果，不是实验的缺陷；如何处理恒定字段属于下一个假设，需要另行预登记。
- **校准集的独立性未核实。** fit 与 calibration 的窗口不重叠（脚本强制检查 sample ID 不重复），但它们是否来自不同的 Normal 运行，本文没有核实。若来自同一次运行，阈值就不是在独立 Normal 运行上定的，这与外部评估建议的“独立 Normal 校准集”不一致。三臂用同一口径，所以配对比较仍然公平，但这条限制要写进结论。独立校准需要新采 Normal 数据，本轮做不了。
- **选择偏差。** 方向来自已经看过标签的两个 Case，单靠现有 v3 不能证明该规则可推广。

## 6. 执行与产物

- 先写单元测试，再写实现：`src/service/modeling/resid_q90.py` 加 `max_excess_from_bounds` 与 `score_m1`；测试放 `tests/test_service_resid_q90_max.py`，覆盖：只取观测位、无观测位返回 0、仅一个字段超出时 max 与 mean 的数量关系、观测位外的任意值不影响结果。
- 脚本：`scripts/service_resid_q90_max.py`，只读 B 臂缓存与标签；输出目录已存在则拒绝覆盖。
- 运行：在 gpu-b 的隔离 worktree 里，沿用 `run-log.md` 的 bundle 部署流程，核对 sha256，运行前 `git status --porcelain` 为空。
- 一致性检查：脚本先用同一缓存重算 B1 与 A0，与已发布的 B 臂产物（参照状态、阈值、逐 Case 表、`excess` 列）逐项核对；不一致则失败，不出 M1 的任何结论。
- 产物：`resid_q90_max.json`（汇总与诊断）入库，结果与判定写入 `max-results.md`，缓存与 checkpoint 不入库。

## 7. 局限

- 负例来自 1 个 Normal Case，三个 seed 共用同一批窗口，seed 间波动不代表数据层面的方差。
- 测试集已被多轮查看，不是盲测。
- 通过只说明值得进入盲测，不说明规则有效。盲测批次的建议规模（至少 2 次新 Normal、2 次独立 CPU 注入、2 次独立 DISKIO 注入，另加一类 A0 擅长的故障做退化检查）在通过之后再另行预登记。
