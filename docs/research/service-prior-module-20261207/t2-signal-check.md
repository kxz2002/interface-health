# T2 信号检查 S3 / S4 与冻结邻居文件

日期：2026-12-07　分支：`exp/prior-module-ideas`（HEAD 4286509，脚本与测试未提交）　数据：selected17。
全部数字来自 `t2_summary.json`（同目录），由 `scripts/service_prior_module_signal.py` 一次运行产出。

## 0. 范围与输入

- 只读 fit Normal（4 个 Case，10148 窗）与校准 Normal（`Normal_20261018T035358Z_4496c85fde8e4f6e`，2853 窗）。未读评价 Normal、故障 Case、任何标签，未计算任何检测指标。
- 邻居估计：`outputs/service/preparation-exploratory-20261020-task4/tt/eligibility_masks.parquet`（sha256 见 `t2_summary.json:inputs.masks_sha256`），按 `fit_ids.json` 过滤。8 态模式 = resource*4 + execution*2 + log，与 `availability_pattern_restore_check.py`（0 不一致）同一口径。
- A0 checkpoint：`outputs/service/temporal-multiseed-a7e7794-gru-seed{1,2,42}-20261023-a/run/model.pt`；三 seed 的 fit_ids 与校准 id 集合一致（脚本断言）。
- S3 读取的 prepared：`/tmp/prior-module-prepared-20261022-a/`（gpu-b `model-task9-prepared-20261022-a` 的只读 rsync，仅 manifest.json / status.json / data/），manifest SHA256 `249d25c188dfa67e28a26fd6561f66f4e372f1bcf06bfb91d9e93da9480a8d41`（与 T1 记录一致）。该副本不含 `run/`，所以 `check_run` 过不了；脚本改用 `read_prepared_copy`，对 manifest 中全部 `data/` 产物做大小与 SHA256 校验，其余逻辑与 `read_prepared` 相同。manifest 里缺失的 `run/provenance.json`、`run/config.json` 记入 `t2_summary.json:s3.artifacts_absent_from_copy`。
- S3 用 CPU 重放 A0 权重。与存储的（gpu-b CUDA）校准 `value_loss` 的最大绝对差为 7.1e-4 / 5.9e-4 / 5.3e-4（seed 1 / 2 / 42），符合 CLAUDE.md 所记「CPU 与 CUDA 的 GRU 重放不逐值一致」。逐维残差之和与 `score_temporal` 的 value_loss 在 rtol 1e-6 内一致（脚本断言）。

## 1. 共同窗口门槛（≥ 200）核对

| 项 | 值 |
|---|---|
| 服务数 | 25 |
| 服务对中共同 fit 窗口最小值 / 中位数 | 280 / 424 |
| 低于 200 的服务对数 | 0 |
| 每个目标的合格候选数最小值 | 24（即除自身外全部） |
| 入选的 top 邻居中最小共同窗口 / 随机邻居中最小共同窗口 | 284 / 281 |

门槛对所有目标都不构成约束，没有候选被排除，没有目标邻居不足 3 个，门槛未降低。共同窗口 = 两服务在同一 (Case, 窗起点) 上都有 fit 窗；最小的 280 来自窗数最少的服务（preserve-other 等）。

## 2. 冻结邻居文件

| 文件 | SHA256 |
|---|---|
| `configs/service/gpg_neighbors_top_v1.json` | `dacb40368e4d4cbfd21961e28ba527a4ce03e0a7647845abd0c0f744b26c8fd8` |
| `configs/service/gpg_neighbors_random_v1.json` | `dd28dabebbe2f51eab91d3edb8fcd0d568f412834fde49aa8769dc062fdb0b00` |

- top：互信息降序，并列按服务 ID 字典序（互信息先取 12 位小数再比较），排除自身，m=3。
- random：固定 seed 0；每个目标用 `default_rng([0, crc32(目标 ID)])` 在合格候选中无放回抽 3 个，结果不依赖传入目标的范围与顺序。
- 两文件同时写入 fit_ids 的数量与 SHA256 摘要、fit Case 列表、每个邻居的共同窗口数（top 另含互信息）。脚本重跑只允许产出逐字节相同的内容，否则报错；脚本第二次运行时两个 SHA256 与第一次相同。
- 例：`ts-order-service` 的 top 邻居 = seat（MI 0.112）、assurance（0.017）、price（0.013）。前三名互信息差距很大的目标不多，多数目标的第 2、3 名互信息很小（见文件 `details`）。

## 3. S4（GPG 动机）：校准 Normal 上的模式对数损失

模型：逐服务 8 态 Laplace 先验 P(模式 | 服务)；「+邻居」= 在每个（服务，邻居上下文）内，用强度 κ=8 向该先验收缩的条件分布，未见过的上下文退化为先验。度量 = 每窗 −log P(真实模式) 的均值，差值 = 先验损失 − 邻居损失（正 = 邻居有帮助）。95% CI 为按时间块（10 窗 = 150 s，共 12 块）的 bootstrap，2000 次，seed 0。主口径预先定为 `history/full`（上一窗、邻居 8 态+缺失，对应 spec 的 GPG-h），其余三种为敏感性。

| 口径 | 校准 Normal 差值 [95% CI] | fit 内（同样本拟合） | fit 留一 Case | 校准窗中未见上下文占比 |
|---|---|---|---|---|
| history/full（主） | +0.0091 [+0.0037, +0.0158] | +0.0286 | +0.0093 | 0.072 |
| history/coarse | +0.0116 [+0.0073, +0.0173] | +0.0238 | +0.0109 | 0.0 |
| same_window/full | +0.0029 [−0.0078, +0.0160] | +0.0378 | +0.0203 | 0.077 |
| same_window/coarse | +0.0057 [−0.0044, +0.0169] | +0.0319 | +0.0225 | 0.0 |

先验自身的校准损失为 0.4295 nats/窗，所以主口径的改善约 2%。

- fit 内差距：fit 内（同样本拟合）差值 +0.0286 对校准 +0.0091，大约 3 倍，说明邻居条件分布在 fit 上有过拟合；留一 Case 的 +0.0093 与校准值接近，可视为真实的跨 Case 增益。
- 随机邻居对照（用 `gpg_neighbors_random_v1.json` 同样跑一遍）：history/full 校准差值 +0.0089 [+0.0059, +0.0118]，history/coarse +0.0116 [+0.0089, +0.0142]，留一 Case +0.0078 / +0.0086。与 top 邻居几乎相同。
- 逐服务（history/full）：差值为正最大的是 seat（+0.062）、auth（+0.024）；为负的有 assurance（−0.026）、travel2（−0.011）、contacts（−0.004）。
- 结论：邻居可用性在校准 Normal 上对模式预测有小而稳定的正增益（主口径 CI 不含 0，同窗口径 CI 含 0），但幅度小（约 2%），且被选出的 top 邻居并不比随机邻居更有信息。所以 S4 支持「邻居可用性含一点信息」，不支持「选对邻居」这一层；C1 对 C3 的比较预期很难拉开。按用户决定仍训练，C1 在报告中标注「S4 信号弱，且 top 与随机无差异」。「无动机支持」是否适用留主会话判断：增益的 CI 不含 0，但 top 对 random 无优势。

## 4. S3（GAF 动机）：残差是否随当前窗观测模式变化

方法：A0（三个 seed 各自的 checkpoint）在校准 Normal 上，逐维平方残差（仅已观测维）及窗级 `value_loss`，按「当前窗观测模式」（8 态，2853 窗中出现 2/3/4/5/6/7 态，计数 59/333/588/2/270/1601）分组。统计量 = 各组「去服务均值后的均值偏差」的加权平方和；置换仅在服务内打乱模式标签（2000 次，seed 0，p = (1+超过次数)/(1+2000)），这样服务间尺度差异和模式构成差异不会冒充模式效应。样本不足 30 的组不参与（模式 5 只有 2 窗，被跳过）。每个 seed 对 13 个检验（窗级 + 12 维）做 Holm 校正。η² = 组间平方和 / 总平方和，是效应量。

| 检验 | 三 seed 的 p（Holm） | η² |
|---|---|---|
| 窗级 value_loss | 0.0080 (0.096) / 0.0165 (0.18) / 0.0075 (0.083) | 0.0039–0.0049 |
| cpu_cores 残差 | 0.0005 (0.0065) ×3 | 0.0018–0.0020 |
| process_count 残差 | 0.0275 (0.30) / 0.0015 (0.018) / 0.0005 (0.0065) | 0.0008–0.0063 |
| error_rate 残差 | 0.0465 / 0.1489 / 0.0235（Holm 均 > 0.2） | 0.0020–0.0054 |
| 其余 9 维 | p 0.12–0.83，Holm 均不显著 | ≤ 0.0018 |

（p 值逐 seed 逐项见 `t2_summary.json:s3.seeds.<seed>.tests`。）

- 稳定出现的只有 cpu_cores：三个 seed 的 Holm p 均为 0.0065。方向一致：模式 4（仅资源可用）与模式 6 的残差低于该服务均值（−0.032、−0.090 左右），模式 7（全可用）略高（+0.027）。
- 窗级 value_loss 的未校正 p 在 0.0075–0.0165，Holm 后 0.083–0.18，三个 seed 均未过 0.05。
- 所有效应量都很小：η² 最大 0.0063（process_count，seed 42），窗级 0.4%–0.5%。也就是说，观测模式只解释了校准 Normal 残差方差的千分之几到半个百分点。
- 注意窗级 value_loss 是对「已观测维」取平均，模式不同则平均的维度集合不同，窗级检验里包含这一构成效应；逐维检验没有这个问题，所以以逐维检验为准。
- 结论：S3 有统计上可检出、但量级很小的信号，主要在 cpu_cores 一维，且三个 seed 一致；窗级信号不稳健。作为 H-G 动机是「弱」，不是「无」。是否标「无动机支持」留主会话。

## 5. 复现

```bash
PYTHONPATH="$PWD" conda run -n interface python scripts/service_prior_module_signal.py \
  --prepared /tmp/prior-module-prepared-20261022-a        # 已存在的邻居文件会被逐字节校验，summary 已存在则拒绝覆盖
PYTHONPATH="$PWD" conda run -n interface python -m pytest tests/test_service_prior_module_signal.py -q   # 25 passed
```

## 6. 与 spec 的偏差

无（冻结超参、邻居规则、门槛均未改动）。spec §8 未规定的细节由本脚本补充，均写在上文且未参考任何 E1 结果：S4 的 κ=8、时间块 10 窗、主口径 history/full 及三个敏感性口径；S3 的统计量、服务内置换、最小组 30 窗、Holm 家族；S3 用 `read_prepared_copy` 绕过缺 `run/` 的 `check_run`，同时校验 data/ 全部产物哈希。
