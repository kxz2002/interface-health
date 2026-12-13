# T1 事实核实（只读）

- 日期：2026-12-10；分支 exp/service-resid-q90-20261210（HEAD 9c8d71f）
- 范围：只读核对，未改源码，未训练。gpu-b 上只做了只读的 python 复现，没有写文件。
- 证据来源：本机源码、gpu-b 只读复现输出（SECTIONn / SEED 行，下文称“复现输出”）。
- 说明：本机源码的精确行号只有一部分记录在案（见各节）。没有行号的条目标“行号待补”，没有编造。

## 1. A0 checkpoint
- gpu-b 上 `~/Code/Repos/interface-health-runs/paf-7419d1e/outputs/service/paf-a0-seed{1,2,42}-20261209-a/run/model.pt` 三个都存在，`torch.load(weights_only=True)` 都能加载。
- 顶层键：`model_state / config / fit_ids / architecture_metadata / availability_prior`。
- **checkpoint 里没有单独的 `settings` 键**。plan 写的 `settings` 不存在。`restore_temporal_model` 会回退到 `config["training"]`（见勘误 E1）。
- `availability_prior` 的键：`schema_version, alpha, counts, fit_ids`（复现输出 SEED 行）。
- `config` 的完整键列表：本轮没有逐项记录，未核实（见未核实项）。
- `architecture_metadata.architecture == shared_gru`。
- 复现输出里的类名是 `TemporalPredictor`。

## 2. 复现 A0 分数
- 用 `restore_temporal_model` 恢复，用 `temporal_inputs(outer, 4, availability_prior=...)` 构造输入。
- 输入形状（复现输出 SECTION7）：
  - context (50575, 4, 28)
  - values (50575, 12)
  - observed (50575, 12) bool
  - availability (50575, 3)
  - prior_logits (50575, 3)
- 字段顺序：cpu_cores, memory_usage_ratio, process_count, observation_count, duration_mean_ms, duration_p95_ms, duration_max_ms, error_rate, event_count, matched_template_count, max_matched_fraction, unmatched_count。
- 复现结果，score 相对已存分数的 max|diff| 在 calibration（2853）和 test（10135）上、三个 seed 全部为 0.0。score 列为 `case_id, score, value_loss, availability_loss`。

| seed | 阈值（复现 = 已存） | AP | AUROC | q99 召回 | q99 误报 |
|---|---|---|---|---|---|
| 1 | 2.2452 | 0.9245 | 0.9915 | 0.8685 | 30 |
| 2 | 2.2280 | 0.9114 | 0.9900 | 0.7820 | 34 |
| 42 | 2.2261 | 0.8909 | 0.9874 | 0.7612 | 42 |

- 与 spec §2 引用的 t9_summary 数字（AP 0.9245/0.9114/0.8909；AUROC 0.9915/0.9900/0.9874；召回 0.8685/0.7820/0.7612；误报 30/34/42）在四位小数下一致，偏差 0。
- 此处未与 `t9_summary.json` 逐字节对比，只与 spec §2 转抄的数字比较（见未核实项）。
- CPU_preserve / DISKIO_preserve 的 q99 召回，与 spec §2 一致：
  - seed1：0.744 / 0.289
  - seed2：0.359 / 0.026
  - seed42：0.179 / 0.026
  - 正例数分别为 39 和 38。
- **隐状态取法**：`forward` 不返回隐状态。在 `model.recurrent` 上取 GRU 最终层隐状态（`hidden[-1]`，形状 (N, 32)），再过原模型的输出头，得到的预测与 `forward` 的输出 max|差| = 0.0（seed 1/2/42 各 512 窗核对）。
- 由隐状态重算 r_k，`r.sum/n_obs` 与 `value_loss` 的差 ≤ 4.8e-7，属 float32 舍入。
- 最小取法示意（**待 T3 按实际模块结构落地并再核对，本文不当作已验证代码**）：

```python
with torch.no_grad():
    _, h = model.recurrent(context_seq)   # 取最终隐状态
    hidden = h[-1]                        # (N, 32)
```

- 该示意中的输入张量名和 recurrent 的调用签名是我写的假设，没有对着源码逐行核对。
- 前面说的“数值等价”是复现脚本得到的，示意代码本身不是它。

## 3. 评估链路
- 本机 `evaluation.py` 里已记录的行号：
  - `QUANTILES = (0.95, 0.975, 0.99, 0.995)`：L13
  - `annotate_calibration`：L16
  - `calibrate(scores, expected_ids, quantiles)`：L48
  - `_classification`：L97
  - `_summary`：L119
  - `evaluate_run`：L185
- AP 和 AUROC 的口径：上一轮 `a0v5.py` 用 `read_prepared` 的标签配 `sklearn` 的 AP / AUROC。
- 复现输出里的 `thr` 等于已存阈值，是 calibration Normal 分数的 q99。
- q99 召回和误报来自 `_classification` 的阈值分类，`evaluate_run` 汇总。
- 逐 Case 召回：`evaluate_run` 的分组汇总（`_summary(grouped=True)`）。具体输出文件名未逐项核对。
- v3 的 289 正 / 2852 负：复现输出 SECTION3 里，主评估窗中正例 289、负例 2852，NaN 为 0。`score_ids` 的 test 集合是 10135 窗，包含 calibration 之外的评分窗。
- 289 正 / 2852 负的划分规则（label bundle 的具体逻辑）未追到源码，未核实。

## 4. fit / calibration 窗口
- 来源：`outer.lists.fit`、`outer.lists.calibration`（`SampleLists`，数据模块 L38 附近；`validate_sample_lists` L94）。
- 选取处：`fit = select(valid & splits.eq("fit") & normal)` L286；`calibration = select(valid & splits.eq("calibration") & normal)` L287。
- 复现输出 SECTION4：
  - 窗口数 fit 10148 / cal 2853 / main 3141。
  - fit 与 cal 的 label 全是 0，label_source 全是 `normal_run_reference`，split 取值分别只有 fit 和 calibration，即都只含 Normal。
  - 服务数 fit 25 / cal 25，cal 服务集合是 fit 的子集（True），fit 与 cal 窗口 id 重叠为 0。
  - 每服务 fit 窗口数最小 342、最大 424。
  - lists_hash：3583b1fb59271b680720db383f3e4b5645ea77a5f728da1b03260454931413bb
- 与 spec §2 一致。

## 5. residual_scaling.py
- 函数：`_arrays` L8；`fit_residual_scales` L27；`scaled_value_loss` L62。
- 测试佐证（本机 tests）：
  - 收缩是 n/(n+32) 型。服务 a 的尺度 161/33，全局尺度 5。
  - 全局尺度下限 1e-4。
  - 要求 permitted_ids 精确匹配，否则抛 `held-out Normal IDs`。
  - 误差必须非负，否则抛 `nonnegative`。
  - 未见服务回退到全局尺度。
- **可复用的思路**：
  - fit ID 精确成员检查。
  - 非负检查。
  - 绝对下限 1e-4。
  - n<32 向全局收缩。
  - 观测位掩码。
- **不适用**：
  - 它拟合的是均值型尺度，用来相除。q90 是分位数，要在观测位上取经验分位，并且只取超出量，不相除。
  - 未见服务时它回退到全局，而 T2 要求报错，行为相反。
- relative_floor=0.1 的具体实现位置和语义：本轮没有读到对应行，未核实。T2 实现时需以源码为准（见勘误 E2）。

## 6. 新测试位置与 fixture
- 本机已读 `tests/service_fixtures.py` 和 `conftest.py`。
- 测试已有同类文件，例如 residual_scaling 的测试。新测试放进同一个 tests 目录，沿用其命名与风格。
- 目录和 fixture 的精确文件名、`service_fixtures.py` 提供的合成数据函数名：行号待补，未逐项记录。T2 开工前需再读一遍确认。
- 测试环境按 plan：`conda run -n interface`，`PYTHONPATH="$PWD"`。

## 7. 缓存 npz 字段方案
可行：A0 冻结，一次前向即可缓存。复现已验证同一份输入上 A0 前向是确定的（score 偏差 0）。

| 字段 | 形状 | 说明 |
|---|---|---|
| sample_id | (N,) str | 窗口 id |
| service | (N,) str | 服务名 |
| split | (N,) str | fit / calibration / test |
| r | (N,12) float32 | (pred−target)²，asinh 的 fit z 空间 |
| observed | (N,12) bool | 观测位 |
| availability_loss | (N,) float32 | |
| a0_score | (N,) float32 | |
| hidden | (N,32) float32 | GRU 最终隐状态 |
| value_loss | (N,) float32 | A0 的 value_loss，用来自检 |

- 窗口范围：fit 10148 + calibration 2853 + test 10135 = 23136 窗。输入总窗数是 50575，里面还有不参与评分的窗，缓存应按 split 过滤。
- 自检：保存时检查 `r.sum/n_obs` 与 `value_loss` 的差 ≤ 1e-6（实测 4.8e-7）。
- z 空间：复现输出 SECTION7 里，在 fit 观测位上，各字段 z 均值约 0、标准差 0.2–0.8。process_count、error_rate、unmatched_count 的标准差为 0.000，与 spec 的“恒定字段”一致。这是 fit z 空间的间接证据。
- “asinh 变换后再按 fit 标准化”这条变换链，我没有逐行读到定义它的源码，所以 z 空间与 A0 一致只算间接证据，未核实。
- 每个 seed 有独立的 A0，缓存应放在 `outputs/service/resid-q90-seed{s}-20261210-a/` 下，一 seed 一份，B、C、D 复用。

## 8. 登记坑
- `temporal_model_metadata` 的 isinstance 链、`validate_temporal_config` 对 score 字符串的硬编码、`service_gru_normal_validation.py` 的配置名映射：本轮没有逐项读到行号，行号待补。
- 判断：新脚本只读 A0 checkpoint，用 `restore_temporal_model` 恢复并调用，不新建 `TemporalPredictor` 子类，不新写 temporal 配置，不走 `validate_temporal_config`。新脚本用自己的 json 配置，不用 `gru_` 前缀文件名映射。
- 所以新脚本可以完全不碰这三处，前提是 T3 实现时不走 `temporal_model_metadata`。
- 这个判断没有对着这三处代码逐行验证，T3 开工时需复核。

## 勘误建议（不自行改 spec）
- E1：plan T1 第 1 条要求列出 checkpoint 的 `settings` 键，实际没有该键。建议改成“`config`、`availability_prior`；settings 回退到 `config["training"]`”。
- E2：spec §3 说下限“与 residual_scaling.py 的 floor 一致”。测试只印证了绝对下限 1e-4。relative_floor=0.1 是否和它一致，我没读到证据。建议 T2 开工前核对。
- E3：spec §2 的计数、q99 数字、CPU/DISKIO 召回，与复现输出一致，无需更正。

## 未核实项
1. `config` 的完整键列表。
2. 与 `t9_summary.json` 文件逐字节对比（只对了 spec §2 的转抄数字）。
3. gpu-b 上读 manifest 的调用被自动模式分类器拦了两次，我没有绕过。manifest 里的 `--preparation`、`--label-bundle` 路径没有核对；本轮复现不需要，因为 `read_prepared` 已带标签。
4. 289 正 / 2852 负划分规则的源码出处。
5. relative_floor=0.1 的实现位置。
6. 第 6、8 节的具体文件名和行号。
7. 隐状态最小代码的精确调用签名。
8. “A0 一次训练约 20 秒”，没有核实。
9. 逐 Case 召回的输出文件名。

## 主会话补充核实(只读,源码证据)

- E2 已解决:`src/service/modeling/residual_scaling.py:56-58` 为 shrinkage_count=32、relative_floor=0.1、absolute_floor=1e-4;`:66-68` 对状态做同值校验。spec §3 的下限说法成立。它拟合的是相除尺度,对未见服务回退全局;T2 要求未知服务报错,不可直接复用该回退逻辑。
- E1 已确认:`src/service/modeling/temporal.py:776-780` 用 `checkpoint.get("settings", config["training"])` 回退,A0 checkpoint 无 settings 键也能恢复,shared_gru 不要求 architecture_metadata。
- 问题 8:`restore_temporal_model`(temporal.py:776-826)不调用 `temporal_model_metadata`(定义于 :722)或 `validate_temporal_config`(scripts/service_temporal_model.py:67)。这两者只在写 checkpoint 或校验训练配置的脚本里被调用(service_temporal_model.py:272/379/484、service_gru_normal_validation.py:89/140/156 等)。新脚本只恢复 A0、不写 checkpoint、不走训练配置校验,可完全不碰。service_gru_normal_validation.py:31-82 的配置文件名映射对应旧的 gpu_b_v1 配置,与本轮无关。
- 问题 6:新增测试放 `tests/`,命名 `test_service_<主题>.py`(如 test_service_residual_scaling.py)。合成数据在 `tests/service_fixtures.py`:`fixture_inputs(tmp_path)`(:11)与 `build_frozen_service_chain(root)`(:72)。T2 的纯 numpy 测试不需要这些 fixture。
- 仍未核实:manifest 路径(被分类器拦截,T3/T4 前由主会话在需要时处理)、289/2852 划分规则的源码出处(复现输出已核对数值)、隐状态示意代码的 recurrent 调用签名(数值等价已由复现脚本验证,T3 实现时对照源码)。
