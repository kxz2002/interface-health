# C-HMM M0/M1 最小原型

原型记录与因果性审查：2026-12-14。

## 当前交付

- `src/service/modeling/prior_exploration_hmm.py` 是 CPU-only、数组接口原型；不读取 prepared manifest、checkpoint、标签、calibration 或 Fault 数据。
- `CHMMModel` 按服务独立拟合两状态对角 Gaussian HMM；默认 `alpha=0.01` 转移平滑、最多 50 次 Baum–Welch、`tolerance=1e-5`、最小方差 `1e-6`。
- 输入先按 Normal fit 做服务内 2D PCA；PCA、HMM 参数和状态条件 Normal reference 均只从 `fit_mask` 指定的 Normal fit 行估计。
- `C-NoTransition` 使用同一模型的 emission/reference、但推理时使用均匀转移；`C-SingleState` 重新拟合一状态对照。
- `normal_fit_gate` 是纯原型裁决器：读取 Normal Case 留出结果，比较 C-HMM 与两个预注册对照，并检查状态退化/近均匀转移。

## 共享输入格式

适配层需提供同长度数组：

| 字段 | 形状 | 语义 |
|---|---|---|
| `hidden_state` | `(n, h_dim)` | 冻结 A0 当前窗口 hidden state；不含 Fault/标签特征 |
| `target_summary` | `(n, 3)` | 当前窗口三模态 Normal-fit z 空间摘要；只用于拟合 Normal reference 和留出误差 |
| `target_valid` | `(n, 3)` | 模态摘要有效位；无观测不填健康值 |
| `a0_prediction` | `(n, 3)` | A0 数值预测的模态级适配视图 |
| `service_ids` | `(n,)` | canonical service ID |
| `case_ids` | `(n,)` | Case ID；只用于分组和 Normal Case 留出 |
| `split_ids` | `(n,)` | fit/calibration/eval 等划分标识；历史和拟合序列不得跨 split |
| `sequence_order` | `(n,)` | Case 内、Service 内的整数毫秒窗口起点；相邻历史槽必须严格相差 15,000 ms |
| `fit_mask` | `(n,)` | 当前折 Normal fit 行；不得包含 calibration 或 Fault |

正式接入仍需由上游把三维模态视图固定映射回 A0 的原始字段，并保存字段顺序、稳定窗口 ID、质量位和 provenance。

## 四窗因果审查

`build_causal_history(..., width=4)` 在 `(case_id, service_id)` 内按 `sequence_order` 排序。它只保留同一 split、相邻窗口起点严格相差 15,000 ms 的连续段；对当前行从该连续段中取之前最多四个槽，按右对齐连续后缀写入 history。gap 和 split 变化会切断历史，组内重复时间键会报错。历史不会跨 Case 或 Service，也不包含当前行。`CHMMModel.predict` 接收 `history_hidden_state`、`service_ids`、`history_valid` 和 `a0_prediction`，不接收当前 `target_summary`。

最后一个历史观测不会被当作当前目标观测：`_filter_next_state` 对每个历史观测先做 emission 更新，再执行一次状态转移；循环结束后返回的是“历史结束后的下一状态”后验。随后以该后验加权 Normal reference，并与 A0 预测按固定 `reference_weight=0.5` 混合。因此，最后一个历史窗参与“从历史推断下一窗状态”，但没有被当作当前窗的 target/reference 直接复制。

没有有效历史时，输出保持 `a0_prediction`，`reason="no_history"`，不会用零值或默认健康值伪造 HMM 参考。未知服务回退原因是 `missing_service`；某模态没有状态 reference 时保持该模态的 A0 输出并标记 `missing_reference`。

审查范围与接入风险（均指 `src/service/modeling/prior_exploration_hmm.py`）：

- **数组级因果性成立。** `build_causal_history` 和 `fit` 使用 `_contiguous_sequences` 按真实时间键排序并拒绝组内重复；`fit` 在 gap、split 变化以及 `fit_mask` 排除行两侧切断序列，因此不会用这些边界估计 transition。`predict` 仍信任调用方给的 slot 顺序和 mask，不验证时间键、Case 或划分；无时间键的直接预测调用不能独立证明输入槽确实是 15 秒网格。
- **固定时间步采用保守连续后缀。** `predict` 只使用截至 `t−15s` 的右对齐连续有效后缀；若 `t−15s` 槽无效，则对已知服务回退到 A0 并标记 `no_history`。它不会压缩缺槽或跨 gap 推进状态，也不实现显式 missing transition。上游仍须保留原位 `history_valid`、整数毫秒窗口起点、稳定窗口 ID 和 split 对齐，不能仅凭无时间键的 history 数组验证真实网格。
- 数组接口只保证最多四个历史 **hidden state**，不证明 A0 hidden 本身只依赖这些原始窗口。真实接入须核对每个 hidden 的生成时间、来源窗口和 checkpoint，禁止当前目标、未来数据、phase、target 元数据、标签进入预测输入。

## Normal-fit 留出与纯原型 gate

`leave_one_case_out` 对 `normal_fit_cases` 逐 Case 留出，每折只用其余指定 Case 拟合服务内 PCA、HMM 和状态 reference。拟合中的 forward-backward 只在当前折的拟合 Case 内运行，与留出推理的 forward filtering 不同。留出误差是 `target_summary - normal_reference`，不是与 A0 混合后预测的误差，也不是 Fault 泛化结果。函数不验证输入的真实划分，仍会在整批数组上构造历史；真实 M1 必须在调用前把输入限制到已核验的 Normal fit。

这是**支持层**留出。如果冻结 A0 或摘要的标准化参数曾用过留出 Case，必须在 provenance 中披露，不能称为端到端未见 Case 验证，也不为此重训 A0。

`compare_controls=True` 时，每折同时返回：

1. `C-HMM`：两状态、学习转移；
2. `C-NoTransition`：相同 fitted emission/reference，推理转移改为均匀；
3. `C-SingleState`：一状态重新拟合。

`normal_fit_gate(folds, uniform_atol, min_mse_gain)` 才会在有匹配对照、预注册容差和可比较留出行时给出 `pass`/`fail`。它的停止条件包括：有效状态少于两状态、转移矩阵接近均匀、无可比较行，或 C-HMM 相对任一对照的 pooled MSE 改善不超过 `min_mse_gain`。这是支持层 gate，不产生 AUROC/AP，也不替代正式评价协议。当前以拟合后验占用估计有效状态数，并检查单折转移矩阵与均匀矩阵的距离；没有实际检查留出后验的持续性或对齐状态后的跨折转移稳定性。通过该函数本身不足以完成附录 §5.3 的验收。

## 当前执行状态

- **M0 数组原型：已验证。** `PYTHONDONTWRITEBYTECODE=1 conda run -n interface python -m pytest -p no:cacheprovider tests/test_service_prior_exploration_hmm.py -q`：`10 passed in 0.16s`。合成测试覆盖精确 15 秒连续历史、gap/split 切断、fit 序列边界、无历史 A0 回退、两种对照、留出接口、空 gate 的 `not_run` 以及内部缺槽时只取连续后缀。
- **真实 Normal-only M1：`fail`。** 五个冻结 A0 seed 均已使用真实 Normal-fit-only 导出完成四折留出；结果目录为 gpu-b 上的 `~/Code/Repos/interface-health-runs/prior-off-20261214-bb810a5/exploration-m1-20261214-r1/hmm-m1-r2`。输入 manifest、输出 manifest 和 sidecar 均通过 SHA256 校验。
- 五个 seed 全部失败，且每个 seed 的 25 个服务均未达到“持续且跨折稳定”的服务闸门。第一个留出 Normal Case 的共同覆盖为 `2677/3735 = 0.7167`，三种模态均低于 80%；第四个留出 Case 的 C-HMM 相对 `C-NoTransition` 和 `C-SingleState` 的参考 MSE 降幅也未同时超过 1%。其余两个中间 Case 的覆盖约 `0.974` 且局部误差可改善，但不足以抵消失败折；因此不进入正式 fit/evaluation。
- 真实运行只使用 Normal fit、冻结 hidden/目标摘要/历史 ID；HMM 后验仅作支持层诊断，不解释为异常概率、根因或真实业务状态。未读取 Fault 或 calibration，未改 A0/A-Off，也未启动正式训练。

## 真实 M1 的最小验收清单

1. **输入和因果性。** 只读核验 prepared manifest、冻结 A0 checkpoint/seed、固定特征顺序与四个 Normal-fit Case 的稳定窗口 ID。适配器只输出 Normal fit，逐样本记录历史 ID、时间差、有效位与回退原因；验证当前/未来行扰动不改变该行的参考后验，以及 Case、Service、划分边界、重复时间键和缺槽行为。
2. **匹配留出。** 在 CPU 上做逐 Case 留出。每折重拟合支持层，`C-NoTransition` 共用同一 PCA、emission 和状态 reference，仅替换推理转移；`C-SingleState` 用相同折重拟合。记录共同可评估 ID、逐 Case/Service/模态覆盖及误差，不能把缺失行填为健康值。
3. **先冻结、后判定。** 在看真实误差之前冻结 `uniform_atol`、`min_mse_gain`、最低覆盖与状态持续性/转移稳定性判据；保留每折占用、后验、转移和对照误差。只有学习转移稳定且在共同样本上胜过两种对照，才可判闸门通过。缺安全输入或未冻结协议时保留 `not_run`；执行后若触发任一停止条件，记录失败理由，不进入下一阶段。
