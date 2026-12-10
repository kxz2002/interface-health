# 054 · PAF / PAF-G 与 OPL 头：两轮架构尝试均为负结果

- **日期**: 2026-12-10
- **PR**: 待提（分支 `exp/service-paf-20261209`）· **Commit**: `7419d1e`…`3cca991` + 本文档
- **类型**: Experiment / Feature / Docs / Test
- **影响域**: Service 先验 GRU、`src/service/modeling/{density,paf,paf_stress,paf_calibration}.py`、`src/service/modeling/temporal.py`（`OplPredictor`）、`scripts/service_paf_*.py`、`scripts/service_gru_normal_validation.py`、`configs/service/tt_temporal_prior_paf{,_g}_gpu_b_v1.json`、`configs/service/tt_temporal_prior_opl_gpu_b_v1.json`、`docs/research/service-flow-20261209/`

## 做了什么

在 `exp/service-paf-20261209` 上做了两轮独立实验，两轮都是负结果。

**v1（PAF / PAF-G，条件密度模型）**：把 A0 的"点预测 + BCE"换成对当前窗的联合条件密度 p(a, m, x | 历史, 先验)，异常分数取负对数似然。a 是 3 个模态可用性位，m 是 12 个数值维观测掩码，x 是 12 个数值；二值部分用 15 个 Bernoulli 头，连续部分用 4 层 MAF；先验只进条件向量，不加到 logit。PAF-G 用 GRU 编码历史，PAF 用扁平 MLP。9 次训练（A0 / PAF-G / PAF × seed 1/2/42），v3 口径 AP 0.6847 / 0.7225，A0 为 0.9089。G1（收敛）、G2（不劣化）均不过。

**v2（OPL 头）**：在 A0 上只加一个 `Linear(32→12)` 的掩码头和对应 BCE 均值项，其余不变。参数量 6447 → 6843。3 次训练，v3 AP 0.8466，同 seed ΔAP 为 −0.081 / −0.035 / −0.070。G2 不过。

两轮的数字、判据与限制见 `docs/research/service-flow-20261209/` 下的 `t7-normal-validation.md`、`t9-e1-results.md`、`t9_summary.json`、`t10-missing-calibration.md`、`t10_summary.json`、`t9b-opl-results.md`、`t9c-opl-e1-results.md`、`t9c_summary.json`、`probe-unmatched-count.md`、`a0-v5-check.md`。

## 关键决策（不在 commit 里）

- **两轮都按预登记判据判负，不改判据翻案。** v1 的 G1、G2 在看到结果前冻结；v2 的提升三条也在训练前冻结。负结果只约束"本实现 + 本协议"。
- **G1 第 3 条在 v2 中被事后改过（v2.1），且必须与原判据并列报告。** 原判据是"末轮 ≤ 1.05 × 本臂最小值"。T9b 运行里同批重跑的 A0 自身三个 seed 全部不过（1.168 / 1.067 / 1.192），OPL 两个 seed 不过。判据对基线不成立，按它判 OPL 没有意义。v2.1 把参考点换成同 seed A0，常数 1.05 不变，三个 seed 通过。这是看到结果后改的，报告里两行都写。
- **PAF 与 A0 之间不存在消融关系。** 输出参数化、损失、先验路径三处同时不同，没有中间臂。v1 spec 的 H1 写"同编码器、换头"，只在编码器层面成立。PAF-G 与 PAF 之间是单因子（同一密度头，只换历史编码器），但条件维度 35 对 64、参数量 149k 对 213k 有混杂。
- **V5（两项按校准 Normal 标准化后相加）只作探索性观察，不作主张。** 它让 PAF 的 AP 到 0.9408、同 seed 对 A0-V5 的 ΔAP 为 +0.039（三 seed 全正）；同样处理 A0 反而从 0.9089 降到 0.9020。结论是"V5 修的是 PAF 特有的尺度失衡，不是对谁都更好的评分规则"。但它是看过 E1、试了 7 个变体之后选的规则，测试集已多轮查看，不能写成 PAF 优于 A0。
- **v2 不引入流、σ 下限或 V5。** 流在 v1 已判负且有已知失败模式；V5 对 A0 是负作用。v2 只检验"把 12 个维度掩码位当作打分对象"这一个因子。
- **两轮都不重跑 A0。** 判定直接用 v1 T8 的 A0 run（`paf-a0-seed{1,2,42}-20261209-a`），其与旧 closeout 数字偏差为 0。

## 坑 / 已知问题

- **`unmatched_count` 在 fit Normal 上恒为 0，是密度模型的 σ 塌缩来源。** 训练用的 Normal Case 里该维只有 1 个取值，模型把 σ 学到约 −5.2 到 −6.8（未贴 ±28 的裁剪边界，floor 占比 0）；留出 Normal Case 里它有 55 个取值，非零样本的 |z| 尾部到几百到上千，单维 NLL 均值 4.5 万到 36 万。E1 的完整 fit 集（4 个 Normal）里该维仍恒为 0，校准 Normal 有 1.45% 样本非零，测试 Normal 有 3.01%。PAF seed2 的主导维不是它，而是 `duration_max_ms`（z 到 1.5 万），说明这是"某维在训练 Normal 上近似恒定"这一类问题，不是单一特征。
- **`temporal_model_metadata` 的 isinstance 链会把未登记架构静默标成 `shared_gru`。** 新增架构必须登记，否则 restore 会误判（v1 T1 发现）。
- **`validate_temporal_config` 对 `score` 字符串硬编码。** 新评分语义必须按架构放行，同时保证旧架构配新字符串报错。
- **`service_gru_normal_validation.py` 的配置路径模板对 PAF / OPL 会拼错。** 模板是 `tt_temporal_prior_gru_{arch}_gpu_b_v1.json`，实际文件名不带 `gru_` 前缀；已加 `architecture_config_paths` 显式映射，并让 PAF / OPL 与 A0 同批训练以保证同 seed 配对。
- **PAF / OPL 的 G1 都需要逐 epoch `validation_nll`，主训练脚本不产生它。** 只有 `service_gru_normal_validation.py` 通过 `train_temporal(validation_ids=...)` 产生；该参数默认 None，A0 路径不变。
- **`scripts/service_paf_missing_stress.py` / `service_paf_calibration.py` 从 checkpoint 的 config 重建输入，是按代码推断的。** T6 用真实 checkpoint 冒烟验证过（重评分最大差 0.0），换 checkpoint 格式需重新验证。
- **在 gpu-b 上用 `pkill -f` 会误杀同机匹配进程。** 一次 subagent 因此触发安全警告；后续任务只允许按精确 PID 结束自己启动的进程。
- **远端 `git fetch origin` 会 TLS / GnuTLS 超时。** 部署方式是 git bundle（本机打包、远端核对 sha256），不要指望 fetch。
- **`evaluation/report.json` 每个约 21 MB。** 仓库只放 summary JSON、CSV 与图；checkpoint / Parquet / MLflow 留 gpu-b。

## 遗留 TODO

1. **PAF / OPL 都缺"拿掉核心机制、保留容量"的对照臂。** 两轮都是"完整模型 vs A0"，即使涨分也回答不了为什么。外部评审（2026-12-10）指出这一点，后续实验应把对照臂写进 spec。
2. **数值项按维归一化从未单独试过。** A0 的 `value_loss` 对已观测维取平均，单维异常被其余维稀释；PAF 在 CPU / DISKIO 上召回 0.87–0.92（A0 为 0.18–0.74）可能与此有关。OPL 没有复现这个现象，所以它来自逐维密度而非"观测模式打分"。
3. **后续方向已记录在 `/tmp/paf-review/`（不入库）：** 外部评审建议"服务先验 GRU + 条件残差分位数网络"，四臂消融（基线 / 按服务固定经验 q90 / 同容量静态网络 / 完整网络）。需注意它与 044 的异方差 GRU（v2 口径 AP 0.534，八方向最差）共享"恒定字段上边界趋零"的风险点。
4. **所有结论都是探索性。** E1 测试集已多轮查看；6 个 Normal Case 已全部用于 fit / 校准 / 评价，没有未看过的数据做确认性验证。外部评审建议：下一笔投入优先给独立 Normal 与新的故障重复，而不是第四个模块。
5. **`spec.md` 的 v1.3 授权记录未写入。** 编辑钩子两次拦截；该记录的内容（用户 2026-12-10 授权失败臂仍跑 E1 作描述性对比）已体现在 `t9-e1-results.md` 与本 entry。
6. **未写 `diagnosis-g1-divergence.md`。** 诊断数据在 `raw/diag/`（`g1_diag.json`、`sigma_t7.json`、`sigma_e1.json` 与脚本），结论已并入本 entry 与 `t9-e1-results.md` §7。
