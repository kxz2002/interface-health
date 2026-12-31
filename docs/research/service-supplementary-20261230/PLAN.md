# 第三章 SPAR 补充实验｜执行方案

2026-12-30 用户已批准：沿用 TT selected17 + v3，不换 #55；40 次正式训练、历史复评、必要的工程适配、测试及 gpu-b 隔离依赖。切换模型后按 [PROGRESS.md](PROGRESS.md) 推进。原交接 `/tmp/ch03-experiments.md` 仅作补充，缺失不阻塞。论文基准 `fbf9b9d`，通过 `git show` 读取 `docs/thesis/drafts/facts/F5-experiments.md` 和 `docs/thesis/drafts/ch03-needs/sec-3.5-needs.md`。不直接改论文、不推送、不重建 DVC、不改历史资产。

## 固定协议

- 每臂种子 7、13、23、37、73。15 s 窗，整 Case 隔离，上下文不跨 Case；仅独立 Normal 拟合、独立 Normal 校准。故障测试不得选配置、轮次、阈值或评分方向。注入信息、阶段、目标、Case 身份及 probe 不入特征。Unknown 排除，缺测不当健康。
- TT：4 Normal fit、1 Normal calibration、1 Normal 和 11 故障所属测试划分；主评价绑定已验收 `configs/service/tt_labels_a_v3_pool_dns_excluded.json` 对应派生包，排除 POOL/DNS，不手删指标。3141 窗（289 正、2852 负）仅作校验。
- 逐臂以 `(case_id, canonical_service_id, window_start_ms)` 对齐 A0 的 fit/cal/test 和实际评分键，检查重复、集合差、标签及来源、有效性、覆盖和排除原因。区分候选池与实际历史门筛选后的训练集。若不同，先冻结共同样本复评规则，再分别报原口径与共同口径；只对同协议、同样本、同种子做配对，披露任务及输入差异。
- 每次独立正常校准分数线性插值 q99，严格 `score > threshold`。保留阈值、TP/FP/TN/FN、正常报警率。连续分数算 AUROC/AP，逐次算 Precision、Recall、F1（2TP/(2TP+FP+FN)），再报均值±样本标准差和逐种子差值。未定义记 null 并解释。种子不是独立故障重复。只作本协议下探索性结论，不以是否提升决定验收。

## 任务与交付

|任务|正式次数|执行与验收重点|
|---|---:|---|
|E1 TT 主表|15|PatchAD、KAN-AD、TimesNet 各五次，冻结历史长配置。复核 IF、OCSVM、A0、SPAR，不重训。表 3-7、图 3-13。|
|E1-S TT 敏感性|15|同三模型各五次，12 窗，与各自长配置对齐训练预算，记录必要结构调整。单独报告，不能用来挑主表配置。|
|E2 SN 内训|10|A0 与 SPAR 各五次，4 窗、隐层 32、50 轮末轮、同输入划分及优化预算。3.6.5 单列，不做冻结迁移。|
|E3 消融|0|复算 A0→L1-Off、L1-Off→L3-Off、A0→L3-Off 五种子五指标和混淆矩阵；不用 Full 或旧先导 GRU。表 3-8、图 3-14。|
|E4 等参数对照|0|L3-Off 分别对 A-Off、A-Single-Off，不用 Dense/Linear 替代。核验训练/部署参数 7758/6447、复杂度、训练耗时、推理中位/p95、峰值显存。三者部署均摘除支路，不预设 LISTA 占优。缺测先列缺口，额外训练另确认；计时固定硬件、批量、预热、同步、重复和范围。|
|E5 案例|0|表 3-9：逐场景可评分正例召回均值±样本标准差及覆盖，无负例不造其他指标。Preserve CPU、DISKIO 展示 A0/SPAR 全五种子曲线，绑定同次阈值、注入前中后时间及有效性，缺口断线。缺全段时用原权重仅作诊断推理，不改变评价资格。|

## 实施入口及验收

1. TT 先读 `../service-20261019/neural-baselines-{literature-20261027,v3-pilot-20261027}.md`。核 `scripts/service_patchad_model.py`、`scripts/service_reconstruction_model.py` 与 `configs/service/tt_{patchad_neural,kanad_reconstruction,timesnet_reconstruction}_v1.json`，对照历史 resolved config、上游提交和 `_short_v1.json`。历史短版另改过轮次及 patch，不直接套用。记录是否含当前窗、掩码、填充、完整历史比例及评分方向。历史 1/2/42 长短共 18 次单列复算，不拼入正式均值。
2. SN 先核 `history/entries/050-eadro-sn-prior-gru-cross-dataset.md` 及 `../service-20261019/` 的 cross-dataset-validation、sn-prior-gru 两份结果。核 v2/v3 命名冲突、字段映射、资源单位、时间偏移、题录和日志语义。对照 `scripts/{run_sn_prior_gru,audit_sn_prior_gru,service_prior_trio_train,service_prior_trio_evaluate}.py` 及 `configs/service/prior_trio/matrix.json`。测试输入维度、标记、历史门、划分隔离及新旧 A0 一致性。SPAR=L3-Off，三步联合训练，校准前关支路，不微调，独立校准后测试。历史三次 q99 AUROC/AP 0.8146/0.9460 仅供追溯，不混 q95。报告受控暴露代理正例比例及常数 AP（历史 4488/5628），不宣称真值泛化。
3. E3–E5 依据 [主实验归档](../service-prior-trio-20261215/README.md) 的 `evidence/{locked,evaluation,report}` 和远端原件。可在正式训练期间复核。负结果、失败和不可比项一并交付，MLP 是否入文留用户决定。
4. 远端新 worktree 下 `outputs/service/<run_id>/` 持久保存权重、逐窗分数、日志、校准及完整配置。每次独立 ID，拒绝覆盖；后台持久运行，记录命令、设备环境、代码版本及 dirty/覆盖层、特征顺序、数据/划分/标签哈希、稳定 ID 与来源。按清单同步源码并核 SHA256，不用 `--delete`。
5. 本目录拟交 `README.md`、`evidence/{summary.json,protocol.json,runs.json,alignment.json,audit.json,manifest.json}`、表图源及复算脚本。按 [实验 PR 清单](../../agents/experiment-pr.md) 核验本地和远端关键哈希，逐次从分数复算，列出表图替换值、真实次数、局限以及 F5、摘要、小结、`review-B/round3/performance.py` 更新点。完整窗口计数仅留实验包。
