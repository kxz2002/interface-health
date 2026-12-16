# Service研究交接 — 2026-10-19

- [服务先验 GRU 的 AR / RBF 配对消融](prior-gru-ar-conclusion.md)：选型来由、停止判据和失败复盘；保留原版模型。附[冻结规格](prior-gru-ar-spec.md)、[执行计划](prior-gru-ar-plan.md)、[逐 seed / 逐故障结果与复验](prior-gru-ar-results.md)及 [history 051](../../../history/entries/051-prior-gru-ar-rbf-ablation.md)。
- [原型记忆瓶颈 D4 前提检验与分支收尾](../service-prototype-memory-20261206/d4-conclusion.md)：冻结规则下 H0 成立，但差值主要来自 case 构成（去掉 KILLPOD 后 +0.036，同 case 内 +0.028），不实现模块、不训练。附 [spec](../service-prototype-memory-20261206/spec.md)（草稿，未冻结）及 [history 052](../../../history/entries/052-prototype-memory-d4-gate.md)。
- [Eadro SN 先验 GRU 统一结果](sn-prior-gru-unified-results-20261029.md)：三 seed proxy 结果与窗长对比，标签全 Unknown（#42，entry 050）；附[首轮结果](sn-prior-gru-results-20261029.md)。
- [per-case 评价 v2 结果](per-case-evaluation-v5-results-20261028.md)：1488 窗 pooled/per-case AUROC/AP，复用已有 checkpoint（#41，entry 049）。
- [微服务领域基线结果](microservice-domain-baselines-results-20261028.md)：MSTGAD/AnoFusion/Triple 风格适配，v3 口径（#40，entry 047）；附[领域调研](microservice-ad-baseline-survey-20261028.md)。
- [神经基线 v3 结果](neural-baselines-v3-pilot-20261027.md)：PatchAD/KAN-AD/TimesNet 及短历史补充（entry 046）。

- [POOL/DNS 排除后的 v3 复评](pool-dns-v3-results.md)：77 个历史时序运行和四个经典基线，含逐 seed 复算摘要与解释边界。

- [原GRU八方向探索结果](gru-eight-directions-results.md)：八方向各三seed及原GRU三seed，共27组；分组GRU双指标均值最好，未通过逐seed稳定替代门槛，保留原GRU默认。附[冻结协议](gru-eight-directions-protocol.md)、[独立审计](gru-eight-directions-audit.json)及[历史基线逐值复放](gru-eight-directions-baseline-replay.json)。

- [模型探索阶段收尾](model-exploration-closeout.md)：本分支完整结果表、保留原GRU的依据、各报告入口、gpu-b旧目录差异及最终隔离副本同步说明。

- [原GRU四方向独立验证](gru-four-directions-results.md)：按[冻结协议](gru-four-directions-protocol.md)完成误差校准、状态融合、服务条件化及短长历史GRU各三seed。短长历史均值略升但seed不稳定，四方向均未达到稳定替代门槛，保留原GRU；实际checkpoint、字典、外层context及MLflow已核验。

- [原GRU三个有界改进候选](gru-improvement-analysis.md)：8窗、hidden64、因果残差均完成三seed；Normal验证及750轮MLflow核对。残差改善Normal预测但损害检测，三个候选均未稳定整体胜出，保留原GRU。附[最终审计](gru-improvement-final-audit.json)。

- [路线A最终分析](route-a-final-analysis.md)：两轮机制消融及21组统一复核，保留原先验GRU；BERT保留为负向消融，按停止规则结束扩大搜索。附[逐seed/分Case/服务表](route-a-result-tables.md)、[小型结果摘要](route-a-results.json)及[Normal诊断](route-a-normal-diagnostic.json)。
- [当前窗口 BERT 语义评分](current-window-semantic-results.md)：独立语义-only与GRU融合均未超过原先验GRU，当前分支停止继续搜索。
- [两条 GRU 路线运行说明](temporal-model-running.md)：原先验 GRU 与可选冻结 BERT 共存、配置选择及产物保留。
- [Normal-only 调参结果](temporal-tuning-protocol-20261023.md)：12 候选及选定配置三 seed 复核，未超过无 BERT 模型。
- [服务先验 GRU 查新](service-prior-gru-novelty-20261023.md)：谨慎推进，说明最近邻、可辩护差异与必要消融。
- [POOL / DNS 观测审计](pool-dns-observability-audit-20261023.md)：未见明确池等待或解析失败证据，优先核查干预路径与实际业务影响。
- [POOL / DNS 干预影响复核与后续路线](pool-dns-impact-verification-20261023.md)：路径核对、请求完整性及业务证据限制；记录后续独立 worktree 的模型消融与受控复现方向。

- [2026-10-23 模型诊断与真实实验](model-collapse-investigation.md)：原SVDD坍缩、重建与可用性对照、Normal服务先验GRU及固定三seed复核；主评价3297窗，先验GRU三seed平均AUROC/AP为0.823970/0.680061，加入冻结BERT历史语义后为0.813235/0.667020，未改善。已见测试集后的探索，保留逐故障盲区；原Task10九方法矩阵尚未全部完成。
- [TT 主评价范围决策](evaluation-scope-decision-20261021.md)：独立 Normal test 负类、Fault 已知正类，不纳入 Fault 注入前负类；保留实施前差距快照及补采版本接入要求。
- [2026-10-20 TT 标签 v2 实施交接](labeling-v2-implementation-20261020.md)：已生成并验收479正类与2975负类的主评价清单；资源有效掩码后397正类、2453负类，附模型接入示例和证据边界。

主任务为Service×固定时间窗正常/异常二分类；维持Normal-only训练，以独立校准阈值输出二分类。允许成熟方法上的适度改进，不以顶会级原创作为启动门槛。Endpoint模型独立开展，Operation/漂移/缺失等不代替主任务。

阅读顺序：

1. [当前研究目标](current-research-goal.md)：用户已对齐的任务、创新尺度及证据边界。
2. [数据与实验协议](dataset-and-protocol.md)：selected17、特征语义、标签及已执行划分。
3. [已完成基线与限制](baseline-findings.md)：保留强规则和失败结果，不等同完整Service准确率。
4. [研究档案与引用](archive-and-references.md)：完整复现原件、独立裁决、文献资料的位置与hash。
5. [下一轮启动说明](next-agent.md)：只在下一轮授权后实施adapter、标签评价表及模型。

重采准备见 [Train-Ticket 重采问题清单](../dataset-recollection-issues.md)：Service/Endpoint 跨层对齐、标签证据、故障覆盖与采集验收；不覆盖现行协议。

本批后续见 [PG-LISTA / PG-LBP / PG-NODE 五 seed 实验归档](../service-prior-trio-20261215/README.md)：完整 Full/Off 和消融结果、选型边界、远端证据与校验文件。

数据根为 `data/tt_service_20261017_004546/`；唯一正式入口是其中 `batch_control/final_acceptance/selected_cases.json` 的17项allowlist。`_handoff/migration_summary.json` 是复制完成门禁，`_handoff/path_map.json` 解析原路径。未知窗口不补健康0；禁止目录glob混入失败attempt或旧new_merge。

旧 `service-method-admission.md`、`service-minimal-v1*.md` 和原/tmp中的Go/No-Go记录按各自旧批次/历史目标解读，**不作为当前轻量原型开发禁令**。保留其原件和负向结果，不以本页重新解释为当时已通过。

## 后续文献资料

- [网页文献调研提炼（2026-10-19）](literature-web-20261019/README.md)：文献任务、数据集、模型机制和开源定位台账；附完整原报告与来源hash。外部报告转述，尚未独立核验或运行；不执行原报告的Agent任务，供后续brainstorming参考。

- [网页Agent复核增量（2026-10-19）](literature-web-20261019/followup-findings.md)：固定版本的实现/数据/评价补证、首轮修正与实际执行范围；附完整合集，不启动其中任务。

- [外部数据验证：Eadro SocialNetwork](cross-dataset-validation.md)：已核验公开数据包及三模态输入/Normal与故障证据边界；用于后续同一模型跨数据集验证，不承担数据集优越性证明。

- [Service模型研发阶段性整理](research-synthesis-20261020.md)：汇总当前模型假设、跨数据集逻辑、SocialNetwork核验、共同特征契约和后续准入工作。

- [训练前准备 Spec](training-preparation-spec.md) 与 [训练前准备 Plan](training-preparation-plan.md)：冻结跨数据集输入、标签、划分、质量门槛和训练前交付物；尚未执行训练。

- [数据准备实现与已执行检查](preparation-implementation.md)：当前TT/SN五表、质量mask/暴露索引、58,483完整窗、93项定向检查与生产来源回查；TT输入准备及SN公开假设下探索输入准备已验收，模型mask与训练尚未执行，全部状态标签Unknown。已修复独立角色/schema验收gate，20项相关复查及新目录只读复验通过；保留首版49项骨架检查历史。

- [TT注入关联标签 Spec](labeling-infrastructure-spec.md)、[Plan](labeling-infrastructure-plan.md) 与 [实现及生产验收](labeling-infrastructure-implementation.md)：版本化标签/划分、真实来源复验及覆盖限制。
