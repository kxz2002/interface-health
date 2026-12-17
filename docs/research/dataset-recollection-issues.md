# Train-Ticket 重采问题清单

用途：供 AnoMod（采集、原始证据、派生导出）和 Interface-Health（数据适配、标签、评价）逐项修复与验收。`P0` 是正式重采前的闸门；`P1` 是正式评估前的验证。**已修**只指列出的版本与环节，**待试采**不能用合入、离线测试或其他批次的验收代替。旧产物按原版本保留；本轮未修复、未重采、未重建或复评。后续为每项补 issue/commit、试采批次与验收产物。

## 复盘基点与批次溯源

| 对象 | 本轮核对结果 |
|---|---|
| Interface-Health | `docs/dataset-sibling-endpoint-traffic` / `3d6d2301ec4a`（PR #54 合并点）；起始只有本清单未提交，TT-03、TT-08 用户增补均保留。|
| AnoMod | `feature/append-case` / `b2753469c2cf`；已有 3 个 tracked 修改及 6 项未跟踪入口（日志传输、测试、runbook 及配置目录），未动。当前能力按 **提交版**核对，不将本地日志 WIP 算作修复。|
| `new_merge`，2026-07-28/29 | 旧采集批次；`data/new_merge/*/trace_data/case_metadata.json` 实存 27 个 Case：1 Normal、16 Lv_E、4 Lv_S、3 Lv_P、3 Lv_D。历史 28→27 的排除、论文 downstream 27→26 的排除不是一个口径（见 TT-03）。AnoMod PR #7 `6ccca70` 加入接口故障/流式日志；#8 `fc68423` 修正资源导出范围和负载超时等并报告另一轮 `run_0726_recollect`；响应字段还涉及 `6dae332` / #11 `4aece99`。这些提交说明当时代码演进，**不是 `new_merge` 每个运行的 commit/参数证明**。|
| selected17，2026-10-17/18 | **AnoMod `fix/tt-collection-repair` 修复链上的独立重采** `service_20261017_004546`，不是 `new_merge` 重派生或重打标。`batch_control/config.json`、冻结 plan、`final_acceptance/selected_cases.json` 绑定同一运行（plan SHA256 `d08dcbe0…a0f33a`）；`execution.jsonl` 有 44 个独立 `attempt_id`，通过工程验收的 17 个 Case 为 6 Normal、11 Fault（**无 Lv_E**），另有 27 个失败 attempt 单独留证。归档 `collection_evidence_20261018T150158Z/manifest.json` 记录当时仅验收 15/17、HEAD `3051877` 且工作树有未提交改动，保存的源码不能当作该 commit 的干净快照或全批运行版本。收尾修复 `917759c` 的离线回归与 2026-10-20 合并的 AnoMod PR #14 `b275346` 均不能倒填为采集时 HEAD（批内变更见 TT-09）。迁移绑定见 `_handoff/migration_summary.json`、`reference_resolution.json` 和 AnoMod `docs/tt-service-20261019-closeout.md`。|

证据位置：以上 `batch_control/` 和 `_handoff/` 位于 Interface-Health `data/tt_service_20261017_004546/`；失败原件以迁移摘要指向的 `research-backups` 为准。下文“Endpoint 探查”是本机 Git 忽略的 `docs/research/endpoint-rerun-20261101/`，不把它当作 PR 内可获取产物。接口历史见 entries 023–033，Service 见 entries 035–039、048–049、055–059；PR 核对以合并记录、改动和既有产物为准。AnoMod #14 的主要审查记录在 `agent-docs/tt-collection-review-followup-20261019.md`，不是 GitHub review 线程。

**分开追溯三条产物链**：旧 `new_merge` 正式 Endpoint Contract 读 `tt_endpoint_health_15s.csv`、`tt_traces_red_15s.csv`、Case 元数据及原始服务观测；历史 downstream benchmark 另读 `tt_fused_15s.csv` 并自行切分和计算标签，一边修复不会自动传给另一边（[entry 028](../../history/entries/028-downstream-benchmark.md)）。selected17 可从 `batch_control` 的计划和执行账本追到 AnoMod `TT_collection-scripts/T-Dataset/case_orchestrate.py` 的归档源码和原始证据；Interface-Health Service 的实际资源特征取自 `raw_scrape_supplement` 绑定的 `service15s/features.parquet`，不从 Endpoint join 或融合 CSV 补服务时间轴（[数据与迁移协议](service-20261019/dataset-and-protocol.md)）。

## 基线与判断

- **Service**：`service_20261017_004546` 的 selected17 有 6 个 Normal 和 11 个 Fault，已采用随机 onset、交错 Normal。当前 v3 主表在 3,298 个合格窗口中有 3,141 个可评分：2,852 负窗全部来自同一个留出 Normal Case，289 正窗来自有受控关联证据的 Fault；TRANSACTION 有 138 个正窗（47.8%），三个 KILL 合计只有 6 个。主表每个 Case 单一类别，无法计算 Case 内 AUROC/AP。这是**当前评价集合**的构成，不是整个采集批次没有其他 Normal 或其他观测。[数据协议](service-20261019/dataset-and-protocol.md) · [纳入决策](service-20261019/evaluation-scope-decision-20261021.md) · [逐 Case 计数](service-prior-four-20261213/summary.json) · [标签局限](../../history/entries/048-per-case-auroc-label-gap.md)
- **Endpoint**：正式历史资产 `new_merge` 有 1 个 Normal、26 个 Fault；旧 Contract 的 8 个业务入口分别属于 8 个服务。`configs/data/ep2_0729.yaml` 记录故障 Case 为 baseline 1,200 s + inject 600 s + recover 120 s，Normal 为 1,800 s 单阶段；因此现有资料支持“约 30 分钟 Normal、约 10 分钟注入”，不支持把历史批次写成“20 分钟注入”。selected17 是另一批：其冻结计划为每 Case 1,800 s 主窗、随机 onset、inject 600 s，不能与 `new_merge` 的固定三阶段直接混说。Endpoint 历史仍只有 1 个 Normal；selected17 没有 `Lv_E` 接口级注入，不能替代接口故障主评估。[旧数据说明](../../AGENTS.md) · [入口映射](../../configs/contract/endpoint_to_service.yaml) · [Endpoint 只读探查](endpoint-rerun-20261101/findings.md) · [selected17 计划](../../data/tt_service_20261017_004546/batch_control/config.json)
- **正例少不等于 AUROC 自动高。** AUROC 衡量正负样本对的排序；重复同一批正例不会改善排序，AP 和 Precision 则会受评测正例占比影响。这里训练是 Normal-only，不是模型从少量有标签正例学了模板。更值得审计的是：正例是否主要来自容易区分的少数事件、负例是否只有一种健康运行、采集或标签是否让正负样本带上与故障本身无关的差异。相邻窗口不能当作独立故障重复。当前证据支持这些风险，不证明 0.99 是泄漏，也未量化各因素贡献。

## P0 · 正式重采前

### TT-01｜同批同窗双层观测与权威归属（采集、派生）

**已知 / 待试采**：`new_merge` Contract 的固定八入口分别映射八个业务服务，Gateway 与数据库不是这张入口表里的父服务；这只说明**旧主实验**没有同服务多入口对照，不证明原始客户端、内部调用或全路由目录只有这些请求。本轮抽查唯一 Normal 的客户端响应文件，11,354 条记录归到八个 method/path 键；未据此推断其他 Case 或全量 Trace。selected17 与 `new_merge` 不是同一采集批次，虽可能保留不同层的原始观测，也没有被验收为同一 `attempt_id`、同一故障事件、同一窗口的权威配对，不能称为 paired。依据：[入口映射](../../configs/contract/endpoint_to_service.yaml)、[Endpoint 探查 §1](endpoint-rerun-20261101/findings.md)；AnoMod `process_tt_traces.py` 按 `endpoint_key` 聚合、由 `service_code` 众数填 `endpoint_service`，Gateway 和业务 Entry 可合并；`tt_endpoint_health` 无权威父服务列。

**修复**（AnoMod 路由/观测；Interface-Health 主键适配）：同一 run 同时采集两层。版本化路由目录，按 `HTTP method + route template` 确定接口 ID、归属服务和生效版本；分开记录 Gateway、实际业务 Entry 和下游依赖。有条件时保存可关联的 `request_id`/`trace_id` 及跨层证据，失败请求没 Trace 时保留原因。两层导出共享 `batch_id, attempt_id, case_id, window_start_ms` 和窗口时钟约定（同一 epoch 15 s 网格，左闭右开），由 `(batch_id, attempt_id, case_id, service_id, window_start_ms)` 连接父服务，并独立标注“被干预组件、直接业务归属、实际受影响/调用依赖”。无请求、采集缺失和无法映射不能混为一类。

**验收**：服务父键唯一、已认领的 Endpoint 窗唯一匹配同 Case 同窗父行，允许多个 Endpoint 对一个服务窗；逐 Case/endpoint 输出关联覆盖率、缺失和歧义。试采包含同一服务下至少两个实际发压接口，并回查原始请求及 Entry；不允许跨 Case、用最近邻补连或把 Gateway 当接口归属。

### TT-02｜独立 Normal 与有证据的难负例（采集、标签、评价）

**已知 / 只改过评价口径**：`new_merge` 唯一 Normal 位于本批最早处，Normal 时长约 1,800 s；这不能替代多个独立 Normal Case。历史 Endpoint expanded pool 还吸收 Fault 参考/非目标窗，不能称作当前整 Case Normal-only。selected17 的采集计划保留 6 个独立 Normal（3 个 block 的前后 Normal）；Interface-Health 当前 Service 主协议再将其划分为 `4 fit / 1 cal / 1 test`，这是采集计划与下游划分两层不同口径。v3 主表的 2,852 个负窗实际全部来自同一个留出 Normal；Fault 注入前参考不进 v3 主表。Interface-Health #41 `2cdff0d` 的 per-case profile 只从**同一个**独立 Normal test 增加到 1,154 个采样窗；1,488 个入选窗中 1,421 个可评分，七个双类故障 Case 用的是注入前代理负例，不是已验证的同阶段难负例。见[旧训练池对照](../../history/entries/030-train-pool-inject-ablation.md)、[per-case 结果](service-20261019/per-case-evaluation-v5-results-20261028.md)。

**修复**（AnoMod 采集矩阵；Interface-Health 划分和标签）：如果 Endpoint 也采用当前 Service 的 Normal-only 协议，Fault Case 的注入前正常窗不能进入 fit/calibration；它最多作为有明确证据时的测试对照，不能替代独立 Normal。因此需要增加的是**独立 Normal Case 的数量**，不是先把唯一 Normal 拉长。建议至少把 paired Normal 分成 fit、calibration 和多个 test Case，并在不同采集块、不同时间位置交错采集；同一批 Normal 采集可同时提供 Service 和 Endpoint 视图，但两个任务的划分和标签仍分别冻结。若资源有限，试采至少验证完整的 Normal 角色分工和独立性，而不是只验证两个 test Normal 后就宣称支持完整 fit/cal/test 协议。Normal Case 的时长应按可用健康窗口数、模型序列长度和跨 Case 独立性共同确定；不能把异常 Case 的缩短方案直接套给 Normal，也不能只靠一个超长 Normal 补足多个独立运行。单个 Normal 从 30 分钟延长到更长，只增加相关窗口，不解决独立运行、日期/负载漂移和误报率泛化问题。另采同负载/相近时间位置、带真实健康证据的对照（可含无实际干预的匹配运行与经证实健康的兄弟接口）。禁止把 Fault 中的注入前、非目标或恢复窗整段填 0。跨运行和同 Case / 匹配对照分表，Fault 不用于拟合、校准、调参。

**验收**：交付 split manifest 与按采集块、Case、服务、Endpoint、证据来源分解的正/负/Unknown 清单；fit/cal/test 无 Case 或时序上下文交叉，至少有多个独立 Normal test。单个 Normal 的 30 分钟应拆成窗口级样本但不计作多个独立 Normal；必须报告 Normal Case 数、每 Case 时长、跨 Case 负载/时间差异和各自误报率。逐 Case 的双类指标只对证据充分的双类 Case 计算，单类保留为不可计算并报告原因。

### TT-03｜故障覆盖、独立事件数和短事件可评价性（采集设计、验收）

**已知 / 待试采**：`new_merge` 的 28→27 是剔除注入期 Trace 缺失的 Gateway KILL（[entry 023，#22](../../history/entries/023-new-merge-dataset-integration.md)）；论文 downstream 26 Case 是另排除 TRANSACTION 的口径，不能代替 Contract 的 27 Case。按 `ep2_0729` 配置，历史接口故障注入目标时长为 600 s（约 10 分钟），不是 20 分钟；实际 metadata 的注入区间也约为 600 s。selected17 没有接口级注入；v3 共同可评分池的 289 个正窗中，TRANSACTION 占 138 个，三个 KILL 合计 6 个，其中 Gateway KILL 仅 1 个（[逐 Case 计数](service-prior-four-20261213/summary.json)）。这 6 个窗不是 6 次独立异常。[历史标签实现](service-20261019/labeling-v2-implementation-20261020.md)只取删除后首次 Ready Pod 和就绪的 Kubernetes 服务端点同时缺失区间内的完整窗。15 s 与 30 s 是允许的最大观测间隔，不是模型窗长：开发期 15 s 容差得到 0 个 KILL 正窗，正式 30 s 容差得到 12 个（输入质量过滤前），不能与 v3 共同可评分数混用。

**修复**（AnoMod 调度与发压；Interface-Health 事件口径）：先定义故障机制 × 目标服务/接口 × 负载/采集块的覆盖矩阵，预设独立重复配额，在可行范围将机制分散到多个目标，恢复核验后再重复。应把“异常暴露时长”和“Case 总时长”分开设计：对可持续故障，优先保证 `600 s` 或试验中的 `1,200 s` 实际注入时长；注入前基线和注入后恢复可以比当前 300 s 更短，以减少负载成本，但必须分别保留足以确认稳态、定位实际 onset、核对注入前同窗请求，以及观察撤除/恢复结果的证据。不能因为这些时段不进入 fit/calibration 就全部删除。当前 `randomized-v2` 是 `total_sec=1800`、`inject_sec=600`、onset `300–900 s`、恢复至少 `300 s`；若改为持续注入 `1,200 s`，要保持相同 onset 范围和恢复预算，主窗至少应为 `2,400 s`，不能只把 `inject_sec` 从 600 改成 1,200。若缩短基线/恢复，则必须同步冻结新的 onset 范围、恢复预算和总窗；600 s 与 1,200 s 结果不能只按“注入时长”解释，除非其余时间协议也相同。`600 s` 与 `1,200 s` 的对照只适用于可持续暴露的机制；单次 Pod KILL、连接中断等瞬时动作按实际生效、传播和恢复事件评价，不人为填充为持续注入。只有当延长能覆盖完整生效、传播、恢复前稳定段且不会把同一事件误当重复时，才采用更长注入；优先增加独立事件和目标/机制覆盖。

**路由发压**：AnoMod 提交版 `TT_collection-scripts/chaos-experiments/endpoints.yaml` 是 4 条目标路由，生成器支持 4 类 HTTPChaos；`TT_collection-scripts/train-ticket-auto-query/test_all_services.py::_run_single_user` 是固定混合业务流，即便有多 worker，也没有指定兄弟接口全程同窗的保证。需给目标和兄弟路由配置可独立检查的负载。正负样本不强配 1:1。

**单次 Pod KILL 专项试采：增加独立事件、减少漏观测，不放宽标签凑正窗。**

- **AnoMod 调度**：单独试采短 Case，不固定 30 分钟。先确认稳态、双就绪和业务流量，保留模型所需连续历史，再随机触发。每个 attempt 只做一次 single KILL，每个目标服务跨采集块独立重复；恢复与清理核验通过后再开始下一次。超时未恢复则停下留证，不自动判健康。repeated-kill 单列，不与单次事件合计。
- **AnoMod 观测**：在 KILL 前后至恢复期间提高 Pod、EndpointSlice 状态和独立业务探针的观测频率，逐请求记录成功、失败和超时。绑定新旧 Pod UID、请求终止与实际终止时刻、替换实例就绪、首个业务成功和持续恢复证据。试采前冻结频率、最大允许间隔和恢复条件；与常规频率对照实测间隔、缺口、业务负载和额外开销，不能仅凭配置判定有效。
- **Interface-Health 标签**：区分终止动作、服务可用性与各接口业务影响。Pod 就绪不等于业务恢复；KILL 不是接口级注入。接口按各自业务证据标注，证据不足记 Unknown；比较同服务多接口传播时须有同窗请求。保留 15 s 模型网格，不按固定时长外扩标签。
- **验收**：逐事件列出观测缺口、满足标签证据的正窗、共同可评分正窗和各步损失原因。保留合格窗的窗口级评价，另报独立事件数、可评分覆盖、事件检出率、替换实例就绪和业务恢复延迟。预先固定检出时限与分母，零可评分窗的事件也须列出；检测延迟从实际终止算到首次可用报警，只有闭窗时间时仅报告离线延迟。

**接口级试采必验：单接口注入，同服务多接口并发。** 仅对目标 Endpoint 注入故障；在同一 Case 内，目标和同一 Service 下至少一个未被注入的兄弟接口都从注入前开始发压，并在注入期间持续并发发送常规业务请求。分别记录每个接口的发压配置、请求终态（含超时、连接失败）与业务结果。按 TT-01 验证注入期确有同窗请求且两接口连到同一父服务窗，不能只检查路由配置或注入前流量。至少验出一组同窗对照：目标接口有独立异常证据，兄弟接口有独立健康证据。未被注入不等于健康；若兄弟接口被波及，按证据记录实际影响，不当作负例；证据不足记 Unknown。

**验收**：对可持续暴露的同一机制，试采至少设置一组当前 `600 s` 协议与一组明确记录 `total_sec`、onset 范围和恢复预算的 `1,200 s` 变体；若保持 onset `300–900 s` 和恢复至少 `300 s`，后者主窗至少为 `2,400 s`；若缩短基线或恢复，按新的冻结时间协议分层比较。预先固定比较指标：实际注入时长与生效延迟、稳定受影响窗口数、注入前同窗请求覆盖、目标请求终态覆盖、Trace/业务证据覆盖、恢复观察长度和事件级可判定性；KILL 等瞬时机制不进入该持续时长对照。

**覆盖与计数**：试采前定各路由最低发送频率和最小同窗覆盖；按注入实际生效区间逐窗对账，不用响应数替代发送数。短到不足一窗的故障按事件区间检查，不强造一个正窗。按批次、机制、目标和块分别列原始 Case/attempt、通过验收的 Case、实际生效/有业务影响/可评分的独立事件，再列窗口分母、Unknown、未评分和失败原因；独立事件按“通过验收的 `attempt_id` + 一个实际注入 episode + 清理完成且无共享残留状态”计数，15 s 窗口、相邻窗口、随机 seed、同一 attempt 内重复 KILL、失败后重试和不同模型运行均不增加事件数。失败 attempt 保留为失败证据，不进入正例事件分母；只有独立 attempt、环境重置、版本/配置、注入身份和质量门禁均可核对时，重复同一机制才计为新的独立事件。以覆盖和独立重复决定补采，不以模型得分或窗口总数决定。正式目标、重复数量和允许的缺口在试采后、看测试成绩前冻结。

### TT-04｜把注入时序与标签尽可能解耦（采集设计、评价）

**已知 / selected17 已改调度，不等于评价去混淆**：本轮从 `new_merge` 26 个 Fault 的 `case_metadata.json` 读到注入开始距主窗起点约 1,203.5–1,203.9 秒。纯时间位置基线 `rel_pos` 在历史口径下 pooled AUROC 0.9340、逐 Case 宏平均 0.9656；#28 的诊断与 #30 的 per-case 归一化不改变固定时序或标签分布。selected17 冻结 plan 已随机 onset 并交错 Normal；Case 内若只取注入前负类与注入中正类（如 #41 的代理对照），随机开始仍改变不了负窗先于正窗。上述证据不证明模型使用了时间。[时间捷径复盘](../../history/entries/027-temporal-confounding-trivial-baseline.md) · [v2 Contract 与主表](../../history/entries/031-contract-v2-percase-normalization.md)

**修复**（AnoMod 调度；Interface-Health 评价）：新 Endpoint 纳入同批随机 onset，随机化故障类型/目标的运行顺序、交错 Normal，并保证不同机制/目标在不同 block 和采集时间位置有重叠；记录随机种子及实际开始/撤除/清理时间，防止某种故障与采集日期、固定流量阶段或配置版本绑定。用 TT-02 的健康对照补足时间位置覆盖。paired 重采必须在同一冻结时间协议内比较 Service 与 Endpoint；若采用 `1,200 s` 变体，单独记录总窗、onset 范围和恢复预算，按协议分层分析，不将 600 s 与 1,200 s 批次合并后只用相对时间位置解释。phase、目标、Case ID 和注入时间只供评价与审计，不作为模型输入。

**验收**：报告实际 onset 和正负窗相对位置分布；用 `rel_pos`、运行顺序等元信息做只读诊断。若简单规则依然高度可分，应调查是采集调度还是评价掩码造成，不能因为脚本配置了随机化就视为通过。

### TT-05｜把干预、业务状态和观测质量分开（采集、标签）

**已知 / 分环节已修**：Interface-Health #24 `717e43e` 修了 `new_merge` Contract 的目标粒度及不可观测目标的训练池吸收闸门；标签仍是注入关联，不是业务状态。旧 `preserve` 曾在后段持续 500，不能用 phase 补健康。selected17 的 Service #35 `21fdc3e` 实现证据和评价范围版本化：v2 有 479 个输入质量过滤前的受控关联正窗；v3 移除 POOL/DNS 的**评价资格**，不改原始标签证据、Normal 划分、模型或阈值。移除原因是机制命中链/实际业务影响证据不足，不证明对应服务健康。[v2 实施](service-20261019/labeling-v2-implementation-20261020.md) · [v3 复评](service-20261019/pool-dns-v3-results.md) · [POOL/DNS 影响复核](service-20261019/pool-dns-impact-verification-20261023.md)

**采集改进 / 待试采**：AnoMod #14 合并版已含探针隔离账本和恢复门禁，但 `agent-docs/tt-collection-review-followup-20261019.md` 的 H3 明确仍需受控业务负载成功率及零成功闸门。selected17 中采用 `baseline-recover-v1` 的 Case 不覆盖故障期下单持久化；不能把该策略倒推到全批（见 TT-09）。部分 Case 曾恢复 checkpoint 通过但终态失败，不能据此把 recover 整段或所有实体标健康。HTTP 状态和响应 hash 都不是独立业务真值。[数据协议](service-20261019/dataset-and-protocol.md) · [Endpoint 探查 §2](endpoint-rerun-20261101/findings.md)

**修复**（AnoMod 探针与验收；Interface-Health 标签）：保留三份可关联证据：故障实际命中/撤除、独立业务探针（关键响应语义、适用场景的写入读回/持久化及恢复检查）、模态覆盖和质量。预先固定证据适用的实体、时段及标签规则；探针若作为独立标签来源，不再作为预测特征，同源阈值也不能冒充独立标签。分开存储 `controlled_exposure` 与业务状态标签，无法判断记 Unknown。

**验收**：逐标签可追溯到证据 ID、来源及适用范围。试采抽查 HTTP 200 但业务失败、控制报告成功但没有实际命中证据、命中但无可验证业务影响、恢复 checkpoint 通过但末端探针失败；在预定健康阶段验收业务成功率和零成功闸门，在故障期保留失败证据而非自动丢 Case。未验证时段或实体不得靠 phase 或模型分数变成真值。

### TT-06｜采集缺失、请求记账和时钟语义（采集、派生）

**已知 / 采集已修、派生未闭环**：`new_merge` 同时代录制器在 `_orig_request` 返回响应后才写，异常退出可不进 `api_responses`，不是可核对的请求分母。selected17 已有客户端 begin/end 账本：本轮抽查 Gateway KILL 的 `load/api_attempts.jsonl`，3,734 条 begin、3,547 条响应终态、187 条 `ConnectionError` 终态，另有 4 条抑制/跳过记录。AnoMod `build_endpoint_health.py` 仍以 `api_responses` 为 RED 聚合入口；其拼接及 Interface-Health `scripts/build_contract.py` 的 Trace×Client 拼接使用 inner join。账本记录到失败，不代表旧 RED 分母已修，也不意味着失败请求无 Trace 的窗进入评分。业务 Entry 与 Gateway 混源另见 TT-01。

**观测限制**：selected17 的 Trace 分片完整性验收不消除 1 ms 查询门槛或业务 Entry 缺失；按 Pod UID/container ID 监督日志流不等于静默健康。资源 R3 共同有效为 41,501/50,575（82.06%，完整资源网格，不是主表评分覆盖率）；实际 scrape 补导与 Prometheus `query_range` 对齐时刻不是同一语义。旧预处理固定 15 s 差分、首点或 reset 填零会掩盖观测不确定性；按 span start 回填结束后才知道的延迟/错误不能证明在线提前量。[Service 数据协议](service-20261019/dataset-and-protocol.md) · [Endpoint 探查 §1–2](endpoint-rerun-20261101/findings.md) · [原始观测语义](../../AGENTS.md)

**修复**（AnoMod 原始观测与 export；Interface-Health 适配）：把请求账本接到 RED 派生，区分已发送、抑制/跳过、各类终态及未决；分别保存 Trace 过滤阈值、日志监督覆盖、事件时间与观测首次可用时间、UTC 同步误差与本机单调计时。资源计数按完整容器/实例身份和实际 `dt` 差分。按 TT-01 输出完整网格，将无请求、来源缺失、关联失败、首点/reset 和不可评分原因分开。缺真实可获得时间的旧产物只主张离线闭窗结果，不以事后回填声称在线可见。

**验收**：逐路由、窗、Case 检查“已发送 = 有唯一终态 + 有原因的未决”，抑制/跳过不进发送数；验证超时、连接失败、无业务 Entry 和日志采集掉线不被静默丢行或填健康。抽查 Pod 重启前后身份、counter reset、跨窗请求和边界时间戳；逐实体、模态和阶段报告覆盖。保留失败 attempt 与验收原因，不能用采集缺失代替业务标签。

### TT-09｜逐 attempt 溯源，隔离原始与派生版本（采集、数据管理）

**已知 / 历史派生漂移已登记**：`new_merge` 曾因 AnoMod 重跑融合改写 189 个 `_pipeline_out` 文件；Interface-Health #31 `9761e1e` 登记已存在的版本，`.dir` 从 `2f049a3d` 到 `9f2080cb`（均为 2,268 文件）。历史逐文件核验 Contract 实际输入零漂移；登记不等于重采或修复源数据。整目录作为 DVC 依赖会让无关派生变化使 build 失效，现象不能泛化为所有实验的输入都变了。[entry 032](../../history/entries/032-new-merge-drift-commit.md)

**已知 / selected17 批内切换**：`batch_control/quality_policy.json` 批内只将资源源点间隔上限从 30 s 放宽至 45 s，源龄和身份间隔仍为 30 s；AnoMod `415df64` 将策略绑定至 attempt。这是验收口径变化，不是抓取频率提升。AnoMod `agent-docs/tt-dataset-status-20261017.md` 记录旧事务超时 attempt 的主负载超时为 10 s、融合注入窗为 0；`7082311` 拆分预算后，合格重试记录为主负载 60 s、probe 10 s，仍属 `all-phases-v1`。`ae6ca99` 引入注入前 drain，合格 HTTPABORT 重试用 `baseline-recover-v1`。见 `batch_control/final_acceptance/acceptance.json`；首个入选 Normal 的两项 timeout 记录为 `null`，不能回填默认值；`failed-preserved-evidence-verification.json` 也记录最早 9 个失败 Normal 缺清理前原件 SHA。归档 `case_orchestrate.py` 的哈希与快照清单一致，但不同于 `3051877`、`917759c` 和 `b275346` 对应的 Git 文件。

**修复**（AnoMod 执行与导出；Interface-Health 版本绑定）：逐 attempt 绑定实际源码/dirty 快照、镜像/工具、解析后配置（超时、探针、质量策略、流量及时间戳）、种子、尝试和验收原因；失败原件也保留。原始、派生、标签、评价各有不可覆盖的版本/manifest、实际输入/输出哈希和上游引用；DVC 依赖限定到实际输入，不把整批派生目录当原始输入。历史无证据字段标 Unknown，不用当前默认值回填。

**验收**：任选试采中通过、失败及变更策略后重试的 attempt，仅凭 manifest 在另一位置定位原始证据并核对哈希、实际策略和验收分母。检查同一原始版本可对应多个派生或评价版本，每个报告可回到唯一输入与公共样本清单，不覆盖原件。

### TT-10｜paired 数据包与现有训推流水线适配（采集、派生、评价）

**已知 / 待实现**：`new_merge` 是历史 Endpoint 批次，selected17 是修复链上的独立 Service 重采；两者没有同一 attempt、同一故障事件和同一时间窗口下的两层样本，不能与未来重采直接拼成一个跨层训练或评价集。未来的 `paired` 不是一张把 Service 与 Endpoint 行混在一起的宽表，而应是一个同步采集包：同一 `batch_id, attempt_id, case_id, window_start_ms/window_end_ms` 下分别保留 Service 和 Endpoint 观测、路由归属、请求/业务证据、标签及 provenance。现有 Service 模型可以只消费 Service 视图；Endpoint-only 可以消费 Endpoint 视图；Endpoint+Service 则需要同窗、稳定父键的联合视图。当前模型主体可能复用，但现有数据入口、Endpoint loader 和评价器不会因采集同步而自动完成这三种视图的派生、缺失处理和划分隔离。

**修复**（AnoMod 原始导出与 Interface-Health adapter/契约）：为每个 paired 批次生成不可覆盖的 `service_view`、`endpoint_view` 和 `endpoint_service_view`，三者共用按 Case/attempt 隔离的 `split_manifest`。Service 视图保留完整 Service×Window 网格和观测掩码；Endpoint 视图保留 Endpoint×Window、无请求/关联失败/采集缺失等状态；联合视图按稳定 `service_id + endpoint_id + window` 关联，允许多个 Endpoint 引用一个 Service 窗，但不允许最近邻、跨 Case 或文件行号补连。Service 标签和 Endpoint 标签分开保存，Unknown、缺证据和不可评分不能填成健康。Interface-Health 为三个视图提供输入 adapter，更新数据集白名单、配置和稳定 ID 校验以识别 paired，但保留旧入口和旧批次的独立配置；不得把 `new_merge`、selected17 和 paired 的行混入同一主训练池或统一指标，跨批迁移只能作为显式的辅助实验。

**验收**：正式重采前用小型 fixture/试采产物，按现有 Service/Endpoint 入口以及拟新增的 Endpoint+Service 入口，实际跑通准备、标签/划分加载、训练、校准、推理、评分和评价的最小链路；若联合入口尚不存在，先以最小 adapter/loader/evaluator 验证，不把“模型代码尚未接入”留到正式采集之后。不要求在 fixture 上证明模型增益，但要求失败时能定位到视图、adapter、标签或评价环节。核对 schema、稳定 ID、Join 基数、重复行、缺失原因和标签分母；同一 `split_manifest` 能生成三个视图，且训练/校准/测试不发生 Case、attempt 或时序上下文交叉。抽查一个 Service 对多个 Endpoint、Endpoint 无请求、Service 观测缺失和 Unknown 的处理；确认 Service 模型不读取 Endpoint 标签或注入元数据，Endpoint+Service 不把 Service 报警作为前置门槛。任一视图无法由 manifest 重建、无法接入对应训推流水线或会破坏旧批次入口时，该批只能作为试采，不能称为正式 paired 数据集。

## P1 · 正式评估前

### TT-07｜冻结新批盲测与验收报告（评价）

**已知 / 历史公共样本已固定，不是新盲测**：Service #52–#54 的 v3 主表以 3,298 合格窗中的 3,141 个共同可评分窗为准（289 正、2,852 负）；负窗来自同一留出 Normal，多个 seed 不是独立采集，不能把其他口径的辅表与主表合并。旧 Endpoint #29 已发现改变训练池会改变评价行集合（14,186 vs 19,566，按公共 ID 对照）；本地历史分数复核里，下游 expanded DeepSVDD 与 v2 融合均有 639 正窗和 16 个双类 Case，但各为 11,284 和 8,132 行，不能从各自 AUROC 的差值推断模态或跨层增益。[#52 汇总](service-prior-four-20261213/summary.json) · [#53 归档](service-prior-off-20261214/result-summary.json) · [#54 评价协议](service-prior-trio-20261215/evidence/evaluation/protocol.json) · [旧公共样本对照](../../history/entries/030-train-pool-inject-ablation.md) · [Endpoint 分数复核](endpoint-rerun-20261101/historical_score_recheck.csv)

**修复**（Interface-Health 评价）：在查看成绩前冻结按采集块/Case 隔离的测试集、模型、阈值、划分、标签和可评分规则。发布原始池→合格池→共同可评分池逐层计数及原因；除 pooled AUROC/AP，报独立 Normal 报警率、固定阈值 P/R/F1、逐机制/目标和事件检出、双类 Case 宏平均，并做按事件等权或去除大 Case 的敏感性分析。相对时间、观测掩码或实体身份只作诊断；诊断高分不自动证明模型泄漏。

**验收**：用试采证据演练发布一份含稳定 ID 和标签哈希的冻结清单，比较项的输入/标签/评分时点与缺失处理可核对；单类和缺分指标显式为不可计算并报告原因，独立事件数不随切窗或 seed 增长。#54 的 Git 归档可核对协议、汇总及哈希；逐样本原件在远端，本轮未读取或复算。

### TT-08｜跨层辅助是否真的有效（派生、评价）

**已知 / 待试采**：旧 `new_merge` 8 个入口没有同服务多接口主对照，selected17 工程验收也没有 TT-03 所需的目标/健康兄弟同窗样本验收。既有融合与单模态结果不能填此缺口；旧 Client 9/12 维公平对照的 Response 增益集中在 PATCH，非 PATCH 的多种基线退步，不能预设添模态就有效（[实验审计入口](service-20261019/README.md)、[历史分数与协议差异](endpoint-rerun-20261101/findings.md)）。

**修复**（Interface-Health 派生与评价）：按 TT-01 固定公共样本，比较 Endpoint-only 与 Endpoint+Service context；统一信息可获得时点，缺服务信息不能把 Endpoint 行从主评价静默删掉，Service 报警不能作 Endpoint 检测前置门槛。若服务聚合直接含目标 Endpoint 同窗证据，标注重复信号并做不含目标接口信号的对照（可分解的特征）；若 Endpoint 拟合依赖服务模型分数，使用独立或按 Normal Case 交叉拟合的分数。

**验收**：用 TT-03 的试采对照验证公共 ID、缺服务上下文的保留/回退规则与信息时点；同窗对照**分别报告目标接口召回率和有健康证据的兄弟接口误报率**，给出两者的独立分母、覆盖及区间来源。受波及的兄弟接口和 Unknown 单列，不纳入健康分母；按接口级/服务级故障来源分层。试采验收报告链路，不要求小样本证明跨层模型增益。

## 正式重采前的四个闸门

1. **同服务同窗对照**（TT-01/03）：先在同一 Case 跑通只注入目标、目标与兄弟持续并发发压，以及同窗父键和实际业务状态验证。
2. **请求和状态证据闭环**（TT-05/06/09）：逐请求对账到派生/评分分母，同时逐 attempt 绑定版本；干预、独立业务状态和观测质量分别验收。
3. **独立重复与时序控制**（TT-02/03/04）：交错多个独立 Normal 和可复验的故障事件，覆盖短事件和合法难负例，验 onset 与标签相对位置；不能靠切更多窗补覆盖。
4. **paired 视图与流水线兼容**（TT-01/08/10）：用同一 manifest 生成 Service、Endpoint 和 Endpoint+Service 三种视图，跑通现有训推入口并核对 Join、缺失、标签和划分；未通过的批次只能作为试采，不能进入正式跨层评价。

## 仍缺的证据

- `new_merge` 每个 Case 的实际采集 commit/dirty 内容和完整解析参数未找到；历史源码只用于陈述当时能力。AnoMod #9 无法读取（查询返回 404），不作为完成证据。
- selected17 已能按 attempt 核对部分实际策略，但没有证据给全部 attempt 绑定完整运行源码、参数和清理前原件哈希；不能把 #14 或单份归档作为整批证明。
- 两批均未验收指定同服务兄弟接口在实际注入区间持续同窗、唯一父键连接和健康对照。缺 POOL/DNS 的充分机制命中与业务影响证据、完整的独立两层状态标签，以及旧观测的真实可用时刻；不能推断非目标健康或在线提前量。
