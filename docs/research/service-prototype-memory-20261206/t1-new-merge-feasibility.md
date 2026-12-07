# T1：new_merge 可行性核实（只读）

日期：2026-12-07
分支：`exp/prototype-memory`
对应：`spec.md` §5.3，`plan.md` T1。

范围：只读。未写代码、未跑模型、未读取任何检测指标或分数。读取了 `data/new_merge`（metadata、目录结构、metric CSV 的列和行计数、trace/日志的文件头和字段计数）、`src/service/` 源码、`wip/prior-gru-ar-rbf-local:configs/service/tt_prior_gru_paired_v3_freeze.json`、selected17 的 `selected_cases.json` 和 `control/` 证据文件结构，以及本机 `outputs/service/` 中已存在的 selected17 fit 产物（只读 `availability_prior.json`）。

## 总体判定

**不可行（严格按 spec §5.3 的要求：与 selected17 v3 同口径标签）。**

原因：v3 标签规则依赖的证据文件（`collection_quality.json`、`load_status.json`、`fault_control.json`、`start_signal.json`、`collection_events.jsonl`、`load/api_attempts.jsonl`、`collection_plan.json`，以及 `runtime_snapshot.json` / `identity_*`）在 new_merge 的 27 个 case 中一个都没有。`load_evidence()` 对 allowlist 内每个 case 会先读这些文件，缺任何一个就抛 `FileNotFoundError`。规则无法原样运行，26 个故障 case 全部不能产出同口径标签。spec §5.3 写明"构造不出来时停下来报告，不另造规则"，所以本 Task 到此停止，回报用户。

补充：用 `case_metadata.json` 的 `inject_*` 与 `target_service` 可以构造一个降级的、只依赖证据的近似标签（见文末"可选降级方案"）。它不是 v3 同口径，是否采用需要用户裁决，本文不采纳。

## 5 项结论摘要

1. 26 个故障 case 的 metadata 五个字段齐全，无缺失。Normal 缺 `target_service`、`chaos_kind`，且 `inject_start_ms` / `inject_end_ms` 键存在但值为 null，这些对 Normal 是预期的。
2. v3 规则依赖 7 类证据文件，new_merge 全部缺失，同口径标签构造不出来。16 个 E 级 HTTP 故障在 metadata 里有 `target_service`，机械上能映射到 service×窗，但 selected17 没有端点级故障先例，语义需另行裁决。
3. metric 与 trace 的原始输入齐全，格式可用；日志只有 kubectl 原始文本，没有 selected17 的 JSONL / registry；还缺 allowlist、handoff、research_service_inputs、collection_quality、control/、load/、probe/ 等。
4. 28 维输入的 25 个服务在 selected17 fit 里全部存在，没有"未知服务"。但资源特征口径（query 时间 vs 校验后的 source 时间）和日志特征（时区、来源格式、需要 selected17 的冻结 Drain 状态）不是原样迁移。
5. Normal 在 15s 口径下 120 窗（service 管线实际用这个），对半切为 60 + 60；10s 口径 180 窗，对半 90 + 90。

## 逐项证据

### (1) metadata 字段

命令：对 `data/new_merge/*/trace_data/case_metadata.json` 逐个解析，检查键是否存在与是否为 null（Python 一次性脚本，输出逐 case 一行，无写入）。

结果：

- 27 个目录都有 `trace_data/case_metadata.json`，且 `case_id` 与目录名完全一致。
- 26 个故障 case：`case_id`、`inject_start_ms`、`inject_end_ms`、`target_service`、`chaos_kind` 全部存在且非 null。缺失项：无。
- `Normal_20260728T161044Z`：缺 `target_service`、`chaos_kind`（键不存在）；`inject_start_ms`、`inject_end_ms` 键存在，值为 null。路径：`data/new_merge/Normal_20260728T161044Z/trace_data/case_metadata.json`。这与 `src/service/protocol.py:load_case_meta`（"inject_* 对 Normal 显式为 null；键必须存在"）一致。
- 与 selected17 metadata 键集的差异：new_merge 只有 19 个键（`anomaly_level, anomaly_type, baseline_sec, case_id, chaos_kind, chaos_yaml, inject_end_ms, inject_sec, inject_start_ms, is_anomaly_case, normal_run_id, recover_sec, recoverable, schedule_mode, target_endpoint, target_service, tt_max_workers, window_end_ms, window_start_ms`）。selected17 还有 `attempt_id, run_id, plan_hash, plan_item_id, planned, actual, collection_status, coverage_status, lifecycle, label_readiness, quality_policy, ...`。`bind_tt_case`（`src/service/preparation.py:89-139`）要求 metadata 含 `attempt_id` 并与 manifest、quality 三方比对，new_merge 缺。
- 分类：`anomaly_level` 分布为 database 3（`tsdb-mysql`）、endpoint 16、performance 3（`ts-preserve-service`）、service 4。KILLPOD 两个 case 的 `chaos_kind` 是 `Schedule`（selected17 同类故障是 `PodChaos` / `pod-kill`，持续约 15 s；new_merge 是 605 s 的 Schedule，语义不同）。

### (2) v3 标签规则依赖的证据

规则来源：

- 冻结文件：`git show wip/prior-gru-ar-rbf-local:configs/service/tt_prior_gru_paired_v3_freeze.json`。它只记录 `evaluation_version=tt_normal_test_and_controlled_positive_v3_pool_dns_excluded`、bundle / acceptance hash、primary_counts（3141 窗，289 正 / 2852 负）和 4 个模型 config 的 sha256，不含规则本身。
- 规则本身在 `configs/service/tt_labels_a_v3_pool_dns_excluded.json` 和 `src/service/labeling/{rules,evidence,expansion,evaluation}.py`。v3 协议关键项：`window_ms=15000`、`expansion_rule=network_and_joint_lifecycle_v1`、`exception_rule=issued_load_transport_exception_overlap_all_services`、`fault_exception_end_rule=end_at_or_before_first_intervention`、`pause_clock_rule`、`evaluation_excluded_cases=[POOL, DNS]`。

规则依赖的证据（`src/service/labeling/evidence.py:load_evidence`，209-441 行）：

| 证据文件（相对 case 根） | 用途 | 引用 | new_merge |
|---|---|---|---|
| `collection_quality.json` | run admission（collection / coverage / processing 状态、errors、Normal 的 cleanup / recovery） | evidence.py:73-97, 322 | 缺 |
| `control/load_status.json` | admission（load errors、attempt_health） | 351 | 缺 |
| `collection_plan.json` | 与 metadata `planned` 比对、Normal / Fault 身份 | 326-339 | 缺 |
| `control/fault_control.json` | 注入区间 `effective_ms` / `removed_ms`、`document.metadata.labels.target_service`、`spec.action`、`apply_requested_ms`、`objects` | evidence.py:372-380；rules.py:105-131 | 缺 |
| `control/start_signal.json` + `collection_events.jsonl` | 干预边界（`first_intervention_requested_ms`、pause 锚点）；决定"pre 窗"负样本 | evidence.py:100-173, 354-369；rules.py:93-99 | 缺 |
| `load/api_attempts.jsonl` | 已发出 load 请求的 transport exception 区间，用于排除负样本窗 | evidence.py:176-206, 382-385；rules.py:148-157 | 缺 |
| `control/runtime_snapshot.json`；`log_data/identity_latest.json` + `identity_events.jsonl` | 网络参与者 / 生命周期扩展正样本 | evidence.py:394-425；expansion.py | 缺 |

另外：

- `candidate_services` 来自 `research_service_inputs/<case>/service15s/research_input_quality.json`（`preparation.py:99-127`），在 new_merge 中没有对应文件（见 (3)）。
- `selected_cases.json` allowlist、`_handoff/*` 校验在 new_merge 中也没有（evidence.py:251-260, 298-300）。
- 窗口对齐方式：15 s 整窗，正样本要求 `start ≤ window_start < window_end ≤ end`（整窗被注入区间包含，rules.py:124），部分重叠为 `partial_boundary` Unknown；负样本为 `window_end ≤ first_intervention_requested_ms`（rules.py:93-99）。

核实命令与输出摘要：

- `for d in data/new_merge/*/; do ls $d; done | sort | uniq -c` 输出 `27 api_responses log_data metric_data _pipeline_out trace_data`：27 个 case 的目录结构完全相同，只有这 5 项。
- `find data/new_merge -name fault_control.json -o -name collection_quality.json -o -name load_status.json -o -name api_attempts.jsonl -o -name collection_events.jsonl -o -name start_signal.json -o -name collection_plan.json -o -name 'identity_*' -o -name runtime_snapshot.json` 输出为空。
- `data/new_merge/` 根下只有 case 目录，没有 `batch_control/`、`_handoff/`、allowlist。

结论：new_merge 每个 case 都不具备 v3 规则所需的证据，**同口径标签不可构造**。

**metadata 里仍有的、与规则相关的信息**（只用于说明可选降级方案，不等于 v3 证据）：

- selected17 里 11 个故障 case 的 `case_metadata.inject_start_ms` / `inject_end_ms` 与 `fault_control.effective_ms` / `removed_ms` 逐个相等（本次核对均为 True）。所以 new_merge 的 `inject_*` 大概率也是 effective / removed，但 new_merge 没有 `apply_requested_ms`。在 selected17 中 `effective_ms - apply_requested_ms` 为 398–6333 ms；new_merge 只能推断，无法验证。
- `api_responses/api_responses.jsonl` 字段是 `timestamp`（秒级）、`method`、`url`、`status_code`、`latency_ms`、`content_length`、`body_hash`。没有 `case_id`、`source`、`event`、`outcome`、`transport_started`、毫秒起止，因此不能替代 `api_attempts.jsonl` 的 transport exception 判据。

**E 级 HTTP 故障（16 个）能否映射为 service 级标签：**

- 16 个都是 `anomaly_level=endpoint`、`chaos_kind=HTTPChaos`，metadata 带 `target_service`（`ts-travel-service` / `ts-travel2-service` / `ts-order-service` / `ts-assurance-service`，每个服务 4 种动作 ABORT / DELAY / PATCH / REPLACE）和 `target_endpoint`（一个具体 `METHOD:/path`）。4 个目标服务都在 25 个候选之内。
- 外部来源（不在 `data/` 内，不受 hash 绑定）`/home/kxz2002/Code/Repos/AnoMod/TT_collection-scripts/chaos-experiments/Lv_E_HTTPABORT_travel.yaml` 的 label 里确有 `target_service: ts-travel-service`、`anomaly_level: endpoint`，`mode: all`，`path` 精确到一个接口。
- 机械上：v3 规则以 `target_service` 取"整个 service×窗"为正样本，所以 E 级能被映射到 service 窗。语义上：selected17 没有端点级故障，该映射把"一个接口被注入"当作"整个服务窗被暴露"，在 selected17 里没有先例。这与 CLAUDE.md "注入对象和时段仅是受控暴露证据，不是完整状态真值"一致，是需要用户裁决的口径问题。
- 无论是否映射，E 级 case 仍然缺 (2) 表里的证据文件，所以在 v3 同口径下它们同样不可构造。

### (3) service 预处理原始输入与目录结构差异

selected17 要求的入口：`src/service/preparation.py:selected_tt_inventory`（28-86）读 `_handoff/migration_summary.json`、`_handoff/path_map.json`、`batch_control/final_acceptance/selected_cases.json`，并对每个 case 调 `bind_tt_case`（89-139），后者要求 `batch_control/research_service_inputs/<case>/source_manifest.json`、`service15s/research_input_quality.json`、`service15s/features.parquet`（hash 绑定）以及 `_audit_implementation` 里的历史实现快照。

new_merge 的原始输入情况：

| 模态 | selected17 | new_merge | 判断 |
|---|---|---|---|
| metric | `metric_data/*_metrics_<ts>.csv`，含 `sample_timestamp_ms`、`sample_status`、`case_id`、`attempt_id`、`identity_status` 等列；另有 `research_service_inputs/<case>/…raw_source_supplement.csv` 和投影 | `metric_data/<case>_metrics_<ts>.csv`，只有 `timestamp`（query 时间，15 s 网格）、`datetime`、`value`、`container`、`pod`、`id`、`cpu`、`job`、`namespace` 等 | 缺校验后的 source 时间，只能用 query 时间口径 |
| trace | 单个 merged JSON（`trace_data/<case>_skywalking_traces_*.json`，30 slice） | 单个 merged JSON（7 slice，Normal 885 MB），`spans[]` 含 `node_id`、`service_code`、`type=Entry`、`start/end_timestamp_ms`、`duration_ms`、`is_error` | 字段与 `entry_observations`（modality_preparation.py:201-219）所需一致，可用 |
| log | `log_data/streams/*.jsonl`（含 `case_id`、`source_timestamp` 带时区、`raw_line`、`segment`、`replay`）+ `stream_registry.json` + `identity_*` | `log_data/<case>/<pod>/<pod>_stream.log`（kubectl 原文，行首是 Spring 本地时间 `2026-07-29 00:40:54.776`，无时区；含启动 banner 与无时间戳的续行）+ `kubernetes_events_*.json` | 格式不同，见下 |
| 校验 / 绑定 | `selected_cases.json` allowlist、`_handoff/*`、`dataset_copy_manifest.jsonl`、`collection_quality.json`、`collection_events.jsonl`、`control/`、`load/`、`probe/`、`collection_plan.json`、`chaos_*.yaml` | 全部没有。`new_merge.dvc` 只记录目录 md5 | 缺 |

metric 细节（`data/new_merge/Normal_20260728T161044Z/metric_data/*.csv`，只做了行计数和去重统计）：

- 5 个资源指标（`container_cpu_usage_seconds_total`、`container_memory_usage_bytes`、`container_memory_working_set_bytes`、`container_spec_memory_limit_bytes`、`container_processes`）都在，各 17908 行。25 个应用 pod 均有数据，限定 `container==服务名` 后每个 pod 121 个时间戳，间隔恒为 15 s，`cpu` 标签仅 `total`，`job=kubelet-cadvisor`，`namespace=default`，每个 pod 唯一 `id`。
- 这与 `src/service/metrics.py:build_metric_windows` 的输入形态一致（minimal_v1 当时就是用它在 new_merge 上构造 R3 特征）。但 selected17 的特征是用 `0-audit_service_research.py:24-55` 里的投影生成的：用 `sample_timestamp_ms` 替换 `timestamp`，并要求 `query-source ∈ [0, 30000] ms` 且 `sample_status=valid`。new_merge 没有这两列，所以拿到的只是 query 时间语义（metrics.py 文件头自己写明"query timestamps do not establish freshness"）。数值最多可能陈旧 30 s，和 selected17 不是同一口径。
- 本次未跑 `build_metric_windows`，所以 new_merge 的 `resource_valid` 窗数未知。

trace 细节：Normal 的 span `start_timestamp_ms` 范围 1785255048653–1785256856287，落在 case 范围 [1785255051635, 1785256860279] 的边缘附近，可以进入 15 s 网格。`tt_modalities`（modality_preparation.py:346-430）要求路径出现在 `dataset_copy_manifest.jsonl` 里，new_merge 没有，需要新 adapter，但解析逻辑（`iter_top_array` + `entry_observations` + `execution_windows`）可复用。

log 细节（Normal，25 个应用 pod 各有 `_stream.log`）：

- 行首时间无时区。从 metadata 看 window_start_utc 为 16:10:51Z，日志最后一行为 00:40:54（同一个 case），推断本地时区为 UTC+8，但这是推断，不是证据。
- `log_events`（modality_preparation.py:460-518）要求每条记录有 `case_id`、带时区的 `source_timestamp` 并且 `raw_line` 以其开头；new_merge 的 `.log` 不满足。`blocked_tables` 里的 `BLOCKED_LOG_TIMEZONE` 就是同一问题的历史记录。
- 无 `stream_registry.json`，所以 `collection_window_status` 不能证明收集覆盖；但对模型输入而言 `log_valid` 只取决于该窗是否有已解析事件（logs.py `_statistics_frames` 要求 `quality_status=="OBSERVED"`），所以影响有限。

**与 selected17 的结构差异，一句话：** selected17 是"采集控制面证据 + 校验后的 source 时间 + 带时区 JSONL 日志"的完整批；new_merge 是旧采集器的裸输出（metric CSV、trace JSON、kubectl 文本日志、client 侧 api_responses），没有控制面证据，也没有 hash 绑定。

### (4) 28 维输入能否用 selected17 fit 的预处理参数原样构造

28 维定义（`src/service/modeling/temporal.py:88`，输入 `context.shape[-1]==28` 见 temporal.py:161-172）：12 个值（3 资源 + 5 执行 + 4 日志统计，`arcsinh` 后）+ 12 个掩码 + 3 个可用性 + 1 个历史有效位。

逐段核对：

- 资源 3 项（`cpu_cores`、`memory_usage_ratio`、`process_count`）：用 selected17 的 `NumericState`（`numeric.py:fit_numeric` / `transform_numeric`）按服务 mean / scale 标准化，机制上可以套用。但输入是 query 时间口径（见 (3)），与 selected17 fit 的口径不同，属于有迁移风险的原样套用，不是严格同口径。
- 执行 5 项：trace 字段一致，可套用。
- 日志 4 项（`event_count`、`matched_template_count`、`max_matched_fraction`、`unmatched_count`）：依赖 selected17 fit 出来的冻结 Drain3 模板状态与 `LogStatisticsState`（`logs.py:fit_logs`、`fit_log_statistics`、`transform_log_statistics`）。该状态在 selected17 的 prepared 产物里，**本机没有**（`outputs/service/*/data/` 为空；`model-task9-prepared-20261027-pool-dns-excluded` 因缺 revision 失败，只留 `status.json`）。状态是否在 gpu-b 上、能否复用，本次无法核实。并且日志输入需要新 adapter（时区、格式），不是原样。
- 可用性 3 项 + 先验：`availability_prior.json`（本机 `outputs/service/temporal-multiseed-a7e7794-gru-seed42-20261023-a/run/availability_prior.json`，selected17 fit 产物）有 25 个服务键，每个服务一个长度 8 的计数向量。

**selected17 fit 里不存在的服务：无。**

- 25 个应用候选在 selected17 的 17 个 case 中完全相同（`research_input_quality.json` 逐个核对，并集 25，每个 case 25 个、2975 窗）。
- new_merge 的 25 个应用 pod 名去掉 hash 后与这 25 个服务一一对应（Normal 的 `log_data` 下 25 个 `ts-*-service-*` 目录；metric 里 25 个 pod）。
- `nacos`、`tsdb-mysql`、`rabbitmq` 等基础设施不在候选网格里，不会进入模型输入。

回退机制（假设将来遇到未知服务，仅作记录）：

- 数值：`numeric.py:130-136`，服务不在 state 里则 `mean=None`，掩码置 False，值置 0.0。
- 日志统计：`logs.py:transform_log_statistics`（686-717），服务缺失或 `available=False` 则掩码置 False，值置 0。
- 可用性先验：`availability.py:243-245`，`per_service` 范围下缺服务计数**直接抛 `ValueError("Missing service Normal-fit prior counts")`，没有回退**；只有 `scope="global"`（252-256 行，聚合所有服务计数）才有统一分布。主模型配置 `tt_temporal_prior_gpu_b_v1.json` 的 `availability_prior.source` 是 `normal_fit_per_service`，所以走 per_service。
- 本次实际不触发，因为 25 个服务都在。

同时记录一条不影响 28 维构造的事实：selected17 里部分服务的可用性分布只有"仅资源"一种模式（例如 `ts-cancel-service`、`ts-execute-service`、`ts-notification-service`、`ts-preserve-other-service`、`ts-rebook-service` 的 pattern=4 计数几乎为全部）。new_merge Normal 的 trace 文件里（按 `"service_code"` 出现次数计，未区分 span 类型）`ts-notification-service` 只有 5 次，`ts-cancel/execute/preserve-other/rebook` 为 0 次，与 selected17 的模式方向一致（未逐项核对）。

### (5) Normal 窗口数

`Normal_20260728T161044Z`：`window_start_ms=1785255051635`，`window_end_ms=1785256860279`，时长 1808.644 s（`data/new_merge/Normal_20260728T161044Z/trace_data/case_metadata.json`）。

按 `src/service/modality_preparation.py:full_grid`（45-55：首窗向上取整、末窗向下取整，只保留完整窗）：

| 口径 | 窗数/服务 | 首窗起点 | 末窗终点 | 对半（前 / 后） | 服务×窗（25 服务） |
|---|---|---|---|---|---|
| 15 s | **120** | 1785255060000 | 1785256860000 | **60 / 60** | 3000（每半 1500） |
| 10 s | 180 | 1785255060000 | 1785256860000 | 90 / 90 | 4500（每半 2250） |

**service 管线实际用 15 s**：`STEP_MS = 15000`（modality_preparation.py:20）、`validate_grid` 要求 15 s（22-33）、`configs/service/tt_labels_a_v3_pool_dns_excluded.json` 的 `window_ms=15000`、`configs/service/tt_temporal_prior_gpu_b_v1.json` 的 `window_ms=15000`。10 s 口径仅是 `_pipeline_out/tt_*_10s.csv`（endpoint 管线产物）里的口径，与 service 无关。作为交叉检查：`_pipeline_out/tt_fused_15s.csv` 有 120 个不同 `timestamp_window`，`tt_fused_10s.csv` 有 179 个（比理论 180 少 1，endpoint 管线自己的取整）。对照 selected17 Normal 每服务 119 窗（`research_input_quality.json` 的 `expected_windows`），差别来自采集时长。

一个影响后半段的注意点：模型上下文是 `strict_past_same_case_service_split`（`temporal.py:117-130`，历史按 (case, service, partition, window) 查），不跨划分边界。对半切后，后半段每个服务的前 4 个窗历史不完整（`context_windows=4`），其历史有效位为 0；前半段（校准）的起头同理。这是协议行为，不是缺陷，但需在 T7 / T8 报告里注明后半段负样本里有 4×25=100 个窗是部分历史。

## 可选降级方案（未采纳，仅供用户裁决）

仅当用户明确同意"放弃 v3 同口径、改用 metadata 级近似标签"时才有意义。规则只依赖 metadata 证据，不依赖任何分数：

- 纳入条件（全部满足）：
  1. `inject_start_ms`、`inject_end_ms` 为整数且 `window_start_ms ≤ inject_start_ms < inject_end_ms`。
  2. `target_service` 属于 25 个候选。
  3. `chaos_kind != "Schedule"`（KILLPOD 是 Schedule 且 `recoverable=false`，在 selected17 对应 `instantaneous_operation` Unknown；new_merge 的 605 s Schedule 语义未知）。
  4. 不在 v3 的 `evaluation_excluded_cases` 类型内（POOL、DNS）。
  5. 不是 minimal_v1 已查看的 3 个 case（P_CPU_preserve、KILLPOD_order、KILLPOD_preserve），即 spec §5.3 已有的剔除。
- 按此规则：纳入 19 个故障 case = 16 个 E 级 HTTP + `Lv_P_DISKIO_preserve` + `Lv_P_NETLOSS_preserve` + `Lv_S_HTTPABORT_preserve`；排除 7 个 = 3 个 D 类（`tsdb-mysql` 不在候选，不满足条件 2；`TRANSACTION_timeout` 在 selected17 要靠 `runtime_snapshot.json` 做网络扩展，此处无证据）+ `Lv_S_DNSFAIL_preserve_no_order`（条件 4）+ 上述 3 个已看过的 case。
- 正样本：目标服务窗 `inject_start_ms ≤ window_start` 且 `window_end ≤ inject_end_ms`（与 v3 一致的整窗包含）；部分重叠为 Unknown。
- 负样本：Normal 窗，以及故障 case 中 `window_end ≤ inject_start_ms - 30000` 的窗。30 s 是为了覆盖 selected17 中 `effective_ms - apply_requested_ms` 最大 6333 ms 的差距并留余量，这个数值本身是推断，不是 new_merge 的证据。
- 无法复现的部分：admission（`collection_quality` / `load_status`）、transport exception 排除、pause 边界、网络 / 生命周期扩展。这些缺口会让该标签比 v3 更宽松，不能与 v3 指标并列。

这属于 spec §5.3 禁止的"另造规则"，所以仅作选项列出，需用户明确批准并相应修改 spec 后，才能进入 T7/T8 的 E2 部分（T2 只用 selected17，不受影响）。

## 未完成 / 未核实项

- 没有运行 `build_metric_windows` 或任何管线代码，因此 new_merge 各 case 的 `resource_valid` 窗数、与 selected17 数值分布的差异未知。
- selected17 的 `NumericState`、冻结 Drain 状态、`LogStatisticsState`、checkpoint 本机找不到（`outputs/service/*/data/` 为空），是否在 gpu-b 未核实；这影响 (4) 中日志 4 维是否能"原样"构造。
- 日志时区 UTC+8 是依据 metadata UTC 时间与日志本地时间的对比推断。
- E 级 HTTP 的 yaml 取自 `AnoMod` 仓库，只确认了 `Lv_E_HTTPABORT_travel.yaml` 和 `Lv_S_HTTPABORT_preserve.yaml` 两个；其余 14 个 E 级 yaml 的 `target_service` 以 metadata 为准，未逐个对照。

## 与 spec 的偏差

无。本 Task 未修改 spec / plan，未写代码，未读取任何检测指标。判定"不可行"是 spec §5.3 已预留的停止条件。
