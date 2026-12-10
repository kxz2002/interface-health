# T1 事实核实（PAF / PAF-G）

日期：2026-12-09　分支：`exp/service-paf-20261209`（HEAD `f257d4d`）　范围：只读；未 ssh gpu-b；未改任何已有文件；未跑模型。
本机行号均针对当前工作树。前序 `docs/research/service-prior-module-20261207/t1-facts.md` 以下简称"前序 t1"。

## 1. gpu-b prepared 存在性与 lists_hash

**待 gpu-b 恢复后核实。** 未 ssh，未猜。本机只有 `outputs/service/model-task9-prepared-20261027-pool-dns-excluded`，其 `status.json` 为 `failed`（`Production text requires a fixed 40-hex revision`），不是 refilter prepared，不可用。`t9_summary.json:175` 记录路径 `.../model-task9-prepared-20261208-v3-refilter`，仅此。

## 2. Normal 角色划分（seed 1/2/42）

结论：**三 seed 完全相同，与 spec §4 一致。**

- 划分由标签协议固定：`configs/service/tt_labels_a_v3_pool_dns_excluded.json` 的 `normal_splits`：fit = `Normal_20261017T020706Z_95064d21e8204018`、`Normal_20261017T110632Z_4c14d1c71d664ca9`、`Normal_20261017T115148Z_cc9a6da5e99a4263`、`Normal_20261018T030819Z_9adec05d73684fb6`；calibration = `Normal_20261018T035358Z_4496c85fde8e4f6e`；test = `Normal_20261018T153211Z_e448a74ed7104ebd`。`src/service/labeling/evidence.py:304-306` 校验、`:436` 使用。
- 本机复核（命令：`python -I` 读 `outputs/service/temporal-multiseed-a7e7794-gru-seed{1,2,42}-20261023-a/run/fit_ids.json`，与 `.../tt-labels-a-v3-pool-dns-excluded-20261027-reviewed/labels/labels.parquet` 联接）：三 seed `fit_ids.json` 均 10148 条、sha256 前 12 位 `90c98801350d`。逐 Case：`020706Z` 1593、`110632Z` 2847、`115148Z` 2851、`030819Z` 2857（合计 10148）。`run/calibration_scores.parquet`：`035358Z` 2853；`run/scores.parquet` 中 `153211Z` 2852。与 spec §4、前序 t1 §2 一致（前序出处文件仍在仓库）。
- 内部验证留出的"最新完整 Normal"：`src/service/modeling/temporal_tuning.py:33-37`（`normal_case_split`）取 fit Case 中 `window_start_ms` 最小值最大者；四个 Case 最早窗起点为 1792202910000 / 1792235250000 / 1792237980000 / 1792292985000，最大者是 `Normal_20261018T030819Z`。**确认。**（`:30` 要求恰好 4 个 fit Case。）
- 1593 的原因沿用前序 t1 §2（1300 Unknown + 82 掩码无效），未重新核对原始异常事件，只核对了窗数 1593。

## 3. v3 标签计数

结论：**成立。** 来源：`outputs/service/tt-labels-a-v3-pool-dns-excluded-20261027-reviewed/labels/{labels,evaluation}.parquet`（本机，已提交为 outputs 不进 Git；仓库内文档证据为前序 t1 §3、`docs/research/service-20261019/pool-dns-v3-results.md`）。

- `evaluation_eligible` 联接 `label`：label0 2975（含 calibration/Normal 等 eligible）、label1 **323** → eligible 正窗 323。
- 与 A0 `scores.parquet` 联接后已评分：负 **2852**、正 **289**（`t9_summary.json` 每个 A0 run 亦记 `positive 289 / negative 2852`）。
- 已评分正窗逐 Case（eligible 正窗 → 已评分）：TRANSACTION 156→138；CPU 39→39；DISKIO 38→38；NETLOSS 39→34；HTTPABORT 39→34；KILLPOD gateway 3→**1**；KILLPOD order 5→**3**；KILLPOD preserve 4→**2**。8 个有正窗的故障 Case，KILLPOD 1/3/2，**与 plan 一致**。
- 评价集中只出现 Normal 与上述 8 个故障 Case；`Lv_D_CONNECTION_POOL_exhaustion`、`Lv_S_DNSFAIL_preserve_no_order`（POOL/DNSFAIL）和 `Lv_D_cachelimit` 在 evaluation eligible 中均无行，即 POOL/DNSFAIL 被排除、cachelimit 无正窗（`labels.parquet` 里这三个 Case 存在但不 eligible）。
- 按 sample 范围：`splits.parquet` 为 fit 11900 / calibration 2975 / test 35700（整表网格，未剔除 Unknown/无效，与 10148/2853 不同口径，勿混）。

## 4. A0 旧 v3 数字出处

结论：**是 `t9_summary.json` 中已存值，不是重算。** `docs/research/service-prior-module-20261207/t9_summary.json` 的 `aggregate.a0`：`ap.mean 0.90894`、`ap.stdev 0.016929`、`auroc.mean 0.98964`、`auroc.stdev 0.0020741`（stdev 为样本标准差口径，未核对 ddof，三个 run 值 AP 0.9245/0.9114/0.8909 手算与 0.0169 吻合 ddof=1）；`q99_recall.mean 0.8039`、`q99_fp.mean 35.33`。文字出处：`t9-e1-results.md:13,35`、`history/entries/053-gaf-gpg-v3-negative.md:12,23`。该 summary 的 prepared 是 `.../model-task9-prepared-20261208-v3-refilter`（`:175`），commit `a8689740`。

## 5. 端点数据只读核对

方法：只按 `batch_control/final_acceptance/selected_cases.json` 的 17 个 case（`cases[].source_metadata`、`pipeline_csvs[].path`）读取；`trace_data/case_metadata.json` 读全文（小），`tt_traces_red_15s.csv` 只 `usecols` 三列。脚本在 /tmp，未写入 data/。

- 11 个故障 Case 的 `trace_data/case_metadata.json`：`target_endpoint` 全部为 `null`（键存在，值 None）；`target_service` 有值（tsdb-mysql / ts-preserve-service / ts-gateway-service / ts-order-service）。6 个 Normal 无这两个键。**确认。**
- 11 个故障 Case 的 `tt_traces_red_15s.csv`（2658–3795 行）：`is_target_endpoint` 非空数 0（全 NaN）；`weak_is_anomaly` 唯一值 [0]；`label_confidence` 唯一值 ['unknown']。**确认。**（Normal 未读这三列。）
- 17 个 Case 的 `pipeline_csvs` 列表中均含 `tt_fused_15s.csv`、`tt_endpoint_health_15s.csv`、`tt_traces_red_15s.csv`（allowlist 路径名核对）。**确认。** 未逐一核对磁盘上文件存在与 sha256，只核对了 allowlist 声明加上 11 个故障 traces CSV 实际可读。

## 6. 代码接入点（`src/service/modeling/temporal.py` 与脚本）

### 6.1 `--method gru` 是否足以走 `training.architecture`

**是。** `scripts/service_temporal_model.py:262-263`：config 含 `training.architecture` 时要求 `method == gru`；`:349` 起 `method==gru` 调 `train_temporal`，由 `build_temporal_model` 按 `settings["architecture"]` 分发。但**配置校验是白名单，新架构不能只改 temporal.py**：
- `ARCHITECTURE_SCHEMAS`（`:49-54`）：新增 `schema_version -> architecture` 两项（paf_flow、paf_g_flow）；`validate_temporal_config` 的 `training_keys`、上下文窗口/hidden 校验（`:96-166`）按架构写死，新架构必须在此放行。
- **`:136` 硬编码 `config["score"] != "masked_value_mse_plus_modality_bce"` 即拒绝。** 联合 NLL 若在 config 写 `score: "joint_conditional_nll"` 会被 `ValueError("Unsupported temporal experiment protocol")` 拒绝；要么放宽该条件（按架构），要么 config 里保留旧字符串（会语义误导）。需主会话决定（见末尾）。其余 score 字段无其它硬编码（`evaluation.py:_scores` 只要求 `sample_id`、`score` 存在且有限）。
- `:102-107` 对 gaf/gpg 单独加 training key；PAF 的 flow 超参若写入 config 需同样加键（否则 `set(config["training"]) != training_keys` 拒绝）。

### 6.2 函数位置与 PAF 需新增的分支

| 函数 | 位置 | PAF 需要新增 |
|---|---|---|
| `temporal_inputs` | `temporal.py:22-158` | 无（输出已含全部所需张量） |
| `TemporalPredictor`（A0 前向） | `:188-239` | 不改（spec 要求字节级不变） |
| GAF 条件/模块（模板） | `:242-322` | — |
| GPG（模板，含 metadata/verify） | `:325-422` | — |
| `temporal_loss` | `:425-432` | A0 路径不改；PAF 不经此函数（前向输出不是 (prediction, logits)） |
| `build_temporal_model` | `:597-661` | 新增 `if architecture == PafModel.architecture ...` 分支，校验 context 形状 (4,28)、hidden 32、无 text |
| `temporal_model_metadata` | `:664-705` | `architecture=` 的 isinstance 链（`:666-679`）对未列类型回落为 `"shared_gru"`，**必须新增 PAF/PAF-G**，并写入 spec §5.7 字段 |
| `restore_temporal_model` | `:708-756` | `:731-734` 对非 shared_gru 要求 metadata 且 architecture 相符；需新增 PAF 元数据校验（类似 `verify_gpg_metadata` `:413-422`），不一致报错 |
| `_model_forward` | `:759-773` | 现返回 `model(context, prior_logits, text_context, **extra)`；PAF 需返回别的结构，需在此或其下游分流 |
| `_fit_indices` | `:776-788` | 无 |
| `modulation_diagnostics` | `:791-836` | 可选；非 GAF/GPG 返回 `{}` |
| `train_temporal` | `:839-904` | `:872-878` 的损失计算 `temporal_loss(prediction, logits, ...)` 需按模型类型换成 NLL；`:892` 诊断 isinstance |
| `score_temporal` | `:907-943` | `:930-933` 用 `temporal_loss` 取 `(score,value_loss,availability_loss)` 并写三列；PAF 需写 NLL 三列加 `nll_binary`、`nll_numeric`，`:938` 的 `frame[["score","value_loss","availability_loss"]] = scores` 是 3 列硬编码赋值 |

`_model_forward` 与 `score_temporal` 均传入完整 tensors（含 `values`、`observed`、`availability`），PAF 的 NLL 需要当前窗 `x/m/a`，在 `train_temporal`/`score_temporal` 内已有（`tensors["values"|"observed"|"availability"]`），不需要新增数据通道，只需在调用处分流。

### 6.3 `temporal_inputs` 张量名与形状（N=样本数）

| 键 | 形状/类型 | 来源 |
|---|---|---|
| `context` | (N,4,28) float32 | `:94-109,128-129`；history 窗 `context[i, 4-lag, :-1]=features[prev]`，末位 `=1.0` 有效位；缺历史则全零 |
| `values` | (N,12) float32 | `:79-83`：`arcsinh`，未观测置 0 |
| `observed` | (N,12) bool | `:77` |
| `availability` | (N,3) float32 | `:84-86` |
| `features` | (N,27) | `values(12)+observed(12)+availability(3)` `:87` |
| `prior_logits` | (N,3) float32 | `availability_prior_logits`（`availability.py:62-101`，`float32`）；无 prior 时 `zeros` |
| `feature_order` | list[str] | `RESOURCE+EXECUTION+columns` |
| `text_context` | None（本任务） | — |

**列顺序与 spec §5.1 一致：** `values = concat([numeric[RESOURCE+EXECUTION], stats(4)])`，`observed = concat([masks, stat_masks & log_mask])`；`RESOURCE=["cpu_cores","memory_usage_ratio","process_count"]`、`EXECUTION=[observation_count,duration_mean_ms,duration_p95_ms,duration_max_ms,error_rate]`（`training.py:23-30`）；log 统计 `LOG_STAT_FIELDS=(event_count,matched_template_count,max_matched_fraction,unmatched_count)`（`logs.py:27-32`）。即 RESOURCE(3)+EXECUTION(5)+LOG_STATS(4)=12。

**28 维布局核实：** `[0:12]` 数值、`[12:24]` 掩码、`[24:27]` 可用性（顺序 resource, execution, log：`availability = stack([masks[RESOURCE].any, masks[EXECUTION].any, log_mask])`）、`[27]` 窗口有效位。与 `gaf_condition`（`:255-263` 取 `[24:27]` 与 `[27]`）、`latest_observed_values`（`:161-168`）使用方式吻合。**spec §5.1/§5.4 的 H 就是 `context`，π 就是 `prior_logits`，当前窗 `a/m/x` 就是同一批次的 `availability/observed/values`，无冲突。**

小说明（非冲突）：log 维的 `m` 为 `stat_masks & log_mask`，而 a_log=log_mask；因此 `a_log=1` 不蕴含 4 个 log 统计维全观测，但 `a_log=0` 蕴含这 4 维 m=0。资源/执行的 `a=any(m)`。这与 spec §10 维度级遮蔽"重算 a_j"一致；模态级遮蔽（a=0 则该模态 m=0）也与数据生成一致。

### 6.4 `score` 字段校验

- 配置层：见 6.1，`joint_conditional_nll` 会被拒（`service_temporal_model.py:136`）。
- 评价层：`src/service/modeling/evaluation.py:36-45` 只要求 `sample_id`、`score`，有限、无重复。无列名白名单；`availability_loss`/`value_loss` 列不被评价层要求。
- 运行 provenance：`:421` `model_version = schema_version + "-" + method`。

### 6.5 `service_gru_normal_validation.py` 与 spec §9 G1 的冲突

- `--architecture` 的 `choices`（`:46-56`）与 config 路径模板 `configs/service/tt_temporal_prior_gru_{architecture}_gpu_b_v1.json`（`:67-69`）：PAF 需新增 choice 与同名配置文件（`paf_flow`/`paf_g_flow` 不符合 `tt_temporal_prior_gru_*` 前缀习惯但可沿用）。`PAIRED_ARCHITECTURES`（`:25`）控制是否同时跑 baseline。
- 该脚本 `:89-94` 训练，`:95` `score_temporal(model, inputs, audit["validation_ids"])`，**只在训练结束后评一次**；逐 epoch 只有训练损失 `history[].mean_loss`（`temporal.py:880-885`）。
- 输出 JSON：`artifacts["normal_validation_results"] = results`（`:145`），经 `_publish`→`runs.py:218-230` 非 Path 值写入 `run/normal_validation_results.json`（该名不含 "report/list/preprocess"，落在 `run/`）。每行字段：`candidate, seed, validation_windows, validation_loss, value_loss, availability_loss, architecture_metadata, unknown_service_windows, training_history`。其中 `validation_loss = scores.score.mean()`（单个标量，**最后 epoch** 的验证值），`training_history` 是 `[{epoch, mean_loss, elapsed_seconds, (diagnostics)}]`。
- **冲突：spec §9 G1 引用 `normal_validation_results.json` 的逐 epoch `validation_nll[0:50]`，现有代码不产生。** 现有只有逐 epoch 训练 `mean_loss` 与结束时的单个验证标量。要实现 G1 必须新增逐 epoch 验证评分（需要 `train_temporal` 的 `progress` 回调拿到 model，或在 `train_temporal` 增加验证数据参数），字段名 `validation_nll` 也不存在。属需新代码，不是纯配置；见偏差 1。
- 另：`prepare_inner` 同 `temporal_tuning.py:50-`，G1 的 `validation_ids` 来自 `audit["validation_ids"]`。

### 6.6 checkpoint `architecture_metadata` 结构

`temporal_model_metadata(model)`（`:664-705`）返回 dict：`architecture`、`service_vocabulary`（`getattr(model,"service_vocabulary",[])`）、`parameter_count`、`service_bias_norm`、`service_bias_norms`；GAF 追加 `condition_mode`、`constant_condition`；GPG 追加 `GPGPredictor.architecture_metadata()`（`:377-387`：`architecture, neighbor_mode, neighbors_sha256, neighbor_dim, encoder_dim, gate_bias_init` 等）。checkpoint 由 `service_temporal_model.py:358-373` 保存：`model_state, config, fit_ids, architecture_metadata, [availability_prior]`；normal_validation 另存 `settings`（`:109-117`）。

### 6.7 GAF / GPG 接入模板（entry 053）

- 模型类继承 `TemporalPredictor`，带类属性 `architecture`；`build_temporal_model` 分支（GAF `:622-640`、GPG `:641-653`）；metadata 分支（`:696-704`）；restore 分支（`:736-756`）+ `verify_gpg_metadata`；`train_temporal` 诊断（`:892`）；配置侧 `ARCHITECTURE_SCHEMAS` + `validate_temporal_config` 白名单（`service_temporal_model.py:49-54,102-107,161-171`）；配置文件 `configs/service/tt_temporal_prior_gru_{gaf,gpg_*}_gpu_b_v1.json`；`service_gru_normal_validation.py` 的 `--architecture` choice；测试 `tests/test_service_gaf.py`、`test_service_gpg.py`。
- 差异：GAF/GPG 都**保持 `(prediction, logits)` 前向与 `temporal_loss`**，所以 `train/score` 无需改。PAF 是首个改变前向输出与损失的架构，改动面比模板大：`train_temporal`、`score_temporal`、`_model_forward` 的调用方都要分流。

## 7. 磁盘 I/O 字段（可选）

只读核对 `Lv_P_DISKIO_preserve_20261018T013644Z_707c577ddacf4703_em/metric_data/*_metrics_*.csv` 的 `metric_name` 列（仅读该列），共 14 个指标名：`container_cpu_usage_seconds_total`、`container_memory_usage_bytes`、`container_memory_working_set_bytes`、`container_processes`、`container_spec_memory_limit_bytes`、`kube_pod_container_info`、`kube_pod_container_state_started`、`kube_pod_container_status_restarts_total`、`kube_pod_info`、`kube_pod_owner`、`kube_pod_start_time`、`kube_pod_status_ready`、`kube_replicaset_owner`、`up`。**没有任何 disk/io/fs/blkio 字段**（大小写不敏感匹配为空）。仅核对了这一个 DISKIO Case；其它 Case 未读。结论：磁盘 I/O 在该采集中不可得（至少 DISKIO Case 中不存在），P0 的 P1 建议不能靠现有数据实现。

## 与 spec 的偏差

1. **（阻断级）G1 所需的逐 epoch 验证 NLL 现有代码不产生。** spec §9 / §7.1 写"从 `normal_validation_results.json` 的逐 epoch 验证 NLL"，字段名 `validation_nll`。现状只有逐 epoch 训练 `mean_loss` 与最终单个 `validation_loss`（见 6.5）。须新增逐 epoch 验证评分逻辑（T7 前），这是代码改动而非协议改动，但 spec 把它当作已有输出。
2. **`validate_temporal_config` 的 `score` 硬编码**（`service_temporal_model.py:136`）会拒绝非 `masked_value_mse_plus_modality_bce` 的 score，spec/plan 未提及。T4 配置与此处必须同时改，且改动不得影响 A0 配置的校验结果。
3. **`temporal_model_metadata` 的 isinstance 链会把未登记架构静默标为 `shared_gru`**（`:666-679`）；spec §5.7 要求元数据准确，T3 必须修此链，否则 restore 会误判。
4. spec §5.4 写 PAF-G 的 `c=[h_gru, π]` 其中 π 是 `prior_logits`（logit）而非概率；spec 没有写明是否对 π 做 sigmoid（GAF 做了 `:254`）。本核实只确认 `prior_logits` 的值域是 logit，未做决定。
5. 未发现 spec 与 `temporal_inputs` 张量布局/列顺序的冲突（6.3）。
6. 与前序 t1 的口径更正（非 spec 冲突）：spec §4 的 "eligible 正窗 323 / 已评分 289 / 负窗 2852" 已逐项核对成立。

## 需要主会话决定的事项

1. **G1 逐 epoch 验证 NLL 的实现方式**（偏差 1）：在 `train_temporal` 增加可选验证 hook（不影响 A0 默认路径），还是在 normal_validation 脚本自己逐 epoch 评分。需明确输出字段名并确认是否视为"不改协议"的实现细节。
2. **config 里 `score` 字段取值**（偏差 2）：改校验为按架构允许 `joint_conditional_nll`，还是 PAF config 保留旧字符串。建议前者，但会触及 `validate_temporal_config` 既有分支，请确认。
3. **π 进入条件 c 的形式**（偏差 4）：直接用 logit，还是 sigmoid 概率（对齐 GAF）。spec 未规定，T3 前须定。
4. **gpu-b 恢复后补第 1 项**：prepared 存在性、`artifact_manifest.json` SHA256、`lists_hash`、各 scope 窗数与正负计数。本机无法替代。
5. PAF 模型类、`train_temporal`/`score_temporal` 分流点的放置位置（直接改 `temporal.py` 还是新模块 `density.py` + 薄适配）；`temporal.py` 已 952 行。
