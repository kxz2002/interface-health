# T1 事实核实

日期：2026-12-07　分支：`exp/prior-module-ideas`（HEAD 2af0bc3）　范围：只读，selected17（`data/tt_service_20261017_004546`），未读 new_merge，未重算、未报告任何检测指标。

gpu-b 状态：`ssh gpu-b` 多次重试均失败（见末尾「无法确定项」），所有远端相关结论按「无法确定」处理。

---

## 1. 无先验 / 全局先验重训

**结论**：确实做过，各 3 seed；但不在 `pool-dns-v3-results.md:24`，而在第 26 行（无先验）、第 27 行（全局先验），第 24 行实际是「误差校准」行。本机没有 checkpoint；gpu-b 上是否还在，无法确定。评价口径：原训练评分在 v2 pooled（3297 行 = 445 正 + 2852 负）下完成，v3 数字来自对已保存分数的重评分（`pool-dns-v3-results.md:45`），不是重训。

证据：
- `docs/research/service-20261019/pool-dns-v3-results.md:26-27`（行内含 no_prior / global_prior 各 3 seed），`:45` 描述重评分（代码 20ab807；远端 `outputs/service/v3-revaluation-part{1..4}-20ab807`、`v3-revaluation-baselines-8413b1a`）。`pool-dns-v3-audit.json` 含 `no_prior_seed{1,2,42}`、`global_prior_seed{1,2,42}` 行。
- run 名：`route-a-no-prior-8bb258c-seed{1,2,42}-20261023-a`（commit 8bb258c，部署目录 `~/Code/Repos/interface-health-runs/route-a-8bb258c`，配置 `tt_temporal_predictor_gpu_b_v1.json`）；`route-a-global-prior-3ad3675-seed{1,2,42}-20261023-a`（commit 3ad3675，配置 `tt_temporal_global_prior_gpu_b_v1.json`）。来源 `docs/research/service-20261019/route-a-results.json`、`route-a-iteration-protocol.md:38,42,54`、`scripts/analyze_service_route_a.py:48-49`。
- 本机 `outputs/service/` 无这两组目录（`ls` 核对）。
- 性质提醒：这是「重训不同架构」，度量的是训练 + 推理的总效应，不是 I1 的「A0 checkpoint 上推理时换评分头」。报告「未量到」指的是先验经训练对隐状态的间接影响，与这两组重训的内容一致，不矛盾；但 spec §5 与 plan T1/T10 引用的行号 `:24` 错误。

## 2. seed 1/2/42 的 Normal 角色；1593 窗的原因

**结论**：三个 seed 的 fit / 校准 / 评价集合完全相同。划分由标签协议 `normal_splits` 固定，seed 只影响训练随机性。

证据：
- `configs/service/tt_labels_a_v3_pool_dns_excluded.json` 的 `normal_splits`：fit = `Normal_20261017T020706Z_95064d21e8204018`、`Normal_20261017T110632Z_4c14d1c71d664ca9`、`Normal_20261017T115148Z_cc9a6da5e99a4263`、`Normal_20261018T030819Z_9adec05d73684fb6`；校准 = `Normal_20261018T035358Z_4496c85fde8e4f6e`；评价 = `Normal_20261018T153211Z_e448a74ed7104ebd`。`src/service/labeling/rules.py:48-65`（split_content_version、build_splits）；`evidence.py:303-307` 校验该结构。
- 本机镜像 `outputs/service/temporal-multiseed-a7e7794-gru-seed{1,2,42}-20261023-a/`：`fit_ids.json`（10148 id）sha256 三 seed 均为 `90c98801350d276a16ddc9fe43663067ee9f68b8e65291e11b122a3bad54b59d`；校准分数 id 哈希 `391e779d0e1c`、评价分数 id 哈希 `c186e6162754` 三 seed 相同；manifest `lists_hash 2c0662135703`、prepared manifest `249d25c188df` 相同。

各 seed 完整划分（三者一致）：

| 角色 | Normal Case | 进入窗数 |
|---|---|---|
| fit | Normal_20261017T020706Z | 1593 |
| fit | Normal_20261017T110632Z | 2847 |
| fit | Normal_20261017T115148Z | 2851 |
| fit | Normal_20261018T030819Z | 2857 |
| 校准 | Normal_20261018T035358Z | 2853 |
| 评价 | Normal_20261018T153211Z | 2852（负窗已评分） |

fit 合计 10148。

1593 的原因：每个 Case 网格 = 25 服务 × 119 窗 = 2975。`Normal_20261017T020706Z` 中 1300 个窗被标为 Unknown（`label_reason = negative_exception`，对应 54 个 ReadTimeout 传输异常事件，起止 1792202935674 至 1792204663686，窗起点 1792202925000..1792204650000，覆盖 25 服务共 52 个起点），剩 1675 个 label 0；其中 82 个因 `RESOURCE_INVALID / NO_OBSERVATIONS`（数值掩码无效）不能入 fit，得 1593。其余三个 fit Normal 没有异常事件，只因资源无效分别损失 128 / 124 / 118 窗（2975→2847 / 2851 / 2857）。证据：`outputs/service/tt-labels-a-v3-pool-dns-excluded-20261027-reviewed/labels/{labels,splits}.parquet`、`exceptions.json`；fit 规则 `src/service/modeling/data.py:build_sample_lists`（valid & split==fit & label==0）。

## 3. A0 配置、旧 closeout 口径、正窗清单

**A0 配置**：就是 `configs/service/tt_temporal_prior_gpu_b_v1.json`（sha256 `8409b24628b1d2a4a060e8462cffe7ddcc385349baef9a743b3657fed431002a`）。与 `git show a7e7794:configs/service/tt_temporal_prior_gpu_b_v1.json` 一致，也与 `outputs/service/temporal-multiseed-a7e7794-gru-seed{1,2,42}-20261023-a/config.json` 一致，仅 seed、isolation_forest random_state、tracking_uri、experiment_name、method 不同。首次引入 bd3e441（#37）。manifest：commit a7e77943…，git_dirty 为空。

**旧 closeout 0.823970 / 0.680061 的口径**：这些 run 的 manifest `evaluation_version = v2`，评价集为 v2 pooled（`tt_normal_test_and_controlled_positive_v2`，3297 行 = 445 正 + 2852 负）。既不是 v3，也不是 per-case v2。因此 plan T9 第 4 步的「A0 重跑 vs 旧 closeout 偏差核对」必须用 v2 pooled 口径重评分比较，不能拿 v3 主表数字去比。（我没有重算这些数值，口径依据来自 manifest、路径与报告文字。）

**正窗清单位置**：
- v2 的 445 个正窗：`outputs/service/tt-labels-a-v2-20261020-verified/labels/`（`evaluation.parquet` 等；manifest sha256 `a07faa56748c07a7476a0d13d043b8964e64e174532d55b7f1f740c3896c2497`），scored 行见 A0 镜像 `scores.parquet`（12598 行，含全部 Case）按 v2 bundle 过滤。
- v3 的 289 个正窗：`outputs/service/tt-labels-a-v3-pool-dns-excluded-20261027-reviewed/labels/{labels,evaluation}.parquet`（manifest sha256 `a27350fb2980f3798a366613d2a250473b4c9f4ac78645eaa1667ae0a853c430`；acceptance `outputs/service/tt-labels-a-v3-pool-dns-excluded-20261027-reviewed-acceptance.json`）。
- 本次导出的清单副本（scratch，不进 Git）：`/tmp/t1/main_v2.csv`、`/tmp/t1/main_v3.csv`。
- 计数核对：v3 scored 3141 = 289 + 2852；v3 == v2 去掉 POOL 117 + DNSFAIL 39 个正窗（核对为真）。v3 正窗按 Case：TRANSACTION 138、CPU 39、DISKIO 38、NETLOSS 34、HTTPABORT 34、KILLPOD gateway 1、order 3、preserve 2；按服务：preserve 179、order 39、travel 37、user 33、gateway 1。cachelimit 无正窗。
- 注意：`evaluation.parquet` 里 v3 eligible 为 3298（323 正）；多出的 157 窗（123 负 + 34 正）`resource_valid=False / NO_OBSERVATIONS`，未被评分。289 是「已评分正窗」，不是「eligible 正窗」。

per-case v2 辅表（profile `tt_per_case_balanced_v2_pool_dns_excluded`，`configs/service/tt_evaluation_splits_v1.json`，bundle `outputs/service/tt-labels-a-v5-per-case-expanded-normal-20261028-c`）：1488 选中 = 167 正 + 1321 负，7 个故障 Case 两类皆有，model_scored_rows 1421，missing_history_rows 67，missing_calibration_rows 71（`docs/research/service-20261019/per-case-evaluation-v5-results-20261028.json`）。

## 4. 逐服务窗口数；未知服务与先验回退

**结论**：评价与校准里的 25 个服务全部出现在 fit 中，不存在未知服务。代码上对缺失服务不回退，而是报错。

逐服务（fit / 校准 / 评价负 / 评价正）：25 服务合计 10148 / 2853 / 2852 / 289。
- 窗数较少的服务：auth 353/102/105，cancel 350/100/99，execute 349/96/95，notification 345/99/96，preserve-other 342/98/98，rebook 354/98/101，assurance 423/118/118；其余 18 个为 424 左右 / 119 / 约 119。
- 评价正窗：preserve 179、order 39、travel 37、user 33、gateway 1，其余 0。
- 全表由 `/tmp/t1/*.py` 脚本从 `outputs/service/temporal-multiseed-a7e7794-gru-seed42-20261023-a/` 的 `fit_ids.json`、`calibration_scores.parquet`、`scores.parquet` 与 v3 `labels.parquet` 联接得出（scratch，不进 Git）。
- 8 态可用性模式（resource*4+execution*2+log）计数 [0..7]：fit [0,0,210,1208,2058,19,992,5661]；评价负窗 [0,0,260,1521,2631,75,1152,6959]（该行为 scored test 全窗，含正窗）；全网格 [2335,32,993,5714,10750,152,4487,26112]。
- 回退行为：`src/service/modeling/availability.py:availability_prior_logits`（62-101）：per_service 范围缺服务时抛 `ValueError("Missing service Normal-fit prior counts")`；global 范围则平铺全局 logit；无静默回退。`fit_availability`（23-42）用 Beta(1,1) 平滑。唯一的「回退全局」是残差尺度：`src/service/modeling/residual_scaling.py:72`（`service_scales.get(service, global_scale)`）。
- 复核：本机 `availability_pattern_restore_check.py` 运行 exit 0，25 服务 × 3 seed，0 个不一致。

## 5. 现有 I1 本机脚本与历史误差校准

**I1 脚本**（同目录 `docs/research/service-prior-module-20261207/`）：
- `prior_only_proxy.py`：逐 seed 计算 `combo = value_loss + prior_bce`，v2 / v3 两口径。输入：`outputs/service/preparation-exploratory-20261020-task4/tt/eligibility_masks.parquet`，及每个 seed 的 `outputs/service/temporal-multiseed-a7e7794-gru-seed{s}-20261023-a/{evaluation/report.json, run/availability_prior.json, run/scores.parquet}`；标签取自 report `main.by_case` 的 classification["0.99"].positive_count；v3 通过名称正则去掉 POOL/DNS 正窗。命令（仓库根目录）：`conda run -n interface python -I docs/research/service-prior-module-20261207/prior_only_proxy.py`。**我没有运行它**（会输出检测指标，违反 T1 约束）。
- `prior_use_decomposition.py`：先验贡献分解，同类输入。
- `availability_pattern_restore_check.py`：模式 / 先验还原核对，已运行，exit 0，0 不一致。
- 注意：输入路径 `run/…`、`evaluation/report.json` 是脚本约定的结构；本机镜像目录 `outputs/service/temporal-multiseed-a7e7794-gru-seed{1,2,42}-20261023-a/` 直接含 `scores.parquet`、`availability_prior.json`，脚本具体路径解析我只读了、没执行，能否原样跑通无法确定。

**现有历史误差校准**：
- 实现：`src/service/modeling/residual_scaling.py`（`fit_residual_scales`、`scaled_value_loss`）+ `scripts/service_gru_error_calibration.py`（`squared_residuals`、restore、main），配置 `configs/service/tt_gru_error_calibration_gpu_b_v1.json`，测试 `tests/test_service_residual_scaling.py`，结果 `docs/research/service-20261019/gru-four-directions-results.md`，审计 `gru-error-calibration-audit.json`，history entry 043。
- 与 spec I2 的差别：现有版本用 inner-validation（4 个 fit Case 中最新者，`src/service/modeling/temporal_tuning.py:normal_case_split`）的 Normal 残差，收缩常数 32，相对下限 0.1，仅处理数值项；spec I2 用校准 Normal，n0=100（w=n/(n+100)），下限为全局尺度中位数的 0.25，数值:BCE=1:1。所以 I2 需要新代码（plan T10），不是复用。

## 6. R 阶段可行性（轮换评价 Normal 与校准 Normal）

**结论**：现有协议下不改代码做不到「纯配置」。但可以不改 `src` 的核心逻辑、通过新建标签 bundle + 新建 prepare 完成；其中仅对调校准/评价而 fit 集不变的情形可以免重训，但现有重评分路径会拦住它。

依据与改动点：
- Normal 角色写在标签协议 `normal_splits`（形状 1 calibration + 4 fit + 1 test，`src/service/labeling/evidence.py:303-307` 只校验形状与键集合，允许置换）。`derive-evaluation` 不允许改它：`src/service/labeling/bundle.py:derive_evaluation_bundle` 的 `allowed_changes`（439-447）不含 `normal_splits`。所以轮换必须用 `scripts/label_service_data.py build` 生成新协议 JSON 对应的新 bundle（含 acceptance），split_version 哈希会随之变化（`rules.py:48-52`）。
- 新 bundle 需要重新 prepare（`scripts/service_model.py` / prepare 路径，gpu-b 上），因为 fit/校准/评价列表和 prepared manifest 都绑定 split_version。
- fit 集变化（例如把 `Normal_20261018T153211Z` 换入 fit）必须重训。
- 仅对调校准与评价（fit 不变）：理论上可复用 checkpoint 只重评分，但 `scripts/service_revaluate_temporal.py` 的 rebind 在 72-73 行对 "Fit or calibration membership changed" 报错，会拦截；需改该检查或另写评分脚本。能否仅靠配置完成：**无法确定**（需进一步通读 `service_model.py` 的 `_score/_model_lists` 与 `evaluation.calibrate`，我未做）。
- 评价侧：`configs/service/tt_evaluation_splits_v1.json` 每个 profile 把 `normal_case_id` 与 `normal_case_quota` 写死；新轮换需要新增 profile 条目（配置改动，`scripts/build_service_eval_split.py` 读取）。
- `src/service/modeling/temporal_tuning.py:normal_case_split` 第 33 行要求 fit Case 恰好 4 个（内部验证用），轮换保持 4 个 fit 才不改代码。
- 内容限制：`Normal_20261017T020706Z` 有 1300 个 Unknown 窗，若放入校准/评价角色，只剩 1593 个可用窗，校准/评价负样本明显变少，也使阈值与误报数不可与其他轮换直接横比。
- 结论对 plan T10：R 阶段「可行」，前提是接受（a）新 bundle + acceptance，（b）新 prepare，（c）新 profile 配置，（d）若 fit 变化则需重训；这不是 spec §6 所写「不改代码」。是否判「可行」留给主会话与用户。

---

## 与 spec 的偏差 / 冲突

1. spec §5 与 plan T1 引用 `pool-dns-v3-results.md:24`；无先验 / 全局先验行实际在 26 / 27 行，第 24 行是误差校准。
2. 旧 closeout 0.823970 / 0.680061 是 v2 pooled（3297 行，445 正）口径，既非 v3 也非 per-case v2；plan T9 第 4 步的偏差核对须用 v2 pooled 重评分，spec §2「评价集口径由 T1 确认」的答案是 v2 pooled。
3. spec §6 写「per-case v2（保留 POOL、DNSFAIL）为辅表」，但实际 profile `tt_per_case_balanced_v2_pool_dns_excluded` 排除了 POOL 与 DNSFAIL（名称与 `tt_evaluation_splits_v1.json` 一致）；保留二者的是 v2 pooled。这会影响 spec §7.4「v2 辅表单独分组描述 POOL/DNSFAIL」：该描述应基于 v2 pooled，而不是现有 per-case profile。
4. 「289 个正窗」是已评分正窗；`evaluation.parquet` 的 v3 eligible 正窗为 323，另 34 个因无观测未评分。
5. 已有无先验 / 全局先验行是重训后重评分（训练 + 推理总效应），不是 I1 式的「同一 checkpoint 换评分头」；spec §5「同口径直接比较，不重训」只在「checkpoint 存在且按 v3 重评分」时成立，其 v3 重评分结果已存在于 `pool-dns-v3-results.md:26-27`，checkpoint 是否仍在无法确定。
6. spec §6「seed 2、42 的划分是否相同」：相同（已核实）；「1593 窗」原因已核实（见第 2 项）。
7. spec §3.2 / plan T2 的「fit Normal 窗口」邻居选取：fit 中第一个 Normal 的窗口只有 1593 个有效窗，且 Unknown 窗被排除；各服务 fit 窗合计至少 342（preserve-other），共同窗口 ≥ 200 的门槛是否满足取决于两服务同时有效的窗数，未核对（T2 自检）；另注意该 Normal 的时间覆盖不均。

## 无法确定项

1. gpu-b 上 `route-a-no-prior-*`、`route-a-global-prior-*`、`v3-revaluation-*` 的 checkpoint 是否存在；全局先验的部署目录未记录。命令：`timeout 40 ssh -T -o ConnectTimeout=15 gpu-b 'ls -d …'`，退出码 255，输出 "Connection closed by 10.160.17.102 port 20749"（`-v` 显示 kex_exchange_identification，连接建立后被远端关闭）。用户已告知 gpu-b 在排队，多次重试均相同，最后一次在本文件写入前。无日志文件（直接终端输出）。
2. A0 的 prepared 父目录 `model-task9-prepared-20261022-a` 只在 gpu-b 上；本机只有 `outputs/service/model-task9-prepared-20261027-pool-dns-excluded` 存根，其构建先前因 "Production text requires a fixed 40-hex revision" 失败，故 prepared 产物未能本机核对。
3. R 阶段「仅对调校准/评价、fit 不变」能否只靠配置 + 现有评分代码完成：需通读 `service_model.py`、`evaluation.calibrate` 才能判定，未做。
4. `prior_only_proxy.py` 与镜像目录结构（`run/…` 子目录）是否原样可跑：未执行（防止输出检测指标），仅静态阅读。
5. 本机无权限读取 `~/.ssh/config`，gpu-b 端口/主机映射未核对（权限拒绝，未重试）。
