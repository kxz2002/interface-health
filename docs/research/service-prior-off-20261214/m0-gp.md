# B-GP M0/M1 支持器层原型

更新：2026-12-14。T 轨按上游提供的 prepared `20261027` 结果停止正式训练（signal `0/3`，pooled `1.1059`，一折 coverage `0.5097`）；本文件未复跑 T。

## 真实 M1 状态：`stop`（已运行，未过闸）

- 本地 `run_gp_m1()` 是内存数组入口，不读 prepared bundle、不加载 checkpoint，也不训练 A0。缺 `hidden_state` 时返回 `blocked_missing_a0_hidden` 和空 `folds`；缺其它必需数组时返回 `blocked_incomplete_normal_fit_bundle`。这是接口闸门，不是一次真实 M1 结果。
- 在 `gpu-b` 上只读核验：prepared bundle 位于 `~/Code/Repos/interface-health/outputs/service/model-task9-prepared-20261208-v3-refilter`，`manifest.json` 的 SHA256 为 `cbcfd4b7556d0972b791c19193fe4e11fef32888051d6e7b1c5f96f48232bc74`，与 A0 seed 7 的父产物记录一致。
- M3 运行根目录为 `~/Code/Repos/interface-health-runs/prior-off-20261214-bb810a5/prior-off-m3-20261214-s7-r2`。`train/A0-s<seed>/run/checkpoint.pt` 存在（seed 7、13、23、37、73），但 checkpoint 不是按窗口导出的模型输出。已核对 `evaluation/A0-7-{main,calibration,local}.parquet` 的列级 schema：模型输出仅有标量 `score`、`value_loss`、`availability_loss` 和阈值后的 `prediction`（0/1）；其余是样本标识、阈值或评价元数据。未发现 `hidden`、`embedding` 或 `context prediction` 导出；评分表有 `sample_id`，但没有显式 `service_id`、`window_start_ms`。
- 冻结 A0 的五个 seed 已通过真实 Normal-fit-only 导出契约，使用独立四折 Normal Case 留出运行 B-GP M1。结果目录留在 gpu-b：`~/Code/Repos/interface-health-runs/prior-off-20261214-bb810a5/exploration-m1-20261214-r1/gp-m1-r1`，输入导出为同一 run 下的 `a0-export`。
- 五个 seed 均停闸。总体平均有效窗口覆盖为 `0.9122`、有效单元覆盖为 `0.9335`，但第一个留出 Normal Case 的窗口覆盖仅约 `0.6999`，触发逐折 80% 覆盖下限；GP 90% 区间总体覆盖约 `0.8122`，低于预注册的 90%。配对 MSE 上，GP 参考均值的误差 `0.1408` 高于线性对照 `0.1283` 和 A0 `0.0717`；GP 混合门 `0.1300` 也未胜过常数门 `0.0901`。20 个 seed×折中，仅 seed `73` 在第一折胜过线性对照，该折覆盖仍不达标；没有任何一折的 GP 混合门胜过常数门。不进入后续正式 fit/evaluation。
- 输入阻断已通过冻结 A0 的原配置复放解除：只为四个 Normal fit Case 导出真实因果 hidden，并按稳定窗口 ID 对齐同次 A0 预测、历史可用性及 prepared 目标和掩码，记录 checkpoint 与 prepared manifest 来源。不以特征、预测值或合成数组替代 hidden。
- 真实运行仅使用 Normal fit、冻结 hidden/目标摘要和稳定窗口键；未读取 Fault 或 calibration，未改 A0/A-Off，也未启动正式训练。远端 `manifest.json` 与每个 seed 产物已做 sidecar/hash 校验。

## 共享输入与责任边界

上游先从可信 split manifest 选出四个 Normal fit Case，按稳定键对齐冻结 A0 和 prepared 后，用下表字段调用 `run_gp_m1(**bundle)`。函数拒绝 Case ID 集合不等于声明集合的输入；它不从 Case 名推断 split，不能代替上游的 manifest 校验。禁止传入混合 split 数组；历史不能跨 Case/split，也不能含当前窗口目标或未来窗。

| 参数 | 形状 | 约定 |
|---|---|---|
| `hidden_state` | `(n, h_dim)` | 冻结 A0 用于预测当前窗的因果 hidden；有效历史行必须有限 |
| `history_available` | `(n,)` bool | 是否具备可用历史；False 行保留在留出覆盖分母、不参与 PCA/拟合，回退 A0 |
| `target_summary`, `target_valid` | `(n, 3)` float/bool | 固定三模态顺序；冻结 A0/prepared 标准化空间内，按观测字段取均值；完全缺失为 `NaN` + False，不填健康零 |
| `a0_prediction` | `(n, 3)` float | 冻结 A0 数值头在同一空间、同一字段到模态映射下的摘要；必须有限，不能由真实目标值构造；评估有效摘要时使用与目标相同的观测字段，不将 mask 作为条件支持器输入 |
| `service_ids`, `stable_ids`, `case_ids` | `(n,)` | canonical service、全局唯一稳定窗口 ID、Case ID；stable ID 仅抽样/审计，Case ID 仅划分 |
| `normal_fit_cases` | 4 个不同 ID | 可信 manifest 的 Normal fit Case 许可清单 |

上游需随导出保存 prepared manifest/冻结 A0 checkpoint 标识（含 seed 或 hash）、固定字段映射及标准化来源。`modality_summary` 可在上游按字段 mask 构造摘要。若额外估计摘要变换而不是直接用冻结 A0/prepared 空间，不能使用留出 Case 估计该变换；当前 runner 不提供变换拟合。缺字段映射或样本对齐证明时，不接真实运行。字段级 12 维融合、可用性 logits、异常分数、独立 q99 与正式评价不在本轮范围。

**支持器层留出 ≠ 端到端留出**：A0 是冻结的全量表示，可能已见过被留出的 Normal Case；本轮只隔离支持器的 PCA、标准化、参考和参数。即使真实闸门通过，也不是 Fault 泛化或替换 A0 的证据。

## 固定数值与可审计产物

- 每折仅取其余三 Case 的有效历史 hidden，按服务中心化并以 SVD 得到 2D PCA；无训练服务或无有效服务/模态时记录 `missing_support`，不删留出行。当前没有另加缺失率特征。
- 每服务/模态将可用目标的稳定 ID 字典排序后等距选至多 256 点；从中按同规则选至多 32 个 inducing 点，不足则全取。GP 和 Linear 共享 256 点、PCA、输入标准化和目标均值 `mu_normal`。报告列出每折留出 ID、PCA fit ID、候选/选中/inducing ID。
- GP 使用零均值 FITC 近似：RBF 长度尺度 `1.0`、信号方差 `1.0`、观测白噪声方差 `0.05`、inducing Cholesky 抖动 `1e-8`。所有选中 fit 目标通过低秩核及残差对角项进入后验，并非只拟合 32 个目标；区间使用含观测噪声的预测标准差。报告含 NumPy 版本和冻结参数。
- GP 用折内有效 fit 候选的预测标准差 q95，`w=clip(std/q95, 0, 1)`；输出 `(1-w)·A0+w·mu_normal`。缺历史或无有效 q95 时回退 A0。Linear 用固定 ridge `1e-3`、截距不惩罚及 fit 残差 RMS（下限 `1e-6`）；同一 q95 门公式在同方差模型下产生 `w=1`，因此核条件预测能力另用后验均值 MSE 对照。ConstGate 固定 `w=0.5` 与同一参考。GP 方差不直接作为异常分数。

## 自动闸门

各折报告 overall、逐模态、完整（3 模态均有摘要）/缺失（至少 1 模态无摘要）分层；空分层指标为 `null`。GP/Linear/ConstGate/A0 的误差都在同一可观测且有支持的配对单元上报告。区分支持均值 MSE 与实际混合门 MSE；GP–ConstGate 报告后者的配对差。区间采用 `mean ± 1.6448536269514722 × std`，并报告实际覆盖、平均区间宽度和回退原因计数。

任一条件即 `stop`（阈值在接触真实导出前固定）：

1. 任一折窗口覆盖（至少 1 个配对模态 / **全部**留出窗口）或单元覆盖（配对单元 / 观测单元）低于 80%，分母为零也不通过。
2. GP 90% 区间 pooled 覆盖低于 90%，或超过半数折欠覆盖；pooled 按配对单元计数加权，不把缺失单元当命中。
3. 无折在配对支持均值 MSE 上严格胜 Linear，或 GP 在多数折退化（四折中 ≥3 折劣于 Linear）；严格优劣绝对容差 `1e-12`。
4. 无折的实际 GP 门 MSE 严格胜 ConstGate（同一容差）。
5. 按折、服务、目标模态控制后，缺失模态数解释至少 95% 的 GP std 组内变差（每等级至少两条，每组至少两等级，以平方和跨组/折合并）。无可比分层或无足够变差时记 `null`，不是无混杂的证据。

## 查新边界

2026-12-15 候选级核对：Quiñonero-Candela & Rasmussen, JMLR 2005（FITC）；Chandola & Vatsavai, SDM 2011（GP 时序变化检测，DOI `10.1137/1.9781611972818.9`）；Futoma et al., ICML 2017（医疗时序 GP→RNN 联合分类）；Lee et al., ICSE 2023，Eadro（多源微服务异常检测与根因定位，arXiv:`2302.05092`）。本次未核实与“冻结先验 GRU hidden + Normal-only 条件 GP + 方差门控 + 常数/线性对照”完全同构的微服务工作；这不是不存在的证明，不据此声明架构创新。
