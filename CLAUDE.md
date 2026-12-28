# Interface-Health

面向微服务系统的Service–Endpoint双层异常感知研究；两层独立建模与输出，保留现有Endpoint管线，并在独立Service数据快照上开展模型原型。

论文写作协作：开工前先读 [docs/thesis/AGREEMENT.md](docs/thesis/AGREEMENT.md)（规范、状态、决策日志的唯一入口）。

## 当前研究目标（2026-10-19）

研究总体目标是 **Service–Endpoint 双层异常感知**。Service 主任务是从 Metrics、Logs、Traces 等运行时观测，对 **Service×固定时间窗**输出正常/异常二分类及可选异常分数；Endpoint 模型独立输出 Endpoint×时间窗结果，后续按真实依赖关联。Service 报警不是 Endpoint 检测的前置条件。Operation、缺失处理、漂移和服务排序仅为可选模块或辅助任务。

目标为可信、可复现的硕士论文，允许在成熟 ML、LSTM/GRU、Transformer、GNN、日志表示等方法上作有动机的适度改进，以公平实验和必要消融说明价值。不以顶会级原创或跨系统验证完成作为启动轻量原型的前提。旧报告的 No-Go/强新颖性评级是当时意见，不构成当前开发禁令；不预先承诺增益或把模型组合写成有效贡献。实验立项与优先级另见下文“创新性与成功判据”。

二分类是输出任务，**不自动改变 Normal-only 训练协议**。用户明确变更前，仅用独立 Normal Case 拟合，用独立 Normal 校准阈值；异常 Case 仅测试，不用于调阈值或选超参数。按整 Case 隔离训练/校准/测试，时序上下文不跨划分边界。模型与统计规则、IF、OCSVM等尽可能同输入、同样本、同划分；保留强规则对照，不因其检出部分故障而禁止轻量模型实验。

注入对象和时段仅是受控暴露证据，不是完整 Service×Window 状态真值。主评价标签须记录 label、label_source、适用范围和证据；不把所有注入窗当异常、非目标或恢复窗当健康。Unknown 从相应训练/评价中排除，不填正常，也不新增第三个预测类别。同源指标弱标签不能冒充独立真值。注入时间、phase、故障类型、Case 名、target、probe结果只供索引/评价，不进入预测特征。Endpoint 历史注入关联评价规则不直接套用于 Service。

当前入口见 [研究索引](docs/research/service-20261019/README.md)：新批 `data/tt_service_20261017_004546/` 仅加载selected17，复制与路径映射见 `_handoff/`；不混旧数据和failed27。旧四Case的 `configs/service/minimal_v1.yaml` 不适用于新批实验。

## 当前研究状态（2026-10-30）

具体数字见研究索引与对应 entry，此处不重复。

- **主模型**：服务先验 GRU（`configs/service/tt_temporal_prior_gpu_b_v1.json`，`src/service/modeling/temporal.py`）。entry 039–044 的改进方向均未过逐seed稳定替代门槛，不替换。
- **评价口径**：主评价 v3 为 `configs/service/tt_labels_a_v3_pool_dns_excluded.json`（排除POOL/DNS，045）；补充 per-case v2 为 profile `tt_per_case_balanced_v2_pool_dns_excluded`（049）。v3下每Case单类，per-case无定义（048）。旧v2、v3、per-case v2 不混表；pooled AP 须注明正类比例；测试集已多轮探索，不称盲测。
- **基线**：IF/OCSVM、PatchAD/KAN-AD/TimesNet（046）、MSTGAD/AnoFusion/Triple风格适配（047）。L2/Max已废案。
- **SN 跨数据集**（050，`data/external/eadro_sn/`）：标签全Unknown，正类仅受控暴露proxy，不与TT指标并列。

## 创新性与成功判据（2026-12）

这是实验立项和排优先级的内部门槛，不改变论文中“不预先承诺增益、不把模型组合写成有效贡献”的措辞原则。成功判据只用于判定成败和排优先级；是否替换主模型由用户决定，不自动触发替换。

### 立项门槛（创新性）
- 架构创新指：在先验 GRU 上，用基础模型模块拼接出复合架构，且同类拼接尚未在微服务异常检测场景使用过。须做文献检索核实，并记录检索范围与结论。
- 命名检验：新架构应能像 LAK（LSTM-Attention-KAN）那样，用各模块名拼成架构名。普通 MLP 等不满足。
- 评分规则、聚合方式、阈值与参照统计（如 B1/B2 的 q90 残差评分、M1 的 max 聚合）不算架构创新：被问“模型架构是什么”时，只能回答 GRU。它们只适用成功判据，不享受高优先级。
- 未达门槛的方向不作为高优先级，也不立项为主线实验。

### 成功判据
- 对照始终是先验 GRU（同协议、同评价口径、同样本）。
- 整体 AUROC 与 AP 相对先验 GRU 有提升即算成功；提升越大，优先级越高。
- 整体持平时，若部分 Case 的 AUROC 或 AP 提升，也可算成功。“持平”的容差暂不定量。
- 新增模块须通过消融：去掉该模块后增益消失，才算成功；消融对照回到先验 GRU。

### 执行顺序
- 先创新性，后指标：没有创新性就不开展实验，其次才看指标提升。
- 忠于先验 + GRU：保留其骨架，只在其上增加模块，且每个模块可单独消融。
- 结论措辞沿用“在本协议下、探索性”。

## 历史Endpoint研究（摘要）

- 背景：为民航SAT项目做技术储备；任务为 per-endpoint×time-window 的 One-Class 检测（仅Normal训练，`phase=='inject'` 只用于评估），客户端RED+服务端RED融合为消融维度。
- 唯一可重建数据集：`data/new_merge/`（27 case，2026-07-28/29单批次，READ-ONLY，已剔除 `Lv_S_KILLPOD_gateway`，见 entry 023/025/032）。配置 `configs/data/new_merge.yaml` + `configs/contract/v{1,2}_new_merge.yaml`，pipeline 为 `dvc_new_merge/dvc.yaml`。
- 其余历史数据（anomod、anomod_v1、endpoint_raw2、normal_v2、new_ep1）均已永久丢失（entry 025/034）；`dvc_reliability_gate/`、`dvc_deviation_weighted/`、`dvc_new_ep1/` 是不可重建死链。**entry 014/016/018/022 及 025 之前的数字作废**，不与之后结果并列比较。
- 结论参考：平凡基线（rel_pos 0.9656、zscore_l2 0.9853）胜过全部学习模型（entry 027/029/031）；RG 已退役（031）。
- `docs/agent-docs/dataset-guide.md` 只描述最早期 anomod 格式与老pipeline，现行口径以本文件与 configs 注释为准。

## Directory Structure
```
data/                          # 全部 READ-ONLY
├── tt_service_20261017_004546/  # 当前Service selected17快照，_handoff 校验
├── external/eadro_sn/           # Eadro SocialNetwork（entry 050）
└── new_merge/                   # 历史Endpoint主数据集
configs/
├── service/                   # Service 标签/评价/模型配置（JSON），当前入口
└── base.yaml data/ contract/ fusion/ model/ training/   # Endpoint Hydra 配置
src/
├── service/                   # Service：preparation、labeling/、modeling/（GRU、基线、evaluation、sn_adapter）
├── contracts/ data/ preprocessors/ fusion/ models/ utils/   # Endpoint 链
└── training/ evaluation/      # 空 stub
scripts/                       # service_*.py / label_service_data.py / run_sn_*.py；Endpoint: build_contract.py, train/eval_baseline_v0.py
docs/research/service-20261019/  # Service 研究索引与全部结果文档
history/                       # entry 与索引
tests/                         # test_service_* 等
```

## Commands

命令是索引，不构成执行授权。Service 训练只在 gpu-b、按当前任务授权运行；参数先 `--help` 核对。**禁止无target的根目录 `dvc repro`**。

```bash
make setup && make torch-cpu        # 新设备；已有环境用 make sync
pip install -e ".[dev]"

# === Service ===
conda run -n interface python scripts/label_service_data.py {build,derive-evaluation,check,diff} --help   # 评价版本从已验证bundle派生，不手删metrics行
conda run -n interface python scripts/build_service_eval_split.py --source ... --preparation ... --profiles configs/service/tt_evaluation_splits_v1.json --profile tt_per_case_balanced_v2_pool_dns_excluded --output ...
conda run -n interface python scripts/service_temporal_model.py --config configs/service/tt_temporal_prior_gpu_b_v1.json --prepared ... --output outputs/service/<run_id> --tracking-uri ... --method gru --seed 42
conda run -n interface python scripts/service_revaluate_temporal.py --prepared ... --bundle ... --acceptance ... --output ...   # 复用已有分数按新口径复评
conda run -n interface python scripts/run_sn_prior_gru.py --prepared-root ... --output ... --seed 42
conda run -n interface python -m pytest tests/test_service_*.py -q

# === 历史 Endpoint（new_merge；stage 列表与多seed手动命令见 entry 023/031）===
dvc repro --single-item dvc_new_merge/dvc.yaml:<stage>
pytest tests/
```

## Config System
- Service 配置为 `configs/service/*.json`，由各脚本 `--config`/`--protocol` 读取。
- Endpoint 用 Hydra，入口 `configs/base.yaml`；`train_baseline_v0.py` 的 `contract_dir`/`out` 是必填 override（`contract_dir=... out=...`），不是 argparse flag；模型与融合经 `hydra.utils.instantiate` 实例化。
- 超参数禁止硬编码。`configs/data/*.yaml` 的 `roots`/`normal_source` 声明数据组成；`expand_train_pool` 的三个 fraction 按数据集实测校准，换数据集须重跑 `build_contract.py` 核实（entry 023）。

## Data Rules
- `data/` 下全部数据集 READ-ONLY；新批只按 `batch_control/final_acceptance/selected_cases.json` allowlist 加载，禁止目录glob。
- 数据变换必须代码化；大文件与敏感数据 gitignore。

## Experiment Tracking & Reproducibility
- 每次实验记录 config snapshot + git commit/dirty + 数据集版本 + seed + 稳定 train/cal/eval ID + 逐样本分数。
- Service 实验在 gpu-b 远端运行，输出 `outputs/service/<run_id>`，已存在拒绝覆盖；checkpoint/Parquet/MLflow 留远端，Git 提交配置、源码和轻量实验归档。gpu-b 同步规范见 `AGENTS.md` §7。
- seed 用 `src/utils/seed.py`，PyTorch 与 NumPy 同时设置。
- **实验 PR 归档门槛**：凡报告训练、推理、复评或诊断结果的 PR（含负结果），开 PR 前必须按[实验 PR 清单与正文模板](docs/agents/experiment-pr.md)归档并核验机器可读结果、评价协议、运行来源和校验清单；正文链接到同一 PR 内的证据。仅有 Markdown 表、截图或远端路径不算完成归档。没有产出结果的基础设施 PR 不受此门槛约束，但不得声称已完成实验验证。

## Code Style
- pre-commit（isort + black）；函数签名加 type hints；训练逻辑与模型定义分离；日志用 `logging`。

## Branch Rules
| 分支 | 用途 |
|------|------|
| `feature/xxx` | 基础设施 |
| `baseline/xxx` | 经典基线 |
| `exp/xxx` | 实验迭代，常配 `.worktrees/` 独立 worktree |
| `docs/xxx` | 文档 |

`AGENTS.md` 是 Codex 侧对应文件，研究状态变化时两者同步。

## Project History
- `history/index.md`（索引 + 影响域倒排）+ `history/entries/NNN-*.md`。**开发前必读 index**，按影响域找 entry；**PR merge 前必写新 entry** 并更新 index。
- 流程见 `skills-local/project-history/SKILL.md`（`make install-skills` 链接到 `.claude/skills/`）。

## Python Environment
- conda 环境 `interface`；torch 需 `make torch-cpu`/`make torch-gpu` 单独安装。
- Claude 运行在 base 环境，验证包须 `conda run -n interface python ...`。

## Testing
- `src/data/`、`src/fusion/`、`src/contracts/`、`src/service/` 核心逻辑必须有单元测试，文件放 `tests/test_<module>.py`。

## Known Gotchas

### Service
- Parquet list 列读回为 ndarray，哈希须按完整内容序列化（entry 038）。
- 恢复 checkpoint 时读 `value_prediction` 字段，不按 state_dict 形状推断架构（042）。
- CPU 与 CUDA 的 GRU 重放不能逐值复现，复核用同设备（044）。
- 多文件 Black 会挂起，逐文件跑（040/042）。
- 审计脚本对 `tracking_uri`/`experiment_name` 须显式白名单（043）。

### 通用
- Log parsing 用 `drain3-improved`（import 同 `drain3`）；Drain 结果依赖输入顺序。
- traces/api_responses 有 endpoint 粒度；metrics/logs 只有 service 粒度，是采集端架构限制。
- Log 特征经 left join 接入，无日志窗为 NaN，均值填补会抹掉"服务无响应"信号。
- 降采样对齐会丢失 metrics 高频 spike。

### 历史 Endpoint 链关键不变量（细节见对应 entry）
- 标签三档：`target_endpoint` 优先于 `target_service`，否则 case 档；判据是 target 字段而非 `anomaly_level`（025）。
- `label_target_observable`：基础设施 target 无可观测行时置 False，既让评估 AUROC 为 null，又阻止 inject 吸收；新增吸收判据须检查被挡行归宿与行守恒（025）。
- `is_target_endpoint` 是含 NaN 的 float64，须 `fillna(True)` 后再取反（022）。
- `expand_train_pool` 不同取值的 eval_all 不同，AUROC 不可横比（016/022）。
- DVC 整目录 dep 会被 `_pipeline_out` 漂移作废，新数据集应拆分派生产物（032）。
- 其余（Normalizer 退化组、KILLPOD gateway 数据缺失、组合模型 optimizer、RG/DWF/log 截断等退役模块）查 entry 012/013/014/018/019/020/023/031。

## Git Commit Convention
MUST: 撰写提交信息__必须__严格遵守提交格式。
MUST: 撰写PR信息的标题__必须__在开头带上type信息
```
<type>: <description>

<optional body>
```
Types: `[Feature]` `[Bugfix]` `[Experiment]` `[Data]` `[Model]` `[Refactor]` `[Docs]` `[Test]` `[Chore]`

> Commit attribution 已全局禁用，无需添加 Co-Authored-By 行。

## Agent skills

### Issue tracker

Issues tracked in GitHub Issues (kxz2002/interface-health), via `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Default five canonical roles (needs-triage / needs-info / ready-for-agent / ready-for-human / wontfix). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout，见 `docs/agents/domain.md`（根 `CONTEXT.md` 与 `docs/adr/` 尚未创建）。
## ARIS Skill Scope
ARIS skills 清单见 `.aris/installed-skills.txt`（含每个 skill 的上游目标）。
For ARIS workflows, prefer the project-local skills under `.claude/skills/` over global skills.
Do not modify or delete files inside any skill that is a symlink (symlinks point into `/home/liu/Code/Repos/aris-llm-chat-mirror`).
Update with: `bash /home/liu/Code/Repos/aris-llm-chat-mirror/tools/install_aris.sh`  (re-runnable; reconciles new/removed skills).
