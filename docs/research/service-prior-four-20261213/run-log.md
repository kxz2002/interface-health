# 开发与实验运行记录

日期：2026-12-13
分支：`exp/prior-gru-four-20261213`
基线：`master@4d30fe8`

## 已执行

| 命令 | 结果 |
|---|---|
| `conda run -n interface python -m pytest -p no:cacheprovider tests/test_service_prior_four_evaluation.py tests/test_service_prior_four_diagnostics.py tests/test_service_prior_four_ab.py tests/test_service_prior_four_cd.py -q` | 41 passed |
| `conda run -n interface python -m pytest -p no:cacheprovider tests/test_service_prior_four_evaluation.py -q` | 8 passed；补充机制归因跨路径回归用例 |
| `conda run -n interface python scripts/service_prior_four.py validate-matrix` | success；九臂、三 seed、27 次矩阵配置通过 |
| 本地 v5 辅表 `accepted_bundle` + `_validate_local_selection` | success；固定 profile 与 frozen fault IDs 可复算 |
| `git diff --check` | success |

## 代码范围

- A：可学习交换与不交换对照。
- B：鲁棒 Kalman 旁路与普通 Kalman 对照。
- C：目标历史隔离与可见目标历史对照。
- D：单调格点投影与无约束格点对照。
- 评测入口：主表/辅表绑定、固定选样复算、checkpoint 分数回放、逐 ID 分数、单类指标 `null`、持平边界和消融归因。

## 2026-12-14 UTC：gpu-b 正式启动

- `gpu-b` 的主机名为 `n1`，GPU 为 RTX 4090 D 24 GiB；使用 `interface`（Python 3.12.15、PyTorch 2.7.1+cu126）。在 `~/Code/Repos/interface-health-runs/prior-four-formal-20261214-v1` 隔离运行，Git 基点 `4d30fe84217ddade3e50639182a54c3097186776`。源码和配置逐个核对 SHA256，固化在批次目录的 `code.sha256`，各 run manifest 记录 Git/dirty 和运行环境。
- 冻结输入 `model-task9-prepared-20261208-v3-refilter` 原始绑定 v3 worktree 包 `ad6a1d071f295a92b82c137887cd695b537327e8bad7c5d42d2d1751df24fc02`。独立验收回执只绑定 v3 reviewed 包 `a27350fb2980f3798a366613d2a250473b4c9f4ac78645eaa1667ae0a853c430`；未给 worktree 包补发回执。预检校验两个包的所有实际文件哈希、六个语义哈希、协议及三份 Parquet 的逐行内容。仅历史 `evaluation_coverage.json` 有差异：旧报表多两个协议元数据字段，其 `excluded_evaluation_case` 与 `excluded_fault_reference` 计数分别为 47,277、9,725；按冻结资源网格重算为 2,556、7,325，匹配 reviewed 报表。评价成员、正负计数及按 Case、来源和资源有效性的覆盖完全一致。
- `preflight-v1.json` 验收通过，SHA256 为 `358fa666a286d59ab5ccf40a2856ac74330a51dd8594f1f34b8128ec8bebc963`。主表 3,298 个入选窗，3,141 可评分（289 正、2,852 负），157 不可评分（12 `log_only`、145 `all_modalities_invalid`）；辅表 1,488 个入选窗，1,421 可评分、7 个双类 Case，67 不可评分（9 `log_only`、58 `all_modalities_invalid`）。预检输出保留 manifest/回执哈希、等价性证据、样本 ID、上下文哈希和各 Case 角色。
- `A0-s1` 退出码 0，`check_run` 验证 13 个产物；完整 50 轮耗时约 14.7 秒（不含冻结输入读取和发布），run 目录 37 MiB。主表 AUROC 0.990256、AP 0.915544；历史 seed 1 为 0.991536、0.924523。对照代码确认历史使用全局随机流，本轮冻结配置使用独立打乱随机流以保证同 seed 各臂的顺序可验证。本轮判断全部以同批 A0 为对照。
- `A0-s1` 模型摘要记录 10,148 个 fit 窗、fit 阶段 31.23 秒，Normal 校准 q99 为 2.240568。CPU checkpoint 回放超出现有容差；使用正式评测的同款 CUDA 路径回放时，全部测试及校准 ID 的总分、数值损失和可用性损失最大绝对差均为 0。统一评测保持 CUDA 和原容差。
- 剩余 26 次正式训练和统一评测由 [run-matrix-gpu-b.sh](run-matrix-gpu-b.sh) 在 `tmux` 会话 `prior-four-matrix-v1` 顺序执行。2026-12-14 02:37:04 UTC，最后一个训练 `D-free/42` 完成，27 个训练退出码均为 0，队列进入统一评测。

批次目录为训练 checkout 下的 `outputs/service/prior-four-formal-20261214-v1/`。`matrix.log` 记录每次训练的开始和结束时间；每个 `<arm>-s<seed>` 对应 run、`.log` 和 `.exit`。

## 2026-12-14 UTC：独立恢复复评

- 首次 `evaluated-v1` 在 A0 的梯度诊断中止。cuDNN RNN 的 eval 模式没有为反向传播保留中间值，`matrix.exit=1`；正式评测目录未发布。保留原日志、训练 checkout 与 27 个成功的 checkpoint。
- 修复仅在计算 A 组梯度诊断时临时将单层、无 dropout 的 GRU 切换为支持反传的模式，并恢复原模式。CUDA 上 17 项诊断测试通过，覆盖 A0、A-CS、A-split 的损失、梯度、模式和权重恢复；本地 CPU 14 项通过、3 项 CUDA 跳过。评分仍在原 eval 路径，复用相同 checkpoint、输入、阈值与评测协议。
- 复评使用 `~/Code/Repos/interface-health-runs/prior-four-eval-20261214-v2`，同一 Git 基点。批次里的 `evaluated-v2.code.sha256` 相对训练 `code.sha256` 只有诊断文件一处变更；复评入口和诊断测试的哈希记录在 `evaluated-v2.support.sha256`。由 [run-evaluation-gpu-b.sh](run-evaluation-gpu-b.sh) 在 `tmux` 会话 `prior-four-eval-v2` 运行，检查 `evaluated-v2.log` 与 `evaluated-v2.exit`。
- 02:44:24 UTC，`evaluated-v2.exit=0`。27 个有效训练 manifest 全部核对；同 seed 的主干初值和 50 轮样本顺序一致。原测试和校准分数的总分、数值损失、可用性损失共六项回放最大绝对差均为 0。54 份评分表和 6 份轨迹文件通过哈希校验，复评协议与预检逐项一致。
- 正式结果见 [结果报告](results.md)。[机器可读摘要](summary.json) 的 `audit` 保存退出码、远端 SHA256、27 个来源 manifest 哈希、复评协议核对结果和回放误差。`matrix.exit=1` 为已恢复的首次复评故障；全部训练可用，无需重训。

## 2026-12-14：本机归档与审查后版本

仓库的 `evidence/runs.json` 经提交钩子补末尾换行，JSON 内容与原件一致；逐字节验签使用本机批次下的原件。

- 已从 gpu-b 同步 63 份文件到本机 `outputs/service/prior-four-formal-20261214-v1/`（Git 忽略）：七份清单和 JSON、27 份训练 manifest、29 份退出状态。按 [summary.json](summary.json) 的 `audit.hashes` 和 `audit.source_manifests` 核对文件 SHA256，核对全部退出码及预检与复评协议。复评原件派生的摘要除批次路径外一致；[review-data.json](review-data.json) 内 27 组主表指标与原件差值均 ≤1e−12。
- 仓库附 [运行目录映射](evidence/runs.json)、[训练源码清单](evidence/code.sha256)、[复评源码清单](evidence/evaluated-v2.code.sha256) 和 [复评辅助清单](evidence/evaluated-v2.support.sha256)。清单相对路径基于各自的远端隔离 checkout；大产物和逐样本复算用的 Parquet 仍在 gpu-b。原始 `evaluated-v2/summary.json` 与仓库精简版同名，`audit.hashes` 指向原件。
- 另同步复评版 `scripts/service_prior_four.py` 和 `src/service/modeling/prior_four_diagnostics.py` 到本机批次下 `eval-source/`，核对 SHA256 与审查后差异。提交钩子另对源码执行了 isort/Black；分支上的这两份源码和测试含[复盘](review.md)中的修复与回归测试，不能据原清单要求其逐字节相同。审查后四个目标测试文件 44 passed、3 项 CUDA-only skipped；矩阵校验通过。
