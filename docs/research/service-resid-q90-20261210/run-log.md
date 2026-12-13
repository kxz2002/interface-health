# run-log

分支 `exp/service-resid-q90-20261210`，基线 master 0c69909（#47）。远端运行都在 gpu-b；原始产物、checkpoint、Parquet、MLflow 留在远端，入库的只有脚本、测试、说明和汇总 json。

## 提交

| 步骤 | 提交 | 内容 | 入库产物 |
|---|---|---|---|
| spec | e506062 | 冻结 spec | `spec.md` |
| T0 | 9c8d71f | plan | `plan.md` |
| T1 | ec196bb | 事实核实 | `t1-facts.md` |
| T2 | 3663f8b | B 核心统计模块与测试 | `src/service/modeling/resid_q90.py`、`tests/test_service_resid_q90.py` |
| T3 | 7897a8f | B 脚本、冻结配置与测试 | `scripts/service_resid_q90.py`、`configs/service/tt_gru_resid_q90_gpu_b_v1.json`、`tests/test_service_resid_q90_script.py` |
| T4/T5 | 683908b | 主评估集改为 `main_test` 名单 | `scripts/service_resid_q90.py`、`tests/test_service_resid_q90_script.py` |
| T5 | beea3dd | B 三 seed 汇总与门 G_B | `resid_q90_summary.json`、`scripts/service_resid_q90_summary.py` |
| T5 | fec7c38 | B 臂结果与判定 | `b-results.md` |
| T6 | 2134551 | C/D 核心模块与测试 | `src/service/modeling/resid_quantile.py`、`tests/test_service_resid_quantile.py`（并给 `resid_q90.py` 加了共用的 `excess_from_bounds`） |
| T7 | a7cca24 | C/D 脚本、冻结配置与测试 | `scripts/service_resid_quantile.py`、`configs/service/tt_gru_resid_quantile_gpu_b_v1.json`、`tests/test_service_resid_quantile_script.py` |
| T8 | a799f35 | C1/D1 汇总与门 G_D | `resid_quantile_summary.json`、`d-results.md`、`scripts/service_resid_quantile_summary.py` |
| 补充诊断 | ae39767 | 事后诊断脚本与测试（首版，gpu-b 首跑失败，见末节） | `scripts/service_resid_q90_postdiag.py`、`tests/test_service_resid_q90_postdiag.py` |
| 诊断补齐 | 7fffe4b | 预登记诊断 1、3 的逐 seed 数值 | `b-results.md`、`d-results.md` |
| run-log | 08da023 | 本文件首版 | `run-log.md` |
| T9 审计 | a4fbe4a | 审计记录与 3 处文档修正 | `t9-audit.md`、`b-results.md`、`d-results.md`、`run-log.md` |
| 补充诊断修复 | f126329 | 修 `load_cache` 未定义，补 4 个加载路径测试 | `scripts/service_resid_q90_postdiag.py`、`tests/test_service_resid_q90_postdiag.py` |

## 远端部署

gpu-b 上 `git fetch origin` 会 TLS 超时，一律用 bundle：本机 `git bundle create`，scp 到 gpu-b，核对 sha256，`git fetch <bundle> exp/service-resid-q90-20261210:refs/remotes/bundle/resid-q90-<sha>`，`git worktree add --detach ../resid-<sha> refs/remotes/bundle/resid-q90-<sha>`。运行前 `git status --porcelain` 为空。gpu-b 上这些 worktree 的主仓库是 `~/Code/Repos/interface-health-runs/resid-683908b`。

| worktree | HEAD | bundle sha256 |
|---|---|---|
| `resid-7897a8f` | 7897a8f | `703de86aee5e27b8d3944f8285fdfb148df6220624f4e7621b7b33d08fec9598` |
| `resid-683908b` | 683908b | `1deb654f5e43ec9a0c52266dcbcd0d982062aff8966dcc3ec4f9326a66248371` |
| `resid-a7cca24` | a7cca24（detached） | `c30bf41b13ce70df17180bdcf9f0536f17e679769f95d55aea5e94d18eea5f48`（远端 `/tmp/resid-a7cca24.bundle`） |
| `resid-a4fbe4a` | a4fbe4a（detached） | `928428089740cc2f54b0c692521f8493b2736398e322348d7cc103a95a406357`（补充诊断首跑，失败，见补充诊断一节） |
| `resid-f126329` | f126329（detached） | `70fb8c7f228244696ac6338c72eaf6ea52d1d992a67b34c982e6661b30f8f737`（补充诊断成功运行） |

`resid-7897a8f` 的 worktree 已注销，目录和其中的输出还在。

## B 臂（cuda）

```bash
I=~/Code/Repos/interface-health/outputs/service
R=~/Code/Repos/interface-health-runs/paf-7419d1e/outputs/service
W=~/Code/Repos/interface-health-runs/resid-683908b
python scripts/service_resid_q90.py \
  --prepared $I/model-task9-prepared-20261208-v3-refilter \
  --preparation $I/preparation-exploratory-20261020-task4 \
  --label-bundle $I/tt-labels-a-v3-pool-dns-excluded-20261027-worktree \
  --baseline-run $R/paf-a0-seed{seed}-20261209-a \
  --config $W/configs/service/tt_gru_resid_q90_gpu_b_v1.json \
  --output $W/outputs/service/resid-q90-seed{seed}-20261210-a \
  --seed {seed} --tracking-uri sqlite:///$W/logs/mlflow-resid.db
```

| run_id | mlflow_run_id | device |
|---|---|---|
| resid-q90-seed1-20261210-a | 1edb783d47dc495e8c7e50c1e7903b81 | cuda |
| resid-q90-seed2-20261210-a | 62019b3fe16c47bdbd657be89fda6f9e | cuda |
| resid-q90-seed42-20261210-a | 43a73785e9234223be2cc65eb1e873ec | cuda |

- `resid-7897a8f/outputs/service/resid-q90-seed1-20261210-a` 是评估口径修正前的首次尝试，没有 `manifest.json`，未发布，已被上表取代。
- T4 的 A0 复现核对并入 B 运行的 A0 对照（`report/evaluation_report_a0_control.json`），没有单独的 `t4-reproduce.md`。
- 汇总在本机：每个 seed 的 `headline_metrics.json`、`per_case_q99.json`、`diagnostics.json` 从 gpu-b scp 到 `/tmp/resid-q90-runs/resid-q90-seed{seed}-20261210-a/run/`，再运行 `python3 scripts/service_resid_q90_summary.py --run-root /tmp/resid-q90-runs --out docs/research/service-resid-q90-20261210/resid_q90_summary.json`。

## C/D 臂（cpu）

worktree `resid-a7cca24`。启动脚本 `run_seeds.sh`（gpu-b 绝对路径，原样）：

```bash
#!/bin/bash
cd /home/u2024110110/Code/Repos/interface-health-runs/resid-a7cca24
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONPATH=/home/u2024110110/Code/Repos/interface-health-runs/resid-a7cca24
for s in 1 2 42; do
  ~/miniconda3/envs/interface/bin/python scripts/service_resid_quantile.py --prepared /home/u2024110110/Code/Repos/interface-health/outputs/service/model-task9-prepared-20261208-v3-refilter --preparation /home/u2024110110/Code/Repos/interface-health/outputs/service/preparation-exploratory-20261020-task4 --label-bundle /home/u2024110110/Code/Repos/interface-health/outputs/service/tt-labels-a-v3-pool-dns-excluded-20261027-worktree --b-run /home/u2024110110/Code/Repos/interface-health-runs/resid-683908b/outputs/service/resid-q90-seed${s}-20261210-a --output-c /home/u2024110110/Code/Repos/interface-health-runs/resid-a7cca24/outputs/service/resid-quantile-c-seed${s}-20261210-a --output-d /home/u2024110110/Code/Repos/interface-health-runs/resid-a7cca24/outputs/service/resid-quantile-d-seed${s}-20261210-a --config /home/u2024110110/Code/Repos/interface-health-runs/resid-a7cca24/configs/service/tt_gru_resid_quantile_gpu_b_v1.json --seed $s --tracking-uri sqlite:////home/u2024110110/Code/Repos/interface-health-runs/resid-a7cca24/logs/mlflow-resid-quantile.db > /home/u2024110110/Code/Repos/interface-health-runs/resid-a7cca24/logs/resid-quantile-seed${s}.log 2>&1 < /dev/null
  echo seed $s rc=$? >> /home/u2024110110/Code/Repos/interface-health-runs/resid-a7cca24/logs/resid-quantile-status.log
done
```

| run_id | mlflow_run_id | device |
|---|---|---|
| resid-quantile-c-seed1-20261210-a | 5fdae01b2bb748609fbf6d635e0757c0 | cpu |
| resid-quantile-c-seed2-20261210-a | 9567ade81bd6430e84d762873ad5d8db | cpu |
| resid-quantile-c-seed42-20261210-a | de07c742caa84d6f82562c126c580a37 | cpu |
| resid-quantile-d-seed1-20261210-a | 0aa788ee34004971a8468425087b1480 | cpu |
| resid-quantile-d-seed2-20261210-a | 3cb6327fe1a64dfe82cae1ffd093dce4 | cpu |
| resid-quantile-d-seed42-20261210-a | 97486191ed7a473eb9abd65b691baa98 | cpu |

- C/D 只读 B 的 `cache.npz`，不重跑 A0；MLP 在 cpu 上训练和评分，不占 GPU。`provenance.device` 的 `"cpu"` 是脚本里写死的，不是运行时探测。
- 汇总在 gpu-b 的 `resid-a7cca24` 内运行 `scripts/service_resid_quantile_summary.py`，参数为 `--run-root <resid-a7cca24/outputs/service> --b-run-root <resid-683908b/outputs/service> --tag 20261210-a --out docs/research/service-resid-q90-20261210/resid_quantile_summary.json`。
- 结果文件当时只留在 worktree 里，a799f35 才入库；入库时脚本经 black 格式化，json 补了末尾换行。

## 补充诊断（事后，不计入判据，cuda 环境只读 B 臂产物）

- 脚本 `scripts/service_resid_q90_postdiag.py` 与测试 `tests/test_service_resid_q90_postdiag.py` 首版在 ae39767 入库（本机 20 个测试通过）。部署到 gpu-b 时先被自动模式的安全分类器拦下（`git bundle` 与 `rsync` 都被拒，理由是 gpu-b 不在可信目的地列表）。用户在 `~/.claude/settings.json` 的 `autoMode.environment` 里把 gpu-b 加入可信目的地后重试放行。
- **首次运行失败**：`resid-a4fbe4a`（detached @ a4fbe4a，bundle sha256 `928428089740cc2f54b0c692521f8493b2736398e322348d7cc103a95a406357`，本机与远端一致）。`_load_seed` 里 `load_cache` 没有 `b_script.` 前缀，读 cache 时抛 `NameError`（脚本第 490 行），rc=1，用时约 1 分 26 秒。输出目录 `outputs/service/resid-q90-postdiag-20261211-a` 已创建但为空。原因：首版测试只覆盖纯函数，没有执行 `_load_seed` 与 `main`。
- **修复**：f126329 补 `b_script.` 前缀并加 4 个加载路径测试（本机 24 个通过）。
- **成功运行**：`resid-f126329`（detached @ f126329，bundle sha256 `70fb8c7f228244696ac6338c72eaf6ea52d1d992a67b34c982e6661b30f8f737`，本机与远端一致），运行前 `git status --porcelain` 为空。输出 `outputs/service/resid-q90-postdiag-20261211-a/resid_q90_postdiag.json`，三个 seed 均记录 `device = cuda`，rc=0，约 2 分 18 秒。
- 命令（路径已展开 `~`）：

```bash
W=~/Code/Repos/interface-health-runs/resid-f126329
O=$W/outputs/service/resid-q90-postdiag-20261211-a
I=~/Code/Repos/interface-health/outputs/service
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$W \
python scripts/service_resid_q90_postdiag.py \
  --prepared $I/model-task9-prepared-20261208-v3-refilter \
  --preparation $I/preparation-exploratory-20261020-task4 \
  --label-bundle $I/tt-labels-a-v3-pool-dns-excluded-20261027-worktree \
  --b-run-root ~/Code/Repos/interface-health-runs/resid-683908b/outputs/service \
  --tag 20261210-a --out $O/resid_q90_postdiag.json
```

- 产物回传：rsync 到本机后核对 sha256，本机与 gpu-b 同为 `bff89b79ff9c80970b6b8dd70884f83861f8fa7ca797298b06513e77bdba1e12`（205159 字节）。入库版本只比它多一个文件末尾换行（205160 字节，sha256 `eb5a26af545bb0bfa528884ad787b85d038c4f8e6b7036d205791cb7a818db4d`），与另两份 summary 的处理一致。结果说明见 `postdiag-results.md`。
- 脚本与测试的最终 sha256（gpu-b 的 `resid-f126329` 与本机一致）：`scripts/service_resid_q90_postdiag.py` `6b4215b89b784a7341acc95dc9b351ba2df5331a0093895bb869586f29a70910`，`tests/test_service_resid_q90_postdiag.py` `38d19cd4e92ca1572465a469dc130330dd566a65800f08492a89637f10e15c81`。
- 脚本只读 B 臂产物。重建的参照、超出量、q99 阈值与逐 Case 表和已发布产物逐项核对，三个 seed 均一致，不一致即失败。
- 这次运行**没有**经过 T9 审计的 A–G 复核；其结果只作解释性线索，不进任何判定。

## T9 审计

独立 subagent 只读审计，结果见 `t9-audit.md`。发现 3 处文档问题已改（b-results.md 的 ΔAUROC 舍入、B2 路径 P 不过的理由、诊断 4 的数值范围），其余为记录项。

## M1（固定 max 聚合）运行（分支 `exp/service-resid-max-20261212`）

预登记 `max-agg-prereg.md`（05be77b），实现与测试 08a8422、d3f4f29。M1 不训练、不重跑 A0，只读 B 臂三个 seed 的 `cache.npz` 重新评分。结果与判定见 `max-results.md`，汇总 json 为 `resid_q90_max.json`。

- **部署**：`resid-d3f4f29`（detached @ d3f4f29），bundle sha256 `679ff34f708ef27a20b4f0b4042bdae3a4795ed912f1b62ec01c41bd0740d41a`（28657234 字节），本机与 gpu-b 一致。运行前 `git status --porcelain` 为空；脚本、两个测试文件与 `resid_q90.py` 的 sha256 与本机逐文件一致。
- **先决检查**：gpu-b 上同一 worktree 内 `test_service_resid_q90_max.py`、`test_service_resid_q90_max_script.py`、`test_service_resid_q90_script.py` 共 87 个测试通过。
- **运行**：一次，未重跑。设备无关（只做 numpy 重评分），输出 `outputs/service/resid-q90-max-20261212-a/resid_q90_max.json`，日志只打印失败判据列表 `["vs_a0.redline", "vs_b1.redline", "guard.other_cases"]`，rc=0。
- **一致性检查**：三个 seed 的 A0 与 B1 都和已发布 B 臂产物逐项一致（参照状态、headline 指标、逐 Case q99 表、q99 阈值、`window_scores` 的三列），脚本才输出 M1；`resid_q90_max.json` 的 `reproduced_b_artifacts` 记录了这五项。
- **产物回传**：scp 到本机后核对 sha256，本机与 gpu-b 同为 `233830859e618558505f594b1db5a7f02eadcebd0f41561ff41c4630902ddce7`（211898 字节）。入库版本只比它多一个文件末尾换行（211899 字节，sha256 `15402fbe0aeedf102fc36188a92a7884858f9c6a75afb174d2e459153c8b088b`），与其他 summary 的处理一致。
- 命令（路径已展开 `~`）：

```bash
W=~/Code/Repos/interface-health-runs/resid-d3f4f29
B=~/Code/Repos/interface-health-runs/resid-683908b/outputs/service
I=~/Code/Repos/interface-health/outputs/service
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$W \
python scripts/service_resid_q90_max.py \
  --prepared $I/model-task9-prepared-20261208-v3-refilter \
  --preparation $I/preparation-exploratory-20261020-task4 \
  --label-bundle $I/tt-labels-a-v3-pool-dns-excluded-20261027-worktree \
  --b-run 1=$B/resid-q90-seed1-20261210-a --b-run 2=$B/resid-q90-seed2-20261210-a --b-run 42=$B/resid-q90-seed42-20261210-a \
  --output $W/outputs/service/resid-q90-max-20261212-a
```

- **这次运行没有经过独立 subagent 审计**：只有脚本内置的 B 臂复现检查与单元测试。结果文档里的数字是我从 json 直接读出并复核的，没有第二个读者核对。
- **部署前的 gpu-b 失联**：首次 scp 与两次只读 ssh 检查曾报 `Connection closed`，已向用户报告并等待恢复；恢复后从头重做部署，没有改端口或 ssh 配置，也没有改为本机运行（那会偏离预登记的运行环境）。
