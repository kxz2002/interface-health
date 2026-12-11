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
| 补充诊断 | ae39767 | 事后诊断脚本与测试（未运行，见末节） | `scripts/service_resid_q90_postdiag.py`、`tests/test_service_resid_q90_postdiag.py` |
| 诊断补齐 | 7fffe4b | 预登记诊断 1、3 的逐 seed 数值 | `b-results.md`、`d-results.md` |

## 远端部署

gpu-b 上 `git fetch origin` 会 TLS 超时，一律用 bundle：本机 `git bundle create`，scp 到 gpu-b，核对 sha256，`git fetch <bundle> exp/service-resid-q90-20261210:refs/remotes/bundle/resid-q90-<sha>`，`git worktree add --detach ../resid-<sha> refs/remotes/bundle/resid-q90-<sha>`。运行前 `git status --porcelain` 为空。gpu-b 上这些 worktree 的主仓库是 `~/Code/Repos/interface-health-runs/resid-683908b`。

| worktree | HEAD | bundle sha256 |
|---|---|---|
| `resid-7897a8f` | 7897a8f | `703de86aee5e27b8d3944f8285fdfb148df6220624f4e7621b7b33d08fec9598` |
| `resid-683908b` | 683908b | `1deb654f5e43ec9a0c52266dcbcd0d982062aff8966dcc3ec4f9326a66248371` |
| `resid-a7cca24` | a7cca24（detached） | `c30bf41b13ce70df17180bdcf9f0536f17e679769f95d55aea5e94d18eea5f48`（远端 `/tmp/resid-a7cca24.bundle`） |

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

## 补充诊断（已入库，未运行）

- 脚本 `scripts/service_resid_q90_postdiag.py`（sha256 `8d080844fc314819dcc03f6c75c0c95ce9a1a41bb05c7b0221d6a6748ae98bcb`）与测试 `tests/test_service_resid_q90_postdiag.py`（sha256 `bfbc4b63086782c6d0f824f72cd8d760bdb61883cdaa3655ff1b25d8fc24e45f`）在 ae39767 入库，本机 20 个测试通过。
- 部署到 gpu-b 被自动模式的安全分类器拦下（git bundle 与 rsync 两个文件都被拒），尚未运行。
- 放行后的运行方式：按上节部署到 `resid-<sha>` 干净 worktree，然后
  `PYTHONPATH=$PWD python scripts/service_resid_q90_postdiag.py --prepared <同 B> --preparation <同 B> --label-bundle <同 B> --b-run-root ~/Code/Repos/interface-health-runs/resid-683908b/outputs/service --tag 20261210-a --out <新路径>/resid_q90_postdiag.json`。
- 脚本只读 B 臂产物，重建的参照、超出量、q99 阈值、逐 Case 表与已发布产物逐项核对，不一致即失败。

## T9 审计

独立 subagent 只读审计，结果见 `t9-audit.md`。发现 3 处文档问题已改（b-results.md 的 ΔAUROC 舍入、B2 路径 P 不过的理由、诊断 4 的数值范围），其余为记录项。
