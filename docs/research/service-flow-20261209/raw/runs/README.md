# raw/runs：远端每个 run 的小型溯源文件

来源：gpu-b `~/Code/Repos/interface-health-runs/{paf-7419d1e,opl-72f8fda}/outputs/service/<run_id>/`，
2026-12-10 用 `ssh cat` 逐个取回（远端 `git fetch` / `rsync ~` 不可用）。

每个 run 目录 5 个文件：

| 文件 | 内容 |
|---|---|
| `config.json` | 该 run 实际使用的解析后配置（含 `training.seed`、`method`、`experiment_name`、`tracking_uri`） |
| `fit_summary.json` | 架构名、参数量、`fit_windows`、seed、checkpoint 策略、训练耗时 |
| `training_history.json` | 逐 epoch 的 `mean_loss` 与耗时（主训练脚本不产生 `validation_nll`，G1 曲线在 `raw/t9b/`） |
| `status.json` | run 状态与 MLflow run id |
| `manifest.json` | 13 项产物的路径、字节数与 sha256（产物本体留远端） |

`launch-logs/` 是 E1 训练启动日志与进度日志。

未取回（体积大或为二进制）：`evaluation/report.json`（每个约 17 MB）、`run/scores.parquet`、
`run/calibration_scores.parquet`、`run/thresholds.json`（200 KB）、`run/fit_ids.json`（693 KB）、
`run/context_sample_ids.json`（17 MB）、`run/availability_prior.json`（716 KB）、`run/model.pt`、MLflow 数据库。

| run_id | 架构 | 参数量 | 分支 |
|---|---|---|---|
| `paf-a0-seed{1,2,42}-20261209-a` | `shared_gru`（A0） | 6447 | v1 |
| `paf-paf_g-seed{1,2,42}-20261209-a` | `paf_g_flow` | 149295 | v1 |
| `paf-paf-seed{1,2,42}-20261209-a` | `paf_flow` | 213391 | v1 |
| `opl-opl-seed{1,2,42}-20261210-a` | `opl_gru` | 6843 | v2 |

注：`config.json` 的 `training.seed` 与 `isolation_forest.random_state` 按 run 设为对应 seed，
其余键与仓库内 `configs/service/tt_temporal_prior_*_gpu_b_v1.json` 一致。
