# T6 部署记录（2026-12-09，gpu-b）

## 部署
- gpu-b 无法 `git fetch origin`（GnuTLS 超时，已试两次）。改用 `git bundle`（本机 /tmp/paf-7419d1e.bundle，sha256 36f7b053...dbd2，远端核对一致），fetch 到远端 `refs/remotes/bundle/paf-20261209`。
- worktree：`~/Code/Repos/interface-health-runs/paf-7419d1e`（detached），HEAD = 7419d1ebed0633d6015c68b2201ffdfbc47f570d。
- `data/tt_service_20261017_004546` 为指向主仓库 data 的软链（worktree 中唯一未跟踪项，未复制）。
- 远端主仓库有未提交修改（分支 feature/service-model-infrastructure，HEAD 21fdc3e6），未触碰。

## GPU 探测（15:44，只读）
host n1，user u2024110110。仅 GPU0：RTX 4090 D，24564 MiB，已用 1 MiB，无进程。冒烟后 1 MiB。

## prepared 核对
路径 `~/Code/Repos/interface-health/outputs/service/model-task9-prepared-20261208-v3-refilter`（存在）。
- 无 `artifact_manifest.json`；实际为 `manifest.json`，sha256 cbcfd4b7556d0972b791c19193fe4e11fef32888051d6e7b1c5f96f48232bc74；status=success。
- sample_lists.json sha256 45d78d90...2b66；lists_hash = 3583b1fb59271b680720db383f3e4b5645ea77a5f728da1b03260454931413bb，与 outputs/service/prior-gru-paired-v3-20261204-source-a/identity.json 的 evaluation_lists_hash 一致。t9_summary.json 本身不含 lists_hash 字段（只有 prepared 路径），故对照对象为 identity.json。
- 窗数/标签：common_fit 10148 (0:10148)；common_calibration 2853 (0:2853)；common_main_test 3141 (0:2852, 1:289)；extended_main_test 3153 (0:2853, 1:300)；diagnostic_positive 289；extended_inference 28279 (Unknown 18132, 0:9847, 1:300)；excluded 2335。
- selected_cases.json 与 _handoff/path_map.json 在主仓库路径存在。

## 环境与回归
torch 2.7.1+cu126，cuda True（conda env interface）。全量 pytest：1331 passed, 5 skipped, 593.55s，rc=0，日志 gpu-b:/tmp/paf-pytest-7419d1e.log。固定 OMP/MKL/OPENBLAS=1，HF/TRANSFORMERS 离线。回归后 worktree 状态不变。

## 冒烟（仅验证管线，结果不进结论）
- 输出 `outputs/service/paf-smoke-7419d1e/`（worktree 内）；config 副本 `cfg/{paf,paf_g}.json`（仅 epochs=2），仓库配置未改。CUDA_VISIBLE_DEVICES=0，seed 1，--tracking-uri sqlite。
- paf_flow、paf_g_flow 均 rc=0，artifacts_checked=13，MLflow sqlite 已有记录。
- checkpoint 经 restore_temporal_model 恢复，同设备（cuda）对 scores.parquet 重评分：score/value_loss/availability_loss/nll_binary/nll_numeric 最大绝对差 0.0（两臂）。
- service_paf_missing_stress.py（modality, f=0.5, 实际 0.4953）与 service_paf_calibration.py 在两臂 checkpoint 上 rc=0，产出 stress.json/csv、calibration.json/png。
- 备注：2 epoch 运行产出 epoch-3.json（含 main_ap/main_auroc，训练管线自动写出），我在列目录时无意 cat 到了 paf 臂的该文件内容（2 epoch 冒烟，不记录数值），不用于任何判断。
- 冒烟耗时：2 epoch 约 10 s/臂；stress 约 6 s、calibration 约 1 分钟。
