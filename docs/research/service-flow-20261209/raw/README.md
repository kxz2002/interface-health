# raw/ 说明

本目录只入库复现脚本（`*.py`）和说明（`*.md`）。逐 run 的原始产物（`*.json`、`*.csv`、`*.log`、`*.png`）**没有入库**，由 `.gitignore` 的 `docs/research/*/raw/**` 规则忽略。

- 报告中出现的 `raw/...` 路径指向作者本机的原始产物，仓库里没有对应文件。
- 报告里每个数字的汇总值见本目录上一级的 `t9_summary.json`、`t9b_summary.json`、`t9c_summary.json`、`t10_summary.json`。
- 原始产物可由本目录脚本和 `configs/service/` 下的配置重新生成。
