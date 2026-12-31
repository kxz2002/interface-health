# 第三章 SPAR 补充实验

**本目录是已完成的实验归档，未改写论文源稿。** 验收状态见 [PROGRESS.md](PROGRESS.md)，执行口径见 [PLAN.md](PLAN.md)，写作替换项见 [HANDOFF.md](HANDOFF.md)。不把烟测、历史复评或诊断推理计入正式 40 次。

## 已验收交付

- [TT 表 3-7、图 3-13、短窗及 SN 汇总](exhibits/formal-exhibits.md)和[逐次指标 CSV](exhibits/formal-metrics.csv)。40 次正式跑次及 14 条 TT 历史参考均从逐窗分数复算。TT 上 SPAR 对 A0 的 AUROC/AP 均值差为 +0.00207/+0.01548，五种子双升；SN 上为 −0.00750/−0.00268，五种子双降。
- [复算结果](evidence/summary.json)包含逐次配置、来源、指标、配对差与身份对齐；[评价协议](evidence/protocol.json)和[远端校验回执](evidence/formal-audit-r03/remote.sha256)绑定源文件。`summary.json` 与远端 `ch03-formal-audit-r03/result.json` 逐字节一致；前两次审计失败见 [日志目录](evidence/audit-failures/)（不属于训练失败）。
- [消融、等参数对照与场景召回表](exhibits/trio-exhibits.md)、[消融图](exhibits/fig-3-14-ablation.svg)、[CPU 曲线](exhibits/case-cpu.svg)、[DISKIO 曲线](exhibits/case-diskio.svg)。[逐种子复算](evidence/trio-detail-r01.json)及[冻结权重全段诊断](evidence/tt-case-replay-r01.json)分别对应主评价与诊断，不混用样本。L3-Off 对 A0 的五指标均值均上升；两个 MLP 的 AUROC/AP 高于 L3-Off，不宣称 LISTA 占优。
- 三臂训练/部署参数分别为 7758/6447。历史训练墙钟含不同诊断，不能严谨比较架构训练成本；训练显存缺测。固定批量同部署骨架的推理成本已列证据。未补跑训练效率实验。
- [TT 历史复算](evidence/tt-historical-r01.json)和[正式 TT 冻结配置](evidence/tt-formal-r01-lock.json)保留原口径与共同样本口径；校准和主评价 ID 共享，但历史门导致实际训练集不同。[SN 历史 q99](evidence/sn-historical-q99.json)仅供追溯，SN 标签为受控暴露代理，不宣称真实状态泛化。

## 正式运行与恢复

gpu-b 独立 worktree：`~/Code/Repos/interface-health-runs/supplementary-experiments`。`outputs/service/ch03-formal-queue-r01/{pid,queue.log,exit-code}` 记录串行队列，依次执行 TT 长/短各 15 次，再按已通过的 SN 烟测闸门执行 SN 10 次。队列及子批次有独立退出码；异常停在失败任务，不覆盖、不静默跳过。

1. TT 核 `ch03-tt-formal-r01/*.command.json`、`*.exit.json`、`*.accepted.json` 和最终 `receipt.json`；SN 核批次及各臂 `ch03-sn-formal-r01-<arm>-s<seed>/manifest.json`。已通过，不重复提交训练。
2. `ch03-formal-audit-r03/` 是只读复算输出。若要复跑，从远端独立 worktree 根目录以新审计目录执行（替换最后一个参数，目标文件必须不存在）：

   ```bash
   p=docs/research/service-supplementary-20261230
   o=outputs/service
   PYTHONPATH="$PWD:$PWD/$p" conda run -n interface python -B "$o/ch03-formal-audit-r03/audit_formal.py" \
     "$o" ../../interface-health/outputs/service ../prior-trio-20261215.8IkFfd/evaluation \
     "$o/ch03-tt-audit-r01/result.json" "$o/ch03-formal-audit-r01/evidence/trio-detail-r01.json" \
     "$o/<new-audit-id>/result.json"
   ```

3. [轻量归档哈希](evidence/manifest.sha256)覆盖本地已归档材料；跑次清单内引用的权重、Parquet、日志和 MLflow 原件留在 gpu-b。失败流水在 [PROGRESS.md](PROGRESS.md)，不删除原件。

## PR 前补档与验证

- 补档 [SN 输入哈希](evidence/sn-input-r02/inputs.sha256)、[TT 首次烟测失败日志](evidence/tt-smoke-r01/batch.log)及[历史消融审计回执](evidence/trio-audit-r01/result.json)。原件分别位于 gpu-b `outputs/service/ch03-{sn-input-r02,tt-smoke-r01,trio-audit-r01}/`；对应 `remote.sha256` 已核验同步字节。
- [源码对账](evidence/gpu-b-source.sha256)记录 gpu-b worktree 中的源码和配置快照（路径相对仓库根目录，不是新训练）。本地暂存前逐项字节匹配；提交时仅共享 `temporal.py` 有一处 Black 格式换行，已确认语法树不变。远端旧版进度文件未覆盖本地最终版。
- 本地 `interface` 环境的 PatchAD、重建基线、时序、SN adapter 和 trio 相关回归测试共 100 项通过。可在本目录运行 `sha256sum --strict -c evidence/manifest.sha256`；提交钩子对必须保留原始字节的回执、快照脚本和生成图只设路径级例外，两份较大的 JSON 是精确复算结果而非原始数据。

从工作区根目录用 `MPLBACKEND=Agg conda run -n interface python -B docs/research/service-supplementary-20261230/render_formal.py` 重画正式表图，历史复评用同目录 `render_trio.py`。
