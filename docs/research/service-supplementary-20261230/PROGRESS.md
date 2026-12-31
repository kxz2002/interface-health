# SPAR 补充实验｜恢复入口

**已完成并归档：40/40 次正式训练通过（TT 长窗 15、短窗 15、SN 10），队列退出 0；E1–E5（含 E1-S）及交付全部通过。** 最终独立复算于 2026-12-31 04:20:20 UTC 完成。验收入口见 [README.md](README.md)，论文替换项见 [HANDOFF.md](HANDOFF.md)。本轮无需重训，未改论文源稿。

## 恢复与更新规则

1. 每次恢复先检查本地及 gpu-b 分支、HEAD、dirty、GPU 和已有作业，核对下方记录与运行目录的 status、manifest、日志。状态冲突先查明，不重复提交任务。以本地此文件为进度入口，远端原件为验收依据。
2. `待办 → 运行中 → 待验 → 通过`，异常记 `阻塞` 或 `失败`。启动前登记 run_id，启动后补会话和日志；每次状态变化、批次结束、切换上下文前更新对应行、顶部计数、阻塞和下一步。重试新 ID，保留旧记录。烟测和复评不计 40 次。
3. 仅当相应前置条件通过才开跑。退出码为零不等于通过：检查产物完整、配置与种子、ID 对齐、独立阈值、五指标复算、覆盖及哈希；证据链接写入记录。任务通过需全部子项有证据，失败不得静默剔除。结果不佳不是失败。

## 任务看板

|ID|状态|前置|通过条件／当前缺口|
|---|---|---|---|
|P0 工作区|通过|—|两端独立分支与 CUDA 已核；见下方初查记录。|
|P1 依赖|通过|P0|复用历史固定版本源码与只读 wheel；三模型实例化和 CUDA 检查通过。|
|P2 TT 资产|通过|P0|18 次与四个经典基线已复算；五次 A0 的实际 fit 集合相同，且等于六臂历史 fit 候选集。|
|P3 TT 开跑检查|通过|P1、P2|`ch03-tt-smoke-r02` 退出 0，六臂均验配置、训练门、五指标及进程内显存；`r01` 证据缺失保留。|
|P4 SN 资产|通过|P0|五张派生表及两份元数据已验哈希；历史 q99 阈值、AUROC/AP 独立复算，分类指标为本轮新增复算。|
|P5 SN 适配|通过|P4|本地 55 项通过；两臂烟测、A0 精确重放和支路摘除通过，见 [SN 烟测回执](evidence/sn-smoke-r01/receipt.json)。|
|P6 主实验原件|通过（原件核查）|P0|A0 fit ID、原校准和分数、五臂权重均已核；历史训练计时不可直接横比，训练显存缺测；E5 原分数不能覆盖实验全段，诊断推理归 E5。|
|E1|通过|P3、P6|长窗 15/15，[批次回执](evidence/tt-formal-r01/receipt.json)及独立复算通过；[表 3-7、图 3-13](exhibits/formal-exhibits.md)列出共同校准/评价 ID 及实际 fit 集合差异。|
|E1-S|通过|P3|短窗 15/15，独立复算通过；[短窗敏感性](exhibits/formal-exhibits.md)单列逐种子短−长差异，不替换主表。|
|E2|通过|P5|SN 10/10，[批次回执](evidence/sn-formal-r01/ch03-sn-formal-r01/receipt.json)、五组配对和逐窗复算均通过；[SN 汇总](exhibits/formal-exhibits.md)保留五个种子 AUROC/AP 均下降的结果，仅作同数据集内受控暴露代理评价。|
|E3|通过|P6|五种子五指标及三组配对差通过；[表 3-8、图 3-14](exhibits/trio-exhibits.md)。|
|E4|通过（缺测已列）|P6|[等参数表及效率口径](exhibits/trio-exhibits.md)；两种 MLP 排序优于 L3-Off，训练墙钟不可直接比较、训练显存缺测。|
|E5|通过|P6|[表 3-9 与两例曲线](exhibits/trio-exhibits.md)；绑定同次阈值和时间边界，不更改主评价资格。|
|交付|通过|E1 至 E5 含 E1-S|[独立复算](evidence/summary.json)、[协议](evidence/protocol.json)、[逐次 CSV](exhibits/formal-metrics.csv)、[论文交接](HANDOFF.md)及[归档清单](evidence/manifest.sha256)齐备；两次审计失败[保留原日志](evidence/audit-failures/)。|

## 正式训练矩阵（每格一个任务）

按 E1 → E1-S → E2 排队，P4–P6 和历史复评可穿插。格内更新状态，详细证据按任务和 seed 查下方流水。

|任务|模型|7|13|23|37|73|
|---|---|---|---|---|---|---|
|E1|PatchAD|通过|通过|通过|通过|通过|
|E1|KAN-AD|通过|通过|通过|通过|通过|
|E1|TimesNet|通过|通过|通过|通过|通过|
|E1-S|PatchAD|通过|通过|通过|通过|通过|
|E1-S|KAN-AD|通过|通过|通过|通过|通过|
|E1-S|TimesNet|通过|通过|通过|通过|通过|
|E2|A0|通过|通过|通过|通过|通过|
|E2|L3-Off|通过|通过|通过|通过|通过|

## 初查记录（2026-12-30，非实验验收）

- 两端 `exp/supplementary-experiments`，创建基准 `origin/master` = `a31679b9da879514ddc4b2625ce2c08c65a996f3`。gpu-b 工作区 `~/Code/Repos/interface-health-runs/supplementary-experiments`；原仓库 `~/Code/Repos/interface-health` 有已有修改，只读。RTX 4090 D，interface 的 torch 2.7.1+cu126、CUDA 可用，`einops` 导入失败。未安装依赖。
- gpu-b 原仓库 `outputs/service/neural-{patchad,kanad,timesnet}-v3-seed{1,2,42}-20261027-a` 及 `neural-short-...` 共 18 组发现权重、分数和清单。来源指向 `model-task9-prepared-20261022-a`，不能只靠目录名选 v3 包。fit ID 文件哈希有四组，先解析实际集合。历史上游提交线索 `38606bc1`、`4e938a17`。
- gpu-b `~/Code/Repos/interface-health-runs/prior-trio-20261215.8IkFfd/evaluation/manifest.json` SHA256 `2df77effa333260899371c8129ca981f66c1d6ff60e84d78d00cbe8e4af81839` 与归档一致，未逐文件复算。
- 本地主仓库 `~/Code/Repos/interface-health/outputs/service/` 下有 `sn-preparation-20261029-task1`、`sn-prior-gru-seed{1,2,42}-20261029-v3` 和 v3 audit。历史 entry 050 写 v2，待核；远端 SN 未定位，不等于不存在。

## 执行流水（追加，含失败与重试）

|时间及时区|任务/模型/seed|状态|run_id 或检查命令|会话/日志/证据路径|结论、阻塞及下一步|
|---|---|---|---|---|---|
|2026-12-30 PT|P0|通过|git status -sb、git rev-parse HEAD origin/master、torch.cuda.is_available()|见初查记录|工作区就绪；P1 排查依赖，P2 核资产。|
|2026-12-30 PT|P1|通过|`upstream_factory` 实例化 PatchAD、KAN-AD、TimesNet|gpu-b 原仓库 `outputs/service/neural-baseline-assets-f2c6899/`|`patchad` = `38606bc1b38f4b099ea053880846e9b434171dd5`、`tslib` = `4e938a1767106324dd753b2a44832bf870a0252e`，均干净。`PYTHONPATH` 直接引用同目录 `einops-0.8.0-py3-none-any.whl`（SHA256 `9572fb63046264a862693b0a87088af3bdc8c068fde03de63453cbbde245465f`）。Python 3.12.15、Torch 2.7.1+cu126、MLflow 3.13.0、RTX 4090 D；未修改共享环境。|
|2026-12-30 PT|P2|进行中|`sha256sum` 比对历史 provenance|gpu-b 原仓库 `outputs/service/`|`model-task9-prepared-20261022-a/manifest.json` = `249d25c188dfa67e28a26fd6561f66f4e372f1bcf06bfb91d9e93da9480a8d41`；`tt-labels-a-v3-pool-dns-excluded-20261027-reviewed/labels/manifest.json` = `a27350fb2980f3798a366613d2a250473b4c9f4ac78645eaa1667ae0a853c430`；同名 `-acceptance.json` = `0e0dac3642b460803b8a67e50b4a6ac4e35a259d6b46d8a3d58012351ee90d4b`。|
|2026-12-30 PT|P1|通过|外部模型 CLI 与模型测试|本地测试 11 passed；远端源码哈希已对齐|两个 CLI 放宽到 NumPy 合法种子范围；未改变历史种子或训练配置。|
|2026-12-30 PT|P2|运行中|`ch03-tt-audit-r01`|gpu-b `outputs/service/ch03-tt-audit-r01/{result.json,stderr.log,exit-code}`；PID 7873|核验 18 次神经基线、四个经典基线及 v3 评价身份；2026-12-31 02:51 UTC 子进程在运行，尚无退出回执。|
|2026-12-30 PT|P6|部分通过|`ch03-trio-audit-r01`|gpu-b `outputs/service/ch03-trio-audit-r01/{result.json,exit-code}`|退出码 0：135 次校准、270 张分数表、70 个 checkpoint 绑定、94 个比较通过。绑定校验不等于逐权重文件或 E4/E5 通过。|
|2026-12-30 PT|P4|部分通过|`audit_sn_prior_gru.py`|[历史 SN 审计](evidence/sn-historical-audit.json)|复算三次历史 A0 的 AUROC/AP 和冻结 ID，不含 q99 分类。源标签全 Unknown；评价标签是角色代理（4488/5628 正），资源单位未确认，减 28800 秒为对齐假设。远端输入待同步。|
|2026-12-30 PT|P4|失败|`ch03-sn-input-r01`|SSH 退出码 1，无远端写入|远端命令错误展开成本机 Windows 主目录；改用远端 shell 展开，以新 ID 重试。|
|2026-12-30 PT|P4|部分通过|`ch03-sn-input-r02`|gpu-b `outputs/service/ch03-sn-input-r02/inputs.sha256`|五张派生表和两份元数据哈希一致；不传原始数据。|
|2026-12-30 PT|P2|待验|`ch03-tt-audit-r01`|退出码 0；`result.json` SHA256 `ba38d2618b06ad50af63e8848bfd046cfc6b782025d4f8d1c0f91d184bf8dc28`|18 次历史神经基线及四个 IF/OCSVM 对照均复算成功，均与 A0 共享 2853 校准及 3141 主评价 ID。训练门为 840/3168/1120（长）和 6249（短）；不宣称与 A0 同训练样本。|
|2026-12-30 PT|P3|已登记|`ch03-tt-smoke-r01-{long,short}-{patchad,kanad,timesnet}-s7`|gpu-b `outputs/service/ch03-tt-smoke-r01/`|先核 5 次 A0 的实际 fit 集合和 9 次历史长配置；之后才冒烟。长 105/64/100 窗、3/100/3 轮；短 12 窗，冻结同轮数，PatchAD 改 `[2,3,4]`。序列包含当前窗，缺失历史零填并带掩码，fit 仅用完整连续序列；长短优化步数不同。|
|2026-12-30 PT|P2|通过|`ch03-tt-smoke-r01/frozen.json`|gpu-b `outputs/service/ch03-tt-smoke-r01/`|五个 A0 的 10148 条 fit ID 集合一致，与各臂历史实际 fit 和历史门排除集的并集完全相同，九次历史长配置一致。冻结实际 fit 差异单列、共享校准/评价交集复算规则。|
|2026-12-30 PT|P3|失败|`ch03-tt-smoke-r01-long-patchad-s7`|PID 10789；`long-patchad-s7.{log,exit.json}`、`batch.log`|模型退出 0、12 个产物自检通过、总耗时 96.85s；外部 `nvidia-smi` 进程采样未获取显存，因此批次未验收，未启动其他臂。|
|2026-12-30 PT|P3|已登记|`ch03-tt-smoke-r02-{long,short}-{patchad,kanad,timesnet}-s7`|gpu-b `outputs/service/ch03-tt-smoke-r02/`|重跑六臂，改由进程内记录 PyTorch 峰值 allocated/reserved，分开保存退出、计时、五指标审计。|
|2026-12-30 PT|P6/E3/E4/E5|部分通过|`ch03-trio-detail-r01`|PID 11644；退出码 0；`result.json` SHA256 `f7c8c6eebd2935f6a57ea0af57e77d89a4c4319d0170b214fdb4be897687e3f3`|五臂 × 五种子复算五指标、混淆矩阵与评价覆盖，逐权重及 manifest 哈希一致；案例召回与效率依据已生成，待归档、核曲线全段及效率可比性。|
|2026-12-30 PT|P4|通过|`ch03-sn-input-r02`、三次历史 q99|[SN 历史 q99](evidence/sn-historical-q99.json)|远端 `sha256sum -c inputs.sha256` 七项通过；三个 q99 阈值及 AUROC/AP 与历史报告一致，混淆矩阵和分类指标为从分数新增复算。|
|2026-12-30 PT|P5|部分通过|temporal、SN 与 trio 测试|本地 `interface` pytest 退出 0，55 passed|不把 base 缺 pytest 记作模型测试失败；待远端 CUDA 烟测。|
|2026-12-30 PT|P6|通过|`ch03-trio-detail-r01` 原件核查|[trio 逐次复算](evidence/trio-detail-r01.json)，两端 SHA256 一致|E4 推理批量 256、预热 20、重复 100；历史训练墙钟含不同诊断开销，不当纯架构计时。E5 必须从冻结权重打全段诊断分，不能拼接历史评分。|
|2026-12-30 PT|P3|运行中|`ch03-tt-smoke-r02`|PID 12186；三个 `long-*.accepted.json`、`.exit.json`、`.cuda.json`|三个长窗退出 0，峰值 allocated 分别 5528788480/140955648/261446144 字节（PatchAD/KAN-AD/TimesNet）；已进入短窗。|
|2026-12-30 PT|P5|已登记|`ch03-sn-smoke-r01-{A0,L3-Off}-s7`|gpu-b `outputs/service/ch03-sn-smoke-r01/`|`run_sn.py`、`temporal.py` 两端 SHA256 一致；待 TT 烟测进程退出后运行，避免干扰显存和耗时。|
|2026-12-30 PT|P5|运行中|`ch03-sn-smoke-r01`|PID 14344，`batch.log`|TT 已退出；检查两个一轮臂及 A0 重放。|
|2026-12-30 PT|P3|通过|`ch03-tt-smoke-r02`|`exit-code` 为 0，`receipt.json` 验收 6，六臂 `*.accepted.json`|P3 正式开跑条件满足；不计入 40 次。|
|2026-12-30 PT|E5 / E1 / E1-S / E2|已登记|`ch03-tt-case-replay-r01`、`ch03-tt-formal-r01`、`ch03-sn-formal-r01`|gpu-b `outputs/service/ch03-formal-queue-r01/`|单 GPU 串行；SN 烟测退出后，先跑原权重诊断，再跑 TT 长→短；最后按 SN 烟测闸门启动 SN，未过门不得训练。每阶段单独写日志和退出码。|
|2026-12-30 PT|P5|通过|`ch03-sn-smoke-r01`|[双臂清单、冻结配置和退出回执](evidence/sn-smoke-r01/)|退出 0；检查同 Case/服务连续上下文、同初始骨架及训练顺序、A0 精确重放、L3 梯度和摘除后的一致性；不计正式次数。|
|2026-12-30 PT|E5|待验|`ch03-tt-case-replay-r01`|退出 0；[逐窗数据与阈值](evidence/tt-case-replay-r01.json) SHA256 `964abc84fcb39534e95e3ce434556e2ce9a54ccf76f226c5214fad4badca28d1` 两端一致|两案例各 119 个完整窗，均符合历史 `extended_inference` 观测门；五种子两臂均重放 2853 条 Normal 校准分数及阈值，逐窗诊断不改主评价资格。CPU 前/中/后 51/39/27，DISKIO 25/38/54，各另有 2 个边界窗。|
|2026-12-30 PT|E1|运行中|`ch03-tt-formal-r01-long-patchad-s7`|队列 PID 16159；`outputs/service/ch03-tt-formal-r01/{start-utc,long-patchad-s7.command.json,long-patchad-s7.log}`|2026-12-31 03:12:36 UTC 开始正式 TT 批次，先跑 3 轮长窗 PatchAD seed 7；验收以逐次退出及 `accepted.json` 为准。|
|2026-12-30 PT|E1 PatchAD s7|通过|`ch03-tt-formal-r01-long-patchad-s7`|[逐次验收](evidence/tt-formal-r01/long-patchad-s7.accepted.json)、[退出回执](evidence/tt-formal-r01/long-patchad-s7.exit.json)|退出 0、87.61 s；12 个运行产物自检、独立 q99 五指标和哈希通过；五份轻量回执两端一致。|
|2026-12-30 PT|E1 PatchAD s13|运行中|`ch03-tt-formal-r01-long-patchad-s13`|`outputs/service/ch03-tt-formal-r01/long-patchad-s13.{command.json,log}`|进程已启动，尚无退出回执。|
|2026-12-30 PT|E3–E5|通过|`render_trio.py`|[表与图](exhibits/trio-exhibits.md)，三份 SVG 解析通过|阈值与复算证据逐种子一致；五种子分别绘线、缺测规则和效率局限见表图。最终论文交接仍待 E1、E1-S、E2。|
|2026-12-30 PT|E1 PatchAD s13|通过|`ch03-tt-formal-r01-long-patchad-s13`|[逐次验收](evidence/tt-formal-r01/long-patchad-s13.accepted.json)、[退出回执](evidence/tt-formal-r01/long-patchad-s13.exit.json)|退出 0；独立 q99 五指标、冻结配置和本地/远端回执哈希通过。|
|2026-12-30 PT|E1 PatchAD s23|运行中|`ch03-tt-formal-r01-long-patchad-s23`|`outputs/service/ch03-tt-formal-r01/long-patchad-s23.command.json`|2026-12-31 03:16:31 UTC 已启动，尚未验收。恢复先核验正式矩阵及队列状态，不重复提交。|
|2026-12-31 04:07:42 UTC|E1、E1-S|跑次通过|`ch03-tt-formal-r01`|[批次回执](evidence/tt-formal-r01/receipt.json)、[两端回执校验](evidence/tt-formal-r01/remote.sha256)|长、短窗各 15 份验收回执，批次退出 0；配置、命令、CUDA、退出与验收回执已归档。SN 随即启动。|
|2026-12-31 04:09:12 UTC|E2|跑次通过|`ch03-sn-formal-r01`|[批次回执](evidence/sn-formal-r01/ch03-sn-formal-r01/receipt.json)、[两端回执校验](evidence/sn-formal-r01/remote.sha256)、[队列日志](evidence/sn-formal-r01/ch03-formal-queue-r01/queue.log)|批次和队列退出 0；10 份清单绑定同一冻结配置，五个种子的两臂逐轮初始化及 fit 顺序哈希一致。正式批次无失败；不重跑，转最终独立复算与交接。|
|2026-12-31 UTC|最终复算|失败|`ch03-formal-audit-r01`|`outputs/service/ch03-formal-audit-r01/{audit.log,exit-code}`|TT 数值校验后，稳定键序列化的 Pandas 参数错误，退出 1；未启动 SN 复算或写出结果，不影响正式训练。|
|2026-12-31 UTC|最终复算|运行中|`ch03-formal-audit-r02`|`outputs/service/ch03-formal-audit-r02/`|修正序列化，保留旧目录，只重做只读复算。|
|2026-12-31 UTC|最终复算|失败|`ch03-formal-audit-r02`|`outputs/service/ch03-formal-audit-r02/{audit.log,exit-code}`|TT 复算及对齐已走通；SN 审计错误地从标签表取身份列，退出 1。保留日志，修复为按样本 ID 一对一关联。|
|2026-12-31 UTC|最终复算|运行中|`ch03-formal-audit-r03`|`outputs/service/ch03-formal-audit-r03/`|先核 SN，再核 TT 并补算完整历史比例；不重训。|
|2026-12-31 04:20:20 UTC|最终复算、E1/E1-S/E2|通过|`ch03-formal-audit-r03`|[退出码](evidence/formal-audit-r03/exit-code)、[结束时间](evidence/formal-audit-r03/end-utc)、[远端哈希](evidence/formal-audit-r03/remote.sha256)|退出 0，从逐窗分数复算 40 个正式跑次和 14 条 TT 历史参考；核验覆盖、混淆矩阵和身份对齐；本地 `summary.json` 与远端 `result.json` 逐字节一致。|
|2026-12-31 UTC|交付|通过|`render_formal.py`、`sha256sum -c evidence/manifest.sha256`|[表图](exhibits/formal-exhibits.md)、[CSV](exhibits/formal-metrics.csv)、[交接](HANDOFF.md)|正式表图重复生成逐字节一致；54 条唯一 CSV 记录、混淆矩阵合计、SVG、链接与远端哈希核验通过。归档清单覆盖本目录文件（不含清单自身）；未重训、未改论文、未提交或推送。|
|2026-12-31|PR 前核验|通过|gpu-b 清点及 `pytest`|[补档与验证](README.md#pr-前补档与验证)|补齐 SN 输入哈希、TT 首次烟测失败记录及历史消融审计回执；源码哈希一致，100 项回归测试通过。未同步权重、逐窗数据或 MLflow，未重训或改论文。|
