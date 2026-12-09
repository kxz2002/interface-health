# GRU / AR / RBF 正式配对：执行与续跑

## 2026-12-04 正式运行记录

- 本机分支 `exp/service-prior-gru-ar`，起点 `f44a78ab6585888693b1ff00418bf956a6baa896`。四组、三 seed、评价包和验收回执在读取本轮故障分数前按 `configs/service/tt_prior_gru_paired_v3_freeze.json` 冻结。
- `gpu-b`（`n1`）已恢复连接。原远端仓库 HEAD `21fdc3e`，有现存未提交修改且不含 `f44a78a`。用增量 Git bundle 在隔离 clone 检出准确的 detached HEAD `f44a78a`，再按清单同步实验源码。远端未修改原工作树、SSH 配置或输入数据。
- 本机清单位于 `outputs/service/prior-gru-paired-v3-20261204-source-a/`。远端 202 个文件通过 SHA256，`source.json` 的 SHA256 为 `cb53d2c1d1803c6d6b7bed38a1860564621d073420ddfea09a77d1b40ce977e3`。
- 远端根目录为 `~/Code/Repos/interface-health-runs/prior-gru-paired-v3-20261204-a/`；`deploy/` 是隔离 clone，`preflight.log` 是预检输出，`bootstrap-a.log` 是初次启动日志，`queue/` 是正式运行目录。预检核验了历史 v2 prepared、v3 派生包及验收回执：主评价为 3,141 窗（289 正、2,852 Normal 负），不是包内 3,298 个语义候选。四组、三 seed 的 CUDA 合成检查通过；使用 GPU 0（RTX 4090 D）、Python 3.12.15、PyTorch 2.7.1+cu126。
- 本机已有 99 项 CPU 回归通过，含合成数据上的实际训练入口、SQLite/MLflow、Parquet 读回和配对校验；恢复部署时又运行架构、配对和队列测试，共 60 项通过。正式队列以九次训练完成，AR 和 RBF 均未过主门槛，未追加无序对照。见[结果与复验](prior-gru-ar-results.md)。

## 登录后执行

1. **只读核对。** 在 `~/Code/Repos/interface-health` 核对 HEAD/dirty、`df -h .`、`nvidia-smi`、`interface` 的 Python/PyTorch 和CUDA。在该仓库 Git 对象中查找冻结基点 `f44a78a`，核对三个只读输入：历史 v2 prepared、`tt-labels-a-v3-pool-dns-excluded-20261027-reviewed`、同名 `-acceptance.json`。远端曾使用多个隔离工作树，按实际查到的位置传绝对路径；不要重建 prepared 或替换 v3。若历史 prepared 的祖先路径已经移动，先报告缺失和哈希，不修改现有 manifest。
2. **隔离部署。** 本机建新的输出目录（下例为本次快照名）；命令只输出显式清单、SHA256 和 Git 基点，不复制原始数据。远端从已有仓库在新目录创建隔离 clone，检出同一基点（detached），不触碰远端现有分支或 dirty 文件。`rsync` 仅同步清单文件；连同 `source.json` 和 `sha256sums` 传入，检查 `sha256sum -c sha256sums`。若冻结提交在远端不存在，不用别的 HEAD 顶替。

   ```bash
   snapshot=outputs/service/prior-gru-paired-v3-20261204-source-a
   conda run -n interface python scripts/run_service_prior_gru_paired.py --export-source "$snapshot"
   # deploy 必须指向新建的远端隔离 clone，而不是现有 checkout。
   rsync -a --files-from="$snapshot/paths.txt" -e 'ssh -T' ./ "gpu-b:$deploy/"
   rsync -a -e 'ssh -T' "$snapshot/source.json" "$snapshot/sha256sums" "gpu-b:$deploy/"
   ```

3. **预检、后台执行。** 在远端隔离 clone 内，从远端实际路径设置 `prepared`、`bundle`、`receipt`、`out` 和经 `nvidia-smi` 确认的空闲 GPU 编号 `gpu`。`out` 是未使用且位于隔离 clone 外的正式队列目录；`bootstrap` 是其父目录下独立日志路径。先用 `--preflight-only`，不会训练；要求 3,141 主集（289 正、2,852 负）、派生关系和四组 CUDA 合成 smoke 均通过。随后只有一个持久队列执行。

   ```bash
   sha256sum -c sha256sums
   export CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
   args=(--prepared "$prepared" --bundle "$bundle" --acceptance "$receipt" \
         --source-manifest "$PWD/source.json" --output "$out")
   conda run --no-capture-output -n interface python scripts/run_service_prior_gru_paired.py \
     "${args[@]}" --preflight-only
   # 只在预检通过后执行；首次启动使用不存在的 bootstrap 日志名。
   (set -o noclobber; nohup conda run --no-capture-output -n interface python \
     scripts/run_service_prior_gru_paired.py "${args[@]}" >"$bootstrap" 2>&1 </dev/null &)
   ```

4. **核验与复算。** `identity.json` 绑定每份源码、实际 CUDA、模型配置哈希、prepared、fit/cal/eval 样本与 v3；`queue-status.json`、活跃 PID、各 run 日志和状态文件一起核验。9 个主 run 全部验证后才计算 `primary.json`；仅当 AR 主门槛通过才追加三次 `unordered`，并生成 `final.json`，否则 `primary.json` 就是最终报告。技术失败可在相同冻结身份下重启，已成功运行不重训，失败尝试保留并递增 `-aN`；先确认旧进程已终止，给重启使用新 bootstrap 日志。用报告中同一 `*-runs.json` 和验收输入再跑 `scripts/service_prior_gru_paired.py`，指定新输出；另独立复算 q99、AP、逐 seed 和逐 Case 差值。只把小型报告与复验说明存入本目录，完整日志与 checkpoint 留远端。
