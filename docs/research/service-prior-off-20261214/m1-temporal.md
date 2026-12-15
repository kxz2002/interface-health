# A-Temporal M1：真实 prepared 留出闸门

**结论：不通过，停止正式训练。** 本次已在远端以 CPU 执行 Normal-fit 按 Case 留一检查；未使用 calibration 或 Fault 样本做拟合或判定，未启动正式训练。

## 实际输入

- 本次闸门使用的 prepared 路径：`gpu-b:~/Code/Repos/interface-health/outputs/service/model-task9-prepared-20261208-v3-refilter`。
- 本地 `outputs/service/model-task9-prepared-20261027-pool-dns-excluded` 的状态为 `failed`，未作为本次输入。运行记录未确认 `20261008` 与 `20261027` 或实际输入同源，不将这些日期对应的路径视为可互换输入。
- 本次审计输出（临时文件）：`/tmp/a-temporal-real-m1.2CkoGF/normal-fit.json`。

## 留出结果

| 留出 Normal Case | 共同有效 ID 数 | 摘要 coverage | 最近顺序 / 置换 lag 的 masked MSE | 计入信号判定 |
| --- | ---: | ---: | ---: | --- |
| `Normal_20261017T020706Z_95064d21e8204018` | 1593 | 0.5097 | 0.9642 | 否：coverage 不足 |
| `Normal_20261017T110632Z_4c14d1c71d664ca9` | 2847 | 0.9069 | 1.1168 | 是：信号未通过 |
| `Normal_20261017T115148Z_cc9a6da5e99a4263` | 2851 | 0.9060 | 1.1256 | 是：信号未通过 |
| `Normal_20261018T030819Z_9adec05d73684fb6` | 2857 | 0.9132 | 1.0675 | 是：信号未通过 |

- **按折计数：** 共 4 个留出折。每折均满足至少 100 个共同有效 ID；1 折 coverage 低于 `0.8`，判为不可判，不计入信号通过率分母。其余 3 折中，满足 `recent_over_permuted <= 0.95` 的为 **0/3**，未达到冻结判据的至少 2/3。JSON 中折级 `status: pass` 表示该折可用于判定，不表示信号通过。
- **Pooled `recent_over_permuted`：`1.1059`**，最近顺序的误差高于置换 lag，方向不支持短期顺序信号。
- **Case isolation：通过**（`case_isolation_failures=[]`）。Normal alarm gate 为 `not_run`：本次 M1 没有已训练候选。

M1 最终状态为 `fail`，原因是 `short_term_signal_gate_failed`。按[附录 §3.3](exploration-appendix.md#33-前提检查与停止条件)保留该负结果，冻结判据不变，不进入正式训练。后续用户另行授权的下游验证不计入 M1，见 [T/G/H 探索](exploration-downstream.md)。
