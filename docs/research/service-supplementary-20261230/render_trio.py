"""Generate the chapter 3 ablation, cost, and case-study exhibits from audited evidence."""

from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt
import numpy as np
from run_tt import HERE, read

METRICS = ("auroc", "ap", "precision", "recall", "f1")
ABLATIONS = ("A0", "L1-Off", "L3-Off")
COMPARISONS = ("L3-Off", "A-Off", "A-Single-Off")
OUTPUT = HERE / "exhibits"


def table(header, rows):
    return "\n".join(
        "|" + "|".join(map(str, row)) + "|" for row in (header, ["---"] * len(header), *rows)
    )


def stat(data, digits=4):
    if data["mean"] is None:
        return "NA"
    return (
        f"{data['mean']:.{digits}f} ± {data['sd']:.{digits}f}"
        if data["sd"] is not None
        else f"{data['mean']:.{digits}f}"
    )


def spread(values, digits=4):
    return stat(dict(mean=mean(values), sd=stdev(values)), digits)


def close_save(figure, name):
    figure.savefig(OUTPUT / name, metadata={"Date": None})
    plt.close(figure)


def ablation_chart(results):
    pairs = ("L1-Off minus A0", "L3-Off minus L1-Off", "L3-Off minus A0")
    figure, axes = plt.subplots(
        1, 3, figsize=(10, 3.1), sharex=True, sharey=True, layout="constrained"
    )
    for axis, pair in zip(axes, pairs, strict=True):
        axis.axvline(0, color="0.5", lw=0.8)
        for index, metric in enumerate(METRICS):
            record = results["contrasts"][pair][metric]
            axis.scatter(
                record["values"], [index] * len(record["values"]), s=12, color="0.65", zorder=2
            )
            axis.errorbar(
                record["mean"], index, xerr=record["sd"], fmt="o", color="#13698d", capsize=3
            )
        axis.set_yticks(range(len(METRICS)), [name.upper() for name in METRICS])
        axis.set_title(pair.replace(" minus ", " − "), fontsize=9)
        axis.set_xlabel("Paired difference")
    axes[0].invert_yaxis()
    close_save(figure, "fig-3-14-ablation.svg")


def case_chart(diagnostic):
    for tag, case in diagnostic["cases"].items():
        bounds = case["bounds"]
        start = bounds["window_start_ms"]
        minutes = [(row["window_start_ms"] - start) / 60000 for row in case["windows"]]
        figure, axes = plt.subplots(
            2, 1, figsize=(8, 5.6), sharex=True, sharey=True, layout="constrained"
        )
        for axis, arm in zip(axes, ("A0", "L3-Off"), strict=True):
            inject, end = (
                (bounds[key] - start) / 60000 for key in ("inject_start_ms", "inject_end_ms")
            )
            axis.axvspan(inject, end, color="0.85", alpha=0.8, zorder=0)
            for index, (seed, runs) in enumerate(diagnostic["runs"].items()):
                trial = runs[arm]
                values = [
                    (
                        trial["scores"].get(row["sample_id"], np.nan)
                        if row["diagnostic_valid"]
                        else np.nan
                    )
                    for row in case["windows"]
                ]
                color = f"C{index}"
                axis.plot(minutes, values, color=color, linewidth=0.9, label=f"Seed {seed}")
                axis.axhline(trial["q99"], color=color, ls="--", linewidth=0.7)
            axis.set_title(f"{tag}: {arm}" if arm == "A0" else f"{tag}: SPAR (L3-Off)")
            axis.set_ylabel("Anomaly score")
            axis.set_xlim(0, (bounds["window_end_ms"] - start) / 60000)
        axes[0].legend(loc="upper right", ncol=5, fontsize=7)
        axes[-1].set_xlabel("Minutes since recorded case start")
        close_save(figure, f"case-{tag.lower()}.svg")


def summarize(results, diagnostic):
    report = [
        "# 第三章补充实验｜已完成的历史复评与诊断",
        "",
        "同一 TT v3 主评价；五种子均值 ± 样本标准差，q99 来自对应独立 Normal 校准。正式外部基线与 SN 结果不在本文件。",
        "",
        "## 表 3-8：消融",
        "",
        table(
            ("模型", *METRICS),
            [
                [arm, *(stat(results["summary"][arm][metric]) for metric in METRICS)]
                for arm in ABLATIONS
            ],
        ),
        "",
        "[图 3-14](fig-3-14-ablation.svg)：灰点为五个逐种子差，蓝点与误差线为均值 ± 样本标准差，不是置信区间。",
        "",
        "## E4：等训练参数对照",
        "",
        table(
            ("模型", *METRICS),
            [
                [arm, *(stat(results["summary"][arm][metric]) for metric in METRICS)]
                for arm in COMPARISONS
            ],
        ),
        "",
        "两种 MLP 的 AUROC/AP 均高于 L3-Off；不支持按这组结果宣称 LISTA 优于 MLP。",
        "",
    ]
    cost_rows = []
    for arm in COMPARISONS:
        trials = [runs[arm]["efficiency"] for runs in results["records"].values()]
        cost_rows.append(
            [
                arm,
                "7758 / 6447",
                spread([trial["training_elapsed_seconds"] for trial in trials], 2),
                *(
                    spread([trial["inference"][field] / divider for trial in trials], digits)
                    for field, divider, digits in (
                        ("median_ms", 1, 4),
                        ("p95_ms", 1, 4),
                        ("peak_cuda_bytes", 2**20, 2),
                        ("peak_above_resident_cuda_bytes", 2**20, 2),
                    )
                ),
            ]
        )
    report.extend(
        [
            table(
                (
                    "模型",
                    "训练 / 部署参数",
                    "历史训练墙钟 (s)",
                    "推理中位 (ms)",
                    "推理 p95 (ms)",
                    "分配峰值 (MiB)",
                    "超驻留峰值 (MiB)",
                ),
                cost_rows,
            ),
            "",
            "- 固定 RTX 4090 D、batch 256、预热 20、同步计时 100 次，汇总各种子批计时统计。训练墙钟含各臂不同诊断开销，不能作纯架构耗时对照；历史训练显存缺失，未新增训练测量。",
            "- 训练时 LISTA 额外字典归一化、Gram 计算和三步展开；若字典为 `d×k`、批量 `B`，其分支前向主项为 `O(dk² + 3Bdk + Bko)`，输出宽度 `o=15`。双支路 MLP 的主项随 `B` 和各线性层尺寸乘积增长；单支路为 `O(B*(32*27+27*15))`。三臂部署均摘除支路，部署算子和参数形状相同。",
            "",
            "## 表 3-9：场景召回",
            "",
        ]
    )
    rows = []
    for case, arms in results["case_recall"].items():
        coverage = {
            tuple(runs[arm]["positive_coverage"][case][key] for key in ("scored", "eligible"))
            for runs in results["records"].values()
            for arm in ("A0", "L3-Off")
        }
        if len(coverage) != 1:
            raise ValueError(f"Different case denominator: {case}")
        scored, eligible = coverage.pop()
        rows.append(
            [
                case.split("_20", 1)[0],
                f"{scored}/{eligible}",
                stat(arms["A0"]),
                stat(arms["L3-Off"]),
            ]
        )
    report.extend(
        [
            table(("场景", "可评分正例 / 合格正例", "A0", "SPAR (L3-Off)"), rows),
            "",
            "[CPU 曲线](case-cpu.svg) · [DISKIO 曲线](case-diskio.svg) · [逐窗源数据](../evidence/tt-case-replay-r01.json)",
            "",
            "灰色为实际注入区间；实线为离线闭窗分数（横轴取窗起点），同色虚线为该次 Normal q99。全段诊断使用冻结可推理门，不能解读为恢复期健康真值或在线提前量；任何无效窗口留空。",
            "",
            "[逐次指标、配对差和混淆矩阵](../evidence/trio-detail-r01.json)",
            "",
        ]
    )
    (OUTPUT / "trio-exhibits.md").write_text("\n".join(report), encoding="utf-8")


def main():
    results = read(HERE / "evidence/trio-detail-r01.json")
    diagnostic = read(HERE / "evidence/tt-case-replay-r01.json")
    if results["protocol_sha256"] != diagnostic["protocol_sha256"]:
        raise ValueError("Case and pooled evidence differ in protocol")
    for seed, paths in diagnostic["runs"].items():
        for arm, trial in paths.items():
            if trial["q99"] != results["records"][seed][arm]["metrics"]["q99"]:
                raise ValueError(f"Threshold mismatch for {arm}/{seed}")
    OUTPUT.mkdir(exist_ok=True)
    plt.rcParams["svg.hashsalt"] = "service-supplementary-20261230"
    ablation_chart(results)
    case_chart(diagnostic)
    summarize(results, diagnostic)


if __name__ == "__main__":
    main()
