"""Render chapter 3 formal tables and the TT main comparison from audited results."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from render_trio import METRICS, stat, table
from run_tt import HERE, read

LABELS = {
    "patchad": "PatchAD",
    "kanad": "KAN-AD",
    "timesnet": "TimesNet",
    "A0": "Prior GRU (A0)",
    "L3-Off": "SPAR (L3-Off)",
    "numeric_if": "Numeric IF",
    "numeric_ocsvm": "Numeric OCSVM",
    "trimodal_if": "Trimodal IF",
    "trimodal_ocsvm": "Trimodal OCSVM",
}
METRIC_LABELS = ("AUROC", "AP", "Precision", "Recall", "F1")


def rows(summaries):
    return [
        [LABELS[arm], *(stat(values[metric]) for metric in METRICS)]
        for arm, values in summaries.items()
    ]


def chart(output, main):
    plt.rcParams["svg.hashsalt"] = "ch03-formal-r01"
    figure, axes = plt.subplots(1, 5, figsize=(12, 4.0), sharey=True, layout="constrained")
    for axis, metric, title in zip(axes, METRICS, METRIC_LABELS, strict=True):
        for index, (arm, entry) in enumerate(main.items()):
            values = entry[metric]
            defined = [value for value in values["values"] if value is not None]
            if defined:
                axis.scatter(defined, [index] * len(defined), s=12, color="#969da0", zorder=2)
                axis.errorbar(
                    values["mean"],
                    index,
                    xerr=values["sd"],
                    fmt="o",
                    capsize=3,
                    color="#056f75" if arm == "L3-Off" else "#234d70",
                    zorder=3,
                )
        axis.set(title=title, xlim=(-0.025, 1.025), xticks=(0, 0.5, 1))
        axis.grid(axis="x", alpha=0.2)
    axes[0].set_yticks(range(len(main)), [LABELS[arm] for arm in main])
    axes[0].invert_yaxis()
    figure.savefig(output / "fig-3-13-performance.svg", metadata={"Date": None})
    plt.close(figure)


def write_tables(output, result):
    summaries, tt = result["summary"], result["tt"]
    classical = {
        arm: {
            metric: dict(mean=trial["metrics"][metric], sd=None, values=[trial["metrics"][metric]])
            for metric in METRICS
        }
        for arm, trial in tt["classical"].items()
    }
    main = {**classical, **summaries["long"], **summaries["references"]}
    header = ("模型", *METRIC_LABELS)
    sections = [
        "# 第三章｜正式补充实验结果",
        "",
        "五种子结果为均值 ± 样本标准差；经典基线为冻结的单次复评，不赋予标准差。"
        "阈值为各次模型独立 Normal 校准的线性 q99，严格大于阈值才报警。",
        "",
        "## 表 3-7：TT 长窗主比较",
        "",
        table(header, rows(main)),
        "",
        "[图 3-13](fig-3-13-performance.svg)：灰点为各次实测，彩点为均值，误差线为样本标准差而非置信区间。",
        "",
        "## TT 短窗敏感性（12 窗，不替换主表）",
        "",
        table(header, rows(summaries["short"])),
        "",
        "### 短窗 − 长窗（同模型同种子）",
        "",
        table(header, rows(result["contrasts"]["short_minus_long"])),
        "",
        "短窗沿用学习率、轮次与批量大小；完整历史门改变实际 fit 数、每轮更新数，"
        "PatchAD 还调整 patch 划分。不能将差值归因于窗口长度一项。",
        "",
        "## 3.6.5：SN 同数据集内训练",
        "",
        table(header, rows(summaries["sn"])),
        "",
        table(
            header,
            [
                [
                    "SPAR − A0",
                    *(stat(result["contrasts"]["sn_spar_minus_a0"][metric]) for metric in METRICS),
                ]
            ],
        ),
        "",
        "SN 正例为受控暴露代理，常数分数 AP 等于正例比例（约 0.7974）。"
        "这不是 TT 冻结迁移，也不能据此声称真实服务状态的跨数据集泛化。",
        "",
        "## 实际训练覆盖与优化步数（TT）",
        "",
    ]
    fit_rows = []
    for mode in ("long", "short"):
        for arm, trials in tt[mode].items():
            fit, steps, context = (
                {trial["fit"]["rows"] for trial in trials.values()},
                {trial["optimizer_steps"] for trial in trials.values()},
                {trial["config"]["sequence_length"] for trial in trials.values()},
            )
            coverage = trials["7"]["coverage"]["complete_context"]
            fit_rows.append(
                [
                    mode,
                    LABELS[arm],
                    *(", ".join(map(str, sorted(values))) for values in (context, fit, steps)),
                    *(f"{scope['full'] / scope['rows']:.1%}" for scope in coverage.values()),
                ]
            )
    sections.extend(
        [
            table(
                (
                    "组",
                    "模型",
                    "序列窗数",
                    "实际 fit",
                    "更新步数",
                    "完整校准历史",
                    "完整主评价历史",
                ),
                fit_rows,
            ),
            "",
            "各臂校准与主评价评分 ID 一致，因此本次共同评分样本口径等于原正式口径。"
            "候选 fit 池与 A0 相同，但神经基线实际 fit 受历史门限制；不等于同训练样本或同输入。",
            "",
            "逐次阈值、混淆矩阵、报警率及配对差值见 [审计结果](../evidence/summary.json) 与 [指标 CSV](formal-metrics.csv)。",
            "",
        ]
    )
    (output / "formal-exhibits.md").write_text("\n".join(sections), encoding="utf-8")
    chart(output, main)


def write_csv(output, result):
    columns = (
        *METRICS,
        "q99",
        "tp",
        "fp",
        "tn",
        "fn",
        "normal_test_fpr",
        "calibration_alarm_rate",
        "test_rows",
        "calibration_rows",
    )
    groups = {**result["tt"], "sn": result["sn"]}
    with (output / "formal-metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("group", "arm", "seed", *columns))
        for group, arms in groups.items():
            for arm, trials in arms.items():
                if group == "classical":
                    trials = {"historical-fixed": trials}
                for seed, trial in trials.items():
                    writer.writerow((group, arm, seed, *(trial["metrics"][key] for key in columns)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=HERE / "evidence/summary.json")
    parser.add_argument("--output", type=Path, default=HERE / "exhibits")
    args = parser.parse_args()
    result = read(args.evidence)
    if result["status"] != "passed" or result["official_runs"] != 40:
        raise ValueError("Expected accepted outputs for all 40 formal runs")
    args.output.mkdir(parents=True, exist_ok=True)
    write_tables(args.output, result)
    write_csv(args.output, result)


if __name__ == "__main__":
    main()
