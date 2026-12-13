from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
# 统一使用本机思源宋体；英文和数字由同一字体族中的 Times New Roman 回退处理。
plt.rcParams["font.family"] = ["Noto Serif CJK SC", "Times New Roman"]
plt.rcParams["axes.unicode_minus"] = False


def _bar_auroc_ap(csv: str, key: str, xlabel: str, title: str | None, stem: str) -> None:
    data = pd.read_csv(ROOT / csv).set_index(key)
    means = data[["auroc_mean", "ap_mean"]]
    stds = data[["auroc_std", "ap_std"]].fillna(0.0)
    stds.columns = means.columns
    axis = means.plot.bar(
        yerr=stds,
        capsize=4,
        figsize=(8.0, 5.0),
        color=["#2171b5", "#de2d26"],
        edgecolor="#1f2937",
        rot=0,
    )
    for container in axis.containers:
        if hasattr(container, "datavalues"):
            axis.bar_label(container, fmt="%.4f", padding=3, fontsize=10)
    axis.set_xlabel(xlabel)
    axis.set_ylabel("按故障过程等权计算的宏平均")
    if title:
        axis.set_title(title)
    axis.set_ylim(0, 1.25)
    axis.legend(["AUROC", "AP"], loc="upper right", ncol=2)
    axis.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(ROOT / f"{stem}.png", dpi=220)
    plt.savefig(ROOT / f"{stem}.svg")
    plt.close()


def plot_endpoint_detectors() -> None:
    _bar_auroc_ap(
        "endpoint_detector_summary.csv",
        "detector",
        "检测器",
        None,
        "endpoint_detector_comparison",
    )


def plot_fusion_selected() -> None:
    _bar_auroc_ap(
        "fusion_selected_summary.csv",
        "fusion_method",
        "融合方式",
        "接口级多模态融合方式比较",
        "fusion_selected_results",
    )


def plot_endpoint_main() -> None:
    _bar_auroc_ap(
        "endpoint_main_summary.csv",
        "method",
        "方法",
        None,
        "endpoint_main_comparison",
    )


def plot_service_prior_comparison() -> None:
    data = pd.read_csv(ROOT / "service_prior_comparison.csv")
    data["model"] = data["model"].replace(
        {"prior_gru": "服务先验 GRU", "no_prior": "无服务先验", "global_prior": "统一先验"}
    )
    means = data.set_index("model")[["auroc_mean", "ap_mean"]]
    stds = data.set_index("model")[["auroc_std", "ap_std"]]
    stds.columns = means.columns
    axis = means.plot.bar(
        yerr=stds,
        capsize=4,
        figsize=(8.0, 5.0),
        color=["#2171b5", "#de2d26"],
        edgecolor="#1f2937",
        rot=0,
    )
    axis.set_xlabel("模型方案")
    axis.set_ylabel("指标值（三个随机种子均值）")
    axis.set_ylim(0, 1.2)
    axis.legend(["AUROC", "AP"], loc="upper right", ncol=2)
    axis.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(ROOT / "service_prior_comparison.png", dpi=220)
    plt.savefig(ROOT / "service_prior_comparison.svg")
    plt.close()


def plot_service_window_configs() -> None:
    data = pd.read_csv(ROOT / "service_window_configs.csv")
    data.index = [f"{windows} 个历史窗口" for windows in data["history_windows"]]
    axis = data[["auroc", "ap"]].plot.bar(
        figsize=(8.0, 5.0),
        color=["#2171b5", "#de2d26"],
        edgecolor="#1f2937",
        rot=0,
    )
    for container in axis.containers:
        axis.bar_label(container, fmt="%.4f", padding=3, fontsize=10)
    axis.set_xlabel("历史窗口配置")
    axis.set_ylabel("指标值（三个随机种子均值）")
    axis.set_ylim(0, 1.2)
    axis.legend(["AUROC", "AP"], loc="upper right", ncol=2)
    axis.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(ROOT / "service_window_configs.png", dpi=220)
    plt.savefig(ROOT / "service_window_configs.svg")
    plt.close()


if __name__ == "__main__":
    plot_endpoint_detectors()
    plot_fusion_selected()
    plot_service_prior_comparison()
    plot_service_window_configs()
