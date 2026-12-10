"""中期报告补充图表（三.1 / 三.2 / 三.3）。

每个 plot_* / make_* 函数可单独运行：
    python plot_midterm_extra.py <函数名> [<函数名> ...]
不带参数时全部运行。只读 data/ 与 outputs/、artifacts/，不训练模型。
中间小数据写入同目录 CSV。
"""

import json
import logging
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[3]
sys.path.insert(0, str(REPO))

LOGGER = logging.getLogger("plot_midterm_extra")

# 统一使用本机思源宋体；英文和数字使用 Times New Roman 回退。
plt.rcParams["font.family"] = ["SimSun", "Noto Serif CJK JP", "Times New Roman", "DejaVu Serif"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 9

BLUE, RED, GRAY = "#2171b5", "#de2d26", "#9ca3af"
EDGE = "#1f2937"
A4_WIDTH = 6.4  # 英寸，A4 单栏正文宽度

DATA_NEW_MERGE = REPO / "data" / "new_merge"
TT_ROOT = REPO / "data" / "tt_service_20261017_004546"
PREP_TT = REPO / "outputs/service/preparation-exploratory-20261020-task4/tt"
RUN_023 = REPO / "outputs/service/temporal-multiseed-a7e7794-gru-seed42-20261023-a/run"
V8_LABELS = REPO / "outputs/service/tt-labels-a-v8-probe-continuity-20261030/labels"
# 统一口径重跑（exp/endpoint-unified-new-merge，v3 contract）的主模型（分模态编码后拼接）四 seed 分数
UNIFIED_RUNS = REPO / ".worktrees/endpoint-unified-new-merge/artifacts/endpoint_unified_v3"
CONCAT_DIRS = [UNIFIED_RUNS / f"independent_concat_seed{seed}" for seed in (42, 1, 2, 3)]
# 仅注入期口径：目标接口注入期窗口为正类，同一时段其余接口窗口为负类
INJECT_ONLY = {"controlled_exposure_target": 1, "inject_nontarget": 0}

FAULT_ZH = {"ABORT": "请求中断", "DELAY": "请求延迟", "PATCH": "响应篡改", "REPLACE": "响应替换"}
FAULT_ORDER = ["ABORT", "DELAY", "PATCH", "REPLACE"]
EXPECTED_MACRO = 0.9422  # 与 fusion_selected_summary.csv 中分模态编码后拼接一致


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(ROOT / f"{stem}.svg")
    if os.environ.get("PREVIEW_DIR"):  # 仅用于本地目检，不进入产物目录
        fig.savefig(Path(os.environ["PREVIEW_DIR"]) / f"{stem}.png", dpi=110)
    plt.close(fig)
    LOGGER.info("written %s.svg", stem)


# --------------------------------------------------------------------------
# 图 1：接口故障过程的多模态时间序列
# --------------------------------------------------------------------------
TS_CASE = "Lv_E_HTTPDELAY_travel2_20260729T024658Z_em"


def plot_endpoint_case_timeseries() -> None:
    fused = pd.read_csv(DATA_NEW_MERGE / TS_CASE / "_pipeline_out" / "tt_fused_15s.csv")
    start = pd.to_datetime(fused["timestamp_window"], utc=True)
    fused["minute"] = (start - start.min()).dt.total_seconds() / 60
    target = fused[fused["endpoint_key"] == fused["target_endpoint"]].sort_values("minute")
    endpoint = target["endpoint_key"].iloc[0]
    origin_ms = start.min().timestamp() * 1000
    inject_start = (target["inject_start_ms"].iloc[0] - origin_ms) / 60000
    inject_end = (target["inject_end_ms"].iloc[0] - origin_ms) / 60000

    panels = [
        ("client_latency_p95", "客户端 p95 时延 (ms)", True),
        ("trace_latency_p95", "调用链 p95 时延 (ms)", True),
        ("client_request_count", "客户端请求数", False),
        ("trace_request_count", "调用链请求数", False),
    ]
    target[["minute", "phase"] + [name for name, _, _ in panels]].assign(
        inject_start_min=inject_start, inject_end_min=inject_end, endpoint_key=endpoint
    ).to_csv(ROOT / "endpoint_case_timeseries.csv", index=False)

    fig, axes = plt.subplots(len(panels), 1, figsize=(A4_WIDTH, 6.0), sharex=True)
    for axis, (column, label, log_scale) in zip(axes, panels):
        axis.axvspan(inject_start, inject_end, color=GRAY, alpha=0.35, lw=0)
        axis.plot(target["minute"], target[column], color=BLUE, lw=1.0, marker="o", ms=2.0)
        axis.set_ylabel(label)
        if log_scale:
            axis.set_yscale("log")
        axis.grid(alpha=0.25)
    axes[0].text(
        (inject_start + inject_end) / 2,
        0.05,
        "故障注入区间",
        transform=axes[0].get_xaxis_transform(),
        ha="center",
        va="bottom",
        fontsize=8,
    )
    axes[-1].set_xlabel("相对实验开始的时间 (分钟)")
    fig.tight_layout()
    _save(fig, "endpoint_case_timeseries")


# --------------------------------------------------------------------------
# 表：Drain3 模板提取示例
# --------------------------------------------------------------------------
LOG_CASE = "Normal_20261017T020706Z_95064d21e8204018"
LOG_SERVICE = "ts-travel-service"
SENSITIVE = re.compile(
    r"\b\d{1,3}(?:\.\d{1,3}){3}\b"  # IPv4
    r"|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"  # UUID
    r"|(?<!\d)1[3-9]\d{9}(?!\d)"  # 手机号
    r"|(?<!\d)\d{17}[\dXx](?!\d)"  # 身份证
    r"|token|password|secret|Bearer|username|userName|orderId",
    re.IGNORECASE,
)


def _clip(text: str, limit: int) -> str:
    text = text.replace("|", "\\|")
    if len(text) <= limit:
        return text
    # 中间省略：保留开头的接口/方法标识和末尾的变量部分（模板的 <*> 常出现在末尾）
    head = limit * 11 // 20
    return text[:head] + " … " + text[-(limit - head - 3) :]


def make_drain3_template_examples() -> None:
    from drain3.template_miner import TemplateMiner
    from drain3.template_miner_config import TemplateMinerConfig

    from src.service.modeling.logs import _clean, _messages

    selected = json.loads(
        (TT_ROOT / "batch_control/final_acceptance/selected_cases.json").read_text()
    )
    allowed = {case["case_id"] for case in selected["cases"]}
    if LOG_CASE not in allowed:
        raise ValueError("log case is not in selected_cases.json")

    windows = pd.read_parquet(PREP_TT / "log_windows.parquet")
    windows = windows[
        windows["run_id"].eq(LOG_CASE)
        & windows["canonical_service_id"].eq(LOG_SERVICE)
        & windows["quality_status"].eq("OBSERVED")
    ].sort_values(
        "sample_id"
    )  # fit_logs 按 sample_id 排序喂入

    # 与 fit_logs 一致：默认 Drain3 配置、关闭掩码、逐窗口去重后的清洗文本
    config = TemplateMinerConfig()
    config.masking_instructions = []
    miner = TemplateMiner(config=config)
    first_raw: dict[int, str] = {}
    for _, row in windows.iterrows():
        messages, _ = _messages(row)
        raw_by_clean = {}
        for item in json.loads(row.messages_json):
            # 展示去掉时间戳/级别/线程/类名前缀后的日志正文，前缀对模板无信息量且占版面
            raw_by_clean.setdefault(_clean(item["message"])[0], _clean(item["message"])[0])
        for message in messages:
            result = miner.add_log_message(message["text"])
            first_raw.setdefault(result["cluster_id"], raw_by_clean[message["text"]])

    clusters = {cluster.cluster_id: cluster for cluster in miner.drain.clusters}
    picks = [
        "[getRestTicketNumber][Get Rest tickets num]",
        "[getTickets][Calculate distance]",
        "[departrue date]",
        "[getRestTicketNumber][Seat request]",
        "[getTripAllDetailInfo][Get trip detail]",
        "[query][Query TripResponse]",
    ]
    rows = []
    for prefix in picks:
        # 同前缀可能有多个簇（Seat request 因 travelDate 取值形成多个簇），取覆盖最多的
        candidates = [c for c in clusters.values() if c.get_template().startswith(prefix)]
        if not candidates:
            raise ValueError(f"template with prefix {prefix} not found")
        cluster = max(candidates, key=lambda c: c.size)
        raw, template = first_raw[cluster.cluster_id], cluster.get_template()
        if SENSITIVE.search(raw) or SENSITIVE.search(template):
            raise ValueError(f"sensitive pattern in {prefix}")
        rows.append((_clip(raw, 110), _clip(template, 110)))

    lines = ["| 原始日志（节选） | 提取的模板 |", "|---|---|"]
    lines += [f"| `{raw}` | `{template}` |" for raw, template in rows]
    lines += [
        "",
        f"注：日志取自一个正常实验过程中 {LOG_SERVICE} 的运行日志（原始日志已省略时间戳、级别、线程名和类名前缀），按 Drain3 默认配置（解析树深度 4，"
        f"相似度阈值 0.4，不设掩码规则）拟合，该服务在该段日志上共提取 {len(clusters)} 个模板。",
    ]
    (ROOT / "drain3_template_examples.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    # 供截图用：该服务全部模板，按覆盖日志条数降序
    ordered = sorted(clusters.values(), key=lambda c: c.size, reverse=True)
    (ROOT / "drain3_templates_ts-travel-service.txt").write_text(
        "\n".join(
            f"[模板 {k:02d}] (覆盖 {c.size} 条)  {c.get_template()}"
            for k, c in enumerate(ordered, 1)
        )
        + "\n",
        encoding="utf-8",
    )
    LOGGER.info("drain3 templates: %d (service %s)", len(clusters), LOG_SERVICE)


# --------------------------------------------------------------------------
# 图 2：服务×模态可用性先验
# --------------------------------------------------------------------------
def availability_counts() -> dict[str, list[int]]:
    """用仓库的 numeric / logs 代码在 v8 评价包的 fit Normal 窗口上重算可用性计数。

    判据与 src/service/modeling/availability.py::availability_patterns 一致；
    fit 成员与 data.py::build_sample_lists 一致（split=fit、label=0、资源或调用至少一项有效）。
    日志可用性按 logs.py::prepare_logs 中 bool(selected) 的无分词器近似：
    质量为 OBSERVED 且清洗后至少有一条非空消息。
    """
    from src.service.modeling.logs import _messages
    from src.service.modeling.numeric import _numeric_frames

    resource = pd.read_parquet(PREP_TT / "resource_windows.parquet")
    execution = pd.read_parquet(PREP_TT / "execution_windows.parquet")
    logs = pd.read_parquet(PREP_TT / "log_windows.parquet")
    splits = pd.read_parquet(V8_LABELS / "splits.parquet")[["sample_id", "split"]]
    labels = pd.read_parquet(V8_LABELS / "labels.parquet")[["sample_id", "label"]]

    _, masks = _numeric_frames(SimpleNamespace(resource=resource, execution=execution), {})
    frame = pd.DataFrame(
        {
            "sample_id": resource["sample_id"].to_numpy(),
            "service": resource["canonical_service_id"].to_numpy(),
            "resource": masks[["cpu_cores", "memory_usage_ratio", "process_count"]]
            .any(axis=1)
            .to_numpy(),
            "execution": masks.drop(columns=["cpu_cores", "memory_usage_ratio", "process_count"])
            .any(axis=1)
            .to_numpy(),
        }
    )
    frame = frame.merge(splits, on="sample_id").merge(labels, on="sample_id")
    frame = frame[frame.split.eq("fit") & frame.label.eq(0) & (frame.resource | frame.execution)]

    observed_logs = logs[logs.sample_id.isin(frame.sample_id) & logs.quality_status.eq("OBSERVED")]
    log_ok = {row.sample_id: len(_messages(row)[0]) > 0 for _, row in observed_logs.iterrows()}
    frame["log"] = frame.sample_id.map(log_ok).fillna(False).astype(bool)
    frame["pattern"] = (
        frame.resource.astype(int) * 4 + frame.execution.astype(int) * 2 + frame.log.astype(int)
    )
    return {
        service: np.bincount(group.pattern, minlength=8).tolist()
        for service, group in frame.groupby("service")
    }


def plot_service_availability_prior() -> None:
    counts = availability_counts()
    saved = json.loads((RUN_023 / "availability_prior.json").read_text())["counts"]
    if counts != saved:
        raise ValueError("recomputed availability counts differ from saved availability_prior.json")
    LOGGER.info("recomputed counts identical to run availability_prior.json")

    rows = []
    for service, vector in counts.items():
        vector = np.asarray(vector)
        total = vector.sum()
        patterns = np.arange(8)
        rows.append(
            {
                "service": service,
                "运行指标": vector[(patterns & 4) != 0].sum() / total,
                "调用链": vector[(patterns & 2) != 0].sum() / total,
                "日志": vector[(patterns & 1) != 0].sum() / total,
            }
        )
    table = pd.DataFrame(rows).set_index("service")
    table = (
        table.assign(_trace=table["调用链"].round(2), _log=table["日志"].round(2))
        .sort_values(["_trace", "_log", "运行指标"], ascending=False)
        .drop(columns=["_trace", "_log"])
    )
    table.to_csv(ROOT / "service_availability_prior.csv")

    fig, axis = plt.subplots(figsize=(A4_WIDTH * 0.72, 7.2))
    image = axis.imshow(table.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    axis.set_xticks(range(table.shape[1]), table.columns)
    axis.set_yticks(range(table.shape[0]), table.index, fontsize=7.5)
    axis.xaxis.tick_top()
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            value = table.iat[i, j]
            axis.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=7.5,
                color="white" if value > 0.6 else EDGE,
            )
    axis.set_xticks(np.arange(-0.5, table.shape[1]), minor=True)
    axis.set_yticks(np.arange(-0.5, table.shape[0]), minor=True)
    axis.grid(which="minor", color="white", lw=1.0)
    axis.tick_params(which="both", length=0)
    colorbar = fig.colorbar(image, ax=axis, fraction=0.06, pad=0.03)
    colorbar.set_label("拟合用正常窗口中该模态有观测的频率")
    fig.tight_layout()
    _save(fig, "service_availability_prior")


def plot_service_availability_prior_horizontal() -> None:
    """横向版本：行为模态、列为服务；读 plot_service_availability_prior 写出的 CSV。"""
    table = pd.read_csv(ROOT / "service_availability_prior.csv", index_col=0).T
    names = [s.removeprefix("ts-").removesuffix("-service") for s in table.columns]
    fig, axis = plt.subplots(figsize=(A4_WIDTH * 1.25, 2.6))
    image = axis.imshow(table.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    axis.set_yticks(range(table.shape[0]), table.index)
    axis.set_xticks(range(table.shape[1]), names, rotation=60, ha="right", fontsize=7.5)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            value = table.iat[i, j]
            axis.text(
                j,
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=6,
                color="white" if value > 0.6 else EDGE,
            )
    axis.set_xticks(np.arange(-0.5, table.shape[1]), minor=True)
    axis.set_yticks(np.arange(-0.5, table.shape[0]), minor=True)
    axis.grid(which="minor", color="white", lw=1.0)
    axis.tick_params(which="both", length=0)
    colorbar = fig.colorbar(image, ax=axis, fraction=0.025, pad=0.01)
    colorbar.set_label("有观测的频率", fontsize=8)
    fig.tight_layout()
    _save(fig, "service_availability_prior_h")


def plot_service_availability_bar() -> None:
    """分组横向柱状图：纵轴为服务，横向柱长为各观测来源在拟合正常窗口中的可用率 p_{s,k}。"""
    table = pd.read_csv(ROOT / "service_availability_prior.csv", index_col=0)
    names = [s.removeprefix("ts-").removesuffix("-service") for s in table.index]
    colors = {"运行指标": BLUE, "调用链": "#22b8cf", "日志": "#51b84b"}
    positions = np.arange(len(table))
    height = 0.27
    fig, axis = plt.subplots(figsize=(A4_WIDTH, 8.6))
    for index, column in enumerate(table.columns):
        offset = (index - 1) * (height + 0.02)
        values = table[column].to_numpy()
        axis.barh(
            positions + offset,
            values,
            height=height,
            label=column,
            color=colors[column],
            edgecolor="white",
            linewidth=0.35,
        )
        # 低可用率柱很短，标出数值；零值标 0，避免读者误以为数据缺失
        for y, value in zip(positions + offset, values):
            if value < 0.2:
                axis.text(value + 0.01, y, f"{value:.2f}", ha="left", va="center", fontsize=6.5)
    axis.set_yticks(positions, names, fontsize=8)
    axis.invert_yaxis()
    axis.set_xlim(0, 1.05)
    axis.set_xticks(np.arange(0, 1.01, 0.2))
    axis.set_xlabel("观测来源可用率")
    axis.set_ylabel("服务")
    axis.grid(axis="x", alpha=0.25)
    axis.set_axisbelow(True)
    axis.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False)
    fig.tight_layout()
    _save(fig, "service_availability_bar")


# --------------------------------------------------------------------------
# 图 3：服务级逐窗异常分数曲线
# --------------------------------------------------------------------------
SCORE_CASE = "Lv_S_HTTPABORT_preserve_20261017T072058Z_daa34643ee434ee4_em"
SCORE_TARGET = "ts-preserve-service"
SCORE_OTHERS = ["ts-order-service", "ts-contacts-service", "ts-station-service"]


def plot_service_score_timeline() -> None:
    scores = pd.read_parquet(RUN_023 / "scores.parquet")
    scores = scores[scores.case_id.eq(SCORE_CASE)]
    threshold = json.loads((RUN_023 / "thresholds.json").read_text())["thresholds"]["0.99"]
    control = json.loads((TT_ROOT / SCORE_CASE / "control" / "fault_control.json").read_text())
    effective, removed = control["effective_ms"], control["removed_ms"]
    scores = scores.assign(minute=(scores.window_start_ms - effective) / 60000)
    keep = scores[scores.canonical_service_id.isin([SCORE_TARGET] + SCORE_OTHERS)]
    keep[["canonical_service_id", "minute", "score"]].sort_values(
        ["canonical_service_id", "minute"]
    ).assign(threshold=threshold, inject_end_min=(removed - effective) / 60000).to_csv(
        ROOT / "service_score_timeline.csv", index=False
    )

    fig, axis = plt.subplots(figsize=(A4_WIDTH, 3.6))
    axis.axvspan(0, (removed - effective) / 60000, color=GRAY, alpha=0.35, lw=0)

    def draw(service: str, **style) -> None:
        part = keep[keep.canonical_service_id.eq(service)].sort_values("minute")
        # 窗口之间缺口超过 1 分钟时断线，避免把未评价窗口之间画成连续曲线
        breaks = part.minute.diff().gt(1.0).cumsum()
        for index, (_, piece) in enumerate(part.groupby(breaks)):
            axis.plot(
                piece.minute,
                piece.score,
                label=style.pop("label", None) if index == 0 else None,
                **style,
            )

    # 只画目标服务：该次运行只对评价集窗口打分，非目标服务注入期窗口为 Unknown、无分数，
    # 画进来会在注入开始处断线，造成"注入后只剩一条曲线"的误读
    draw(SCORE_TARGET, color=RED, lw=1.4, marker="o", ms=2.5, label=f"{SCORE_TARGET}（故障目标）")
    axis.axhline(threshold, color=EDGE, ls="--", lw=1.0)
    axis.text(
        0.99,
        threshold * 0.93,
        "判定阈值（校准集 99 分位）",
        transform=axis.get_yaxis_transform(),
        ha="right",
        va="top",
        fontsize=8,
    )
    axis.set_yscale("log")
    axis.set_xlabel("相对故障生效时刻的时间 (分钟)")
    axis.set_ylabel("异常分数（对数刻度）")
    axis.text(
        (removed - effective) / 120000,
        0.97,
        "故障注入区间",
        transform=axis.get_xaxis_transform(),
        ha="center",
        va="top",
        fontsize=8,
    )
    axis.grid(alpha=0.25, which="major")
    axis.legend(loc="upper left", fontsize=7.5)
    fig.tight_layout()
    _save(fig, "service_score_timeline")


# --------------------------------------------------------------------------
# 图 4、5：接口融合（concat）逐过程 AUROC 与分数分布
# --------------------------------------------------------------------------
def _load_concat(seed_index: int) -> pd.DataFrame:
    frame = pd.read_parquet(CONCAT_DIRS[seed_index] / "scores.parquet")
    frame = frame[
        frame.case_id.str.startswith("Lv_E_") & frame.label_source.isin(INJECT_ONLY)
    ].copy()
    frame["label"] = frame.label_source.map(INJECT_ONLY)
    frame["fault"] = frame.case_id.str.extract(r"Lv_E_HTTP([A-Z]+)_")[0]
    return frame


def concat_case_auroc() -> pd.DataFrame:
    """16 个 Lv_E 过程 × 4 seed 的仅注入期 AUROC；先核对宏平均与汇总表一致。"""
    rows = []
    for seed_index in range(len(CONCAT_DIRS)):
        for case_id, group in _load_concat(seed_index).groupby("case_id"):
            rows.append(
                {
                    "seed_index": seed_index,
                    "case_id": case_id,
                    "fault": group.fault.iloc[0],
                    "endpoint_key": group.loc[group.label.eq(1), "endpoint_key"].iloc[0],
                    "auroc": roc_auc_score(group.label, group.score),
                }
            )
    table = pd.DataFrame(rows)
    if table.case_id.nunique() != 16:
        raise ValueError("expected 16 Lv_E cases with both classes")
    macro = table.groupby("seed_index").auroc.mean().mean()
    if round(macro, 4) != EXPECTED_MACRO:
        raise ValueError(f"macro AUROC {macro:.4f} != {EXPECTED_MACRO}")
    LOGGER.info(
        "reproduced macro AUROC %.4f, by type %s",
        macro,
        table.groupby("fault").auroc.mean().round(4).to_dict(),
    )
    return table


def plot_fusion_case_auroc_heatmap() -> None:
    table = concat_case_auroc()
    per_case = table.groupby(["fault", "case_id", "endpoint_key"], as_index=False).auroc.mean()
    interfaces = per_case.groupby("fault").endpoint_key.apply(lambda s: sorted(s))
    same_set = all(interfaces[f] == interfaces["ABORT"] for f in FAULT_ORDER)
    LOGGER.info("same 4 interfaces across fault types: %s", same_set)
    if not same_set:
        raise ValueError("fault types act on different interface sets; heatmap layout needs rework")
    columns = interfaces["ABORT"]
    grid = per_case.pivot(index="fault", columns="endpoint_key", values="auroc").loc[
        FAULT_ORDER, columns
    ]
    grid.index = [f"{FAULT_ZH[f]} ({f})" for f in FAULT_ORDER]
    grid.to_csv(ROOT / "fusion_case_auroc.csv")

    labels = []
    for column in columns:
        method, path = column.split(":", 1)
        service, rest = path.replace("/api/v1/", "").split("/", 1)
        labels.append(f"{method}\n{service}\n/{rest}")
    fig, axis = plt.subplots(figsize=(A4_WIDTH, 3.6))
    image = axis.imshow(grid.to_numpy(), cmap="Blues", vmin=0.7, vmax=1.0, aspect="auto")
    axis.set_xticks(range(len(labels)), labels, fontsize=7)
    axis.set_yticks(range(len(grid)), grid.index)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            value = grid.iat[i, j]
            axis.text(
                j,
                i,
                f"{value:.4f}",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if value > 0.93 else EDGE,
            )
    axis.set_xticks(np.arange(-0.5, grid.shape[1]), minor=True)
    axis.set_yticks(np.arange(-0.5, grid.shape[0]), minor=True)
    axis.grid(which="minor", color="white", lw=1.5)
    axis.tick_params(which="both", length=0)
    axis.set_xlabel("被注入故障的接口")
    colorbar = fig.colorbar(image, ax=axis, fraction=0.04, pad=0.03)
    colorbar.set_label("AUROC（4 个随机种子均值）")
    fig.tight_layout()
    _save(fig, "fusion_case_auroc_heatmap")


def plot_endpoint_score_timeline() -> None:
    """分模态编码后拼接（seed 42）在一个接口故障过程中各接口的逐窗分数。

    过程按规则选取而非挑效果：取四 seed 平均 AUROC 最接近宏平均的过程。
    """
    table = concat_case_auroc()
    per_case = table.groupby("case_id").auroc.mean()
    case_id = (per_case - per_case.mean()).abs().idxmin()
    LOGGER.info(
        "timeline case %s (AUROC %.4f, macro %.4f)", case_id, per_case[case_id], per_case.mean()
    )

    frame = pd.read_parquet(CONCAT_DIRS[0] / "scores.parquet")
    frame = frame[frame.case_id.eq(case_id)]
    fused = pd.read_csv(DATA_NEW_MERGE / case_id / "_pipeline_out" / "tt_fused_15s.csv")
    start, end = fused.inject_start_ms.dropna().iloc[0], fused.inject_end_ms.dropna().iloc[0]
    target = frame.loc[frame.label_source.eq("controlled_exposure_target"), "endpoint_key"].iloc[0]
    frame = frame.assign(minute=(frame.window_start_ms - start) / 60000)
    frame[["endpoint_key", "minute", "score", "label_source"]].to_csv(
        ROOT / "endpoint_score_timeline.csv", index=False
    )

    fig, axis = plt.subplots(figsize=(A4_WIDTH, 3.6))
    axis.axvspan(0, (end - start) / 60000, color=GRAY, alpha=0.35, lw=0)
    label = "其他接口"
    for endpoint, part in frame.groupby("endpoint_key"):
        if endpoint == target:
            continue
        part = part.sort_values("minute")
        # 低流量接口有无请求的空窗，缺口超过 1 分钟时断线，避免画出跨越空窗的直线
        for _, piece in part.groupby(part.minute.diff().gt(1.0).cumsum()):
            axis.plot(piece.minute, piece.score, color=BLUE, alpha=0.35, lw=0.8, label=label)
            label = None
    part = frame[frame.endpoint_key.eq(target)].sort_values("minute")
    method, path = target.split(":", 1)
    axis.plot(
        part.minute,
        part.score,
        color=RED,
        lw=1.4,
        marker="o",
        ms=2.5,
        label=f"故障接口 {method} {path.replace('/api/v1', '')}",
    )
    axis.set_yscale("log")
    axis.set_xlabel("相对故障注入开始时刻的时间（分钟）")
    axis.set_ylabel("异常分数（对数刻度）")
    axis.text(
        (end - start) / 120000,
        0.97,
        "故障注入区间",
        transform=axis.get_xaxis_transform(),
        ha="center",
        va="top",
        fontsize=8,
    )
    axis.grid(alpha=0.25)
    axis.legend(loc="upper left", fontsize=7.5)
    fig.tight_layout()
    _save(fig, "endpoint_score_timeline")


def plot_fusion_score_distribution() -> None:
    frame = _load_concat(0)  # 单一 seed（42）：不同 seed 的分数尺度不可直接混合
    frame = frame[frame.fault.isin(FAULT_ORDER)]
    frame[["fault", "label", "score"]].to_csv(ROOT / "fusion_score_distribution.csv", index=False)

    fig, axis = plt.subplots(figsize=(A4_WIDTH, 3.8))
    width, gap = 0.34, 0.2
    for index, fault in enumerate(FAULT_ORDER):
        part = frame[frame.fault.eq(fault)]
        for offset, (label, color) in zip((-1, 1), ((0, BLUE), (1, RED))):
            values = part.loc[part.label.eq(label), "score"].to_numpy()
            box = axis.boxplot(
                values,
                positions=[index + offset * (width + gap) / 2],
                widths=width,
                whis=(5, 95),
                showfliers=False,
                patch_artist=True,
                medianprops=dict(color=EDGE, lw=1.2),
                boxprops=dict(edgecolor=EDGE),
                whiskerprops=dict(color=EDGE),
                capprops=dict(color=EDGE),
            )
            box["boxes"][0].set_facecolor(color)
            box["boxes"][0].set_alpha(0.75)
    axis.set_yscale("log")
    axis.set_xticks(range(len(FAULT_ORDER)), [FAULT_ZH[f] for f in FAULT_ORDER])
    axis.set_xlabel("故障类型")
    axis.set_ylabel("异常分数（对数刻度）")
    axis.grid(axis="y", alpha=0.25)
    handles = [
        plt.Rectangle((0, 0), 1, 1, facecolor=BLUE, alpha=0.75, edgecolor=EDGE),
        plt.Rectangle((0, 0), 1, 1, facecolor=RED, alpha=0.75, edgecolor=EDGE),
    ]
    axis.legend(handles, ["同时段其他接口窗口", "故障接口窗口"], loc="upper left")
    fig.tight_layout()
    _save(fig, "fusion_score_distribution")


ALL = [
    plot_endpoint_case_timeseries,
    make_drain3_template_examples,
    plot_service_availability_prior,
    plot_service_availability_prior_horizontal,
    plot_service_availability_bar,
    plot_service_score_timeline,
    plot_fusion_case_auroc_heatmap,
    plot_endpoint_score_timeline,
    plot_fusion_score_distribution,
]

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    wanted = set(sys.argv[1:])
    for function in ALL:
        if not wanted or function.__name__ in wanted:
            function()
