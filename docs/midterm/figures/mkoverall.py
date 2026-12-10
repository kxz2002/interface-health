"""draw.io overall research framework (Figure 1), layout after the reference report."""

import sys

from mkendpoint import Figure
from mkgru import BLUE, CYAN, ORANGE, PURPLE

DARK = "#1f2937"


class Framework(Figure):
    def dashed_line(self, x1, y1, x2, y2, color=DARK, sw=1.8):
        self.line(x1, y1, x2, y2, color=color, sw=sw)
        self.cells[-1] = self.cells[-1].replace("endArrow=none;", "endArrow=none;dashed=1;")
        self.svg_shapes[-1] = self.svg_shapes[-1].replace("/>", ' stroke-dasharray="8 6"/>')


def boxes_row(c, y, h, w, gap, total_w, items, color, link=True):
    x0 = total_w / 2 - (len(items) * w + (len(items) - 1) * gap) / 2
    for k, (title, desc) in enumerate(items):
        x = x0 + k * (w + gap)
        c.rect(x, y, w, h, stroke=color, lines=[(title, 18, True), (desc, 15, False)], sw=2)
        if k and link:
            c.edge([(x - gap, y + h / 2), (x, y + h / 2)], color)


def build(path):
    W = 1800
    c = Framework("总体研究框架", W, 940)

    c.rect(
        40,
        20,
        W - 80,
        200,
        fill="#fff8f1",
        stroke="#f5c08f",
        lines=[("微服务异常监控应用系统设计与实现", 20, True)],
        dashed=True,
        top=True,
    )
    boxes_row(
        c,
        85,
        100,
        395,
        30,
        W,
        [
            ("多模态数据接入与窗口处理", "按 15 秒窗口整理服务与接口窗口"),
            ("基于 FastAPI 与 Vue 开发前后端", "服务状态概览、接口详情与排查页面"),
            ("基于 MySQL 与文件存储管理数据", "检测事件、模型版本与观测资料"),
            ("基于智能体的辅助排查", "对照两级检测结果，检索证据并生成排查步骤"),
        ],
        ORANGE,
        link=False,
    )

    models = [
        (
            40,
            820,
            "基于服务先验与时序建模的服务级异常检测",
            "#f8f5ff",
            "#b9a6e8",
            PURPLE,
            [
                ("服务窗口输入构造", "12 维观测值、观测标记与模态可用性，4 个历史窗口"),
                ("服务先验 GRU 时序建模", "按服务统计模态可用性先验，以对数几率偏移加入预测"),
                ("异常评分与判定", "观测预测误差与可用性误差，独立正常数据校准阈值"),
            ],
            "服务窗口",
        ),
        (
            980,
            1760,
            "基于单类检测器与多模态融合的接口级异常检测",
            "#f1fafc",
            "#8fd3e0",
            CYAN,
            [
                ("接口观测与响应级字段接入", "调用链统计、客户端请求统计与响应级字段，共 21 维"),
                ("分模态编码与多模态融合", "接口观测与所属服务的运行指标、日志统计分别编码后拼接"),
                ("Deep SVDD 单类检测", "只用正常窗口训练，以表示到球心的距离作为异常分数"),
            ],
            "接口窗口",
        ),
    ]
    for x0, x1, title, fill, stroke, color, steps, sample in models:
        cx = (x0 + x1) / 2
        c.rect(
            x0,
            290,
            x1 - x0,
            380,
            fill=fill,
            stroke=stroke,
            lines=[(title, 20, True)],
            dashed=True,
            top=True,
        )
        for k, (t, d) in enumerate(steps):
            y = 345 + k * 106
            c.rect(cx - 330, y, 660, 80, stroke=color, lines=[(t, 18, True), (d, 15, False)], sw=2)
            if k:
                c.edge([(cx, y - 26), (cx, y)], color)
        c.edge([(cx - 60, 220), (cx - 60, 290)], DARK)
        c.text(cx - 115, 255, "在线窗口", 15, color=DARK, width=90)
        c.edge([(cx + 60, 290), (cx + 60, 220)], DARK)
        c.text(cx + 115, 255, "异常分数", 15, color=DARK, width=90)
        c.edge([(cx, 740), (cx, 670)], DARK)
        c.text(cx + 55, 705, sample, 15, color=DARK, width=90)

    c.dashed_line(820, 480, 980, 480)
    c.text(900, 455, "按服务身份与", 15, color=DARK, width=150)
    c.text(900, 505, "时间窗口关联", 15, color=DARK, width=150)

    c.rect(
        40,
        740,
        W - 80,
        180,
        fill="#f5f9ff",
        stroke="#9cc3f0",
        lines=[("多模态微服务异常数据集构建", 20, True)],
        dashed=True,
        top=True,
    )
    boxes_row(
        c,
        800,
        95,
        370,
        50,
        W,
        [
            ("受控故障注入", "TrainTicket 系统，服务层与接口层故障"),
            ("多模态观测采集", "运行指标、系统日志、调用链与接口响应"),
            ("预处理与标签生成", "身份规范化、窗口对齐与日志模板提取"),
            ("两类窗口样本", "服务 × 15 秒窗口、接口 × 15 秒窗口"),
        ],
        BLUE,
    )
    c.save(path)


if __name__ == "__main__":
    build(sys.argv[1])
