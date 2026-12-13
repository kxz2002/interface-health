"""draw.io architecture figure for independent-concat + Deep SVDD (endpoint level)."""

import sys

from mkgru import ARROW, BLUE, CYAN, GRAY, GREEN, ORANGE, PURPLE, Canvas  # noqa: E402

CLIENT, RESP, RED = "#127a8f", "#d4699e", "#e15759"


class Figure(Canvas):
    def dot(self, cx, cy, r, fill, stroke=None, sw=1.2):
        stroke = stroke or fill
        nid = self._id("d")
        style = f"ellipse;html=1;fillColor={fill};strokeColor={stroke};strokeWidth={sw};"
        self.cells.append(
            f'<mxCell id="{nid}" value="" style="{style}" vertex="1" parent="1">'
            f'<mxGeometry x="{cx - r}" y="{cy - r}" width="{2 * r}" height="{2 * r}" as="geometry"/></mxCell>'
        )
        self.svg_shapes.append(
            f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'
        )

    def ring(self, cx, cy, r, fill, stroke):
        nid = self._id("s")
        style = f"ellipse;html=1;fillColor={fill};strokeColor={stroke};strokeWidth=2;dashed=1;"
        self.cells.append(
            f'<mxCell id="{nid}" value="" style="{style}" vertex="1" parent="1">'
            f'<mxGeometry x="{cx - r}" y="{cy - r}" width="{2 * r}" height="{2 * r}" as="geometry"/></mxCell>'
        )
        self.svg_shapes.append(
            f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="2" stroke-dasharray="7 5"/>'
        )

    def line(self, x1, y1, x2, y2, color="#b8bec8", sw=0.7):
        nid = self._id("l")
        style = f"endArrow=none;strokeWidth={sw};strokeColor={color};"
        self.cells.append(
            f'<mxCell id="{nid}" style="{style}" edge="1" parent="1"><mxGeometry relative="1" as="geometry">'
            f'<mxPoint x="{x1}" y="{y1}" as="sourcePoint"/><mxPoint x="{x2}" y="{y2}" as="targetPoint"/>'
            "</mxGeometry></mxCell>"
        )
        self.svg_shapes.append(
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}"/>'
        )

    def edge(self, points, color=ARROW, dashed=False):
        super().edge(points, color)
        if dashed:
            self.cells[-1] = self.cells[-1].replace("rounded=0;", "rounded=0;dashed=1;")
            self.svg_paths[-1] = self.svg_paths[-1].replace("/>", ' stroke-dasharray="7 5"/>')

    def save(self, path):
        super().save(path)
        # marker 默认按线宽缩放（2 倍），短箭头只剩箭头头部；改为用户坐标下的小箭头
        with open(path, encoding="utf-8") as handle:
            doc = handle.read()
        doc = doc.replace(
            '<marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto">'
            f'<path d="M0,0 L0,6 L9,3 z" fill="{ARROW}"/>',
            '<marker id="arrow" markerUnits="userSpaceOnUse" markerWidth="14" markerHeight="10" refX="11" refY="4" '
            f'orient="auto"><path d="M0,0 L0,8 L12,4 z" fill="{ARROW}"/>',
        )
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(doc)

    def bar(self, x, y, w, h, parts):
        total = sum(n for n, _ in parts)
        for n, color in parts:
            seg = w * n / total
            self.rect(x, y, seg, h, fill=color, stroke="#ffffff", rx=0, sw=1)
            x += seg


def build(path):
    c = Figure("分模态编码后拼接的接口级 Deep SVDD 模型结构", 2100, 820)
    c.text(
        1050, 32, "分模态编码后拼接的接口级 Deep SVDD 模型结构", size=28, color="#000000", width=900
    )
    for x, w, title, fill, stroke in [
        (20, 270, "① 多模态观测", "#f5f9ff", "#9cc3f0"),
        (320, 340, "② 预处理与窗口对齐", "#f5f9ff", "#9cc3f0"),
        (700, 720, "③ 分模态编码与拼接", "#f8f5ff", "#b9a6e8"),
        (1440, 640, "④ Deep SVDD 与异常评分", "#f4fbf2", "#9fd39a"),
    ]:
        c.rect(
            x,
            60,
            w,
            740,
            fill=fill,
            stroke=stroke,
            lines=[(title, 20, True)],
            dashed=True,
            top=True,
        )

    # ① 多模态观测
    c.rect(33, 100, 244, 300, stroke=CYAN, lines=[("接口观测，21 维", 18, True)], top=True, sw=2)
    for y, label, n, color in [
        (158, "调用链统计 · 9 维", 9, CYAN),
        (215, "客户端请求统计 · 9 维", 9, CLIENT),
        (272, "响应级字段 · 3 维", 3, RESP),
    ]:
        c.text(155, y, label, 15, color="#000000", width=230)
        c.squares(155 - n * 17 / 2, y + 13, [color] * n, size=14, gap=3)
    c.text(155, 340, "请求数、时延分位数、错误率、", 14, width=230)
    c.text(155, 364, "状态码比例、响应长度与摘要", 14, width=230)
    for y, title, n, color, d1, d2 in [
        (430, "所属服务运行指标，5 维", 5, BLUE, "CPU 与内存使用率、", "网络收发错误率、进程数"),
        (610, "所属服务日志统计，3 维", 3, GREEN, "日志事件率、错误日志比例、", "模板多样性"),
    ]:
        c.rect(33, y, 244, 150, stroke=color, lines=[(title, 16, True)], top=True, sw=2)
        c.squares(155 - n * 17 / 2, y + 48, [color] * n, size=14, gap=3)
        c.text(155, y + 98, d1, 14, width=230)
        c.text(155, y + 122, d2, 14, width=230)

    # ② 预处理与窗口对齐
    c.rect(335, 100, 310, 230, lines=[("按所属服务与时间窗口对齐", 17, True)], top=True)
    c.rect(
        360,
        140,
        260,
        60,
        stroke=CYAN,
        lines=[("接口窗口", 16, True), ("（接口, 15 秒窗口）", 14, False)],
        sw=2,
    )
    c.rect(
        360,
        240,
        260,
        60,
        stroke=BLUE,
        lines=[("服务窗口", 16, True), ("（所属服务, 15 秒窗口）", 14, False)],
        sw=2,
    )
    c.text(490, 220, "↕ 按所属服务关联", 14, color="#000000", width=200)
    c.rect(
        335,
        370,
        310,
        130,
        lines=[
            ("过程内标准化", 17, True),
            ("z = (x − μ) / σ", 16, False),
            ("μ、σ 按实验过程和接口（服务）计算", 14, False),
            ("样本较少时向全局统计量收缩", 14, False),
        ],
    )
    c.rect(
        335,
        540,
        310,
        90,
        lines=[
            ("缺失值填补", 17, True),
            ("以训练窗口均值填补", 14, False),
            ("全缺失字段置 0", 14, False),
        ],
    )
    c.rect(335, 660, 310, 125, lines=[("三模态窗口输入", 17, True)], top=True)
    for y, label, colors in [
        (700, "接口 21", [CYAN] * 9 + [CLIENT] * 9 + [RESP] * 3),
        (728, "指标 5", [BLUE] * 5),
        (756, "日志 3", [GREEN] * 3),
    ]:
        c.text(380, y + 4, label, 14, color="#000000", width=70)
        c.squares(420, y, colors, size=8, gap=2)

    c.edge([(277, 170), (360, 170)], CYAN)
    c.edge([(277, 505), (300, 505), (300, 262), (360, 262)], BLUE)
    c.edge([(277, 685), (310, 685), (310, 282), (360, 282)], GREEN)
    for y0, y1 in [(330, 370), (500, 540), (630, 660)]:
        c.edge([(490, y0), (490, y1)])

    # ③ 分模态编码与拼接
    c.rect(
        715,
        100,
        540,
        280,
        fill="#ffffff",
        stroke=CYAN,
        lines=[("接口编码分支", 17, True)],
        dashed=True,
        top=True,
    )
    c.rect(
        730,
        180,
        110,
        120,
        stroke=CYAN,
        lines=[("接口输入", 16, True), ("21 维", 15, False)],
        top=True,
        sw=2,
    )
    c.bar(745, 260, 80, 16, [(9, CYAN), (9, CLIENT), (3, RESP)])
    c.rect(
        880,
        185,
        140,
        110,
        fill="#efe9fb",
        stroke=PURPLE,
        lines=[("全连接层", 17, True), ("21 → 16", 16, False), ("无偏置", 14, False)],
        sw=2,
    )
    c.rect(1060, 210, 65, 60, fill="#efe9fb", stroke=PURPLE, lines=[("ReLU", 16, True)], sw=2)
    c.rect(
        1165, 185, 85, 110, stroke=CYAN, lines=[("接口表示", 15, True), ("16 维", 15, False)], sw=2
    )
    c.edge([(840, 240), (880, 240)], PURPLE)
    c.edge([(1020, 240), (1060, 240)], PURPLE)
    c.edge([(1125, 240), (1165, 240)], PURPLE)

    c.rect(
        715,
        410,
        540,
        370,
        fill="#ffffff",
        stroke=BLUE,
        lines=[("服务编码分支", 17, True)],
        dashed=True,
        top=True,
    )
    c.rect(
        730, 470, 105, 80, stroke=BLUE, lines=[("运行指标", 16, True), ("5 维", 15, False)], sw=2
    )
    c.rect(
        730, 640, 105, 80, stroke=GREEN, lines=[("日志统计", 16, True), ("3 维", 15, False)], sw=2
    )
    c.circle(870, 595, 18, "+")
    c.text(906, 625, "8 维", 14, color="#000000", width=50)
    c.rect(
        925,
        540,
        95,
        110,
        fill="#efe9fb",
        stroke=PURPLE,
        lines=[("全连接层", 16, True), ("8 → 16", 16, False), ("无偏置", 14, False)],
        sw=2,
    )
    c.rect(1060, 565, 65, 60, fill="#efe9fb", stroke=PURPLE, lines=[("ReLU", 16, True)], sw=2)
    c.rect(
        1165, 540, 85, 110, stroke=BLUE, lines=[("服务表示", 15, True), ("16 维", 15, False)], sw=2
    )
    c.edge([(835, 510), (870, 510), (870, 577)], BLUE)
    c.edge([(835, 680), (870, 680), (870, 613)], GREEN)
    c.edge([(888, 595), (925, 595)], PURPLE)
    c.edge([(1020, 595), (1060, 595)], PURPLE)
    c.edge([(1125, 595), (1165, 595)], PURPLE)

    c.rect(
        1290,
        150,
        115,
        490,
        fill="#ffffff",
        stroke=PURPLE,
        lines=[("拼接", 17, True), ("融合表示 z", 15, False), ("32 维", 15, False)],
        top=True,
        sw=2,
    )
    for k in range(16):
        c.rect(1325, 270 + k * 15, 11, 11, fill=CYAN, stroke=CYAN, rx=2, sw=1)
        c.rect(1355, 270 + k * 15, 11, 11, fill=BLUE, stroke=BLUE, rx=2, sw=1)
    c.text(1347, 538, "接口 16", 14, color=CLIENT, width=100)
    c.text(1347, 560, "服务 16", 14, color=BLUE, width=100)
    c.edge([(1250, 240), (1290, 240)], CYAN)
    c.edge([(1250, 595), (1290, 595)], BLUE)

    c.edge([(645, 704), (668, 704), (668, 240), (730, 240)], CYAN)
    c.edge([(645, 732), (678, 732), (678, 510), (730, 510)], BLUE)
    c.edge([(645, 760), (688, 760), (688, 680), (730, 680)], GREEN)

    # ④ Deep SVDD 映射网络
    c.rect(
        1455,
        100,
        610,
        290,
        fill="#ffffff",
        stroke=PURPLE,
        lines=[("Deep SVDD 映射网络 φ", 17, True)],
        dashed=True,
        top=True,
    )
    cols = [
        (1550, 8, "#eef0f3", GRAY),
        (1700, 12, "#efe9fb", PURPLE),
        (1850, 12, "#efe9fb", PURPLE),
        (2000, 8, "#eaf6e8", GREEN),
    ]
    cy, gap = 255, 14
    ys = [[cy + (i - (n - 1) / 2) * gap for i in range(n)] for _, n, _, _ in cols]
    for (x, n, fill, stroke), y in zip(cols, ys):
        c.rect(x - 14, y[0] - 13, 28, y[-1] - y[0] + 26, fill=fill, stroke=stroke, rx=12, sw=1.2)
    for (x0, *_), (x1, *_), y0, y1 in zip(cols, cols[1:], ys, ys[1:]):
        for a in y0:
            for b in y1:
                c.line(x0 + 6, a, x1 - 6, b)
    for (x, n, fill, stroke), y in zip(cols, ys):
        for v in y:
            c.dot(x, v, 5, "#ffffff", stroke)
    for x, label in [(1625, "32 → 64"), (1775, "64 → 64"), (1925, "64 → 32")]:
        c.text(x, 152, label, 14, color="#000000", width=90)
    for (x, *_), dim, act in zip(
        cols, ["32 维", "64 维", "64 维", "32 维"], ["输入 z", "ReLU", "ReLU", "表示 φ(x)"]
    ):
        c.text(x, 350, dim, 14, color="#000000", width=90)
        c.text(x, 371, act, 14, width=90)
    c.edge([(1405, 255), (1536, 255)], PURPLE)

    # ④ 超球与评分
    c.rect(
        1470,
        425,
        260,
        125,
        fill="#fff4ea",
        stroke=ORANGE,
        lines=[
            ("球心 c", 17, True),
            ("正常训练窗口表示的均值", 14, False),
            ("分量绝对值小于 0.1 时取 ±0.1", 14, False),
            ("训练与推理中保持固定", 14, False),
        ],
        dashed=True,
        sw=2,
    )
    c.rect(
        1470,
        580,
        260,
        110,
        fill="#efe9fb",
        stroke=PURPLE,
        lines=[
            ("训练目标", 17, True),
            ("最小化正常窗口的 ‖φ(x) − c‖²", 14, False),
            ("编码分支与映射网络联合更新", 14, False),
        ],
        sw=2,
    )

    sx, sy, sr = 1880, 540, 105
    c.ring(sx, sy, sr, "#ffffff", PURPLE)
    for dx, dy in [
        (-30, -22),
        (18, -35),
        (40, 8),
        (-45, 18),
        (5, 30),
        (-12, -48),
        (30, 40),
        (-38, -5),
        (52, -18),
        (-20, 45),
        (12, -10),
        (-55, -30),
        (25, 18),
        (-5, 58),
    ]:
        c.dot(sx + dx, sy + dy, 4, GREEN)
    ax, ay = 1985, 465
    c.edge([(sx, sy), (ax - 4, ay + 3)], RED)
    c.dot(ax, ay, 6, RED)
    c.dot(sx, sy, 5, "#000000")
    c.text(sx - 14, sy + 16, "c", 16, color="#000000", width=20)
    c.text(1958, 520, "s(x)", 15, color=RED, width=50)
    c.edge([(1730, 487), (1758, 487), (1758, sy), (sx - 7, sy)], ORANGE, dashed=True)
    c.edge([(sx, 390), (sx, sy - sr)])
    c.text(sx + 34, 412, "φ(x)", 15, color="#000000", width=50)
    for y, color, label in [(610, GREEN, "正常窗口"), (634, RED, "异常窗口")]:
        c.dot(2005, y, 5, color)
        c.text(2045, y, label, 14, width=60)

    c.rect(
        1730,
        680,
        320,
        100,
        fill="#eaf6e8",
        stroke=GREEN,
        lines=[
            ("接口异常分数", 18, True),
            ("s(x) = ‖φ(x) − c‖²", 15, False),
            ("接口 × 15 秒窗口", 14, False),
        ],
        sw=2,
    )
    c.edge([(sx, sy + sr), (sx, 680)], GREEN)
    c.save(path)


if __name__ == "__main__":
    build(sys.argv[1])
