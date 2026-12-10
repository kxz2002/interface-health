"""Chinese draw.io replica of `Service Prior GRU流程图.png` as a .drawio.svg."""

import html
import sys

FONT = "SimSun"
SVG_FONT = "SimSun, Noto Serif CJK SC, Songti SC, serif"
ARROW = "#4b5563"
BLUE, CYAN, GREEN, GRAY, LIGHT, PURPLE, ORANGE = (
    "#2f80ed",
    "#22b8cf",
    "#51b84b",
    "#8a9099",
    "#d3d7dc",
    "#8e6bd8",
    "#f2994a",
)


class Canvas:
    def __init__(self, name, width, height):
        self.name, self.width, self.height = name, width, height
        self.cells, self.svg_shapes, self.svg_paths, self.count = [], [], [], 0

    def _id(self, prefix):
        self.count += 1
        return f"{prefix}{self.count}"

    def rect(
        self,
        x,
        y,
        w,
        h,
        fill="#ffffff",
        stroke=ARROW,
        lines=(),
        dashed=False,
        rx=8,
        top=False,
        sw=1.5,
        nid=None,
    ):
        nid = nid or self._id("r")
        parts = []
        for text, size, bold in lines:
            body = html.escape(text)
            parts.append(
                f'<font style="font-size:{size}px">'
                + (f"<b>{body}</b>" if bold else body)
                + "</font>"
            )
        style = (
            f"rounded={1 if rx else 0};arcSize={6 if top else 12};whiteSpace=wrap;html=1;fillColor={fill};"
            f"strokeColor={stroke};strokeWidth={sw};fontFamily={FONT};fontColor=#000000;"
            f"dashed={1 if dashed else 0};verticalAlign={'top' if top else 'middle'};spacingTop={8 if top else 0};"
        )
        self.cells.append(
            f'<mxCell id="{nid}" value="{html.escape("<br>".join(parts))}" style="{style}" vertex="1" parent="1">'
            f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>'
        )
        dash = ' stroke-dasharray="6 4"' if dashed else ""
        self.svg_shapes.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" stroke="{stroke}" '
            f'stroke-width="{sw}"{dash}/>'
        )
        heights = [size * 1.35 for _, size, _ in lines]
        cursor = y + 8 + 4 if top else y + h / 2 - sum(heights) / 2
        for (text, size, bold), lh in zip(lines, heights):
            weight = ' font-weight="bold"' if bold else ""
            self.svg_shapes.append(
                f'<text x="{x + w / 2}" y="{cursor + size}" font-size="{size}"{weight}>{html.escape(text)}</text>'
            )
            cursor += lh
        return nid

    def squares(self, x, y, colors, size=14, gap=3):
        for k, color in enumerate(colors):
            self.rect(x + k * (size + gap), y, size, size, fill=color, stroke=color, rx=2, sw=1)

    def circle(self, cx, cy, r, label):
        nid = self._id("c")
        style = f"ellipse;whiteSpace=wrap;html=1;fillColor=#ffffff;strokeColor={ARROW};strokeWidth=2;fontFamily={FONT};fontSize=22;"
        self.cells.append(
            f'<mxCell id="{nid}" value="{label}" style="{style}" vertex="1" parent="1">'
            f'<mxGeometry x="{cx - r}" y="{cy - r}" width="{2 * r}" height="{2 * r}" as="geometry"/></mxCell>'
        )
        self.svg_shapes.append(
            f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="#ffffff" stroke="{ARROW}" stroke-width="2"/>'
            f'<text x="{cx}" y="{cy + 8}" font-size="22">{label}</text>'
        )

    def text(self, x, y, value, size=13, color="#374151", width=300):
        nid = self._id("t")
        style = f"text;html=1;align=center;verticalAlign=middle;fontFamily={FONT};fontSize={size};fontColor={color};"
        self.cells.append(
            f'<mxCell id="{nid}" value="{html.escape(value)}" style="{style}" vertex="1" parent="1">'
            f'<mxGeometry x="{x - width / 2}" y="{y - 12}" width="{width}" height="24" as="geometry"/></mxCell>'
        )
        self.svg_shapes.append(
            f'<text x="{x}" y="{y + size / 2 - 1}" font-size="{size}" fill="{color}">{html.escape(value)}</text>'
        )

    def edge(self, points, color=ARROW):
        nid = self._id("e")
        (sx, sy), (tx, ty) = points[0], points[-1]
        inner = "".join(f'<mxPoint x="{px}" y="{py}"/>' for px, py in points[1:-1])
        style = f"endArrow=block;endFill=1;strokeWidth=2;strokeColor={color};rounded=0;"
        self.cells.append(
            f'<mxCell id="{nid}" style="{style}" edge="1" parent="1"><mxGeometry relative="1" as="geometry">'
            f'<mxPoint x="{sx}" y="{sy}" as="sourcePoint"/><mxPoint x="{tx}" y="{ty}" as="targetPoint"/>'
            + (f'<Array as="points">{inner}</Array>' if inner else "")
            + "</mxGeometry></mxCell>"
        )
        px, py = points[-2]
        step = lambda a, b: (a > b) - (a < b)
        end = (tx - 5 * step(tx, px), ty - 5 * step(ty, py))
        d = "M" + " L".join(f"{a} {b}" for a, b in points[:-1] + [end])
        self.svg_paths.append(f'<path d="{d}" stroke="{color}"/>')

    def save(self, path):
        mxfile = (
            f'<mxfile host="app.diagrams.net"><diagram name="{html.escape(self.name)}">'
            f'<mxGraphModel page="1" pageWidth="{self.width}" pageHeight="{self.height}"><root>'
            '<mxCell id="0"/><mxCell id="1" parent="0"/>'
            + "".join(self.cells)
            + "</root></mxGraphModel></diagram></mxfile>"
        )
        doc = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" height="{self.height}" '
            f'viewBox="0 0 {self.width} {self.height}" content="{html.escape(mxfile, quote=True)}">'
            '<rect width="100%" height="100%" fill="#ffffff"/>'
            '<defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto">'
            f'<path d="M0,0 L0,6 L9,3 z" fill="{ARROW}"/></marker></defs>'
            f'<g font-family="{SVG_FONT}" text-anchor="middle" fill="#000000">{"".join(self.svg_shapes)}</g>'
            f'<g stroke-width="2" fill="none" marker-end="url(#arrow)">{"".join(self.svg_paths)}</g></svg>'
        )
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(doc)


def build(path):
    c = Canvas("服务先验 GRU 模型结构", 1820, 900)
    c.text(910, 32, "服务先验 GRU 模型结构", size=28, color="#000000", width=600)
    for x, w, title, fill, stroke in [
        (20, 280, "① 三模态观测", "#f5f9ff", "#9cc3f0"),
        (320, 560, "② 掩码感知的窗口表示", "#f5f9ff", "#9cc3f0"),
        (900, 520, "③ GRU 编码与预测输出", "#f8f5ff", "#b9a6e8"),
        (1440, 370, "④ 异常评分", "#f4fbf2", "#9fd39a"),
    ]:
        c.rect(
            x,
            60,
            w,
            820,
            fill=fill,
            stroke=stroke,
            lines=[(title, 19, True)],
            dashed=True,
            top=True,
        )

    for y, title, desc, color in [
        (130, "运行指标", "资源特征 3 维", BLUE),
        (360, "调用链", "调用执行特征 5 维", CYAN),
        (590, "系统日志", "日志统计特征 4 维", GREEN),
    ]:
        c.rect(
            40,
            y,
            240,
            90,
            fill="#ffffff",
            stroke=color,
            lines=[(title, 17, True), (desc, 14, False)],
            sw=2,
        )
    c.edge([(280, 175), (310, 175), (310, 400), (340, 400)], BLUE)
    c.edge([(280, 420), (340, 420)], CYAN)
    c.edge([(280, 635), (310, 635), (310, 450), (340, 450)], GREEN)

    c.rect(340, 380, 220, 90, lines=[("观测值 x，12 维", 15, True)], top=True)
    c.squares(352, 418, [BLUE] * 3 + [CYAN] * 5 + [GREEN] * 4, size=13, gap=3)
    c.text(450, 452, "每个 15 秒窗口，已标准化", 12)

    for y, h, title, desc, colors in [
        (
            100,
            80,
            "观测掩码 m，12 维",
            "来自各字段的观测质量",
            [GRAY, LIGHT, GRAY, GRAY, LIGHT, GRAY, GRAY, GRAY, LIGHT, GRAY, GRAY, GRAY],
        ),
        (195, 80, "模态可用性 a，3 维", "资源、执行、日志是否有观测", [BLUE, CYAN, GREEN]),
        (290, 70, "历史有效位 r，1 维", "来自历史序列构造", [GRAY]),
    ]:
        c.rect(340, y, 300, h, lines=[(title, 15, True)], top=True)
        c.squares(355, y + 32, colors, size=13)
        c.text(490, y + h - 14, desc, 11, width=280)
    c.rect(690, 215, 160, 50, fill="#eef0f3", lines=[("拼接", 16, True)])
    c.edge([(640, 140), (665, 140), (665, 232), (690, 232)])
    c.edge([(640, 240), (690, 240)])
    c.edge([(640, 325), (665, 325), (665, 248), (690, 248)])

    c.rect(600, 380, 270, 90, lines=[("[x, m, a, r] → 28 维窗口表示", 15, True)], top=True)
    c.squares(
        612, 412, [BLUE] * 3 + [CYAN] * 3 + [GRAY] * 5 + [BLUE, CYAN, GREEN, GRAY], size=12, gap=3
    )
    c.text(735, 452, "缺失值以 0 占位，并由掩码显式标记", 11)
    c.edge([(770, 265), (770, 380)])
    c.edge([(560, 425), (600, 425)])

    c.text(625, 560, "历史输入，4 × 28", 16, color="#000000")
    c.edge([(735, 470), (735, 545)])
    for k, label in enumerate(["t − 4", "t − 3", "t − 2", "t − 1"]):
        y = 585 + k * 38
        c.text(372, y + 14, label, 14, width=60)
        for x, w, color in [(400, 180, None), (590, 160, LIGHT), (760, 55, None), (825, 25, GRAY)]:
            if color is None and w == 180:
                for j, seg in enumerate([BLUE, CYAN, GREEN]):
                    c.rect(x + j * 60, y, 58, 28, fill=seg, stroke="#ffffff", rx=2, sw=1)
            elif color is None:
                for j, seg in enumerate([BLUE, CYAN, GREEN]):
                    c.rect(x + j * 18, y, 17, 28, fill=seg, stroke="#ffffff", rx=2, sw=1)
            else:
                c.rect(x, y, w, 28, fill=color, stroke="#ffffff", rx=2, sw=1)
    for x, label in [(490, "12（观测值）"), (670, "12（掩码）"), (787, "3（可用性）"), (850, "1")]:
        c.text(x, 755, label, 12, width=110)
    c.text(625, 790, "同一过程、同一服务、同一划分内连续的 15 秒窗口", 13)
    c.edge([(850, 640), (895, 640), (895, 385), (920, 385)])

    c.rect(
        920,
        330,
        150,
        110,
        fill="#efe9fb",
        stroke=PURPLE,
        lines=[("共享 GRU", 16, True), ("隐藏维度 32", 14, False)],
        sw=2,
    )
    c.text(1095, 368, "隐状态", 12, width=60)
    c.edge([(1070, 385), (1120, 385)], PURPLE)
    c.rect(
        1120,
        330,
        120,
        110,
        fill="#efe9fb",
        stroke=PURPLE,
        lines=[("线性层", 16, True), ("32 → 15", 14, False)],
        sw=2,
    )
    c.rect(
        1260,
        250,
        160,
        70,
        stroke=PURPLE,
        lines=[("预测观测值", 15, True), ("12 维", 13, False)],
        sw=2,
    )
    c.rect(
        1260,
        380,
        160,
        70,
        stroke=PURPLE,
        lines=[("可用性对数几率", 15, True), ("3 维", 13, False)],
        sw=2,
    )
    c.edge([(1240, 370), (1250, 370), (1250, 285), (1260, 285)], PURPLE)
    c.edge([(1240, 405), (1260, 405)], PURPLE)
    c.circle(1340, 520, 18, "+")
    c.edge([(1340, 450), (1340, 502)])

    c.rect(
        920,
        600,
        170,
        90,
        fill="#fff4ea",
        stroke=ORANGE,
        lines=[
            ("正常拟合窗口的", 15, True),
            ("模态可用性", 15, True),
            ("仅使用训练用正常窗口", 11, False),
        ],
        sw=2,
    )
    c.text(1120, 625, "计数", 12, width=60)
    c.text(1120, 668, "取对数几率", 11, width=60)
    c.edge([(1090, 645), (1150, 645)], ORANGE)
    c.rect(
        1150,
        600,
        170,
        90,
        fill="#fff4ea",
        stroke=ORANGE,
        lines=[("按服务的", 15, True), ("可用性先验", 15, True), ("3 维固定对数几率", 12, False)],
        sw=2,
    )
    c.edge([(1320, 645), (1340, 645), (1340, 538)], ORANGE)
    c.text(1160, 760, "由正常拟合数据的可用性标记估计，训练和推理中保持固定", 12, width=480)

    c.rect(
        1460,
        100,
        330,
        160,
        fill="#f3f4f6",
        stroke=GRAY,
        lines=[("当前窗口观测值与字段掩码", 15, True)],
        top=True,
    )
    c.text(1540, 150, "当前观测值，12 维", 12, width=140)
    c.squares(1480, 165, [GRAY] * 12, size=13)
    c.text(1540, 205, "字段掩码，12 维", 12, width=140)
    c.squares(
        1480,
        220,
        [GRAY, LIGHT, GRAY, GRAY, LIGHT, GRAY, GRAY, GRAY, LIGHT, GRAY, GRAY, GRAY],
        size=13,
    )
    c.rect(
        1620, 320, 160, 60, fill="#eaf6e8", stroke=GREEN, lines=[("掩码观测误差", 15, True)], sw=2
    )
    c.edge([(1700, 260), (1700, 320)], GREEN)
    c.edge([(1420, 285), (1520, 285), (1520, 350), (1620, 350)], PURPLE)
    c.rect(
        1620,
        440,
        160,
        110,
        fill="#f3f4f6",
        stroke=GRAY,
        lines=[("当前模态可用性", 14, True), ("3 维", 13, False)],
        top=True,
    )
    c.squares(1670, 495, [GRAY, GRAY, GRAY], size=16, gap=6)
    c.text(1700, 530, "资源、执行、日志", 11, width=140)
    c.rect(
        1450,
        590,
        140,
        80,
        stroke=PURPLE,
        lines=[("先验调整后的", 13, True), ("可用性对数几率", 13, True), ("3 维", 12, False)],
        sw=2,
    )
    c.edge([(1358, 520), (1430, 520), (1430, 630), (1450, 630)])
    c.rect(1620, 600, 160, 60, fill="#eaf6e8", stroke=GREEN, lines=[("可用性误差", 15, True)], sw=2)
    c.edge([(1700, 550), (1700, 600)], GREEN)
    c.edge([(1590, 630), (1620, 630)], PURPLE)
    c.circle(1700, 720, 18, "+")
    c.edge([(1700, 660), (1700, 702)], GREEN)
    c.edge([(1780, 350), (1798, 350), (1798, 720), (1718, 720)], GREEN)
    c.rect(
        1580,
        780,
        220,
        80,
        fill="#eaf6e8",
        stroke=GREEN,
        lines=[("服务异常分数", 17, True), ("服务 × 15 秒窗口", 13, False)],
        sw=2,
    )
    c.edge([(1700, 738), (1700, 780)], GREEN)
    c.save(path)


if __name__ == "__main__":
    build(sys.argv[1])
